//! Pin-guarded RFC 6902 JSON Patch application, per-operation cherry-picking, inverse-patch
//! computation for exact 1-click revert, and minimal plan diff construction.

use std::collections::BTreeSet;

use json_patch::{Patch, PatchOperation};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, info};

use crate::error::{PlannerError, Result};
use crate::ir::SetPlan;

/// Validated result of applying a pin-guarded RFC 6902 patch onto a base [`SetPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchedSetPlan {
    /// Validated [`SetPlan`] produced by applying `applied_patch`.
    pub plan: SetPlan,
    /// The RFC 6902 patch operations that were applied.
    pub applied_patch: Patch,
    /// Exact RFC 6902 inverse patch (`json_patch::diff(&patched_val, &base_val)`) restoring
    /// the original base plan bit-for-bit.
    pub inverse_patch: Patch,
    /// Human-readable descriptions aligned 1:1 with `applied_patch.0`.
    pub op_descriptions: Vec<String>,
}

/// Applies an RFC 6902 [`Patch`] to `base` while strictly enforcing pinned-slot immutability.
///
/// Any operation touching a slot with `base.slots[idx].pinned == true` — via `op.path()`,
/// `Move`/`Copy` `from` pointers, or whole-array/root replacements that modify, shift, or delete
/// a pinned slot — is hard-blocked with [`PlannerError::PinnedSlotImmutable`].
///
/// Upon success, validates all resulting [`SetPlan`] invariants, computes the exact inverse
/// patch restoring `base` bit-for-bit, and produces human-readable descriptions for every op.
///
/// # Errors
/// Returns:
/// - [`PlannerError::PinnedSlotImmutable`] if any operation touches, shifts, modifies, or deletes
///   a pinned slot.
/// - [`PlannerError::Patch`] if RFC 6902 application fails.
/// - [`PlannerError::Serialization`] if the patched JSON cannot deserialize back into [`SetPlan`].
/// - [`PlannerError::InvalidSetPlan`] if the resulting plan violates structural invariants.
pub fn apply_pin_guarded_patch(base: &SetPlan, patch: &Patch) -> Result<PatchedSetPlan> {
    let base_val = serde_json::to_value(base)?;
    let base_slots_json = base_val
        .get("slots")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);

    // 1. Pre-flight RFC 6901 pointer inspection for every operation (both `path` and `from`).
    for op in &patch.0 {
        guard_operation_against_pins(op, base, base_slots_json)?;
    }

    // 2. Apply RFC 6902 patch cleanly on cloned JSON value.
    let mut patched_val = base_val.clone();
    json_patch::patch(&mut patched_val, patch)?;

    // 3. Deserialize and verify post-patch pinned-slot bit-for-bit preservation (catches indirect
    //    shifts such as inserting/removing an earlier unpinned slot before a pinned slot).
    let patched_plan: SetPlan = serde_json::from_value(patched_val.clone())?;
    for (idx, base_slot) in base.slots.iter().enumerate() {
        if base_slot.pinned && patched_plan.slots.get(idx) != Some(base_slot) {
            return Err(PlannerError::PinnedSlotImmutable {
                slot_index: base_slot.slot_index,
            });
        }
    }

    // 4. Validate structural SetPlan invariants.
    patched_plan.validate()?;

    // 5. Compute exact inverse patch restoring `base_val` bit-for-bit.
    let inverse_patch = json_patch::diff(&patched_val, &base_val);
    let op_descriptions: Vec<String> = patch.0.iter().map(describe_patch_op).collect();

    info!(
        plan_id = %base.id,
        ops = patch.0.len(),
        inverse_ops = inverse_patch.0.len(),
        pinned_slots = base.pinned_slot_indices().len(),
        lint_errors_before = base.lint_errors,
        lint_errors_after = patched_plan.lint_errors,
        "applied pin-guarded RFC 6902 patch"
    );

    Ok(PatchedSetPlan {
        plan: patched_plan,
        applied_patch: patch.clone(),
        inverse_patch,
        op_descriptions,
    })
}

/// Applies only a user-selected subset of operations (`selected_indices`) from `patch` onto
/// `base`, enforcing the exact same pinned-slot guard, invariant validation, and inverse-patch
/// generation as [`apply_pin_guarded_patch`].
///
/// Indices are deduplicated and applied in ascending original patch order so relative operation
/// semantics remain coherent.
///
/// # Errors
/// Returns [`PlannerError::InvalidPatch`] if any index in `selected_indices` is out of bounds,
/// or any error returned by [`apply_pin_guarded_patch`].
pub fn apply_cherry_picked_ops(
    base: &SetPlan,
    patch: &Patch,
    selected_indices: &[usize],
) -> Result<PatchedSetPlan> {
    let mut unique_indices = BTreeSet::new();
    for &idx in selected_indices {
        if idx >= patch.0.len() {
            return Err(PlannerError::InvalidPatch(format!(
                "cherry-pick operation index {idx} out of bounds (patch has {} ops)",
                patch.0.len()
            )));
        }
        unique_indices.insert(idx);
    }

    let selected_ops: Vec<PatchOperation> = unique_indices
        .into_iter()
        .map(|idx| patch.0[idx].clone())
        .collect();
    let filtered_patch = Patch(selected_ops);

    debug!(
        plan_id = %base.id,
        selected = filtered_patch.0.len(),
        total = patch.0.len(),
        "applying cherry-picked RFC 6902 patch operations"
    );

    apply_pin_guarded_patch(base, &filtered_patch)
}

/// Computes a minimal RFC 6902 [`Patch`] transforming `base` into `target`.
///
/// Validates `target` structural invariants before computing the diff so downstream tools never
/// emit structurally broken plans.
///
/// # Errors
/// Returns [`PlannerError::InvalidSetPlan`] if `target` fails invariant validation or
/// [`PlannerError::Serialization`] if JSON conversion fails.
pub fn build_plan_patch(base: &SetPlan, target: &SetPlan) -> Result<Patch> {
    target.validate()?;
    let base_val = serde_json::to_value(base)?;
    let target_val = serde_json::to_value(target)?;
    let patch = json_patch::diff(&base_val, &target_val);

    debug!(
        plan_id = %base.id,
        ops = patch.0.len(),
        "built minimal RFC 6902 set plan diff"
    );

    Ok(patch)
}

fn guard_operation_against_pins(
    op: &PatchOperation,
    base: &SetPlan,
    base_slots_json: &[Value],
) -> Result<()> {
    // `test` is read-only and never mutates the document.
    if matches!(op, PatchOperation::Test(_)) {
        return Ok(());
    }

    let first_pinned = base.slots.iter().find(|s| s.pinned).map(|s| s.slot_index);

    // Check `from` pointer on Move and Copy operations.
    match op {
        PatchOperation::Move(m) => {
            check_pointer_pin_mutation(
                m.from.as_str(),
                op,
                None,
                base,
                base_slots_json,
                first_pinned,
            )?;
            check_pointer_pin_mutation(
                m.path.as_str(),
                op,
                None,
                base,
                base_slots_json,
                first_pinned,
            )?;
            return Ok(());
        }
        PatchOperation::Copy(c) => {
            check_pointer_pin_mutation(
                c.from.as_str(),
                op,
                None,
                base,
                base_slots_json,
                first_pinned,
            )?;
            check_pointer_pin_mutation(
                c.path.as_str(),
                op,
                None,
                base,
                base_slots_json,
                first_pinned,
            )?;
            return Ok(());
        }
        PatchOperation::Add(a) => {
            check_pointer_pin_mutation(
                a.path.as_str(),
                op,
                Some(&a.value),
                base,
                base_slots_json,
                first_pinned,
            )?;
        }
        PatchOperation::Replace(r) => {
            check_pointer_pin_mutation(
                r.path.as_str(),
                op,
                Some(&r.value),
                base,
                base_slots_json,
                first_pinned,
            )?;
        }
        PatchOperation::Remove(r) => {
            check_pointer_pin_mutation(
                r.path.as_str(),
                op,
                None,
                base,
                base_slots_json,
                first_pinned,
            )?;
        }
        PatchOperation::Test(_) => {}
    }

    Ok(())
}

fn check_pointer_pin_mutation(
    pointer: &str,
    op: &PatchOperation,
    new_value: Option<&Value>,
    base: &SetPlan,
    base_slots_json: &[Value],
    first_pinned: Option<u32>,
) -> Result<()> {
    let segments = parse_rfc6901_segments(pointer);

    // Empty pointer `""` targets the root SetPlan document.
    if segments.is_empty() {
        if let Some(pin_idx) = first_pinned {
            if let Some(val) = new_value {
                verify_slots_value_preserves_pins(val.get("slots"), base, base_slots_json)?;
            } else {
                return Err(PlannerError::PinnedSlotImmutable {
                    slot_index: pin_idx,
                });
            }
        }
        return Ok(());
    }

    if segments[0] != "slots" {
        return Ok(());
    }

    // Exact `/slots` array mutation.
    if segments.len() == 1 {
        if let Some(pin_idx) = first_pinned {
            match (op, new_value) {
                (PatchOperation::Replace(_) | PatchOperation::Add(_), Some(val)) => {
                    verify_slots_value_preserves_pins(Some(val), base, base_slots_json)?;
                }
                _ => {
                    return Err(PlannerError::PinnedSlotImmutable {
                        slot_index: pin_idx,
                    });
                }
            }
        }
        return Ok(());
    }

    // `/slots/<index>` or `/slots/<index>/...`
    let index_token = segments[1].as_str();
    if index_token == "-" {
        // Appending past the end of `/slots` does not touch existing pinned slots.
        return Ok(());
    }

    if let Some(idx) = parse_rfc6901_array_index(index_token)
        && let Some(slot) = base.slots.get(idx)
        && slot.pinned
    {
        return Err(PlannerError::PinnedSlotImmutable {
            slot_index: slot.slot_index,
        });
    }

    Ok(())
}

fn verify_slots_value_preserves_pins(
    candidate_slots: Option<&Value>,
    base: &SetPlan,
    base_slots_json: &[Value],
) -> Result<()> {
    let arr = candidate_slots.and_then(Value::as_array);
    for (idx, slot) in base.slots.iter().enumerate() {
        if !slot.pinned {
            continue;
        }
        let matches = arr
            .and_then(|slots| slots.get(idx))
            .is_some_and(|v| base_slots_json.get(idx) == Some(v));
        if !matches {
            return Err(PlannerError::PinnedSlotImmutable {
                slot_index: slot.slot_index,
            });
        }
    }
    Ok(())
}

fn parse_rfc6901_segments(pointer: &str) -> Vec<String> {
    if pointer.is_empty() {
        return Vec::new();
    }
    pointer
        .strip_prefix('/')
        .unwrap_or(pointer)
        .split('/')
        .map(|seg| seg.replace("~1", "/").replace("~0", "~"))
        .collect()
}

fn parse_rfc6901_array_index(token: &str) -> Option<usize> {
    if token.is_empty() || (token.starts_with('0') && token.len() > 1) || token.starts_with('+') {
        return None;
    }
    token.parse::<usize>().ok()
}

fn describe_patch_op(op: &PatchOperation) -> String {
    match op {
        PatchOperation::Add(a) => {
            format!(
                "Add {} = {}",
                format_path_label(a.path.as_str()),
                summarize_value(&a.value)
            )
        }
        PatchOperation::Remove(r) => {
            format!("Remove {}", format_path_label(r.path.as_str()))
        }
        PatchOperation::Replace(r) => {
            format!(
                "Update {} to {}",
                format_path_label(r.path.as_str()),
                summarize_value(&r.value)
            )
        }
        PatchOperation::Move(m) => {
            format!(
                "Move {} -> {}",
                format_path_label(m.from.as_str()),
                format_path_label(m.path.as_str())
            )
        }
        PatchOperation::Copy(c) => {
            format!(
                "Copy {} -> {}",
                format_path_label(c.from.as_str()),
                format_path_label(c.path.as_str())
            )
        }
        PatchOperation::Test(t) => {
            format!(
                "Assert {} == {}",
                format_path_label(t.path.as_str()),
                summarize_value(&t.value)
            )
        }
    }
}

fn format_path_label(pointer: &str) -> String {
    let segments = parse_rfc6901_segments(pointer);
    match segments.as_slice() {
        [] => "set plan".to_owned(),
        [section, idx] if section == "slots" => format!("slot {idx}"),
        [section, idx, field, rest @ ..] if section == "slots" => {
            if rest.is_empty() {
                format!("slot {idx} {field}")
            } else {
                format!("slot {idx} {field}/{}", rest.join("/"))
            }
        }
        [section, idx] if section == "transitions" => format!("transition {idx}"),
        [section, idx, field, rest @ ..] if section == "transitions" => {
            if rest.is_empty() {
                format!("transition {idx} {field}")
            } else {
                format!("transition {idx} {field}/{}", rest.join("/"))
            }
        }
        _ => pointer.to_owned(),
    }
}

fn summarize_value(val: &Value) -> String {
    match val {
        Value::Null => "null".to_owned(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            if s.len() > 48 {
                let truncated: String = s.chars().take(45).collect();
                format!("\"{truncated}...\"")
            } else {
                format!("\"{s}\"")
            }
        }
        Value::Array(arr) => format!("[{} items]", arr.len()),
        Value::Object(map) => {
            if let Some(uuid) = map.get("track_uuid").and_then(Value::as_str) {
                format!("slot({uuid})")
            } else if let Some(arch) = map.get("archetype").and_then(Value::as_str) {
                format!("recipe({arch})")
            } else {
                format!("{{{} fields}}", map.len())
            }
        }
    }
}
