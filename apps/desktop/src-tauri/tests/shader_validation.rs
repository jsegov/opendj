//! Offline GLSL ES 3.00 (`#version 300 es`) shader validation gate powered by `naga`.
//!
//! Validates every `.vert` and `.frag` shader in `apps/desktop/src/shaders/` in CI without a GPU:
//! 1. Enforces strict WebGL2 GLSL ES 3.00 syntax, precision, and paired vertex/fragment varying
//!    interface matching on the raw shader files.
//! 2. Mechanically lowers WebGL2 `#version 300 es` interface declarations into Vulkan GLSL 450
//!    while keeping every function, expression, control-flow branch, and `main()` verbatim.
//! 3. Parses via `naga::front::glsl::Frontend` and validates full IR via `naga::valid::Validator`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use naga::ShaderStage;
use naga::front::glsl::{Frontend, Options};
use naga::valid::{Capabilities, ValidationFlags, Validator};

const EXPECTED_SHADERS: [&str; 6] = [
    "overlay.frag",
    "overlay.vert",
    "waveform_detail.frag",
    "waveform_detail.vert",
    "waveform_overview.frag",
    "waveform_overview.vert",
];

fn shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("src")
        .join("shaders")
}

/// Validates strict WebGL2 GLSL ES 3.00 rules and lowers the interface header to Vulkan GLSL 450
/// so `naga::front::glsl::Frontend` + `naga::valid::Validator` type-check the complete shader body.
#[allow(clippy::too_many_lines)]
fn lower_es300_to_naga_vulkan450(
    source: &str,
    stage: ShaderStage,
    label: &str,
) -> Result<String, String> {
    let lines: Vec<&str> = source.lines().collect();
    let Some(first_non_empty) = lines.iter().map(|l| l.trim()).find(|l| !l.is_empty()) else {
        return Err(format!("{label}: shader file is empty"));
    };
    if first_non_empty != "#version 300 es" {
        return Err(format!(
            "{label}: first non-empty line must be `#version 300 es`, found `{first_non_empty}`"
        ));
    }

    if stage == ShaderStage::Fragment
        && !lines.iter().any(|l| {
            matches!(
                l.trim(),
                "precision highp float;" | "precision mediump float;"
            )
        })
    {
        return Err(format!(
            "{label}: GLSL ES 3.00 fragment shader must declare float precision"
        ));
    }

    for (idx, raw) in lines.iter().enumerate() {
        let code = strip_line_comment(raw).trim();
        let line_no = idx + 1;
        if code.contains("gl_VertexIndex") {
            return Err(format!(
                "{label}:{line_no}: use WebGL2 `gl_VertexID`, not Vulkan `gl_VertexIndex`"
            ));
        }
        if code.contains("layout(binding") || code.contains("layout(set") {
            return Err(format!(
                "{label}:{line_no}: Vulkan descriptor set/binding qualifiers are invalid in WebGL2 GLSL ES 3.00"
            ));
        }
        if (stage == ShaderStage::Vertex && code.starts_with("layout(") && code.contains(" out "))
            || (stage == ShaderStage::Fragment
                && code.starts_with("layout(")
                && code.contains(" in "))
        {
            return Err(format!(
                "{label}:{line_no}: explicit `layout(location = ...)` is forbidden on inter-stage varyings in GLSL ES 3.00"
            ));
        }
    }

    let mut uniform_block_members = Vec::new();
    let mut sampler_decls = Vec::new();
    let mut body_lines = Vec::with_capacity(lines.len() + 16);

    let mut next_binding = 1_u32;
    let mut next_in_loc = 0_u32;
    let mut next_out_loc = 0_u32;
    let mut brace_depth = 0_i32;

    for raw in &lines {
        let trimmed = raw.trim();
        let code = strip_line_comment(raw).trim();

        if trimmed == "#version 300 es" {
            continue;
        }
        if brace_depth == 0 && code.starts_with("precision ") {
            // Precision statements are ES-specific; omit in core 450 while keeping line count close.
            body_lines.push(String::new());
            continue;
        }

        if brace_depth == 0
            && let Some(rest) = code.strip_prefix("uniform ")
            && rest.ends_with(';')
        {
            if is_sampler_uniform(rest) {
                let binding = next_binding;
                next_binding += 1;
                let vulkan_decl = lower_es_sampler_decl(rest);
                sampler_decls.push(format!(
                    "layout(set = 0, binding = {binding}) uniform {vulkan_decl}"
                ));
            } else {
                uniform_block_members.push(format!("    {rest}"));
            }
            body_lines.push(String::new());
            continue;
        }

        if brace_depth == 0 && code.starts_with("in ") && code.ends_with(';') {
            let loc = next_in_loc;
            next_in_loc += 1;
            body_lines.push(format!("layout(location = {loc}) {code}"));
            continue;
        }

        if brace_depth == 0 && code.starts_with("out ") && code.ends_with(';') {
            let loc = next_out_loc;
            next_out_loc += 1;
            body_lines.push(format!("layout(location = {loc}) {code}"));
            continue;
        }

        for ch in code.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth -= 1,
                _ => {}
            }
        }
        body_lines.push((*raw).to_owned());
    }

    let mut vulkan_src = String::with_capacity(source.len() + 256);
    vulkan_src.push_str("#version 450 core\n");
    if stage == ShaderStage::Vertex {
        vulkan_src.push_str("#define gl_VertexID gl_VertexIndex\n");
    }
    if !uniform_block_members.is_empty() {
        vulkan_src.push_str("layout(set = 0, binding = 0) uniform OpenDjUniforms {\n");
        for member in &uniform_block_members {
            vulkan_src.push_str(member);
            vulkan_src.push('\n');
        }
        vulkan_src.push_str("};\n");
    }
    for sampler in &sampler_decls {
        vulkan_src.push_str(sampler);
        vulkan_src.push('\n');
    }
    for line in &body_lines {
        vulkan_src.push_str(line);
        vulkan_src.push('\n');
    }

    Ok(vulkan_src)
}

fn validate_shader_source(source: &str, stage: ShaderStage, label: &str) -> Result<(), String> {
    let vulkan_src = lower_es300_to_naga_vulkan450(source, stage, label)?;

    let mut frontend = Frontend::default();
    let module = frontend
        .parse(&Options::from(stage), &vulkan_src)
        .map_err(|errs| {
            format!("{label}: naga GLSL parse error:\n{errs:?}\n--- lowered ---\n{vulkan_src}")
        })?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    validator
        .validate(&module)
        .map_err(|err| format!("{label}: naga IR validation error:\n{err:?}"))?;

    Ok(())
}

fn strip_line_comment(line: &str) -> &str {
    line.split("//").next().unwrap_or("")
}

fn is_sampler_uniform(rest: &str) -> bool {
    let ty = rest.split_whitespace().next().unwrap_or("");
    ty.contains("sampler")
}

/// Maps WebGL2 ES 3.00 combined sampler types (`usampler2D`, `isampler2D`, `sampler2D`) to
/// Vulkan 450 texture types (`utexture2D`, `itexture2D`, `texture2D`) accepted by `naga`.
fn lower_es_sampler_decl(rest: &str) -> String {
    let mut parts = rest.splitn(2, char::is_whitespace);
    let ty = parts.next().unwrap_or("");
    let tail = parts.next().unwrap_or("").trim();
    let vulkan_ty = match ty {
        "usampler2D" => "utexture2D",
        "isampler2D" => "itexture2D",
        "sampler2D" => "texture2D",
        other => other,
    };
    format!("{vulkan_ty} {tail}")
}

/// Extracts top-level bare `in <type> <name>;` or `out <type> <name>;` varyings for pair matching.
fn extract_varyings(source: &str, qualifier: &str) -> Vec<(String, String)> {
    let prefix = format!("{qualifier} ");
    let mut out = Vec::new();
    let mut depth = 0_i32;

    for raw in source.lines() {
        let code = strip_line_comment(raw).trim();
        if depth == 0
            && let Some(rest) = code.strip_prefix(&prefix)
            && let Some(trimmed) = rest.strip_suffix(';')
        {
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if tokens.len() >= 2 {
                out.push((
                    tokens[tokens.len() - 2].to_owned(),
                    tokens[tokens.len() - 1].to_owned(),
                ));
            }
        }
        for ch in code.chars() {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {}
            }
        }
    }
    out
}

#[test]
fn all_desktop_glsl_es300_shaders_parse_and_validate_with_naga() {
    let dir = shaders_dir();
    assert!(
        dir.is_dir(),
        "expected shaders directory at '{}'",
        dir.display()
    );

    let mut found_names = Vec::new();
    let mut vert_varyings: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut frag_varyings: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();

    let entries = fs::read_dir(&dir);
    assert!(entries.is_ok(), "failed to read shaders dir");
    if let Ok(read_dir) = entries {
        for entry in read_dir.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let stage = match ext {
                "vert" => ShaderStage::Vertex,
                "frag" => ShaderStage::Fragment,
                _ => continue,
            };
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_owned();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned();

            let src_res = fs::read_to_string(&path);
            assert!(src_res.is_ok(), "failed to read shader '{file_name}'");
            if let Ok(source) = src_res {
                let res = validate_shader_source(&source, stage, &file_name);
                assert!(res.is_ok(), "{}", res.err().unwrap_or_default());

                match stage {
                    ShaderStage::Vertex => {
                        vert_varyings.insert(stem, extract_varyings(&source, "out"));
                    }
                    ShaderStage::Fragment => {
                        frag_varyings.insert(stem, extract_varyings(&source, "in"));
                    }
                    _ => {}
                }
            }
            found_names.push(file_name);
        }
    }

    found_names.sort();
    for expected in EXPECTED_SHADERS {
        assert!(
            found_names.iter().any(|n| n == expected),
            "missing required shader '{expected}' in '{}'",
            dir.display()
        );
    }

    // Verify paired vertex `out` varyings match paired fragment `in` varyings identically.
    for (stem, v_outs) in &vert_varyings {
        if let Some(f_ins) = frag_varyings.get(stem) {
            assert_eq!(
                v_outs, f_ins,
                "varying interface mismatch between {stem}.vert and {stem}.frag"
            );
        }
    }
}

#[test]
fn naga_validator_rejects_broken_glsl_and_non_es300_shaders() {
    let missing_version = "precision highp float;\nout vec4 c;\nvoid main() { c = vec4(1.0); }\n";
    assert!(validate_shader_source(missing_version, ShaderStage::Fragment, "bad_version").is_err());

    let missing_precision = "#version 300 es\nout vec4 c;\nvoid main() { c = vec4(1.0); }\n";
    assert!(
        validate_shader_source(missing_precision, ShaderStage::Fragment, "no_precision").is_err()
    );

    let type_error = "#version 300 es\nprecision highp float;\nout vec4 c;\nvoid main() { float x = vec3(1.0); c = vec4(x); }\n";
    assert!(validate_shader_source(type_error, ShaderStage::Fragment, "type_error").is_err());

    let undefined_ident =
        "#version 300 es\nprecision highp float;\nout vec4 c;\nvoid main() { c = u_missing; }\n";
    assert!(validate_shader_source(undefined_ident, ShaderStage::Fragment, "undef").is_err());
}
