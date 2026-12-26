import {
  Activity,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  RefreshCw,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { useMemo, useState } from "react";
import type {
  AiFeedbackTagDto,
  AiTraceDetailDto,
  AiTraceSourceDto,
  AiTraceSummaryDto,
  ExportTraceEvalCaseResultDto,
} from "../bindings";
import {
  FEEDBACK_TAG_OPTIONS,
  type TraceSpanTreeNode,
  buildSpanTree,
  prettyPrintJson,
  spanKindLabel,
} from "../utils/setIde";

interface TraceInspectorDrawerProps {
  readonly traces: readonly AiTraceSummaryDto[];
  readonly sourceFilter: AiTraceSourceDto | null;
  readonly selectedTraceId: string | null;
  readonly selectedDetail: AiTraceDetailDto | null;
  readonly tracesLoading: boolean;
  readonly detailLoading: boolean;
  readonly submittingFeedback: boolean;
  readonly exportedEval: ExportTraceEvalCaseResultDto | null;
  readonly onChangeSourceFilter: (source: AiTraceSourceDto | null) => void;
  readonly onRefresh: () => void;
  readonly onSelectTrace: (traceId: string) => void;
  readonly onSubmitFeedback: (
    traceId: string,
    rating: number,
    tags: AiFeedbackTagDto[],
    note: string,
  ) => void;
  readonly onExportEvalCase: (traceId: string) => void;
  readonly onClearExportedEval: () => void;
}

const SOURCE_FILTERS: readonly {
  readonly value: AiTraceSourceDto | null;
  readonly label: string;
}[] = [
  { value: null, label: "All" },
  { value: "set_ide", label: "Set IDE" },
  { value: "voice", label: "Voice" },
  { value: "pivot", label: "Pivot" },
  { value: "eval", label: "Eval" },
];

function sourceLabel(source: AiTraceSourceDto): string {
  switch (source) {
    case "set_ide":
      return "Set IDE";
    case "voice":
      return "Voice";
    case "pivot":
      return "Pivot";
    case "eval":
      return "Eval";
  }
}

interface SpanTreeRowsProps {
  readonly nodes: readonly TraceSpanTreeNode[];
  readonly traceStartMs: number;
  readonly traceTotalMs: number;
  readonly expandedSpans: Readonly<Record<string, boolean>>;
  readonly onToggleSpan: (spanId: string) => void;
}

function SpanTreeRows({
  nodes,
  traceStartMs,
  traceTotalMs,
  expandedSpans,
  onToggleSpan,
}: SpanTreeRowsProps) {
  return (
    <>
      {nodes.map((node) => {
        const { span, depth, children } = node;
        const isExpanded = expandedSpans[span.span_id] === true;
        const safeTotal = Math.max(1, traceTotalMs);
        const offsetPct = Math.max(
          0,
          Math.min(92, ((span.started_at - traceStartMs) / safeTotal) * 100),
        );
        const widthPct = Math.max(
          4,
          Math.min(100 - offsetPct, (span.latency_ms / safeTotal) * 100),
        );

        return (
          <div key={span.span_id} className="trace-span-node">
            <button
              type="button"
              className={`trace-span-row kind-${span.span_kind} ${isExpanded ? "expanded" : ""}`}
              style={{ paddingLeft: `${String(6 + depth * 14)}px` }}
              aria-expanded={isExpanded}
              data-testid={`trace-span-row-${span.span_id}`}
              data-span-kind={span.span_kind}
              data-span-name={span.name}
              onClick={() => {
                onToggleSpan(span.span_id);
              }}
            >
              <span className="span-chevron">
                {isExpanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
              </span>
              <span className={`span-kind-badge kind-${span.span_kind}`}>
                {spanKindLabel(span.span_kind)}
              </span>
              <span className="span-name mono" title={span.name}>
                {span.name}
              </span>
              <span className="span-waterfall-track" aria-hidden="true">
                <span
                  className={`span-waterfall-bar kind-${span.span_kind}`}
                  style={{
                    left: `${offsetPct.toFixed(1)}%`,
                    width: `${widthPct.toFixed(1)}%`,
                  }}
                />
              </span>
              <span className="span-latency mono-tiny">{String(span.latency_ms)} ms</span>
            </button>

            {isExpanded && (
              <div
                className="span-payload-drawer"
                style={{ marginLeft: `${String(14 + depth * 14)}px` }}
                data-testid={`span-payload-${span.span_id}`}
              >
                <div className="span-payload-meta mono-tiny">
                  <span>Status: {span.status}</span>
                  <span>·</span>
                  <span>
                    Tokens: {String(span.input_tokens)} in / {String(span.output_tokens)} out
                  </span>
                </div>
                <div className="span-json-section">
                  <span className="span-json-label">Attributes (gen_ai.*)</span>
                  <pre className="span-json-pre mono">{prettyPrintJson(span.attributes_json)}</pre>
                </div>
                {span.input_json !== null && (
                  <div className="span-json-section">
                    <span className="span-json-label">Input (Redacted)</span>
                    <pre className="span-json-pre mono">{prettyPrintJson(span.input_json)}</pre>
                  </div>
                )}
                {span.output_json !== null && (
                  <div className="span-json-section">
                    <span className="span-json-label">Output (Redacted)</span>
                    <pre className="span-json-pre mono">{prettyPrintJson(span.output_json)}</pre>
                  </div>
                )}
              </div>
            )}

            {children.length > 0 && (
              <SpanTreeRows
                nodes={children}
                traceStartMs={traceStartMs}
                traceTotalMs={traceTotalMs}
                expandedSpans={expandedSpans}
                onToggleSpan={onToggleSpan}
              />
            )}
          </div>
        );
      })}
    </>
  );
}

export function TraceInspectorDrawer({
  traces,
  sourceFilter,
  selectedTraceId,
  selectedDetail,
  tracesLoading,
  detailLoading,
  submittingFeedback,
  exportedEval,
  onChangeSourceFilter,
  onRefresh,
  onSelectTrace,
  onSubmitFeedback,
  onExportEvalCase,
  onClearExportedEval,
}: TraceInspectorDrawerProps) {
  const [lastTraceId, setLastTraceId] = useState<string | null>(selectedTraceId);
  const [expandedSpans, setExpandedSpans] = useState<Record<string, boolean>>({});
  const [rating, setRating] = useState<number>(-1);
  const [selectedTags, setSelectedTags] = useState<AiFeedbackTagDto[]>([]);
  const [note, setNote] = useState<string>("");
  const [copiedNotice, setCopiedNotice] = useState<boolean>(false);

  // Reset per-trace expanded payloads & triage form cleanly on selection change
  if (lastTraceId !== selectedTraceId) {
    setLastTraceId(selectedTraceId);
    setExpandedSpans({});
    setSelectedTags([]);
    setNote("");
    setCopiedNotice(false);
  }

  const spanTree = useMemo(
    () => (selectedDetail !== null ? buildSpanTree(selectedDetail.spans) : []),
    [selectedDetail],
  );

  const toggleTag = (tag: AiFeedbackTagDto): void => {
    setSelectedTags((prev) =>
      prev.includes(tag) ? prev.filter((item) => item !== tag) : [...prev, tag],
    );
  };

  const handleToggleSpan = (spanId: string): void => {
    setExpandedSpans((prev) => ({ ...prev, [spanId]: prev[spanId] !== true }));
  };

  const handleSubmitFeedback = (): void => {
    if (selectedDetail === null) return;
    onSubmitFeedback(selectedDetail.trace.trace_id, rating, selectedTags, note);
    setNote("");
    setSelectedTags([]);
  };

  const handleCopyJsonl = (): void => {
    if (exportedEval === null) return;
    if (typeof navigator !== "undefined" && "clipboard" in navigator) {
      void navigator.clipboard.writeText(exportedEval.jsonl_line).catch(() => {
        // Clipboard may be restricted in headless contexts
      });
    }
    setCopiedNotice(true);
    setTimeout(() => {
      setCopiedNotice(false);
    }, 1800);
  };

  return (
    <div className="drawer-body" data-testid="trace-inspector-drawer">
      {/* Header Controls & Source Filter */}
      <div className="trace-toolbar">
        <fieldset className="segmented-group fieldset-reset" aria-label="Filter traces by source">
          {SOURCE_FILTERS.map((sf) => (
            <button
              key={sf.label}
              type="button"
              className={`seg-btn ${sourceFilter === sf.value ? "active" : ""}`}
              data-testid={`trace-source-filter-${sf.value ?? "all"}`}
              onClick={() => {
                onChangeSourceFilter(sf.value);
              }}
            >
              {sf.label}
            </button>
          ))}
        </fieldset>
        <button
          type="button"
          className="icon-btn"
          aria-label="Refresh AI traces"
          disabled={tracesLoading}
          onClick={onRefresh}
        >
          <RefreshCw size={13} />
        </button>
      </div>

      {/* Trace List */}
      <div className="trace-list" data-testid="trace-list">
        {traces.length === 0 ? (
          <div className="inspector-empty-small">
            {tracesLoading
              ? "Loading SQLite V3 Rig traces…"
              : "No traces recorded yet. Run a Set IDE agent turn to capture a Rig trace."}
          </div>
        ) : (
          traces.map((tr) => {
            const isSelected = tr.trace_id === selectedTraceId;
            return (
              <button
                key={tr.trace_id}
                type="button"
                className={`trace-list-item ${isSelected ? "selected" : ""}`}
                data-testid={`trace-item-${tr.trace_id}`}
                onClick={() => {
                  onSelectTrace(tr.trace_id);
                }}
              >
                <div className="trace-item-top">
                  <span className={`trace-source-pill source-${tr.source}`}>
                    {sourceLabel(tr.source)}
                  </span>
                  <span className="trace-model mono">{tr.model}</span>
                  <span className={`trace-status status-${tr.status}`}>{tr.status}</span>
                  {tr.latest_rating !== null && (
                    <span
                      className={`trace-rating-badge ${
                        tr.latest_rating > 0 ? "rating-up" : "rating-down"
                      }`}
                      data-testid={`trace-rating-${tr.trace_id}`}
                    >
                      {tr.latest_rating > 0 ? "👍" : "👎"}
                    </span>
                  )}
                </div>
                <div className="trace-item-prompt">{tr.prompt_summary || "(untitled turn)"}</div>
                <div className="trace-item-metrics mono-tiny">
                  <span>
                    {String(tr.input_tokens + tr.output_tokens)} tok
                    {tr.cached_tokens > 0 ? ` (${String(tr.cached_tokens)} cached)` : ""}
                  </span>
                  <span>·</span>
                  <span>{String(tr.latency_ms)} ms</span>
                  <span>·</span>
                  <span>
                    Lints {String(tr.lint_errors_before)}→{String(tr.lint_errors_after)}
                  </span>
                </div>
              </button>
            );
          })
        )}
      </div>

      {/* Selected Trace Waterfall + Triage Feedback + JSONL Eval Export */}
      {detailLoading && (
        <div className="inspector-empty-small">Loading parent/child span waterfall…</div>
      )}

      {selectedDetail !== null && !detailLoading && (
        <div className="trace-detail-panel" data-testid="trace-detail-panel">
          <div className="trace-detail-head">
            <div className="trace-detail-title">
              <Activity size={13} className="brand-icon" />
              <span className="section-tag">
                RIG SPAN WATERFALL ({String(selectedDetail.spans.length)} spans)
              </span>
            </div>
            <button
              type="button"
              className="btn-ghost btn-xs"
              data-testid="export-eval-case-btn"
              onClick={() => {
                onExportEvalCase(selectedDetail.trace.trace_id);
              }}
            >
              <Download size={11} />
              <span>Export Eval Case (JSONL)</span>
            </button>
          </div>

          <div className="trace-span-tree" data-testid="trace-span-tree">
            <SpanTreeRows
              nodes={spanTree}
              traceStartMs={selectedDetail.trace.started_at}
              traceTotalMs={Math.max(
                1,
                selectedDetail.trace.ended_at - selectedDetail.trace.started_at,
                selectedDetail.trace.latency_ms,
              )}
              expandedSpans={expandedSpans}
              onToggleSpan={handleToggleSpan}
            />
          </div>

          {/* Exported Redacted JSONL Preview */}
          {exportedEval !== null && (
            <div className="eval-export-box" data-testid="exported-jsonl-preview">
              <div className="eval-export-head">
                <span className="section-tag">REDACTED JSONL EVAL CASE</span>
                <div className="eval-export-actions">
                  <button
                    type="button"
                    className="micro-btn active-cyan"
                    data-testid="copy-eval-jsonl-btn"
                    onClick={handleCopyJsonl}
                  >
                    <Copy size={10} />
                    <span>{copiedNotice ? "Copied!" : "Copy JSONL"}</span>
                  </button>
                  <button type="button" className="micro-btn" onClick={onClearExportedEval}>
                    Hide
                  </button>
                </div>
              </div>
              <pre className="eval-jsonl-pre mono" data-testid="exported-jsonl-text">
                {exportedEval.jsonl_line}
              </pre>
            </div>
          )}

          {/* 1-Click Thumbs Up / Down Triage Panel */}
          <div className="trace-feedback-panel" data-testid="trace-feedback-panel">
            <div className="trace-feedback-head">
              <span className="section-tag">EVAL TRIAGE FEEDBACK</span>
              <div className="thumbs-toggle-row">
                <button
                  type="button"
                  className={`micro-btn ${rating === 1 ? "active-green" : ""}`}
                  aria-pressed={rating === 1}
                  data-testid="feedback-thumbs-up"
                  onClick={() => {
                    setRating(1);
                  }}
                >
                  <ThumbsUp size={11} />
                  <span>Good</span>
                </button>
                <button
                  type="button"
                  className={`micro-btn ${rating === -1 ? "active-red" : ""}`}
                  aria-pressed={rating === -1}
                  data-testid="feedback-thumbs-down"
                  onClick={() => {
                    setRating(-1);
                  }}
                >
                  <ThumbsDown size={11} />
                  <span>Flag</span>
                </button>
              </div>
            </div>

            <div className="feedback-tags-grid">
              {FEEDBACK_TAG_OPTIONS.map((opt) => {
                const active = selectedTags.includes(opt.tag);
                return (
                  <button
                    key={opt.tag}
                    type="button"
                    aria-pressed={active}
                    className={`micro-btn feedback-tag-pill ${
                      active ? (opt.sentiment === "pos" ? "active-green" : "active-amber") : ""
                    }`}
                    data-testid={`feedback-tag-${opt.tag}`}
                    onClick={() => {
                      toggleTag(opt.tag);
                    }}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <div className="feedback-submit-row">
              <input
                type="text"
                className="studio-input"
                placeholder="Optional triage note (secrets auto-redacted)…"
                aria-label="Trace triage note"
                value={note}
                data-testid="feedback-note-input"
                onChange={(e) => {
                  setNote(e.target.value);
                }}
              />
              <button
                type="button"
                className="btn-primary btn-xs"
                disabled={submittingFeedback}
                data-testid="submit-feedback-btn"
                onClick={handleSubmitFeedback}
              >
                Save
              </button>
            </div>

            {selectedDetail.feedback.length > 0 && (
              <div className="feedback-history-list" data-testid="feedback-history-list">
                {selectedDetail.feedback.map((fb) => (
                  <div key={fb.id} className="feedback-history-row">
                    <span>{fb.rating > 0 ? "👍" : "👎"}</span>
                    <span className="feedback-history-tags">
                      {fb.tags.length > 0 ? fb.tags.join(", ") : "untagged"}
                    </span>
                    {fb.note.length > 0 && <span className="feedback-history-note">{fb.note}</span>}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
