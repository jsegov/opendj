import { HelpCircle, Send } from "lucide-react";
import { useState } from "react";
import type { ClarifyingQuestionBatchDto } from "../bindings";

interface ClarifyingInterviewCardProps {
  readonly batch: ClarifyingQuestionBatchDto;
  readonly disabled: boolean;
  readonly onSubmitAnswers: (formattedAnswers: string) => void;
}

export function ClarifyingInterviewCard({
  batch,
  disabled,
  onSubmitAnswers,
}: ClarifyingInterviewCardProps) {
  const [selectedOptions, setSelectedOptions] = useState<Record<string, string>>(() => {
    const initial: Record<string, string> = {};
    for (const q of batch.questions) {
      const first = q.options[0];
      if (first !== undefined) {
        initial[q.id] = first;
      }
    }
    return initial;
  });
  const [customNotes, setCustomNotes] = useState<Record<string, string>>({});

  const handleSubmit = (): void => {
    const parts: string[] = [];
    for (const q of batch.questions) {
      const custom = (customNotes[q.id] ?? "").trim();
      const chosen = custom.length > 0 ? custom : (selectedOptions[q.id] ?? "");
      if (chosen.length > 0) {
        parts.push(`${q.id}: ${chosen}`);
      }
    }
    const prompt =
      parts.length > 0
        ? `Build and refine set with ${parts.join(", ")}. Swap weak rollers and repair any vocal clashes.`
        : "Build a 2h House Marathon set and repair any vocal clashes.";
    onSubmitAnswers(prompt);
  };

  return (
    <div className="clarifying-card" data-testid="clarifying-interview-card">
      <div className="clarifying-head">
        <HelpCircle size={14} className="brand-icon" />
        <span className="clarifying-title">Rung-0 Clarifying Interview</span>
      </div>
      <p className="clarifying-intro">{batch.intro_message}</p>

      <div className="clarifying-questions">
        {batch.questions.map((q) => {
          const current = selectedOptions[q.id] ?? "";
          return (
            <div key={q.id} className="clarifying-q-block" data-testid={`clarify-q-${q.id}`}>
              <div className="clarifying-q-label">
                <span>{q.prompt}</span>
                {q.required && <span className="required-dot">*</span>}
              </div>
              <div className="clarifying-options">
                {q.options.map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    className={`micro-btn ${current === opt ? "active-cyan" : ""}`}
                    aria-pressed={current === opt}
                    disabled={disabled}
                    data-testid={`clarify-opt-${q.id}-${opt.replace(/\W+/g, "_").toLowerCase()}`}
                    onClick={() => {
                      setSelectedOptions((prev) => ({ ...prev, [q.id]: opt }));
                    }}
                  >
                    {opt}
                  </button>
                ))}
              </div>
              {q.allow_custom && (
                <input
                  type="text"
                  className="studio-input clarifying-custom-input"
                  placeholder="Optional custom preference…"
                  aria-label={`Custom answer for ${q.prompt}`}
                  value={customNotes[q.id] ?? ""}
                  disabled={disabled}
                  onChange={(e) => {
                    setCustomNotes((prev) => ({ ...prev, [q.id]: e.target.value }));
                  }}
                />
              )}
            </div>
          );
        })}
      </div>

      <div className="clarifying-footer">
        <button
          type="button"
          className="btn-primary btn-xs"
          disabled={disabled}
          data-testid="clarify-submit-btn"
          onClick={handleSubmit}
        >
          <Send size={12} />
          <span>Continue with Selections</span>
        </button>
      </div>
    </div>
  );
}
