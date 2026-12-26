import { X } from 'lucide-react';
import { FaceNestLogo, LOGO_OPTIONS } from './FaceNestLogo';
import type { LogoVariant } from '../types/facenest';

interface LogoOptionsPanelProps {
  selected: LogoVariant;
  onSelect: (variant: LogoVariant) => void;
  onClose: () => void;
}

export function LogoOptionsPanel({ selected, onSelect, onClose }: LogoOptionsPanelProps) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/55"
      role="dialog"
      aria-modal="true"
      aria-label="Choose FaceNest logo mark"
    >
      <div className="w-full max-w-3xl bg-[var(--fn-card)] border border-[var(--fn-border)] p-6 sm:p-8 max-h-[90vh] overflow-y-auto">
        <div className="flex items-start justify-between gap-4 pb-5 border-b border-[var(--fn-border)]">
          <div>
            <p className="text-[11px] uppercase tracking-[0.16em] text-[var(--fn-accent)] font-medium">
              Identity Specimen
            </p>
            <h2 className="fn-serif text-2xl sm:text-3xl font-medium mt-1">
              Three hand-drawn logo options
            </h2>
            <p className="text-sm text-[var(--fn-muted)] mt-1">
              Each mark uses uneven single-color ink strokes around an oval face, shown at 48px and 24px on both Paper and Darkroom grounds.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close logo options"
            className="p-2 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-5 mt-6">
          {LOGO_OPTIONS.map((opt) => {
            const active = selected === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => onSelect(opt.id)}
                className={`text-left border p-4 fn-transition cursor-pointer flex flex-col gap-4 ${
                  active
                    ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                    : 'border-[var(--fn-border)] hover:border-[var(--fn-ink)]'
                }`}
              >
                <div className="grid grid-cols-2 border border-[var(--fn-border)]">
                  <div className="bg-[#F6F3EE] text-[#17150F] flex flex-col items-center justify-center gap-3 py-6">
                    <FaceNestLogo variant={opt.id} size={48} />
                    <FaceNestLogo variant={opt.id} size={24} />
                  </div>
                  <div className="bg-[#0A0A0B] text-[#F2EFE9] flex flex-col items-center justify-center gap-3 py-6">
                    <FaceNestLogo variant={opt.id} size={48} />
                    <FaceNestLogo variant={opt.id} size={24} />
                  </div>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)]">
                    {opt.code}
                  </span>
                  {active && (
                    <span className="text-[11px] font-medium text-[var(--fn-accent)]">
                      Previewing
                    </span>
                  )}
                </div>

                <div>
                  <h3 className="fn-serif text-lg font-medium">{opt.name}</h3>
                  <p className="text-xs text-[var(--fn-muted)] mt-1 leading-relaxed">{opt.note}</p>
                </div>
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between pt-5 mt-6 border-t border-[var(--fn-border)] text-xs text-[var(--fn-muted)]">
          <span>Active preview applies immediately across the header in both themes.</span>
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 bg-[var(--fn-accent)] text-[#F6F3EE] font-medium hover:bg-[var(--fn-accent-hover)] fn-transition cursor-pointer"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
