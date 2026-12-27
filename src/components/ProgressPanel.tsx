import { useRef } from 'react';
import { Pause, Play, Square } from 'lucide-react';
import { formatDuration } from '../utils/scrfdMath';

export interface ProgressPanelProps {
  label: string;
  message: string;
  done: number;
  total: number;
  percent?: number;
  elapsedSeconds?: number;
  etaSeconds?: number | null;
  paused?: boolean;
  speedLabel?: string;
  extraText?: string;
  onPause?: () => void;
  onResume?: () => void;
  onCancel?: () => void;
  showControls?: boolean;
}

export function ProgressPanel({
  label,
  message,
  done,
  total,
  percent,
  elapsedSeconds,
  etaSeconds,
  paused = false,
  speedLabel,
  extraText,
  onPause,
  onResume,
  onCancel,
  showControls = true,
}: ProgressPanelProps) {
  const safeTotal = Math.max(0, total);
  const safeDone = Math.min(safeTotal || done, Math.max(0, done));
  const remaining = Math.max(0, safeTotal - safeDone);
  const rawPct =
    percent !== undefined
      ? Math.max(0, Math.min(100, percent))
      : safeTotal > 0
      ? Math.min(100, (safeDone / safeTotal) * 100)
      : 0;
  const maxPctRef = useRef(0);
  const prevTotalRef = useRef(safeTotal);
  if ((safeDone === 0 && rawPct === 0) || (safeTotal === 0 && prevTotalRef.current > 0)) {
    maxPctRef.current = 0;
  }
  prevTotalRef.current = safeTotal;
  const computedPct = Math.max(maxPctRef.current, rawPct);
  maxPctRef.current = computedPct;

  return (
    <div className="fn-card p-4 space-y-2.5" role="status" aria-live="polite">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
            {paused ? `${label} · Paused` : label}
          </p>
          <p className="text-sm font-medium mt-0.5 break-all">{message}</p>
        </div>
        <span className="fn-serif text-2xl tabular-nums shrink-0">{computedPct.toFixed(0)}%</span>
      </div>

      <div className="h-[3px] w-full bg-[var(--fn-border)] overflow-hidden">
        <div
          className="h-full bg-[var(--fn-accent)] fn-transition"
          style={{ width: `${computedPct}%` }}
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--fn-muted)] tabular-nums">
        <span>
          Done: <strong className="text-[var(--fn-ink)]">{safeDone.toLocaleString()}</strong> · Remaining:{' '}
          <strong className="text-[var(--fn-ink)]">{remaining.toLocaleString()}</strong>
          {speedLabel ? ` · ${speedLabel}` : ''}
          {extraText ? ` · ${extraText}` : ''}
        </span>
        <span>
          {etaSeconds !== null && etaSeconds !== undefined && !paused
            ? `ETA ${formatDuration(etaSeconds)}`
            : elapsedSeconds !== undefined
            ? `Elapsed ${formatDuration(elapsedSeconds)}`
            : ''}
        </span>
      </div>

      {showControls && (onPause || onResume || onCancel) && (
        <div className="flex flex-wrap items-center gap-2 pt-0.5">
          {paused && onResume ? (
            <button
              type="button"
              onClick={onResume}
              className="px-3 py-1.5 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" /> Resume
            </button>
          ) : (
            onPause && (
              <button
                type="button"
                onClick={onPause}
                className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Pause className="w-3.5 h-3.5" /> Pause
              </button>
            )
          )}
          {onCancel && (
            <button
              type="button"
              onClick={onCancel}
              className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Square className="w-3 h-3" /> Cancel
            </button>
          )}
        </div>
      )}
    </div>
  );
}
