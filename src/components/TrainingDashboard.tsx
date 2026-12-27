import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  GitBranch,
  History,
  Play,
  RotateCcw,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import {
  loadLocalLearningState,
  resetAllLearning,
  rollbackToVersion,
  saveLocalLearningState,
  type LearningHistoryEntry,
  type LocalLearningState,
} from '../utils/localLearner';
import {
  LEARNING_UPDATED_EVENT,
  trainLearningStateInWorker,
} from '../utils/learnerWorkerClient';

function formatPct(v?: number): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  return `${(v * 100).toFixed(1)}%`;
}

function formatDateTime(ms: number): string {
  try {
    return new Date(ms).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}

export function TrainingDashboard() {
  const [state, setState] = useState<LocalLearningState>(() => loadLocalLearningState());
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [evaluating, setEvaluating] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    const refresh = () => setState(loadLocalLearningState());
    window.addEventListener(LEARNING_UPDATED_EVENT, refresh);
    return () => window.removeEventListener(LEARNING_UPDATED_EVENT, refresh);
  }, []);

  const timeline = state.history;
  const chartPoints = useMemo(() => {
    const ordered = [...timeline].reverse().slice(-20);
    if (ordered.length === 0) return [];
    const w = 640;
    const h = 140;
    const padX = 28;
    const padY = 18;
    return ordered.map((entry, idx) => {
      const acc = typeof entry.accuracyAfter === 'number' ? entry.accuracyAfter : entry.evalScore;
      const x =
        ordered.length === 1
          ? w / 2
          : padX + (idx / (ordered.length - 1)) * (w - padX * 2);
      const y = padY + (1 - Math.max(0, Math.min(1, acc))) * (h - padY * 2);
      return { x, y, acc, entry, originalIdx: timeline.indexOf(entry) };
    });
  }, [timeline]);

  const handleEvaluateNow = async () => {
    setEvaluating(true);
    setMessage(null);
    try {
      const latest = loadLocalLearningState();
      const trainableCount = latest.feedback.filter(
        (e) => Number.isFinite(e.features[0]) && e.reason !== 'not_a_face'
      ).length;
      if (trainableCount < 4) {
        setMessage('Need at least 4 confirm, reject, merge, or move actions before evaluating a new version.');
        return;
      }
      const prevVersion = latest.model.version;
      const next = await trainLearningStateInWorker(latest, 'manual');
      saveLocalLearningState(next);
      setState(next);
      setSelectedIdx(0);
      if (next.model.version > prevVersion) {
        setMessage(
          `Promoted v${next.model.version} — held-out accuracy improved to ${formatPct(next.model.holdoutScore)}.`
        );
      } else {
        setMessage(
          next.model.rollbackReason ||
            `Kept v${next.model.version} because candidate did not beat current held-out accuracy.`
        );
      }
    } finally {
      setEvaluating(false);
    }
  };

  const handleRollback = (version: number) => {
    const res = rollbackToVersion(loadLocalLearningState(), version);
    if (res.ok) {
      saveLocalLearningState(res.state);
      setState(res.state);
      setSelectedIdx(0);
    }
    setMessage(res.message);
  };

  const handleReset = () => {
    const fresh = resetAllLearning();
    setState(fresh);
    setSelectedIdx(0);
    setConfirmReset(false);
    setMessage('Training state reset to baseline v1. Future actions will retrain automatically in the background.');
  };

  const peopleCount = Object.keys(state.people).length;
  const confirmedRefs = Object.values(state.people).reduce(
    (sum, p) => sum + p.references.filter((r) => !r.provisional).length,
    0
  );
  const provisionalRefs = Object.values(state.people).reduce(
    (sum, p) => sum + p.references.filter((r) => r.provisional).length,
    0
  );
  const activeAcc = state.model.holdoutScore ?? state.model.evalScore;
  const selectedEntry: LearningHistoryEntry | null = timeline[selectedIdx] ?? timeline[0] ?? null;

  return (
    <div className="space-y-8">
      <section className="max-w-3xl">
        <p className="text-[11px] uppercase tracking-[0.16em] text-[var(--fn-muted)] mb-2">
          On-Device Background Learning
        </p>
        <h1 className="fn-serif text-3xl sm:text-5xl font-medium tracking-tight leading-[1.08]">
          Training timeline &amp; safe rollback.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          FaceNest learns privately in the background from your merge, confirm, reject, move, rename, and upload signals. The active version rises only when measured held-out accuracy improves — and you can roll back to any prior promoted version at any time.
        </p>
      </section>

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="fn-card p-4">
          <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Active Version</p>
          <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">v{state.model.version}</p>
        </div>
        <div className="fn-card p-4">
          <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Held-out Accuracy</p>
          <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">{formatPct(activeAcc)}</p>
        </div>
        <div className="fn-card p-4">
          <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Examples Used</p>
          <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">{state.feedback.length}</p>
        </div>
        <div className="fn-card p-4">
          <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Learned People</p>
          <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">
            {peopleCount}
            <span className="text-xs font-normal text-[var(--fn-muted)] ml-1">
              ({confirmedRefs}c / {provisionalRefs}p)
            </span>
          </p>
        </div>
        <div className="fn-card p-4 col-span-2 lg:col-span-1">
          <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Cannot-Link Guards</p>
          <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">{state.cannotLink.length}</p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2.5">
        <button
          type="button"
          onClick={() => void handleEvaluateNow()}
          disabled={evaluating}
          className="px-4 py-2.5 min-h-[42px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-50 text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" />
          {evaluating ? 'Evaluating...' : 'Run evaluation now'}
        </button>

        {!confirmReset ? (
          <button
            type="button"
            onClick={() => setConfirmReset(true)}
            className="px-3.5 py-2.5 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Reset to v1
          </button>
        ) : (
          <div className="inline-flex items-center gap-2 border border-[var(--fn-accent)] px-3 py-1.5 text-xs bg-[var(--fn-surface)]">
            <span>Clear all local training history?</span>
            <button
              type="button"
              onClick={handleReset}
              className="px-2 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] font-medium cursor-pointer"
            >
              Confirm reset
            </button>
            <button
              type="button"
              onClick={() => setConfirmReset(false)}
              className="px-2 py-1 border border-[var(--fn-border)] cursor-pointer"
            >
              Cancel
            </button>
          </div>
        )}

        <span className="text-[11px] text-[var(--fn-muted)] inline-flex items-center gap-1 ml-auto">
          <ShieldCheck className="w-3.5 h-3.5 text-[var(--fn-accent)]" />
          100% on-device · Nothing uploaded
        </span>
      </div>

      {message && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-4 py-3 text-xs">
          {message}
        </div>
      )}

      {/* Interactive Accuracy Chart */}
      <section className="fn-card p-6 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="fn-serif text-xl font-medium inline-flex items-center gap-2">
            <Activity className="w-4 h-4 text-[var(--fn-accent)]" />
            Accuracy progression
          </h2>
          <span className="text-[11px] text-[var(--fn-muted)]">
            Click a point to inspect details
          </span>
        </div>

        {chartPoints.length === 0 ? (
          <div className="border border-dashed border-[var(--fn-border)] p-8 text-center text-xs text-[var(--fn-muted)] space-y-1">
            <p className="font-medium text-[var(--fn-ink)]">No training versions yet</p>
            <p>
              Confirm, reject, merge, or move faces in Sort or Find People. Once 4+ examples are recorded, background training evaluates candidates automatically.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <svg
              viewBox="0 0 640 140"
              className="w-full min-w-[360px] h-36 border border-[var(--fn-border)] bg-[var(--fn-bg)]"
              role="img"
              aria-label="Training held-out accuracy timeline"
            >
              {[0, 0.25, 0.5, 0.75, 1].map((g) => {
                const y = 18 + (1 - g) * (140 - 36);
                return (
                  <g key={g}>
                    <line x1={28} x2={612} y1={y} y2={y} stroke="var(--fn-border)" strokeWidth={1} strokeDasharray="3 3" />
                    <text x={6} y={y + 3} fontSize="9" fill="var(--fn-muted)">
                      {Math.round(g * 100)}%
                    </text>
                  </g>
                );
              })}
              {chartPoints.length > 1 && (
                <polyline
                  fill="none"
                  stroke="var(--fn-accent)"
                  strokeWidth={2}
                  points={chartPoints.map((p) => `${p.x},${p.y}`).join(' ')}
                />
              )}
              {chartPoints.map((p, i) => {
                const isSelected = p.originalIdx === selectedIdx;
                const isActive = p.entry.status === 'active';
                return (
                  <g
                    key={`${p.entry.version}-${p.entry.createdAt}-${i}`}
                    onClick={() => setSelectedIdx(p.originalIdx)}
                    className="cursor-pointer"
                  >
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={isSelected ? 6.5 : 4.5}
                      fill={isActive ? 'var(--fn-accent)' : 'var(--fn-bg)'}
                      stroke={isActive ? 'var(--fn-ink)' : 'var(--fn-muted)'}
                      strokeWidth={isSelected ? 2 : 1.5}
                    />
                  </g>
                );
              })}
            </svg>
          </div>
        )}

        {selectedEntry && (
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-4 flex flex-wrap items-start justify-between gap-3 text-xs">
            <div className="space-y-1 max-w-2xl">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold">Version v{selectedEntry.version}</span>
                <span className="text-[var(--fn-muted)]">{formatDateTime(selectedEntry.createdAt)}</span>
                <span className="text-[10px] uppercase tracking-[0.1em] px-1.5 py-0.5 border border-[var(--fn-border)]">
                  {selectedEntry.status === 'active' ? 'Promoted' : 'Kept Previous / Rolled Back'}
                </span>
                {selectedEntry.trigger && (
                  <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-muted)]">
                    Trigger: {selectedEntry.trigger}
                  </span>
                )}
              </div>
              <p className="tabular-nums">
                Examples used: <strong>{selectedEntry.pairCount}</strong> · Accuracy:{' '}
                <strong>{formatPct(selectedEntry.accuracyBefore)}</strong> →{' '}
                <strong>{formatPct(selectedEntry.accuracyAfter ?? selectedEntry.evalScore)}</strong>
              </p>
              <p className="text-[var(--fn-muted)]">
                {selectedEntry.whatChanged || selectedEntry.reason || 'Evaluated on held-out examples.'}
              </p>
            </div>
            {selectedEntry.status === 'active' &&
              selectedEntry.modelSnapshot &&
              selectedEntry.version !== state.model.version && (
                <button
                  type="button"
                  onClick={() => handleRollback(selectedEntry.version)}
                  className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Rollback to v{selectedEntry.version}
                </button>
              )}
          </div>
        )}
      </section>

      {/* Version Timeline List */}
      <section className="fn-card p-6 space-y-4">
        <h2 className="fn-serif text-xl font-medium inline-flex items-center gap-2">
          <History className="w-4 h-4 text-[var(--fn-accent)]" />
          Version timeline ({timeline.length})
        </h2>

        {timeline.length === 0 ? (
          <p className="text-xs text-[var(--fn-muted)]">
            Timeline entries appear automatically after your first background training check.
          </p>
        ) : (
          <div className="divide-y divide-[var(--fn-border)] border-t border-[var(--fn-border)]">
            {timeline.map((entry, idx) => {
              const before = entry.accuracyBefore;
              const after = typeof entry.accuracyAfter === 'number' ? entry.accuracyAfter : entry.evalScore;
              const delta =
                typeof before === 'number' && Number.isFinite(before)
                  ? (after - before) * 100
                  : null;
              const canRollback =
                entry.status === 'active' &&
                Boolean(entry.modelSnapshot) &&
                entry.version !== state.model.version;
              const isCurrent =
                entry.status === 'active' && entry.version === state.model.version;
              return (
                <div
                  key={`${entry.version}-${entry.createdAt}-${idx}`}
                  onClick={() => setSelectedIdx(idx)}
                  className={`py-3.5 px-2 flex flex-col sm:flex-row sm:items-center justify-between gap-3 cursor-pointer fn-transition ${
                    selectedIdx === idx ? 'bg-[var(--fn-surface)]' : 'hover:bg-[var(--fn-surface)]/60'
                  }`}
                >
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="inline-flex items-center gap-1 font-semibold tabular-nums">
                        {isCurrent ? (
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 dark:text-emerald-400" />
                        ) : (
                          <GitBranch className="w-3.5 h-3.5 text-[var(--fn-muted)]" />
                        )}
                        v{entry.version}
                      </span>
                      <span className="text-[var(--fn-muted)]">{formatDateTime(entry.createdAt)}</span>
                      <span
                        className={`text-[10px] uppercase tracking-[0.08em] px-1.5 py-0.5 border ${
                          isCurrent
                            ? 'border-emerald-600 text-emerald-700 dark:text-emerald-400'
                            : entry.status === 'active'
                              ? 'border-[var(--fn-border)] text-[var(--fn-ink)]'
                              : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                        }`}
                      >
                        {isCurrent ? 'Active' : entry.status === 'active' ? 'Prior version' : 'Not promoted / Rolled back'}
                      </span>
                      {entry.trigger && (
                        <span className="text-[10px] text-[var(--fn-muted)] capitalize">
                          via {entry.trigger}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-[var(--fn-muted)]">
                      {entry.whatChanged || entry.reason || 'Evaluated on held-out examples.'}
                    </p>
                  </div>

                  <div className="flex items-center gap-3 shrink-0 text-xs tabular-nums">
                    <div className="text-right">
                      <div className="font-medium">
                        {formatPct(before)} → {formatPct(after)}
                        {delta !== null && (
                          <span
                            className={`ml-1.5 text-[11px] ${
                              delta > 0.01
                                ? 'text-emerald-700 dark:text-emerald-400'
                                : delta < -0.01
                                  ? 'text-amber-700 dark:text-amber-400'
                                  : 'text-[var(--fn-muted)]'
                            }`}
                          >
                            ({delta > 0 ? '+' : ''}
                            {delta.toFixed(1)}%)
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] text-[var(--fn-muted)]">
                        {entry.pairCount} examples
                      </div>
                    </div>

                    {canRollback && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleRollback(entry.version);
                        }}
                        className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" />
                        Rollback
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
