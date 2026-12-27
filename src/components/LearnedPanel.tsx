import { useState } from 'react';
import { Brain, RefreshCw, RotateCcw, ShieldCheck, Trash2 } from 'lucide-react';
import {
  loadLocalLearningState,
  resetAllLearning,
  saveLocalLearningState,
  type LocalLearningState,
} from '../utils/localLearner';
import { trainLearningStateInWorker } from '../utils/learnerWorkerClient';

export function LearnedPanel() {
  const [state, setState] = useState<LocalLearningState>(() => loadLocalLearningState());
  const [training, setTraining] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);

  const peopleList = Object.values(state.people);
  const confirmedCount = state.feedback.filter((f) => f.label === 1).length;
  const rejectedCount = state.feedback.filter((f) => f.label === 0).length;
  const singleCount = state.feedback.filter((f) => f.weight >= 0.9).length;
  const bulkCount = state.feedback.length - singleCount;

  const reasonCounts = state.feedback.reduce(
    (acc, f) => {
      if (f.reason === 'wrong_person') acc.wrong += 1;
      else if (f.reason === 'too_blurry') acc.blurry += 1;
      else if (f.reason === 'not_a_face') acc.notFace += 1;
      return acc;
    },
    { wrong: 0, blurry: 0, notFace: 0 }
  );

  const handleRetrain = async () => {
    setTraining(true);
    setNotice(null);
    try {
      const next = await trainLearningStateInWorker(loadLocalLearningState());
      saveLocalLearningState(next);
      setState(next);
      if (next.model.rollbackReason && next.model.rolledBackFrom) {
        setNotice(next.model.rollbackReason);
      } else {
        setNotice(
          `Updated to version ${next.model.version}${
            next.model.pairCount > 0 ? ` (${(next.model.evalScore * 100).toFixed(1)}% match on your examples)` : ''
          }.`
        );
      }
    } finally {
      setTraining(false);
    }
  };

  const handleReset = () => {
    const fresh = resetAllLearning();
    setState(fresh);
    setConfirmReset(false);
    setNotice('Cleared all learned examples and reset FaceNest back to default matching.');
  };

  return (
    <div className="space-y-8">
      <section className="pb-6 border-b border-[var(--fn-border)] flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            On-Device Memory
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            What FaceNest learned
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Every confirm, reject, merge, move, or rename stays strictly on this device. FaceNest never sends photos or learned notes anywhere and only keeps an update when it matches your choices as well or better than before.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={training || state.feedback.length < 4}
            onClick={() => void handleRetrain()}
            className="px-4 py-2.5 min-h-[44px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${training ? 'animate-spin' : ''}`} />
            {training ? 'Updating...' : 'Update from my choices'}
          </button>
          {!confirmReset ? (
            <button
              type="button"
              onClick={() => setConfirmReset(true)}
              className="px-4 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
          ) : (
            <button
              type="button"
              onClick={handleReset}
              className="px-4 py-2.5 min-h-[44px] bg-red-700 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Confirm Reset
            </button>
          )}
        </div>
      </section>

      {notice && (
        <div className="fn-card p-3.5 border border-[var(--fn-accent)]/40 text-xs">{notice}</div>
      )}

      <section className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="fn-card p-4 space-y-1">
          <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Saved choices</p>
          <p className="fn-serif text-3xl tabular-nums">{state.feedback.length}</p>
          <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
            {confirmedCount} yes · {rejectedCount} no
          </p>
        </div>
        <div className="fn-card p-4 space-y-1">
          <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Action weight</p>
          <p className="fn-serif text-3xl tabular-nums">{singleCount}</p>
          <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
            single (full) · {bulkCount} bulk (lighter)
          </p>
        </div>
        <div className="fn-card p-4 space-y-1">
          <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Kept apart</p>
          <p className="fn-serif text-3xl tabular-nums">{state.cannotLink.length}</p>
          <p className="text-[11px] text-[var(--fn-muted)]">pairs never grouped</p>
        </div>
        <div className="fn-card p-4 space-y-1">
          <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Scorer version</p>
          <p className="fn-serif text-3xl tabular-nums">v{state.model.version}</p>
          <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
            {state.model.pairCount > 0
              ? `${(state.model.evalScore * 100).toFixed(0)}% on ${state.model.pairCount} examples`
              : 'Default starting rules'}
          </p>
        </div>
      </section>

      {state.model.rollbackReason && (
        <div className="fn-card p-4 border border-amber-500/60 flex items-start gap-2.5 text-xs">
          <ShieldCheck className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <p className="font-medium">Automatic safety rollback</p>
            <p className="text-[var(--fn-muted)] mt-0.5">{state.model.rollbackReason}</p>
          </div>
        </div>
      )}

      {(reasonCounts.wrong > 0 || reasonCounts.blurry > 0 || reasonCounts.notFace > 0) && (
        <section className="fn-card p-5 space-y-2">
          <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)]">
            Reasons you gave for &ldquo;No&rdquo;
          </p>
          <div className="flex flex-wrap gap-3 text-xs tabular-nums">
            <span className="px-3 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)]">
              Wrong person: <strong>{reasonCounts.wrong}</strong>
            </span>
            <span className="px-3 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)]">
              Too blurry: <strong>{reasonCounts.blurry}</strong>
            </span>
            <span className="px-3 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)]">
              Not a face: <strong>{reasonCounts.notFace}</strong>
            </span>
          </div>
        </section>
      )}

      <section className="fn-card p-5 space-y-3">
        <div className="flex items-center gap-2">
          <Brain className="w-4 h-4 text-[var(--fn-accent)]" />
          <h2 className="fn-serif text-xl font-medium">People FaceNest remembers ({peopleList.length})</h2>
        </div>
        {peopleList.length === 0 ? (
          <p className="text-xs text-[var(--fn-muted)]">
            No saved examples yet. Confirm or reject matches in Find People, or rename/merge/split people in Sort Photos to start teaching FaceNest on your device.
          </p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {peopleList.map((p) => {
              const confirmed = p.references.filter((r) => !r.provisional).length;
              const provisional = p.references.length - confirmed;
              const tags = Array.from(new Set(p.references.map((r) => r.poseTag)));
              return (
                <div key={p.personId} className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-1 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium truncate">{p.personName}</span>
                    <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                      Match level {p.threshold.toFixed(2)}
                    </span>
                  </div>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                    {confirmed} confirmed example{confirmed === 1 ? '' : 's'}
                    {provisional > 0 ? ` · ${provisional} auto-added` : ''}
                  </p>
                  <p className="text-[10px] uppercase tracking-[0.08em] text-[var(--fn-muted)]">
                    Angles: {tags.join(', ') || 'front'}
                  </p>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {state.history.length > 0 && (
        <section className="fn-card p-5 space-y-2">
          <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)]">
            Update history
          </p>
          <div className="divide-y divide-[var(--fn-border)] text-xs">
            {state.history.slice(0, 8).map((h, i) => (
              <div key={`${h.version}_${i}`} className="py-2 flex flex-wrap items-center justify-between gap-2 tabular-nums">
                <span>
                  Version {h.version} · {h.pairCount} examples · {(h.evalScore * 100).toFixed(1)}%
                </span>
                <span className={h.status === 'rolled_back' ? 'text-amber-700' : 'text-[#2E7D4F]'}>
                  {h.status === 'rolled_back' ? 'Rolled back (kept safer version)' : 'Active'}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
