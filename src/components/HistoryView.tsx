import { useEffect, useState } from 'react';
import { Download, Pencil, Trash2 } from 'lucide-react';
import { backendApi, mediaUrl, runZipUrl } from '../api/backendClient';
import { triggerUrlDownload } from '../utils/browserMedia';
import type { BackendHealth, BackendRunSummary, EngineImportResult } from '../types/facenest';

interface HistoryViewProps {
  health: BackendHealth | null;
  onReopenRun: (result: EngineImportResult, runId: string, undoDepth: number) => void;
}

export function HistoryView({ health, onReopenRun }: HistoryViewProps) {
  const [runs, setRuns] = useState<BackendRunSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');
  const [error, setError] = useState<string | null>(null);

  const backendOnline = Boolean(health?.ok);

  const loadRuns = async () => {
    if (!backendOnline) return;
    setLoading(true);
    setError(null);
    try {
      const res = await backendApi.listRuns();
      setRuns(res.runs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load SQLite history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadRuns();
  }, [backendOnline]);

  const handleRename = async (id: string) => {
    if (!draftName.trim()) return;
    try {
      await backendApi.renameRun(id, draftName.trim());
      setEditingId(null);
      await loadRuns();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rename failed.');
    }
  };

  const handleReopen = async (id: string) => {
    try {
      const detail = await backendApi.getRun(id);
      onReopenRun(detail.payload as unknown as EngineImportResult, id, detail.undo_depth ?? 0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reopen run.');
    }
  };

  const handleRemove = async (id: string) => {
    try {
      await backendApi.removeRun(id);
      setRuns((prev) => prev.filter((r) => r.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not remove history entry.');
    }
  };

  return (
    <div className="space-y-10">
      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          04 / History
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Every past run, kept locally in SQLite.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Reopen earlier photo sorts, rename runs, jump straight to their output folders, or remove entries from the log. Removing history never deletes your photos.
        </p>
      </section>

      {!backendOnline && (
        <div className="fn-card p-6 text-sm text-[var(--fn-muted)] space-y-2">
          <p className="font-medium text-[var(--fn-ink)]">Local SQLite history requires the Python backend.</p>
          <p>
            Launch FaceNest locally with{' '}
            <code className="font-mono text-[var(--fn-accent)]">python3 start_facenest.py</code> to store and reopen every run across restarts.
          </p>
        </div>
      )}

      {error && (
        <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-sm">
          {error}
        </div>
      )}

      {backendOnline && loading && (
        <p className="text-sm text-[var(--fn-muted)]">Loading runs from SQLite...</p>
      )}

      {backendOnline && !loading && runs.length === 0 && (
        <div className="fn-card p-8 text-center space-y-2">
          <p className="fn-serif text-2xl">No runs recorded yet.</p>
          <p className="text-sm text-[var(--fn-muted)]">
            Sort a folder, extract a video, or render a slideshow and it will appear here automatically.
          </p>
        </div>
      )}

      {runs.length > 0 && (
        <div className="divide-y divide-[var(--fn-border)] border-t border-b border-[var(--fn-border)]">
          {runs.map((run) => {
            const dateStr = new Date(run.created_at * 1000).toLocaleString();
            const isEditing = editingId === run.id;
            return (
              <article key={run.id} className="py-6 flex flex-col md:flex-row md:items-center gap-5">
                <div className="flex items-center gap-1.5 shrink-0">
                  {run.thumbnails.length > 0 ? (
                    run.thumbnails.slice(0, 3).map((thumb) => (
                      <div
                        key={thumb}
                        className="w-14 h-16 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden"
                      >
                        <img
                          src={mediaUrl(thumb)}
                          alt=""
                          loading="lazy"
                          className="w-full h-full object-cover"
                        />
                      </div>
                    ))
                  ) : (
                    <div className="w-14 h-16 bg-[var(--fn-surface)] border border-[var(--fn-border)] flex items-center justify-center text-[10px] uppercase text-[var(--fn-muted)]">
                      {run.run_type}
                    </div>
                  )}
                </div>

                <div className="flex-1 min-w-0 space-y-1">
                  <div className="flex items-center gap-2 text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)]">
                    <span className="text-[var(--fn-accent)] font-medium">{run.run_type}</span>
                    <span>·</span>
                    <span className="tabular-nums">{dateStr}</span>
                  </div>

                  {isEditing ? (
                    <div className="flex items-center gap-2 max-w-md pt-1">
                      <input
                        type="text"
                        value={draftName}
                        onChange={(e) => setDraftName(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleRename(run.id)}
                        className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-1 text-sm"
                        autoFocus
                      />
                      <button
                        type="button"
                        onClick={() => handleRename(run.id)}
                        className="px-3 py-1 bg-[var(--fn-accent)] text-[#F6F3EE] text-xs font-medium cursor-pointer"
                      >
                        Save
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingId(null)}
                        className="px-2 py-1 text-xs text-[var(--fn-muted)] cursor-pointer"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <h2 className="fn-serif text-2xl font-medium truncate">{run.name}</h2>
                  )}

                  <p className="text-xs text-[var(--fn-muted)] truncate">{run.source_path}</p>
                  <p className="text-xs text-[var(--fn-muted)] tabular-nums pt-0.5">
                    {run.total_items} items · {run.people_count} people · {run.review_count} Review ·{' '}
                    {run.no_face_count} No Face
                    {run.images_per_sec > 0 ? ` · ${run.images_per_sec.toFixed(1)}/s` : ''}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  {run.run_type === 'photos' && (
                    <button
                      type="button"
                      onClick={() => handleReopen(run.id)}
                      className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                    >
                      Reopen
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setEditingId(run.id);
                      setDraftName(run.name);
                    }}
                    className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                    aria-label="Rename run"
                    title="Rename"
                  >
                    <Pencil className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => triggerUrlDownload(runZipUrl(run.id), `facenest_${run.id}.zip`)}
                    className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                    aria-label="Download run results as ZIP"
                    title="Download ZIP"
                  >
                    <Download className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleRemove(run.id)}
                    className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] hover:text-[var(--fn-accent)] cursor-pointer"
                    aria-label="Remove from history"
                    title="Remove from SQLite history"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
