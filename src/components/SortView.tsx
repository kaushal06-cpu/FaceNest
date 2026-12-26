import { useRef, useState } from 'react';
import {
  FolderOpen,
  Pause,
  Play,
  RotateCcw,
  Square,
  SlidersHorizontal,
  ArrowUpRight,
  Trash2,
} from 'lucide-react';
import { backendApi, mediaUrl } from '../api/backendClient';
import type {
  BackendHealth,
  BackendJobSnapshot,
  EngineImportResult,
  ScannedLocalFile,
} from '../types/facenest';

interface SortViewProps {
  health: BackendHealth | null;
  activeResult: EngineImportResult | null;
  activeRunId: string | null;
  undoDepth: number;
  localFiles: ScannedLocalFile[];
  rootFolderName: string | null;
  isReadingLocal: boolean;
  localReadDone: number;
  localReadTotal: number;
  onPickLocalFolder: (files: FileList) => void;
  onImportJson: (file: File) => void;
  onResultReady: (result: EngineImportResult, runId?: string, undoDepth?: number) => void;
  onRefreshHealth: () => void;
  onClearLocal: () => void;
}

export function SortView({
  health,
  activeResult,
  activeRunId,
  undoDepth,
  localFiles,
  rootFolderName,
  isReadingLocal,
  localReadDone,
  localReadTotal,
  onPickLocalFolder,
  onImportJson,
  onResultReady,
  onRefreshHealth,
  onClearLocal,
}: SortViewProps) {
  const [folderPath, setFolderPath] = useState('');
  const [matchThreshold, setMatchThreshold] = useState(activeResult?.match_threshold ?? 0.45);
  const [fastMode, setFastMode] = useState(false);
  const [retryCloseup, setRetryCloseup] = useState(false);
  const [job, setJob] = useState<BackendJobSnapshot | null>(null);
  const [busyRegroup, setBusyRegroup] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const jsonInputRef = useRef<HTMLInputElement>(null);

  const backendOnline = Boolean(health?.ok);
  const engineReady = Boolean(health?.engine_ready);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const pollJob = (jobId: string) => {
    stopPolling();
    pollTimerRef.current = window.setInterval(async () => {
      try {
        const snap = await backendApi.getJob(jobId);
        setJob(snap);
        if (snap.status === 'completed' && snap.run_id) {
          stopPolling();
          const detail = await backendApi.getRun(snap.run_id);
          const payload = detail.payload as unknown as EngineImportResult;
          onResultReady(payload, snap.run_id, detail.undo_depth ?? 0);
          onRefreshHealth();
          setNotice(`Sorted ${payload.total_images_scanned} photos into ${payload.clusters.length} people folders.`);
        } else if (snap.status === 'cancelled' || snap.status === 'error') {
          stopPolling();
          if (snap.error) setError(snap.error);
        }
      } catch (err) {
        stopPolling();
        setError(err instanceof Error ? err.message : 'Lost connection to local backend.');
      }
    }, 350);
  };

  const handleNativeBrowse = async () => {
    setError(null);
    try {
      const { path } = await backendApi.pickFolder();
      if (path) setFolderPath(path);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open native folder picker.');
    }
  };

  const handleStartBackendSort = async () => {
    setError(null);
    setNotice(null);
    if (!folderPath.trim()) {
      setError('Choose or enter a photo folder path first.');
      return;
    }
    try {
      const snap = await backendApi.startSort({
        folder_path: folderPath.trim(),
        match_threshold: matchThreshold,
        fast: fastMode,
        retry_closeup: retryCloseup,
        copy_files: true,
      });
      setJob(snap);
      pollJob(snap.job_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start sorting.');
    }
  };

  const handleRegroup = async (newThreshold: number, applyCopy = false) => {
    setMatchThreshold(newThreshold);
    if (!activeRunId || !backendOnline) return;
    setBusyRegroup(true);
    setError(null);
    try {
      const res = await backendApi.regroupRun(activeRunId, newThreshold, applyCopy);
      const payload = res.payload as unknown as EngineImportResult;
      onResultReady(payload, activeRunId, res.undo_depth);
      setNotice(
        applyCopy
          ? `Regrouped at ${newThreshold.toFixed(2)} and updated copied folders.`
          : `Regrouped in memory at ${newThreshold.toFixed(2)} (no rescan).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Regrouping failed.');
    } finally {
      setBusyRegroup(false);
    }
  };

  const handleUndo = async () => {
    if (!activeRunId) return;
    try {
      const res = await backendApi.undoRun(activeRunId);
      if (res.ok && res.payload) {
        onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth ?? 0);
        setNotice(`Undid: ${res.undone_action ?? 'last change'}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Undo failed.');
    }
  };

  const activeCluster =
    activeResult?.clusters.find((c) => c.cluster_id === selectedClusterId) ??
    activeResult?.clusters[0] ??
    null;

  return (
    <div className="space-y-10">
      {/* Masthead */}
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            01 / Archive &amp; Sort
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Sort every photo by person, completely offline.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Scans subfolders recursively with SCRFD and ArcFace, caches face embeddings in SQLite so unchanged files skip re-decoding, and copies originals cleanly into Person 1..N, Review, and No Face.
          </p>
        </div>

        <div className="flex flex-col items-start lg:items-end gap-1.5 text-xs text-[var(--fn-muted)] shrink-0">
          <div className="flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${
                engineReady
                  ? 'bg-[#2E7D4F]'
                  : backendOnline
                    ? 'bg-[var(--fn-accent)]'
                    : 'bg-[var(--fn-muted)]'
              }`}
            />
            <span className="text-[var(--fn-ink)] font-medium">
              {engineReady
                ? `Engine ready · ${health?.active_provider}`
                : backendOnline
                  ? 'API online · install insightface/onnxruntime'
                  : 'Browser preview mode (start Python backend locally)'}
            </span>
          </div>
          {backendOnline && (
            <span>
              Cache: {health?.cache.cached_files ?? 0} files · FFmpeg:{' '}
              {health?.ffmpeg_installed ? 'ready' : 'missing'}
            </span>
          )}
        </div>
      </section>

      {/* Primary Sort Controls */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          <div className="fn-card p-6 space-y-5">
            <div>
              <label
                htmlFor="sort-folder-path"
                className="block text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium mb-2"
              >
                Source photo folder (all subfolders included)
              </label>
              <div className="flex flex-col sm:flex-row gap-2.5">
                <input
                  id="sort-folder-path"
                  type="text"
                  value={folderPath}
                  onChange={(e) => setFolderPath(e.target.value)}
                  placeholder="/path/to/your/photos"
                  className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3.5 py-2.5 text-sm text-[var(--fn-ink)] placeholder:text-[var(--fn-muted)] focus:outline-none focus:border-[var(--fn-accent)]"
                />
                {backendOnline && (
                  <button
                    type="button"
                    onClick={handleNativeBrowse}
                    className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center justify-center gap-2 fn-transition cursor-pointer whitespace-nowrap"
                  >
                    <FolderOpen className="w-4 h-4" />
                    Browse
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-[var(--fn-border)]">
              <label className="flex items-start gap-2.5 text-sm cursor-pointer">
                <input
                  type="checkbox"
                  checked={fastMode}
                  onChange={(e) => setFastMode(e.target.checked)}
                  className="mt-0.5 accent-[#C8462B]"
                />
                <span>
                  <span className="font-medium block">Fast model (buffalo_s)</span>
                  <span className="text-xs text-[var(--fn-muted)]">320px SCRFD for quicker CPU scans</span>
                </span>
              </label>
              <label className="flex items-start gap-2.5 text-sm cursor-pointer">
                <input
                  type="checkbox"
                  checked={retryCloseup}
                  onChange={(e) => setRetryCloseup(e.target.checked)}
                  className="mt-0.5 accent-[#C8462B]"
                />
                <span>
                  <span className="font-medium block">Retry close-up padding</span>
                  <span className="text-xs text-[var(--fn-muted)]">Border-pad images when no face is found</span>
                </span>
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <button
                type="button"
                onClick={handleStartBackendSort}
                disabled={!backendOnline || job?.status === 'running' || job?.status === 'paused'}
                className="px-5 py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-45 text-[#F6F3EE] text-sm font-medium fn-transition cursor-pointer disabled:cursor-not-allowed"
              >
                Start offline sort
              </button>

              <button
                type="button"
                onClick={() => folderInputRef.current?.click()}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium fn-transition cursor-pointer"
              >
                Inspect folder in browser
              </button>
              <input
                ref={folderInputRef}
                type="file"
                multiple
                className="hidden"
                {...({ webkitdirectory: '', directory: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
                onChange={(e) => {
                  if (e.target.files?.length) onPickLocalFolder(e.target.files);
                  e.target.value = '';
                }}
              />

              <button
                type="button"
                onClick={() => jsonInputRef.current?.click()}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium fn-transition cursor-pointer"
              >
                Open JSON report
              </button>
              <input
                ref={jsonInputRef}
                type="file"
                accept=".json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onImportJson(f);
                  e.target.value = '';
                }}
              />
            </div>

            {!backendOnline && (
              <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-4 text-xs leading-relaxed">
                <p className="font-medium text-[var(--fn-ink)] mb-1">
                  Start the local Python backend with one command:
                </p>
                <code className="block font-mono text-[var(--fn-accent)] mt-1">
                  python3 start_facenest.py
                </code>
                <p className="text-[var(--fn-muted)] mt-1.5">
                  You can still inspect a real local folder (EXIF rotation, blur scores, duplicate filenames) or import a JSON report directly in the browser right now.
                </p>
              </div>
            )}
          </div>

          {/* Live Job Progress (Stage 2) */}
          {job && (
            <div className="fn-card p-5 space-y-3">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                    Job {job.status}
                  </p>
                  <p className="text-sm font-medium mt-0.5">{job.message || 'Working...'}</p>
                </div>
                <span className="fn-serif text-2xl tabular-nums">{job.percent.toFixed(0)}%</span>
              </div>

              <div className="h-[3px] w-full bg-[var(--fn-border)] overflow-hidden">
                <div
                  className="h-full bg-[var(--fn-accent)] fn-transition"
                  style={{ width: `${Math.min(100, job.percent)}%` }}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-[var(--fn-muted)] tabular-nums">
                <span>
                  {job.done}/{job.total} photos · {job.images_per_sec.toFixed(1)} img/s · Cache hits: {job.cache_hits}
                </span>
                <span>
                  {job.eta_seconds !== null ? `ETA ${job.eta_seconds.toFixed(0)}s` : `Elapsed ${job.elapsed_seconds.toFixed(1)}s`}
                </span>
              </div>

              {(job.status === 'running' || job.status === 'paused') && (
                <div className="flex items-center gap-2 pt-1">
                  {job.status === 'running' ? (
                    <button
                      type="button"
                      onClick={async () => setJob(await backendApi.pauseJob(job.job_id))}
                      className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    >
                      <Pause className="w-3.5 h-3.5" /> Pause
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={async () => setJob(await backendApi.resumeJob(job.job_id))}
                      className="px-3 py-1.5 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    >
                      <Play className="w-3.5 h-3.5" /> Resume
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={async () => {
                      setJob(await backendApi.cancelJob(job.job_id));
                      stopPolling();
                    }}
                    className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Square className="w-3 h-3" /> Cancel
                  </button>
                </div>
              )}
            </div>
          )}

          {error && (
            <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-sm text-[var(--fn-ink)]">
              {error}
            </div>
          )}
          {notice && (
            <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-4 py-3 text-sm text-[var(--fn-ink)]">
              {notice}
            </div>
          )}
        </div>

        {/* Right Editorial Column: Threshold Slider & Cache */}
        <aside className="lg:col-span-5 space-y-5">
          <div className="fn-card p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-medium">
                <SlidersHorizontal className="w-4 h-4 text-[var(--fn-accent)]" />
                <span>Match threshold</span>
              </div>
              <span className="fn-serif text-2xl tabular-nums text-[var(--fn-accent)]">
                {matchThreshold.toFixed(2)}
              </span>
            </div>

            <input
              type="range"
              min={0.25}
              max={0.85}
              step={0.01}
              value={matchThreshold}
              onChange={(e) => setMatchThreshold(Number(e.target.value))}
              aria-label="Cosine match threshold"
              className="w-full fn-range cursor-pointer"
            />

            <div className="flex justify-between text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">
              <span>0.25 looser</span>
              <span>0.45 default</span>
              <span>0.85 strict</span>
            </div>

            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Raise if different people share a folder; lower if one person splits into two. Regrouping reuses cached embeddings instantly without rescanning.
            </p>

            {activeRunId && backendOnline && (
              <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--fn-border)]">
                <button
                  type="button"
                  disabled={busyRegroup}
                  onClick={() => handleRegroup(matchThreshold, false)}
                  className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium fn-transition cursor-pointer disabled:opacity-50"
                >
                  {busyRegroup ? 'Regrouping...' : 'Regroup without rescan'}
                </button>
                <button
                  type="button"
                  disabled={busyRegroup}
                  onClick={() => handleRegroup(matchThreshold, true)}
                  className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium cursor-pointer disabled:opacity-50"
                >
                  Apply to folders
                </button>
                {undoDepth > 0 && (
                  <button
                    type="button"
                    onClick={handleUndo}
                    className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Undo ({undoDepth})
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="fn-card p-6 space-y-3">
            <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
              Copy-only guarantee &amp; SQLite cache
            </p>
            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Originals are only read. Output folders are always excluded from future scans, and duplicate filenames across subfolders are preserved with folder prefixes.
            </p>
            {backendOnline && (
              <div className="flex items-center justify-between pt-2 border-t border-[var(--fn-border)] text-xs">
                <span>Cached files: {health?.cache.cached_files ?? 0}</span>
                <button
                  type="button"
                  onClick={async () => {
                    await backendApi.clearCache();
                    onRefreshHealth();
                    setNotice('Embedding cache cleared.');
                  }}
                  className="text-[var(--fn-muted)] hover:text-[var(--fn-accent)] inline-flex items-center gap-1 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" /> Clear cache
                </button>
              </div>
            )}
          </div>
        </aside>
      </section>

      {/* Active Run Contact Sheet */}
      {activeResult && (
        <section className="pt-8 border-t border-[var(--fn-border)] space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
                Active Run
              </p>
              <h2 className="fn-serif text-3xl font-medium mt-1">
                {activeResult.clusters.length} people across {activeResult.total_images_scanned} items
              </h2>
              <p className="text-xs text-[var(--fn-muted)] mt-1 tabular-nums">
                Review: {activeResult.review_paths?.length ?? activeResult.review_faces.length} · No Face:{' '}
                {activeResult.no_face_paths.length} · Unreadable: {activeResult.unreadable_files.length}
                {typeof activeResult.images_per_sec === 'number' && activeResult.images_per_sec > 0
                  ? ` · ${activeResult.images_per_sec.toFixed(1)} img/s`
                  : ''}
                {typeof activeResult.max_between_person_similarity === 'number'
                  ? ` · Max cross-person sim ${activeResult.max_between_person_similarity}`
                  : ''}
              </p>
            </div>
            {backendOnline && activeResult.output_dir && (
              <button
                type="button"
                onClick={() => backendApi.openFolder(activeResult.output_dir)}
                className="px-4 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer self-start"
              >
                Open output folder <ArrowUpRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-4">
            {activeResult.clusters.map((cluster) => {
              const firstPath = cluster.photo_paths?.[0];
              const isSelected = activeCluster?.cluster_id === cluster.cluster_id;
              return (
                <button
                  key={cluster.cluster_id}
                  type="button"
                  onClick={() => setSelectedClusterId(cluster.cluster_id)}
                  className={`text-left border p-2 fn-transition cursor-pointer ${
                    isSelected
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                      : 'border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-ink)]'
                  }`}
                >
                  <div className="aspect-[4/5] bg-[var(--fn-surface)] overflow-hidden mb-2 flex items-center justify-center">
                    {backendOnline && firstPath ? (
                      <img
                        src={mediaUrl(firstPath)}
                        alt={cluster.name}
                        loading="lazy"
                        className="w-full h-full object-cover"
                      />
                    ) : (
                      <span className="fn-serif text-xl text-[var(--fn-muted)]">
                        {cluster.name.slice(0, 2)}
                      </span>
                    )}
                  </div>
                  <p className="text-xs font-medium truncate">{cluster.name}</p>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                    {cluster.photo_count ?? cluster.photo_paths?.length ?? cluster.face_ids.length} photos
                  </p>
                </button>
              );
            })}
          </div>

          {activeCluster && activeCluster.photo_paths && activeCluster.photo_paths.length > 0 && backendOnline && (
            <div className="space-y-3 pt-4">
              <h3 className="fn-serif text-xl font-medium">
                {activeCluster.name} <span className="italic text-[var(--fn-muted)]">({activeCluster.photo_paths.length})</span>
              </h3>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
                {activeCluster.photo_paths.slice(0, 24).map((p) => (
                  <div key={p} className="aspect-square bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden">
                    <img src={mediaUrl(p)} alt={p} loading="lazy" className="w-full h-full object-cover" />
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Browser Local Inspection Sheet (when user uses browser folder picker) */}
      {(isReadingLocal || localFiles.length > 0) && (
        <section className="pt-8 border-t border-[var(--fn-border)] space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                Browser Local Inspection
              </p>
              <h2 className="fn-serif text-2xl font-medium">
                {rootFolderName ?? 'Selected folder'}{' '}
                <span className="italic text-[var(--fn-muted)]">
                  ({isReadingLocal ? `${localReadDone}/${localReadTotal}` : `${localFiles.length} images`})
                </span>
              </h2>
            </div>
            <button
              type="button"
              onClick={onClearLocal}
              className="text-xs text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
            >
              Clear
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3">
            {localFiles.slice(0, 36).map((f) => (
              <div key={f.id} className="fn-card p-1.5">
                <div className="aspect-square bg-[var(--fn-surface)] overflow-hidden flex items-center justify-center">
                  {f.previewUrl ? (
                    <img src={f.previewUrl} alt={f.filename} className="w-full h-full object-cover" />
                  ) : (
                    <span className="text-[11px] text-[var(--fn-muted)] uppercase">{f.ext}</span>
                  )}
                </div>
                <p className="text-[11px] truncate mt-1.5 font-medium">{f.filename}</p>
                <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                  {f.status === 'ok'
                    ? `Blur ${Math.round(f.blurScore ?? 0)} · EXIF ${f.exifOrientation}`
                    : f.status}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
