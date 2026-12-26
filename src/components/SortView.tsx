import { useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  FolderOpen,
  Images,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Trash2,
} from 'lucide-react';
import { backendApi, mediaUrl } from '../api/backendClient';
import type { BackendHealth, BackendJobSnapshot, EngineImportResult } from '../types/facenest';

interface SortViewProps {
  health: BackendHealth | null;
  activeResult: EngineImportResult | null;
  activeRunId: string | null;
  undoDepth: number;
  onResultReady: (result: EngineImportResult, runId?: string, undoDepth?: number) => void;
  onRefreshHealth: () => void;
}

export function SortView({
  health,
  activeResult,
  activeRunId,
  undoDepth,
  onResultReady,
  onRefreshHealth,
}: SortViewProps) {
  const [selectedFolder, setSelectedFolder] = useState<string | null>(null);
  const [pickedPhotos, setPickedPhotos] = useState<string[]>([]);
  const [checkedPhotos, setCheckedPhotos] = useState<string[]>([]);
  const [matchThreshold, setMatchThreshold] = useState(activeResult?.match_threshold ?? 0.45);
  const [fastMode, setFastMode] = useState(false);
  const [retryCloseup, setRetryCloseup] = useState(false);
  const [job, setJob] = useState<BackendJobSnapshot | null>(null);
  const [busyRegroup, setBusyRegroup] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);

  const backendOnline = Boolean(health?.ok);
  const engineReady = Boolean(health?.engine_ready);
  const missingItems = health?.missing ?? [
    'Local Python backend not running (run: python3 start_facenest.py)',
  ];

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
          setNotice(
            `Sorted ${payload.total_images_scanned} photos into ${payload.clusters.length} people folders.`
          );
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

  const handleChooseFolder = async () => {
    setError(null);
    setNotice(null);
    try {
      const { path } = await backendApi.pickFolder('Choose photo folder to sort');
      if (path) {
        setSelectedFolder(path);
        const list = await backendApi.listFolderPhotos(path);
        setPickedPhotos(list.photos);
        setCheckedPhotos(list.photos);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open OS folder picker.');
    }
  };

  const handleChoosePhotos = async () => {
    setError(null);
    setNotice(null);
    try {
      const { paths } = await backendApi.pickFiles('image');
      if (paths.length > 0) {
        setSelectedFolder(null);
        setPickedPhotos(paths);
        setCheckedPhotos(paths);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open OS photo picker.');
    }
  };

  const togglePhoto = (p: string) => {
    setCheckedPhotos((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  };

  const handleStartSort = async () => {
    setError(null);
    setNotice(null);
    if (!engineReady) return;
    if (!selectedFolder) {
      if (checkedPhotos.length === 0) {
        setError('Use Choose folder or Choose photos first.');
        return;
      }
      // Derive common parent directory from chosen photos
      const parts = checkedPhotos[0].split(/[\\/]/);
      parts.pop();
      const parentDir = parts.join('/') || '/';
      try {
        const snap = await backendApi.startSort({
          folder_path: parentDir,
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
      return;
    }

    try {
      const snap = await backendApi.startSort({
        folder_path: selectedFolder,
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
          : `Regrouped instantly at ${newThreshold.toFixed(2)} (no rescan).`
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
      {/* Editorial Header */}
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            01 / Sort Photos
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Sort every photo by person, offline.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Pick a folder or individual photos using your system picker. Originals are only read and copied into Person 1..N, Review, and No Face.
          </p>
        </div>

        <div className="flex flex-col items-start lg:items-end gap-1.5 text-xs text-[var(--fn-muted)] shrink-0">
          <div className="flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${
                engineReady ? 'bg-[#2E7D4F]' : 'bg-[var(--fn-accent)]'
              }`}
            />
            <span className="text-[var(--fn-ink)] font-medium">
              {engineReady
                ? `Ready · ${health?.active_provider}`
                : 'Engine not ready'}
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

      {/* Honest Missing Dependencies Banner (replaces preview-only mode) */}
      {!engineReady && (
        <section className="fn-card border-l-2 border-l-[var(--fn-accent)] p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-[var(--fn-ink)]">
            <AlertCircle className="w-4 h-4 text-[var(--fn-accent)]" />
            <span>Sorting is disabled until these required components are ready:</span>
          </div>
          <ul className="list-disc pl-6 space-y-1 text-xs text-[var(--fn-muted)]">
            {missingItems.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          <p className="text-xs text-[var(--fn-muted)] pt-1">
            Run one command on your PC to check dependencies, rebuild the UI, and start FaceNest:{' '}
            <code className="font-mono text-[var(--fn-accent)]">python3 start_facenest.py</code>
          </p>
        </section>
      )}

      {/* Picker Controls (buttons only — ZERO typed path boxes) */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          <div className="fn-card p-6 space-y-5">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium mb-3">
                Select source using your OS picker
              </p>
              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  disabled={!backendOnline}
                  onClick={handleChooseFolder}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer disabled:cursor-not-allowed"
                >
                  <FolderOpen className="w-4 h-4" />
                  Choose folder
                </button>
                <button
                  type="button"
                  disabled={!backendOnline}
                  onClick={handleChoosePhotos}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer disabled:cursor-not-allowed"
                >
                  <Images className="w-4 h-4" />
                  Choose photos
                </button>
              </div>

              {(selectedFolder || pickedPhotos.length > 0) && (
                <div className="mt-4 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3 text-xs space-y-1">
                  {selectedFolder && (
                    <p className="font-medium break-all">{selectedFolder}</p>
                  )}
                  <p className="text-[var(--fn-muted)] tabular-nums">
                    {checkedPhotos.length} of {pickedPhotos.length} photos selected
                  </p>
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-[var(--fn-border)]">
              <label className="flex items-start gap-2.5 text-sm cursor-pointer">
                <input
                  type="checkbox"
                  checked={fastMode}
                  onChange={(e) => setFastMode(e.target.checked)}
                  className="mt-0.5 accent-[var(--fn-accent)]"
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
                  className="mt-0.5 accent-[var(--fn-accent)]"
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
                onClick={handleStartSort}
                disabled={
                  !engineReady ||
                  checkedPhotos.length === 0 ||
                  job?.status === 'running' ||
                  job?.status === 'paused'
                }
                className="px-5 py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium fn-transition cursor-pointer disabled:cursor-not-allowed"
              >
                Sort photos
              </button>
            </div>
          </div>

          {/* Multi-select Thumbnail Grid with Select All */}
          {pickedPhotos.length > 0 && (
            <div className="fn-card p-5 space-y-4">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium tabular-nums">
                  {checkedPhotos.length} / {pickedPhotos.length} selected
                </span>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setCheckedPhotos(pickedPhotos)}
                    className="font-medium text-[var(--fn-accent)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => setCheckedPhotos([])}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 max-h-64 overflow-y-auto">
                {pickedPhotos.slice(0, 60).map((p) => {
                  const isChecked = checkedPhotos.includes(p);
                  return (
                    <button
                      key={p}
                      type="button"
                      onClick={() => togglePhoto(p)}
                      className={`relative border p-0.5 cursor-pointer fn-transition ${
                        isChecked
                          ? 'border-[var(--fn-accent)]'
                          : 'border-[var(--fn-border)] opacity-60'
                      }`}
                    >
                      <img
                        src={mediaUrl(p)}
                        alt={p.split(/[\\/]/).pop() ?? ''}
                        loading="lazy"
                        className="aspect-square w-full object-cover"
                      />
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Live Job Progress */}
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
                  {job.done}/{job.total} · {job.images_per_sec.toFixed(1)} img/s · Cache hits: {job.cache_hits}
                </span>
                <span>
                  {job.eta_seconds !== null
                    ? `ETA ${job.eta_seconds.toFixed(0)}s`
                    : `Elapsed ${job.elapsed_seconds.toFixed(1)}s`}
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
            <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-sm">
              {error}
            </div>
          )}
          {notice && (
            <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-4 py-3 text-sm">
              {notice}
            </div>
          )}
        </div>

        {/* Right Column: Match Slider & Cache */}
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
              Regroup cached embeddings instantly without rescanning. Raise if different people mix; lower if one person splits.
            </p>

            {activeRunId && backendOnline && (
              <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--fn-border)]">
                <button
                  type="button"
                  disabled={busyRegroup}
                  onClick={() => handleRegroup(matchThreshold, false)}
                  className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer disabled:opacity-50"
                >
                  {busyRegroup ? 'Regrouping...' : 'Regroup now'}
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
              Copy-only &amp; SQLite cache
            </p>
            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Originals are never moved or deleted. Output folders are always excluded from future scans, and duplicate filenames across subfolders are preserved.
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

      {/* Active Run Results */}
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
                {activeCluster.name}{' '}
                <span className="italic text-[var(--fn-muted)]">({activeCluster.photo_paths.length})</span>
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
    </div>
  );
}
