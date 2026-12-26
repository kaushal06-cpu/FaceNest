import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  AlertCircle,
  Download,
  FolderOpen,
  Images,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Square,
  Trash2,
} from 'lucide-react';
import { backendApi, mediaUrl, runZipUrl } from '../api/backendClient';
import type { BackendHealth, BackendJobSnapshot, EngineImportResult } from '../types/facenest';
import {
  createZipBlob,
  isImageFile,
  triggerBlobDownload,
  triggerUrlDownload,
} from '../utils/browserMedia';

interface PickedBrowserPhoto {
  id: string;
  file: File;
  name: string;
  relPath: string;
  previewUrl: string;
}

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
  const [sourceLabel, setSourceLabel] = useState<string | null>(null);
  const [pickedPhotos, setPickedPhotos] = useState<PickedBrowserPhoto[]>([]);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [matchThreshold, setMatchThreshold] = useState(activeResult?.match_threshold ?? 0.45);
  const [fastMode, setFastMode] = useState(false);
  const [retryCloseup, setRetryCloseup] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [job, setJob] = useState<BackendJobSnapshot | null>(null);
  const [busyRegroup, setBusyRegroup] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const previewUrlsRef = useRef<string[]>([]);

  const backendOnline = Boolean(health?.ok);
  const engineReady = Boolean(health?.engine_ready);
  const missingItems = health?.missing ?? [
    'Local Python backend not running (run: python3 start_facenest.py)',
  ];

  const revokePreviousPreviews = (next: PickedBrowserPhoto[]) => {
    for (const url of previewUrlsRef.current) {
      URL.revokeObjectURL(url);
    }
    previewUrlsRef.current = next.map((p) => p.previewUrl);
  };

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
      for (const url of previewUrlsRef.current) URL.revokeObjectURL(url);
    };
  }, []);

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

  const ingestFileList = (fileList: FileList | null, fromFolder: boolean) => {
    setError(null);
    setNotice(null);
    if (!fileList || fileList.length === 0) return;

    const all = Array.from(fileList);
    const images = all.filter(isImageFile);
    if (images.length === 0) {
      setError('No supported image files (JPG, PNG, WEBP, HEIC, BMP) found in your selection.');
      return;
    }

    const next: PickedBrowserPhoto[] = images.map((file, idx) => {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      return {
        id: `${file.name}-${file.size}-${file.lastModified}-${idx}`,
        file,
        name: file.name,
        relPath: rel,
        previewUrl: URL.createObjectURL(file),
      };
    });

    revokePreviousPreviews(next);
    setPickedPhotos(next);
    setCheckedIds(new Set(next.map((p) => p.id)));

    if (fromFolder) {
      const rootFolder = next[0].relPath.includes('/')
        ? next[0].relPath.split('/')[0]
        : 'Selected folder';
      setSourceLabel(`Folder: ${rootFolder}`);
    } else {
      setSourceLabel(`${next.length} selected photo${next.length === 1 ? '' : 's'}`);
    }

    if (!engineReady) {
      setNotice(
        `Loaded ${next.length} photo preview${next.length === 1 ? '' : 's'} in the browser. ` +
          `Face sorting requires the local Python backend (python3 start_facenest.py).`
      );
    }
  };

  const handleFolderPicked = (e: ChangeEvent<HTMLInputElement>) => {
    ingestFileList(e.target.files, true);
    e.currentTarget.value = '';
  };

  const handlePhotosPicked = (e: ChangeEvent<HTMLInputElement>) => {
    ingestFileList(e.target.files, false);
    e.currentTarget.value = '';
  };

  const togglePhoto = (id: string) => {
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const checkedPhotos = pickedPhotos.filter((p) => checkedIds.has(p.id));

  const handleStartSort = async () => {
    setError(null);
    setNotice(null);
    if (!engineReady) {
      setError('Face sorting requires the local Python backend and InsightFace/ONNX Runtime (run: python3 start_facenest.py).');
      return;
    }
    if (checkedPhotos.length === 0) {
      setError('Use Choose folder or Choose photos first.');
      return;
    }

    setUploading(true);
    try {
      const label = (sourceLabel ?? 'photos').replace(/[^a-zA-Z0-9_-]+/g, '_');
      const uploaded = await backendApi.uploadFiles(
        checkedPhotos.map((p) => p.file),
        label
      );
      setUploading(false);
      setNotice(`Uploaded ${uploaded.count} photo(s) to local backend. Starting face sort...`);

      const snap = await backendApi.startSort({
        folder_path: uploaded.upload_dir,
        match_threshold: matchThreshold,
        fast: fastMode,
        retry_closeup: retryCloseup,
        copy_files: true,
      });
      setJob(snap);
      pollJob(snap.job_id);
    } catch (err) {
      setUploading(false);
      setError(err instanceof Error ? err.message : 'Failed to upload or start sorting.');
    }
  };

  const handleDownloadSelectedZip = async () => {
    if (checkedPhotos.length === 0) return;
    setError(null);
    try {
      const entries = await Promise.all(
        checkedPhotos.map(async (p) => ({
          name: p.relPath || p.name,
          data: new Uint8Array(await p.file.arrayBuffer()),
        }))
      );
      const zip = createZipBlob(entries);
      triggerBlobDownload(zip, 'facenest_selected_photos.zip');
      setNotice(`Downloaded ${entries.length} selected photo(s) as facenest_selected_photos.zip.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not build ZIP download.');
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
      {/* Hidden real browser file inputs (work on PC & mobile browsers, even offline) */}
      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="sr-only"
        aria-label="Choose photo folder input"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={handleFolderPicked}
      />
      <input
        ref={photosInputRef}
        type="file"
        accept="image/*"
        multiple
        className="sr-only"
        aria-label="Choose photos input"
        onChange={handlePhotosPicked}
      />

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
            Pick a folder (on PC browsers) or select multiple photos (works on phones too). When the local Python backend is running, photos upload to it and sort into Person 1..N, Review, and No Face.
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
                : 'Preview mode (face sorting needs Python)'}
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

      {/* Honest Missing Dependencies Banner */}
      {!engineReady && (
        <section className="fn-card border-l-2 border-l-[var(--fn-accent)] p-5 space-y-3">
          <div className="flex items-center gap-2 text-sm font-medium text-[var(--fn-ink)]">
            <AlertCircle className="w-4 h-4 text-[var(--fn-accent)]" />
            <span>You can still pick, preview, and download photos here. Face sorting needs:</span>
          </div>
          <ul className="list-disc pl-6 space-y-1 text-xs text-[var(--fn-muted)]">
            {missingItems.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
          <p className="text-xs text-[var(--fn-muted)] pt-1">
            Run locally for full offline face sorting:{' '}
            <code className="font-mono text-[var(--fn-accent)]">python3 start_facenest.py</code>
          </p>
        </section>
      )}

      {/* Picker Controls (ALWAYS enabled — browser file inputs work on phone & PC) */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          <div className="fn-card p-6 space-y-5">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium mb-3">
                Pick photos from your device
              </p>
              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={() => folderInputRef.current?.click()}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <FolderOpen className="w-4 h-4" />
                  Choose folder
                </button>
                <button
                  type="button"
                  onClick={() => photosInputRef.current?.click()}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <Images className="w-4 h-4" />
                  Choose photos
                </button>
              </div>
              <p className="text-[11px] text-[var(--fn-muted)] mt-2">
                On phone browsers where folder picking is unsupported, use <strong>Choose photos</strong> for multi-selection.
              </p>

              {(sourceLabel || pickedPhotos.length > 0) && (
                <div className="mt-4 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3 text-xs space-y-1">
                  {sourceLabel && <p className="font-medium break-all">{sourceLabel}</p>}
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
                  uploading ||
                  job?.status === 'running' ||
                  job?.status === 'paused'
                }
                className="px-5 py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium fn-transition cursor-pointer disabled:cursor-not-allowed"
              >
                {uploading ? 'Uploading to backend...' : 'Sort photos'}
              </button>
              {checkedPhotos.length > 0 && (
                <button
                  type="button"
                  onClick={handleDownloadSelectedZip}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" /> Download selected (.zip)
                </button>
              )}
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
                    onClick={() => setCheckedIds(new Set(pickedPhotos.map((p) => p.id)))}
                    className="font-medium text-[var(--fn-accent)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => setCheckedIds(new Set())}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 max-h-64 overflow-y-auto">
                {pickedPhotos.slice(0, 120).map((p) => {
                  const isChecked = checkedIds.has(p.id);
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => togglePhoto(p.id)}
                      className={`relative border p-0.5 cursor-pointer fn-transition ${
                        isChecked
                          ? 'border-[var(--fn-accent)]'
                          : 'border-[var(--fn-border)] opacity-60'
                      }`}
                    >
                      <img
                        src={p.previewUrl}
                        alt={p.name}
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
              Browser uploads are copied into a local session folder; your originals are never moved or deleted. Download sorted results as a ZIP file right from the browser.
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
            {backendOnline && activeRunId && (
              <button
                type="button"
                onClick={() => triggerUrlDownload(runZipUrl(activeRunId), `facenest_${activeRunId}.zip`)}
                className="px-4 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer self-start"
              >
                <Download className="w-3.5 h-3.5" /> Download sorted ZIP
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
