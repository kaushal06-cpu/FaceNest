import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Film,
  Maximize2,
  ScanFace,
  Square,
  Upload,
  X,
} from 'lucide-react';
import type { BackendHealth } from '../types/facenest';
import {
  runBrowserFaceSort,
  type BrowserSortController,
  type BrowserSortInputItem,
  type BrowserSortProgress,
} from '../utils/browserFaceClient';
import {
  clearVideoRunFrames,
  getVideoFrameBlob,
  saveVideoFrameBlob,
  type StoredBrowserRun,
} from '../utils/facenestDb';
import {
  createZipBlob,
  formatBytes,
  isVideoFile,
  probeBrowserVideo,
  sanitizeFilename,
  streamBrowserVideoFrames,
  triggerBlobDownload,
  type BrowserExtractedFrameMeta,
} from '../utils/browserMedia';
import { estimateVideoFrameCount, formatDuration } from '../utils/scrfdMath';

interface VideoExtractViewProps {
  health: BackendHealth | null;
  onSortedVideoRun: (run: StoredBrowserRun) => void;
}

const PAGE_SIZE = 48;

export function VideoExtractView({ onSortedVideoRun }: VideoExtractViewProps) {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [browserMeta, setBrowserMeta] = useState<{
    width: number;
    height: number;
    durationSeconds: number;
    estimatedSourceFps: number;
  } | null>(null);

  const [mode, setMode] = useState<'fps' | 'every'>('fps');
  const [browserFps, setBrowserFps] = useState(1);
  const [maxEdge, setMaxEdge] = useState(640);
  const [videoRunId, setVideoRunId] = useState<string | null>(null);
  const [frameMetas, setFrameMetas] = useState<BrowserExtractedFrameMeta[]>([]);
  const [pageUrls, setPageUrls] = useState<Record<number, string>>({});
  const [browserPage, setBrowserPage] = useState(1);
  const [extracting, setExtracting] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number; elapsedSec: number } | null>(null);

  // Full-screen viewer state
  const [viewerIndex, setViewerIndex] = useState<number | null>(null);
  const [viewerUrl, setViewerUrl] = useState<string | null>(null);

  // Separate face sorting state
  const [sortThreshold, setSortThreshold] = useState(0.45);
  const [sortProgress, setSortProgress] = useState<BrowserSortProgress | null>(null);
  const [sorting, setSorting] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const cancelExtractRef = useRef(false);
  const sortControllerRef = useRef<BrowserSortController | null>(null);
  const pageUrlsRef = useRef<Record<number, string>>({});
  const viewerUrlRef = useRef<string | null>(null);
  const previewUrlRef = useRef<string | null>(null);

  useEffect(() => {
    return () => {
      cancelExtractRef.current = true;
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
      if (viewerUrlRef.current) URL.revokeObjectURL(viewerUrlRef.current);
      for (const u of Object.values(pageUrlsRef.current)) URL.revokeObjectURL(u);
    };
  }, []);

  // Load ONLY the current page's Object URLs from IndexedDB so RAM stays low on 10+ minute videos
  useEffect(() => {
    let active = true;
    const loadPageBlobs = async () => {
      if (!videoRunId || frameMetas.length === 0) return;
      const start = (browserPage - 1) * PAGE_SIZE;
      const slice = frameMetas.slice(start, start + PAGE_SIZE);
      const nextUrls: Record<number, string> = {};
      for (const meta of slice) {
        const rec = await getVideoFrameBlob(videoRunId, meta.index);
        if (!active) break;
        if (rec) nextUrls[meta.index] = URL.createObjectURL(rec.blob);
      }
      if (!active) {
        for (const u of Object.values(nextUrls)) URL.revokeObjectURL(u);
        return;
      }
      for (const u of Object.values(pageUrlsRef.current)) URL.revokeObjectURL(u);
      pageUrlsRef.current = nextUrls;
      setPageUrls(nextUrls);
    };
    void loadPageBlobs();
    return () => {
      active = false;
    };
  }, [videoRunId, browserPage, frameMetas.length]);

  // Load full-screen viewer frame on demand
  useEffect(() => {
    let active = true;
    const load = async () => {
      if (viewerIndex === null || !videoRunId) {
        if (viewerUrlRef.current) {
          URL.revokeObjectURL(viewerUrlRef.current);
          viewerUrlRef.current = null;
        }
        setViewerUrl(null);
        return;
      }
      const rec = await getVideoFrameBlob(videoRunId, viewerIndex);
      if (!active || !rec) return;
      if (viewerUrlRef.current) URL.revokeObjectURL(viewerUrlRef.current);
      const url = URL.createObjectURL(rec.blob);
      viewerUrlRef.current = url;
      setViewerUrl(url);
    };
    void load();
    return () => {
      active = false;
    };
  }, [viewerIndex, videoRunId]);

  useEffect(() => {
    if (viewerIndex === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setViewerIndex(null);
      else if (e.key === 'ArrowRight') {
        setViewerIndex((cur) => (cur !== null && cur < frameMetas.length ? cur + 1 : cur));
      } else if (e.key === 'ArrowLeft') {
        setViewerIndex((cur) => (cur !== null && cur > 1 ? cur - 1 : cur));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [viewerIndex, frameMetas.length]);

  const resetFrames = async (oldRunId: string | null) => {
    for (const u of Object.values(pageUrlsRef.current)) URL.revokeObjectURL(u);
    pageUrlsRef.current = {};
    setPageUrls({});
    setFrameMetas([]);
    setBrowserPage(1);
    setProgress(null);
    setViewerIndex(null);
    if (oldRunId) {
      await clearVideoRunFrames(oldRunId).catch(() => {});
    }
  };

  const ingestVideo = async (file: File | null) => {
    if (!file) return;
    setError(null);
    setNotice(null);
    if (!isVideoFile(file)) {
      setError('Please pick a supported video file (MP4, MOV, WebM, MKV, AVI, M4V).');
      return;
    }

    await resetFrames(videoRunId);
    setVideoRunId(null);

    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    setVideoFile(file);
    setVideoPreviewUrl(nextUrl);

    try {
      const meta = await probeBrowserVideo(file);
      setBrowserMeta(meta);
    } catch (err) {
      setBrowserMeta(null);
      setError(err instanceof Error ? err.message : 'Browser could not read video metadata.');
    }
  };

  const handleVideoPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    void ingestVideo(file);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = Array.from(e.dataTransfer.files ?? []).find(isVideoFile) ?? e.dataTransfer.files?.[0] ?? null;
    void ingestVideo(file);
  };

  const expectedCount = browserMeta
    ? estimateVideoFrameCount(browserMeta.durationSeconds, mode, browserFps, browserMeta.estimatedSourceFps)
    : 0;

  const handleStartExtract = async () => {
    if (!videoFile || !browserMeta) return;
    setError(null);
    setNotice(null);
    await resetFrames(videoRunId);

    const nextRunId = `vid_${Date.now().toString(36)}`;
    setVideoRunId(nextRunId);
    setExtracting(true);
    cancelExtractRef.current = false;
    const t0 = performance.now();

    try {
      const metas: BrowserExtractedFrameMeta[] = [];
      const res = await streamBrowserVideoFrames(videoFile, {
        mode,
        fps: browserFps,
        maxEdge,
        jpegQuality: 0.8,
        expectedTotal: expectedCount,
        shouldCancel: () => cancelExtractRef.current,
        onFrame: async (frame, done, total) => {
          // Persist blob directly to IndexedDB to keep RAM flat on long videos
          await saveVideoFrameBlob({
            key: `${nextRunId}:${frame.index}`,
            videoRunId: nextRunId,
            index: frame.index,
            timestampSeconds: frame.timestampSeconds,
            name: frame.name,
            blob: frame.blob,
          });
          metas.push({
            index: frame.index,
            timestampSeconds: frame.timestampSeconds,
            name: frame.name,
            sizeBytes: frame.sizeBytes,
          });
          setFrameMetas((prev) => [...prev, metas[metas.length - 1]]);
          setProgress({
            done,
            total,
            elapsedSec: (performance.now() - t0) / 1000,
          });
        },
      });

      setNotice(
        res.cancelled
          ? `Stopped after extracting ${res.extractedCount} frame(s) (saved locally for viewing & ZIP).`
          : `Extracted ${res.extractedCount} frame(s) from 0s to ${formatDuration(res.durationSeconds)}. Click any frame for full-screen view, or sort faces separately below.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Frame extraction failed.');
    } finally {
      setExtracting(false);
    }
  };

  const handleDownloadFrameZip = async () => {
    if (!videoRunId || frameMetas.length === 0 || !videoFile) return;
    setError(null);
    const maxZipBatch = 400;
    const slice = frameMetas.slice(0, maxZipBatch);
    try {
      const entries: Array<{ name: string; data: Uint8Array }> = [];
      for (const m of slice) {
        const rec = await getVideoFrameBlob(videoRunId, m.index);
        if (rec) {
          entries.push({ name: m.name, data: new Uint8Array(await rec.blob.arrayBuffer()) });
        }
      }
      const base = sanitizeFilename(videoFile.name.replace(/\.[^.]+$/, ''), 'video');
      triggerBlobDownload(createZipBlob(entries), `${base}_frames.zip`);
      setNotice(
        frameMetas.length > maxZipBatch
          ? `Downloaded first ${maxZipBatch} frames as ${base}_frames.zip (to protect browser memory).`
          : `Downloaded ${entries.length} frames as ${base}_frames.zip.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create frames ZIP.');
    }
  };

  const handleDownloadSingleFrame = async (index: number) => {
    if (!videoRunId) return;
    const rec = await getVideoFrameBlob(videoRunId, index);
    if (rec) triggerBlobDownload(rec.blob, rec.name);
  };

  const handleSortExtractedFrames = async () => {
    if (!videoRunId || frameMetas.length === 0 || !videoFile) return;
    setError(null);
    setNotice(null);
    setSorting(true);

    try {
      const items: BrowserSortInputItem[] = [];
      for (const m of frameMetas) {
        const rec = await getVideoFrameBlob(videoRunId, m.index);
        if (!rec) continue;
        items.push({
          id: m.name,
          name: m.name,
          relPath: `${videoFile.name}/${m.name}`,
          sourceKind: 'video-frame',
          timestampSeconds: m.timestampSeconds,
          blob: rec.blob,
        });
      }

      const saved = await runBrowserFaceSort(items, {
        runType: 'video',
        sourceLabel: `Video: ${videoFile.name}`,
        runName: `${videoFile.name} (frames)`,
        matchThreshold: sortThreshold,
        fastMode: true,
        retryCloseup: false,
        videoFps: mode === 'fps' ? browserFps : browserMeta?.estimatedSourceFps ?? 30,
        onProgress: setSortProgress,
        controllerRef: sortControllerRef,
      });
      onSortedVideoRun(saved);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Face sorting failed.';
      if (msg !== 'Sorting cancelled.') setError(msg);
    } finally {
      setSorting(false);
    }
  };

  const totalPages = Math.max(1, Math.ceil(frameMetas.length / PAGE_SIZE));
  const currentSlice = frameMetas.slice((browserPage - 1) * PAGE_SIZE, browserPage * PAGE_SIZE);
  const viewerMeta = viewerIndex !== null ? frameMetas.find((m) => m.index === viewerIndex) : null;

  return (
    <div className="space-y-10">
      <input
        ref={videoInputRef}
        type="file"
        accept="video/*"
        className="sr-only"
        aria-label="Choose video input"
        onChange={handleVideoPicked}
      />

      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          02 / Video Frames
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Extract frames from 0s to the end, right in your browser.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Choose every frame or N frames per second. Frames stream straight into IndexedDB as they are captured so long videos stay memory-safe, with a full-screen viewer and separate face sorting.
        </p>
      </section>

      <section
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`fn-card p-6 space-y-5 fn-transition ${
          isDragging ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]' : ''
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => videoInputRef.current?.click()}
              className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
            >
              <Film className="w-4 h-4" /> Choose video
            </button>
            {videoFile && (
              <span className="text-xs text-[var(--fn-muted)]">
                {videoFile.name} ({formatBytes(videoFile.size)})
              </span>
            )}
          </div>
          <span className="text-[11px] text-[var(--fn-muted)] hidden sm:inline-flex items-center gap-1">
            <Upload className="w-3 h-3" /> Drag &amp; drop enabled
          </span>
        </div>

        {videoPreviewUrl && (
          <div className="grid grid-cols-1 md:grid-cols-12 gap-5 items-start pt-2">
            <div className="md:col-span-6 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden">
              <video
                src={videoPreviewUrl}
                controls
                playsInline
                className="w-full max-h-64 bg-black"
              />
            </div>

            <div className="md:col-span-6 space-y-4">
              {browserMeta && (
                <div className="grid grid-cols-3 gap-3 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3.5 text-xs">
                  <div>
                    <span className="text-[10px] text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Resolution</span>
                    <span className="fn-serif text-lg tabular-nums mt-0.5 block">
                      {browserMeta.width}×{browserMeta.height}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Duration</span>
                    <span className="fn-serif text-lg tabular-nums mt-0.5 block">
                      {formatDuration(browserMeta.durationSeconds)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Expected frames</span>
                    <span className="fn-serif text-lg tabular-nums text-[var(--fn-accent)] mt-0.5 block">
                      ~{expectedCount.toLocaleString()}
                    </span>
                  </div>
                </div>
              )}

              <div className="space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => setMode('fps')}
                    className={`px-3 py-1.5 border font-medium cursor-pointer ${
                      mode === 'fps'
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-ink)]'
                        : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                    }`}
                  >
                    N frames / second
                  </button>
                  <button
                    type="button"
                    onClick={() => setMode('every')}
                    className={`px-3 py-1.5 border font-medium cursor-pointer ${
                      mode === 'every'
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-ink)]'
                        : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                    }`}
                  >
                    Every frame (0s → end)
                  </button>
                </div>

                {mode === 'fps' && (
                  <label className="flex items-center justify-between gap-4">
                    <span className="text-[var(--fn-muted)]">Capture rate (frames/sec)</span>
                    <input
                      type="number"
                      min={0.05}
                      max={30}
                      step={0.05}
                      value={browserFps}
                      onChange={(e) => setBrowserFps(Math.max(0.05, Number(e.target.value) || 1))}
                      className="w-24 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs tabular-nums"
                    />
                  </label>
                )}

                <label className="flex items-center justify-between gap-4">
                  <span className="text-[var(--fn-muted)]">Frame size limit (memory saver)</span>
                  <select
                    value={maxEdge}
                    onChange={(e) => setMaxEdge(Number(e.target.value))}
                    className="bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs"
                  >
                    <option value={480}>480 px (longest videos)</option>
                    <option value={640}>640 px (balanced)</option>
                    <option value={960}>960 px (high detail)</option>
                    <option value={0}>Original resolution</option>
                  </select>
                </label>

                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={extracting || !browserMeta}
                    onClick={handleStartExtract}
                    className="px-4 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
                  >
                    {extracting ? 'Extracting frames...' : 'Extract frames'}
                  </button>
                  {extracting && (
                    <button
                      type="button"
                      onClick={() => {
                        cancelExtractRef.current = true;
                      }}
                      className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Square className="w-3 h-3" /> Stop
                    </button>
                  )}
                </div>

                {progress && (
                  <div className="space-y-1">
                    <div className="h-[3px] w-full bg-[var(--fn-border)] overflow-hidden">
                      <div
                        className="h-full bg-[var(--fn-accent)] fn-transition"
                        style={{ width: `${Math.min(100, progress.total > 0 ? (progress.done / progress.total) * 100 : 0)}%` }}
                      />
                    </div>
                    <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                      Captured {progress.done} / ~{progress.total} frames · Elapsed {progress.elapsedSec.toFixed(1)}s
                    </p>
                  </div>
                )}
              </div>
            </div>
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
      </section>

      {/* Separate Face Sorting Section (decoupled from extraction) */}
      {frameMetas.length > 0 && (
        <section className="fn-card p-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <h2 className="fn-serif text-xl font-medium">Sort extracted frames by face (separate step)</h2>
              <p className="text-xs text-[var(--fn-muted)] mt-0.5">
                Runs the local browser face engine over the {frameMetas.length} extracted frames and saves the result to History.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-2 text-xs">
                <span className="text-[var(--fn-muted)]">Match</span>
                <input
                  type="range"
                  min={0.25}
                  max={0.85}
                  step={0.01}
                  value={sortThreshold}
                  onChange={(e) => setSortThreshold(Number(e.target.value))}
                  className="w-24 fn-range"
                />
                <span className="tabular-nums font-medium">{sortThreshold.toFixed(2)}</span>
              </label>
              <button
                type="button"
                disabled={sorting || extracting}
                onClick={handleSortExtractedFrames}
                className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <ScanFace className="w-3.5 h-3.5" />
                {sorting ? 'Sorting frames...' : 'Sort frames by person'}
              </button>
              {sorting && (
                <button
                  type="button"
                  onClick={() => sortControllerRef.current?.cancel()}
                  className="px-3 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
                >
                  Cancel
                </button>
              )}
            </div>
          </div>

          {sortProgress && (
            <div className="text-xs text-[var(--fn-muted)] space-y-1 tabular-nums">
              <p className="text-[var(--fn-ink)] font-medium">{sortProgress.message}</p>
              <p>
                {sortProgress.done}/{sortProgress.total} · {sortProgress.imagesPerSec.toFixed(1)} img/s · ETA {formatDuration(sortProgress.etaSeconds)}
              </p>
            </div>
          )}
        </section>
      )}

      {/* Paged Streaming Frame Gallery */}
      {frameMetas.length > 0 && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-[var(--fn-border)]">
            <div>
              <h2 className="fn-serif text-2xl font-medium tabular-nums">
                {frameMetas.length} frames extracted
              </h2>
              <p className="text-xs text-[var(--fn-muted)]">
                Stored safely in IndexedDB. Tap any frame to open the full-screen viewer.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleDownloadFrameZip}
                className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Download ZIP
              </button>
              <div className="flex items-center gap-2 text-xs tabular-nums">
                <button
                  type="button"
                  disabled={browserPage <= 1}
                  onClick={() => setBrowserPage((p) => p - 1)}
                  className="p-2 border border-[var(--fn-border)] disabled:opacity-40 cursor-pointer"
                  aria-label="Previous frame page"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="px-1">
                  Page {browserPage} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={browserPage >= totalPages}
                  onClick={() => setBrowserPage((p) => p + 1)}
                  className="p-2 border border-[var(--fn-border)] disabled:opacity-40 cursor-pointer"
                  aria-label="Next frame page"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-3 sm:grid-cols-6 md:grid-cols-8 gap-2">
            {currentSlice.map((frame) => {
              const thumbUrl = pageUrls[frame.index];
              return (
                <button
                  key={frame.index}
                  type="button"
                  onClick={() => setViewerIndex(frame.index)}
                  title={`Open frame #${frame.index} (${frame.timestampSeconds}s)`}
                  className="group border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-card)] p-1 cursor-pointer text-left"
                >
                  <div className="relative aspect-video bg-[var(--fn-surface)] overflow-hidden flex items-center justify-center">
                    {thumbUrl ? (
                      <img src={thumbUrl} alt={frame.name} className="w-full h-full object-cover" />
                    ) : (
                      <span className="text-[10px] text-[var(--fn-muted)]">...</span>
                    )}
                    <span className="opacity-0 group-hover:opacity-100 absolute top-1 right-1 bg-black/60 text-white p-0.5 fn-transition">
                      <Maximize2 className="w-2.5 h-2.5" />
                    </span>
                  </div>
                  <p className="text-[10px] text-[var(--fn-muted)] tabular-nums mt-1 text-center">
                    #{frame.index} · {frame.timestampSeconds}s
                  </p>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {/* Full-Screen Frame Viewer Modal */}
      {viewerIndex !== null && viewerMeta && (
        <div
          className="fixed inset-0 z-50 bg-black/92 flex flex-col items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Full-screen frame viewer"
        >
          <div className="w-full max-w-5xl flex items-center justify-between text-white pb-3">
            <span className="text-xs sm:text-sm tabular-nums">
              {viewerMeta.name} · #{viewerMeta.index} / {frameMetas.length} · {viewerMeta.timestampSeconds}s
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleDownloadSingleFrame(viewerMeta.index)}
                className="px-3 py-1.5 border border-white/30 hover:border-white text-xs inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Download
              </button>
              <button
                type="button"
                onClick={() => setViewerIndex(null)}
                aria-label="Close full-screen viewer"
                className="p-1.5 border border-white/30 hover:border-white cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="relative flex-1 w-full max-w-5xl flex items-center justify-center min-h-0">
            <button
              type="button"
              disabled={viewerIndex <= 1}
              onClick={() => setViewerIndex((cur) => (cur !== null && cur > 1 ? cur - 1 : cur))}
              aria-label="Previous frame"
              className="absolute left-2 p-2.5 bg-black/60 text-white border border-white/30 disabled:opacity-30 cursor-pointer"
            >
              <ChevronLeft className="w-5 h-5" />
            </button>
            {viewerUrl ? (
              <img
                src={viewerUrl}
                alt={viewerMeta.name}
                className="max-h-[80vh] max-w-full object-contain"
              />
            ) : (
              <p className="text-white/70 text-sm">Loading frame...</p>
            )}
            <button
              type="button"
              disabled={viewerIndex >= frameMetas.length}
              onClick={() => setViewerIndex((cur) => (cur !== null && cur < frameMetas.length ? cur + 1 : cur))}
              aria-label="Next frame"
              className="absolute right-2 p-2.5 bg-black/60 text-white border border-white/30 disabled:opacity-30 cursor-pointer"
            >
              <ChevronRight className="w-5 h-5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
