import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { ChevronLeft, ChevronRight, Download, Film, HardDrive, Square } from 'lucide-react';
import { backendApi, mediaUrl, runZipUrl } from '../api/backendClient';
import type { BackendHealth, BackendJobSnapshot } from '../types/facenest';
import {
  createZipBlob,
  extractBrowserVideoFrames,
  formatBytes,
  isVideoFile,
  probeBrowserVideo,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
  type BrowserExtractedFrame,
} from '../utils/browserMedia';

interface VideoExtractViewProps {
  health: BackendHealth | null;
}

const PAGE_SIZE = 48;

export function VideoExtractView({ health }: VideoExtractViewProps) {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [browserMeta, setBrowserMeta] = useState<{
    width: number;
    height: number;
    durationSeconds: number;
  } | null>(null);
  const [browserFps, setBrowserFps] = useState(1);
  const [browserFrames, setBrowserFrames] = useState<BrowserExtractedFrame[]>([]);
  const [browserPage, setBrowserPage] = useState(1);
  const [extractingBrowser, setExtractingBrowser] = useState(false);
  const [browserProgress, setBrowserProgress] = useState<{ done: number; total: number } | null>(null);

  const [classifyPeople, setClassifyPeople] = useState(true);
  const [matchThreshold, setMatchThreshold] = useState(0.45);
  const [uploading, setUploading] = useState(false);
  const [probe, setProbe] = useState<{
    video: { width: number; height: number; fps: number; duration_seconds: number; decoded_frame_count: number };
    estimated_mb: number;
    disk_check: { ok: boolean; free_mb: number; required_mb: number };
  } | null>(null);
  const [job, setJob] = useState<BackendJobSnapshot | null>(null);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [framesDir, setFramesDir] = useState<string | null>(null);
  const [paged, setPaged] = useState<{
    total_frames: number;
    page: number;
    total_pages: number;
    frames: Array<{ index: number; name: string; path: string }>;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const cancelBrowserRef = useRef(false);
  const pollRef = useRef<number | null>(null);

  const backendOnline = Boolean(health?.ok);
  const ffmpegReady = Boolean(health?.ffmpeg_installed);

  useEffect(() => {
    return () => {
      if (pollRef.current !== null) window.clearInterval(pollRef.current);
      if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);
      for (const f of browserFrames) URL.revokeObjectURL(f.url);
    };
  }, []);

  const clearBrowserFrames = () => {
    for (const f of browserFrames) URL.revokeObjectURL(f.url);
    setBrowserFrames([]);
    setBrowserPage(1);
    setBrowserProgress(null);
  };

  const loadPage = async (dir: string, page: number) => {
    try {
      const res = await backendApi.pagedFrames(dir, page, PAGE_SIZE);
      setPaged({
        total_frames: res.total_frames,
        page: res.page,
        total_pages: res.total_pages,
        frames: res.frames,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load frame thumbnails.');
    }
  };

  const handleVideoPicked = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!file) return;

    setError(null);
    setNotice(null);
    setProbe(null);
    setPaged(null);
    setFramesDir(null);
    setActiveRunId(null);
    clearBrowserFrames();

    if (!isVideoFile(file)) {
      setError('Please pick a video file (MP4, MOV, WebM, MKV, AVI).');
      return;
    }

    if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);
    const nextUrl = URL.createObjectURL(file);
    setVideoFile(file);
    setVideoPreviewUrl(nextUrl);

    try {
      const meta = await probeBrowserVideo(file);
      setBrowserMeta(meta);
    } catch (err) {
      setBrowserMeta(null);
      setError(
        err instanceof Error
          ? `${err.message} ${backendOnline && ffmpegReady ? 'You can still extract via FFmpeg backend.' : ''}`
          : 'Could not read video metadata in the browser.'
      );
    }
  };

  const handleBrowserExtract = async () => {
    if (!videoFile) return;
    setError(null);
    setNotice(null);
    clearBrowserFrames();
    setExtractingBrowser(true);
    cancelBrowserRef.current = false;

    try {
      const frames = await extractBrowserVideoFrames(videoFile, {
        fps: browserFps,
        jpegQuality: 0.85,
        onProgress: (done, total) => setBrowserProgress({ done, total }),
        shouldCancel: () => cancelBrowserRef.current,
      });
      setBrowserFrames(frames);
      setNotice(
        cancelBrowserRef.current
          ? `Stopped after extracting ${frames.length} frame(s) in the browser.`
          : `Extracted ${frames.length} frame(s) right in your browser. Download all as a ZIP below.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Browser frame extraction failed.');
    } finally {
      setExtractingBrowser(false);
    }
  };

  const handleDownloadBrowserZip = async () => {
    if (browserFrames.length === 0 || !videoFile) return;
    setError(null);
    try {
      const entries = await Promise.all(
        browserFrames.map(async (f) => ({
          name: f.name,
          data: new Uint8Array(await f.blob.arrayBuffer()),
        }))
      );
      const blob = createZipBlob(entries);
      const base = sanitizeFilename(videoFile.name.replace(/\.[^.]+$/, ''), 'video');
      triggerBlobDownload(blob, `${base}_frames.zip`);
      setNotice(`Downloaded ${entries.length} frames as ${base}_frames.zip.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create frames ZIP.');
    }
  };

  const handleBackendExtract = async () => {
    if (!videoFile || !backendOnline || !ffmpegReady) return;
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      const uploaded = await backendApi.uploadFiles([videoFile], 'video_extract');
      const serverVideoPath = uploaded.files[0]?.path;
      if (!serverVideoPath) throw new Error('Uploaded video path missing from backend response.');
      setUploading(false);

      const info = await backendApi.probeVideo(serverVideoPath);
      setProbe(info);

      const snap = await backendApi.extractVideo({
        video_path: serverVideoPath,
        classify_people: classifyPeople,
        match_threshold: matchThreshold,
        jpeg_quality: 3,
      });
      setJob(snap);
      if (pollRef.current !== null) window.clearInterval(pollRef.current);
      pollRef.current = window.setInterval(async () => {
        try {
          const cur = await backendApi.getJob(snap.job_id);
          setJob(cur);
          if (cur.status === 'completed' && cur.run_id) {
            if (pollRef.current !== null) window.clearInterval(pollRef.current);
            setActiveRunId(cur.run_id);
            const run = await backendApi.getRun(cur.run_id);
            const fdir =
              (run.payload?.frames_dir as string | undefined) ||
              (run.output_dir ? `${run.output_dir}/All Frames` : null);
            if (fdir) {
              setFramesDir(fdir);
              await loadPage(fdir, 1);
            }
            setNotice('Backend extraction finished. Download the sorted ZIP below.');
          } else if (cur.status === 'error' || cur.status === 'cancelled') {
            if (pollRef.current !== null) window.clearInterval(pollRef.current);
            if (cur.error) setError(cur.error);
          }
        } catch (err) {
          if (pollRef.current !== null) window.clearInterval(pollRef.current);
          setError(err instanceof Error ? err.message : 'Lost connection while extracting frames.');
        }
      }, 450);
    } catch (err) {
      setUploading(false);
      setError(err instanceof Error ? err.message : 'Failed to upload or extract video on backend.');
    }
  };

  const browserTotalPages = Math.max(1, Math.ceil(browserFrames.length / PAGE_SIZE));
  const browserSlice = browserFrames.slice(
    (browserPage - 1) * PAGE_SIZE,
    browserPage * PAGE_SIZE
  );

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
          Extract frames right in your browser or with FFmpeg.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Works in phone and PC browsers without any backend: preview the video, extract JPEG frames with canvas, and download them as a ZIP. With the local backend running, upload to FFmpeg to extract every single frame and sort by person.
        </p>
      </section>

      <section className="fn-card p-6 space-y-5">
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
                <div className="grid grid-cols-2 gap-3 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-4 text-xs">
                  <div>
                    <span className="text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Resolution</span>
                    <span className="fn-serif text-xl tabular-nums mt-0.5 block">
                      {browserMeta.width}×{browserMeta.height}
                    </span>
                  </div>
                  <div>
                    <span className="text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Duration</span>
                    <span className="fn-serif text-xl tabular-nums mt-0.5 block">
                      {browserMeta.durationSeconds.toFixed(1)}s
                    </span>
                  </div>
                </div>
              )}

              <div className="space-y-2 text-xs">
                <label className="flex items-center justify-between gap-4">
                  <span className="text-[var(--fn-muted)]">Browser capture rate (frames/sec)</span>
                  <input
                    type="number"
                    min={0.2}
                    max={15}
                    step={0.2}
                    value={browserFps}
                    onChange={(e) => setBrowserFps(Math.max(0.2, Number(e.target.value) || 1))}
                    className="w-20 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs tabular-nums"
                  />
                </label>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={extractingBrowser || !browserMeta}
                    onClick={handleBrowserExtract}
                    className="px-4 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
                  >
                    {extractingBrowser ? 'Extracting in browser...' : 'Extract frames in browser'}
                  </button>
                  {extractingBrowser && (
                    <button
                      type="button"
                      onClick={() => {
                        cancelBrowserRef.current = true;
                      }}
                      className="px-3 py-2 border border-[var(--fn-border)] text-xs inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Square className="w-3 h-3" /> Stop
                    </button>
                  )}
                </div>
                {browserProgress && (
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                    Captured {browserProgress.done} / {browserProgress.total} frames
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        <div className="flex flex-col sm:flex-row sm:items-center gap-6 pt-4 border-t border-[var(--fn-border)]">
          <label className="flex items-center gap-2.5 text-sm cursor-pointer">
            <input
              type="checkbox"
              checked={classifyPeople}
              onChange={(e) => setClassifyPeople(e.target.checked)}
              className="accent-[var(--fn-accent)]"
            />
            <span>Sort extracted frames by person (requires Python backend)</span>
          </label>
          {classifyPeople && (
            <div className="flex items-center gap-3 text-xs">
              <span className="text-[var(--fn-muted)]">Match threshold</span>
              <input
                type="range"
                min={0.25}
                max={0.85}
                step={0.01}
                value={matchThreshold}
                onChange={(e) => setMatchThreshold(Number(e.target.value))}
                className="w-28 fn-range"
              />
              <span className="tabular-nums font-medium">{matchThreshold.toFixed(2)}</span>
            </div>
          )}
        </div>

        {probe && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-4 text-xs">
            <div>
              <span className="text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Decoded frames</span>
              <span className="fn-serif text-xl tabular-nums mt-0.5 block">{probe.video.decoded_frame_count}</span>
            </div>
            <div>
              <span className="text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Resolution / FPS</span>
              <span className="fn-serif text-xl tabular-nums mt-0.5 block">
                {probe.video.width}×{probe.video.height} · {probe.video.fps}
              </span>
            </div>
            <div>
              <span className="text-[var(--fn-muted)] block uppercase tracking-[0.12em]">Estimated disk</span>
              <span className="fn-serif text-xl tabular-nums mt-0.5 block">~{probe.estimated_mb} MB</span>
            </div>
            <div>
              <span className="text-[var(--fn-muted)] block uppercase tracking-[0.12em] flex items-center gap-1">
                <HardDrive className="w-3 h-3" /> Free space
              </span>
              <span className={`fn-serif text-xl tabular-nums mt-0.5 block ${probe.disk_check.ok ? '' : 'text-[var(--fn-accent)]'}`}>
                {probe.disk_check.free_mb} MB ({probe.disk_check.ok ? 'OK' : 'LOW'})
              </span>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!backendOnline || !ffmpegReady || !videoFile || uploading || job?.status === 'running'}
            onClick={handleBackendExtract}
            className="px-4 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
          >
            {uploading ? 'Uploading video...' : 'Extract ALL frames + sort (FFmpeg backend)'}
          </button>
          {(!backendOnline || !ffmpegReady) && (
            <span className="text-xs text-[var(--fn-muted)]">
              Full-rate FFmpeg extraction &amp; face sorting need the local backend (<code className="font-mono text-[11px]">python3 start_facenest.py</code>).
            </span>
          )}
        </div>

        {job && (
          <div className="pt-3 border-t border-[var(--fn-border)] text-xs text-[var(--fn-muted)] flex items-center justify-between tabular-nums">
            <span className="text-[var(--fn-ink)] font-medium">
              {job.status.toUpperCase()} — {job.message}
            </span>
            <span>Elapsed {job.elapsed_seconds.toFixed(1)}s</span>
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

      {/* Browser-extracted frames with ZIP & single-frame download */}
      {browserFrames.length > 0 && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-[var(--fn-border)]">
            <div>
              <h2 className="fn-serif text-2xl font-medium">
                {browserFrames.length} frames extracted in browser
              </h2>
              <p className="text-xs text-[var(--fn-muted)]">
                Click any frame to download it, or download everything as a ZIP.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleDownloadBrowserZip}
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
                  Page {browserPage} / {browserTotalPages}
                </span>
                <button
                  type="button"
                  disabled={browserPage >= browserTotalPages}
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
            {browserSlice.map((frame) => (
              <button
                key={frame.name}
                type="button"
                onClick={() => triggerBlobDownload(frame.blob, frame.name)}
                title={`Download ${frame.name} (${frame.timestampSeconds}s)`}
                className="border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-card)] p-1 cursor-pointer text-left"
              >
                <div className="aspect-video bg-[var(--fn-surface)] overflow-hidden">
                  <img src={frame.url} alt={frame.name} className="w-full h-full object-cover" />
                </div>
                <p className="text-[10px] text-[var(--fn-muted)] tabular-nums mt-1 text-center">
                  #{frame.index} · {frame.timestampSeconds}s
                </p>
              </button>
            ))}
          </div>
        </section>
      )}

      {/* Backend-extracted frames */}
      {paged && framesDir && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-[var(--fn-border)]">
            <div>
              <h2 className="fn-serif text-2xl font-medium">
                {paged.total_frames} saved frames (FFmpeg)
              </h2>
              <p className="text-xs text-[var(--fn-muted)] truncate max-w-xl">{framesDir}</p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              {activeRunId && (
                <button
                  type="button"
                  onClick={() => triggerUrlDownload(runZipUrl(activeRunId), `facenest_frames_${activeRunId}.zip`)}
                  className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" /> Download ZIP
                </button>
              )}
              <div className="flex items-center gap-2 text-xs tabular-nums">
                <button
                  type="button"
                  disabled={paged.page <= 1}
                  onClick={() => loadPage(framesDir, paged.page - 1)}
                  className="p-2 border border-[var(--fn-border)] disabled:opacity-40 cursor-pointer"
                  aria-label="Previous frame page"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="px-2">
                  Page {paged.page} / {paged.total_pages}
                </span>
                <button
                  type="button"
                  disabled={paged.page >= paged.total_pages}
                  onClick={() => loadPage(framesDir, paged.page + 1)}
                  className="p-2 border border-[var(--fn-border)] disabled:opacity-40 cursor-pointer"
                  aria-label="Next frame page"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-3 sm:grid-cols-6 md:grid-cols-8 gap-2">
            {paged.frames.map((frame) => (
              <div key={frame.path} className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-1">
                <div className="aspect-video bg-[var(--fn-surface)] overflow-hidden">
                  <img
                    src={mediaUrl(frame.path)}
                    alt={frame.name}
                    loading="lazy"
                    className="w-full h-full object-cover"
                  />
                </div>
                <p className="text-[10px] text-[var(--fn-muted)] tabular-nums mt-1 text-center">
                  #{frame.index}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
