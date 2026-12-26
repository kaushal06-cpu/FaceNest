import { useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Film, HardDrive } from 'lucide-react';
import { backendApi, mediaUrl } from '../api/backendClient';
import type { BackendHealth, BackendJobSnapshot } from '../types/facenest';

interface VideoExtractViewProps {
  health: BackendHealth | null;
}

export function VideoExtractView({ health }: VideoExtractViewProps) {
  const [videoPath, setVideoPath] = useState<string | null>(null);
  const [classifyPeople, setClassifyPeople] = useState(true);
  const [matchThreshold, setMatchThreshold] = useState(0.45);
  const [probe, setProbe] = useState<{
    video: { width: number; height: number; fps: number; duration_seconds: number; decoded_frame_count: number };
    estimated_mb: number;
    disk_check: { ok: boolean; free_mb: number; required_mb: number };
  } | null>(null);
  const [job, setJob] = useState<BackendJobSnapshot | null>(null);
  const [framesDir, setFramesDir] = useState<string | null>(null);
  const [paged, setPaged] = useState<{
    total_frames: number;
    page: number;
    total_pages: number;
    frames: Array<{ index: number; name: string; path: string }>;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingProbe, setLoadingProbe] = useState(false);
  const pollRef = useRef<number | null>(null);

  const backendOnline = Boolean(health?.ok);
  const ffmpegReady = Boolean(health?.ffmpeg_installed);

  const loadPage = async (dir: string, page: number) => {
    try {
      const res = await backendApi.pagedFrames(dir, page, 48);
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

  const handleChooseVideo = async () => {
    setError(null);
    setProbe(null);
    try {
      const { path } = await backendApi.pickFile('video');
      if (!path) return;
      setVideoPath(path);
      setLoadingProbe(true);
      try {
        const info = await backendApi.probeVideo(path);
        setProbe(info);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not probe selected video.');
      } finally {
        setLoadingProbe(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open OS video picker.');
    }
  };

  const handleExtract = async () => {
    if (!videoPath) return;
    setError(null);
    try {
      const snap = await backendApi.extractVideo({
        video_path: videoPath,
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
            const run = await backendApi.getRun(cur.run_id);
            const fdir =
              (run.payload?.frames_dir as string | undefined) ||
              (run.output_dir ? `${run.output_dir}/All Frames` : null);
            if (fdir) {
              setFramesDir(fdir);
              await loadPage(fdir, 1);
            }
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
      setError(err instanceof Error ? err.message : 'Failed to start extraction.');
    }
  };

  return (
    <div className="space-y-10">
      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          02 / Video Frames
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Extract every frame to disk, with no cap.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Checks free disk space via ffprobe, writes every decoded frame straight to disk through FFmpeg, then sorts frames by person and pages thumbnails.
        </p>
      </section>

      <section className="fn-card p-6 space-y-5">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!backendOnline}
            onClick={handleChooseVideo}
            className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-sm font-medium inline-flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
          >
            <Film className="w-4 h-4" /> Choose video
          </button>
          {loadingProbe && <span className="text-xs text-[var(--fn-muted)]">Inspecting video with ffprobe...</span>}
        </div>

        {videoPath && (
          <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3 text-xs break-all">
            {videoPath}
          </div>
        )}

        <div className="flex flex-col sm:flex-row sm:items-center gap-6 pt-3 border-t border-[var(--fn-border)]">
          <label className="flex items-center gap-2.5 text-sm cursor-pointer">
            <input
              type="checkbox"
              checked={classifyPeople}
              onChange={(e) => setClassifyPeople(e.target.checked)}
              className="accent-[var(--fn-accent)]"
            />
            <span>Sort extracted frames by person</span>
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
              <span
                className={`fn-serif text-xl tabular-nums mt-0.5 block ${
                  probe.disk_check.ok ? '' : 'text-[var(--fn-accent)]'
                }`}
              >
                {probe.disk_check.free_mb} MB ({probe.disk_check.ok ? 'OK' : 'LOW'})
              </span>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!backendOnline || !ffmpegReady || !videoPath || job?.status === 'running'}
            onClick={handleExtract}
            className="px-5 py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
          >
            Extract all frames to disk
          </button>
          {!ffmpegReady && (
            <span className="text-xs text-[var(--fn-muted)]">
              Requires the local backend and FFmpeg (<code className="font-mono text-[11px]">python3 start_facenest.py</code>).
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
      </section>

      {paged && framesDir && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-[var(--fn-border)]">
            <div>
              <h2 className="fn-serif text-2xl font-medium">
                {paged.total_frames} saved frames
              </h2>
              <p className="text-xs text-[var(--fn-muted)] truncate max-w-xl">{framesDir}</p>
            </div>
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
