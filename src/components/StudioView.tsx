import { useState } from 'react';
import { ArrowDown, ArrowUp, FolderOpen, Images, Music, Save, Trash2, Video } from 'lucide-react';
import { backendApi, mediaUrl } from '../api/backendClient';
import type { BackendHealth } from '../types/facenest';

interface StudioViewProps {
  health: BackendHealth | null;
}

export function StudioView({ health }: StudioViewProps) {
  const [available, setAvailable] = useState<string[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [secondsPerImage, setSecondsPerImage] = useState(2.5);
  const [resolution, setResolution] = useState('1080p');
  const [fadeSeconds, setFadeSeconds] = useState(0.5);
  const [musicPath, setMusicPath] = useState<string | null>(null);
  const [outputPath, setOutputPath] = useState<string | null>(null);
  const [title, setTitle] = useState('FaceNest Reel');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    output_path: string;
    duration_seconds: number;
    resolution: string;
    file_size_bytes: number;
  } | null>(null);

  const backendOnline = Boolean(health?.ok);
  const ffmpegReady = Boolean(health?.ffmpeg_installed);

  const handleChooseFolder = async () => {
    setError(null);
    try {
      const { path } = await backendApi.pickFolder('Choose folder for slideshow');
      if (!path) return;
      const res = await backendApi.listFolderPhotos(path);
      setAvailable(res.photos);
      setSelected(res.photos);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load photos from folder.');
    }
  };

  const handleChoosePhotos = async () => {
    setError(null);
    try {
      const { paths } = await backendApi.pickFiles('image');
      if (paths.length === 0) return;
      setAvailable(paths);
      setSelected(paths);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open OS photo picker.');
    }
  };

  const handleChooseMusic = async () => {
    setError(null);
    try {
      const { path } = await backendApi.pickFile('audio');
      if (path) setMusicPath(path);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not pick music file.');
    }
  };

  const handleChooseOutput = async () => {
    setError(null);
    try {
      const safeName = `${(title.trim() || 'facenest_slideshow').replace(/\s+/g, '_').toLowerCase()}.mp4`;
      const { path } = await backendApi.saveFile(safeName, '.mp4');
      if (path) setOutputPath(path);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open save dialog.');
    }
  };

  const toggleItem = (p: string) => {
    setSelected((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  };

  const moveItem = (index: number, delta: -1 | 1) => {
    setSelected((prev) => {
      const next = [...prev];
      const target = index + delta;
      if (target < 0 || target >= next.length) return prev;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  };

  const handleExport = async () => {
    setError(null);
    setResult(null);
    if (selected.length === 0) {
      setError('Choose photos or a folder first.');
      return;
    }
    let targetOut = outputPath;
    if (!targetOut) {
      const saved = await backendApi.saveFile('facenest_slideshow.mp4', '.mp4');
      targetOut = saved.path;
      if (targetOut) setOutputPath(targetOut);
    }
    if (!targetOut) return;

    setBusy(true);
    try {
      const res = await backendApi.makeVideo({
        image_paths: selected,
        output_path: targetOut,
        seconds_per_image: secondsPerImage,
        resolution,
        fade_seconds: fadeSeconds,
        music_path: musicPath || undefined,
        title: title.trim() || 'FaceNest Slideshow',
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'FFmpeg export failed.');
    } finally {
      setBusy(false);
    }
  };

  const estDuration = Math.max(
    0,
    selected.length * secondsPerImage -
      Math.max(0, selected.length - 1) * Math.min(fadeSeconds, secondsPerImage * 0.45)
  );

  return (
    <div className="space-y-10">
      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          03 / Make Video
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Cut photos into an H.264 film.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Choose photos or a whole folder with Select All, reorder shots, adjust pacing, resolution, and crossfades, add optional music, and export MP4 with FFmpeg.
        </p>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          <div className="fn-card p-6 space-y-4">
            <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
              Source photos
            </p>
            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                disabled={!backendOnline}
                onClick={handleChooseFolder}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
              >
                <FolderOpen className="w-4 h-4" /> Choose folder
              </button>
              <button
                type="button"
                disabled={!backendOnline}
                onClick={handleChoosePhotos}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
              >
                <Images className="w-4 h-4" /> Choose photos
              </button>
            </div>

            {available.length > 0 && (
              <div className="flex items-center justify-between pt-2 border-t border-[var(--fn-border)] text-xs">
                <span className="tabular-nums text-[var(--fn-muted)]">
                  Selected {selected.length} of {available.length} photos
                </span>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setSelected(available)}
                    className="font-medium text-[var(--fn-accent)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelected([])}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
            )}
          </div>

          {selected.length > 0 && (
            <div className="fn-card p-5 space-y-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                Shot order ({selected.length})
              </p>
              <div className="divide-y divide-[var(--fn-border)] max-h-[380px] overflow-y-auto">
                {selected.map((p, idx) => (
                  <div key={p} className="flex items-center gap-3 py-2">
                    <span className="text-xs text-[var(--fn-muted)] w-6 tabular-nums">{idx + 1}.</span>
                    <div className="w-12 h-9 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden shrink-0">
                      {backendOnline && (
                        <img src={mediaUrl(p)} alt="" className="w-full h-full object-cover" />
                      )}
                    </div>
                    <span className="text-xs truncate flex-1">{p.split(/[\\/]/).pop()}</span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => moveItem(idx, -1)}
                        disabled={idx === 0}
                        className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] disabled:opacity-30 cursor-pointer"
                        aria-label="Move up"
                      >
                        <ArrowUp className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => moveItem(idx, 1)}
                        disabled={idx === selected.length - 1}
                        className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] disabled:opacity-30 cursor-pointer"
                        aria-label="Move down"
                      >
                        <ArrowDown className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => toggleItem(p)}
                        className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                        aria-label="Remove from sequence"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <aside className="lg:col-span-5 fn-card p-6 space-y-5 self-start">
          <div>
            <label htmlFor="studio-title" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
              Title
            </label>
            <input
              id="studio-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm focus:outline-none focus:border-[var(--fn-accent)]"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label htmlFor="studio-dur" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
                Seconds / image
              </label>
              <input
                id="studio-dur"
                type="number"
                min={0.5}
                max={30}
                step={0.5}
                value={secondsPerImage}
                onChange={(e) => setSecondsPerImage(Number(e.target.value))}
                className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="studio-fade" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
                Fade (sec)
              </label>
              <input
                id="studio-fade"
                type="number"
                min={0}
                max={4}
                step={0.1}
                value={fadeSeconds}
                onChange={(e) => setFadeSeconds(Number(e.target.value))}
                className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm tabular-nums"
              />
            </div>
          </div>

          <div>
            <label htmlFor="studio-res" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
              Resolution
            </label>
            <select
              id="studio-res"
              value={resolution}
              onChange={(e) => setResolution(e.target.value)}
              className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm"
            >
              <option value="720p">720p (1280 × 720)</option>
              <option value="1080p">1080p (1920 × 1080)</option>
              <option value="1440p">1440p (2560 × 1440)</option>
              <option value="4k">4K (3840 × 2160)</option>
              <option value="vertical">Vertical (1080 × 1920)</option>
            </select>
          </div>

          <div className="space-y-2">
            <button
              type="button"
              disabled={!backendOnline}
              onClick={handleChooseMusic}
              className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              <Music className="w-3.5 h-3.5" />
              {musicPath ? `Music: ${musicPath.split(/[\\/]/).pop()}` : 'Choose optional music'}
            </button>

            <button
              type="button"
              disabled={!backendOnline}
              onClick={handleChooseOutput}
              className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-45 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              {outputPath ? `Save as: ${outputPath.split(/[\\/]/).pop()}` : 'Choose output MP4 location'}
            </button>
          </div>

          <div className="pt-3 border-t border-[var(--fn-border)] flex items-center justify-between text-xs text-[var(--fn-muted)] tabular-nums">
            <span>Estimated runtime</span>
            <span className="text-[var(--fn-ink)] font-medium">{estDuration.toFixed(1)}s</span>
          </div>

          <button
            type="button"
            disabled={!backendOnline || !ffmpegReady || busy || selected.length === 0}
            onClick={handleExport}
            className="w-full py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
          >
            <Video className="w-4 h-4" />
            {busy ? 'Rendering with FFmpeg...' : 'Export MP4'}
          </button>

          {error && (
            <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-3 py-2 text-xs">
              {error}
            </div>
          )}

          {result && (
            <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-3 py-2.5 text-xs space-y-1">
              <p className="font-medium">
                Exported {result.resolution} MP4 ({result.duration_seconds}s)
              </p>
              <p className="text-[var(--fn-muted)] break-all">{result.output_path}</p>
            </div>
          )}
        </aside>
      </section>
    </div>
  );
}
