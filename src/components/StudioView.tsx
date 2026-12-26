import { useState } from 'react';
import { ArrowDown, ArrowUp, FolderOpen, Music, Trash2, Video } from 'lucide-react';
import { backendApi, mediaUrl } from '../api/backendClient';
import type { BackendHealth } from '../types/facenest';

interface StudioViewProps {
  health: BackendHealth | null;
}

export function StudioView({ health }: StudioViewProps) {
  const [folderPath, setFolderPath] = useState('');
  const [available, setAvailable] = useState<string[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [secondsPerImage, setSecondsPerImage] = useState(2.5);
  const [resolution, setResolution] = useState('1080p');
  const [fadeSeconds, setFadeSeconds] = useState(0.5);
  const [musicPath, setMusicPath] = useState('');
  const [outputPath, setOutputPath] = useState('');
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

  const loadFolder = async (targetPath: string) => {
    setError(null);
    try {
      const res = await backendApi.listFolderPhotos(targetPath);
      setAvailable(res.photos);
      setSelected(res.photos);
      if (!outputPath) setOutputPath(`${res.folder}/facenest_slideshow.mp4`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not list photos in folder.');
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
      setError('Select at least one image first.');
      return;
    }
    if (!outputPath.trim()) {
      setError('Specify an output .mp4 path.');
      return;
    }
    setBusy(true);
    try {
      const res = await backendApi.makeVideo({
        image_paths: selected,
        output_path: outputPath.trim(),
        seconds_per_image: secondsPerImage,
        resolution,
        fade_seconds: fadeSeconds,
        music_path: musicPath.trim() || undefined,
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
    selected.length * secondsPerImage - Math.max(0, selected.length - 1) * Math.min(fadeSeconds, secondsPerImage * 0.45)
  );

  return (
    <div className="space-y-10">
      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          03 / Make Video
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Cut a folder into an H.264 film.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Pick a whole folder with Select All, reorder shots, set pacing, resolution, and crossfade duration, add an optional music track, and render locally with FFmpeg.
        </p>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          <div className="fn-card p-6 space-y-4">
            <label
              htmlFor="studio-folder-input"
              className="block text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium"
            >
              Load photos from folder
            </label>
            <div className="flex flex-col sm:flex-row gap-2.5">
              <input
                id="studio-folder-input"
                type="text"
                value={folderPath}
                onChange={(e) => setFolderPath(e.target.value)}
                placeholder="/path/to/Person 1"
                className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3.5 py-2.5 text-sm focus:outline-none focus:border-[var(--fn-accent)]"
              />
              {backendOnline && (
                <>
                  <button
                    type="button"
                    onClick={async () => {
                      const { path } = await backendApi.pickFolder();
                      if (path) {
                        setFolderPath(path);
                        await loadFolder(path);
                      }
                    }}
                    className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
                  >
                    <FolderOpen className="w-4 h-4" /> Browse
                  </button>
                  <button
                    type="button"
                    onClick={() => folderPath.trim() && loadFolder(folderPath.trim())}
                    className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium cursor-pointer"
                  >
                    Load
                  </button>
                </>
              )}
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

          <div>
            <label htmlFor="studio-music" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
              Optional music track
            </label>
            <div className="flex gap-2">
              <input
                id="studio-music"
                type="text"
                value={musicPath}
                onChange={(e) => setMusicPath(e.target.value)}
                placeholder="/path/to/track.mp3"
                className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm"
              />
              {backendOnline && (
                <button
                  type="button"
                  onClick={async () => {
                    const { path } = await backendApi.pickFile('audio');
                    if (path) setMusicPath(path);
                  }}
                  className="px-3 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                  aria-label="Pick music file"
                >
                  <Music className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>

          <div>
            <label htmlFor="studio-out" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
              Output MP4 path
            </label>
            <input
              id="studio-out"
              type="text"
              value={outputPath}
              onChange={(e) => setOutputPath(e.target.value)}
              placeholder="/path/to/output.mp4"
              className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm"
            />
          </div>

          <div className="pt-3 border-t border-[var(--fn-border)] flex items-center justify-between text-xs text-[var(--fn-muted)] tabular-nums">
            <span>Estimated runtime</span>
            <span className="text-[var(--fn-ink)] font-medium">{estDuration.toFixed(1)}s</span>
          </div>

          <button
            type="button"
            disabled={!backendOnline || busy || selected.length === 0}
            onClick={handleExport}
            className="w-full py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-45 text-[#F6F3EE] text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
          >
            <Video className="w-4 h-4" />
            {busy ? 'Rendering with FFmpeg...' : 'Export MP4'}
          </button>

          {!backendOnline && (
            <p className="text-xs text-[var(--fn-muted)]">
              Connect the local Python backend (<code className="font-mono text-[var(--fn-accent)]">python3 start_facenest.py</code>) to export MP4 files with FFmpeg.
            </p>
          )}

          {error && (
            <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-3 py-2 text-xs">
              {error}
            </div>
          )}

          {result && (
            <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-3 py-2.5 text-xs space-y-1">
              <p className="font-medium">Exported {result.resolution} MP4 ({result.duration_seconds}s)</p>
              <p className="text-[var(--fn-muted)] break-all">{result.output_path}</p>
            </div>
          )}
        </aside>
      </section>
    </div>
  );
}
