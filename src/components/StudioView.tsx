import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { ArrowDown, ArrowUp, Download, FolderOpen, Images, Music, Trash2, Video } from 'lucide-react';
import { backendApi, mediaDownloadUrl } from '../api/backendClient';
import type { BackendHealth } from '../types/facenest';
import {
  isAudioFile,
  isImageFile,
  renderBrowserSlideshowWebM,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
} from '../utils/browserMedia';

interface StudioPhoto {
  id: string;
  file: File;
  name: string;
  previewUrl: string;
}

interface StudioViewProps {
  health: BackendHealth | null;
}

export function StudioView({ health }: StudioViewProps) {
  const [available, setAvailable] = useState<StudioPhoto[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [secondsPerImage, setSecondsPerImage] = useState(2.5);
  const [resolution, setResolution] = useState('720p');
  const [fadeSeconds, setFadeSeconds] = useState(0.5);
  const [musicFile, setMusicFile] = useState<File | null>(null);
  const [title, setTitle] = useState('FaceNest Reel');
  const [busy, setBusy] = useState(false);
  const [progressPct, setProgressPct] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [result, setResult] = useState<{
    kind: 'browser-webm' | 'backend-mp4';
    filename: string;
    durationSeconds: number;
    resolution: string;
    sizeBytes: number;
    downloadUrl: string;
  } | null>(null);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const musicInputRef = useRef<HTMLInputElement | null>(null);
  const previewUrlsRef = useRef<string[]>([]);
  const resultBlobUrlRef = useRef<string | null>(null);

  const backendOnline = Boolean(health?.ok);
  const ffmpegReady = Boolean(health?.ffmpeg_installed);

  useEffect(() => {
    return () => {
      for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
      if (resultBlobUrlRef.current) URL.revokeObjectURL(resultBlobUrlRef.current);
    };
  }, []);

  const ingestImages = (list: FileList | null) => {
    setError(null);
    setNotice(null);
    if (!list || list.length === 0) return;
    const images = Array.from(list).filter(isImageFile);
    if (images.length === 0) {
      setError('No supported images found in your selection.');
      return;
    }

    for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
    const items: StudioPhoto[] = images.map((file, idx) => ({
      id: `${file.name}-${file.size}-${idx}`,
      file,
      name: file.name,
      previewUrl: URL.createObjectURL(file),
    }));
    previewUrlsRef.current = items.map((i) => i.previewUrl);
    setAvailable(items);
    setSelectedIds(items.map((i) => i.id));
    setNotice(`Loaded ${items.length} photo(s). Reorder or export below.`);
  };

  const handleFolderPicked = (e: ChangeEvent<HTMLInputElement>) => {
    ingestImages(e.target.files);
    e.currentTarget.value = '';
  };

  const handlePhotosPicked = (e: ChangeEvent<HTMLInputElement>) => {
    ingestImages(e.target.files);
    e.currentTarget.value = '';
  };

  const handleMusicPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!f) return;
    if (!isAudioFile(f)) {
      setError('Please pick a supported audio file (MP3, WAV, M4A, AAC, FLAC, OGG).');
      return;
    }
    setError(null);
    setMusicFile(f);
    setNotice(`Selected audio: ${f.name}`);
  };

  const selectedPhotos = selectedIds
    .map((id) => available.find((p) => p.id === id))
    .filter((p): p is StudioPhoto => Boolean(p));

  const moveItem = (index: number, delta: -1 | 1) => {
    setSelectedIds((prev) => {
      const next = [...prev];
      const target = index + delta;
      if (target < 0 || target >= next.length) return prev;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  };

  const removeItem = (id: string) => {
    setSelectedIds((prev) => prev.filter((x) => x !== id));
  };

  const handleExportBackendMp4 = async () => {
    if (selectedPhotos.length === 0) {
      setError('Choose photos or a folder first.');
      return;
    }
    setError(null);
    setNotice(null);
    setBusy(true);
    setProgressPct(10);
    try {
      const uploaded = await backendApi.uploadFiles(
        selectedPhotos.map((p) => p.file),
        'slideshow_photos'
      );
      const imagePaths = uploaded.files.map((f) => f.path);
      let serverMusicPath: string | undefined;
      if (musicFile) {
        const upAudio = await backendApi.uploadFiles([musicFile], 'slideshow_audio');
        serverMusicPath = upAudio.files[0]?.path;
      }

      const safeBase = sanitizeFilename(title || 'facenest_slideshow', 'facenest_slideshow');
      const outPath = `${uploaded.upload_dir}/${safeBase}.mp4`;
      setProgressPct(55);

      const res = await backendApi.makeVideo({
        image_paths: imagePaths,
        output_path: outPath,
        seconds_per_image: secondsPerImage,
        resolution,
        fade_seconds: fadeSeconds,
        music_path: serverMusicPath,
        title: title.trim() || 'FaceNest Slideshow',
      });
      const dlUrl = mediaDownloadUrl(res.output_path);
      setResult({
        kind: 'backend-mp4',
        filename: `${safeBase}.mp4`,
        durationSeconds: res.duration_seconds,
        resolution: res.resolution,
        sizeBytes: res.file_size_bytes,
        downloadUrl: dlUrl,
      });
      triggerUrlDownload(dlUrl, `${safeBase}.mp4`);
      setNotice(`Exported ${safeBase}.mp4 via FFmpeg and started download.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'FFmpeg MP4 export failed.');
    } finally {
      setBusy(false);
      setProgressPct(null);
    }
  };

  const handleExportBrowserWebM = async () => {
    if (selectedPhotos.length === 0) {
      setError('Choose photos or a folder first.');
      return;
    }
    setError(null);
    setNotice(null);
    setBusy(true);
    setProgressPct(0);
    try {
      const out = await renderBrowserSlideshowWebM(
        selectedPhotos.map((p) => p.file),
        {
          secondsPerImage,
          resolution,
          musicFile,
          onProgress: (pct) => setProgressPct(pct),
        }
      );
      if (resultBlobUrlRef.current) URL.revokeObjectURL(resultBlobUrlRef.current);
      const blobUrl = URL.createObjectURL(out.blob);
      resultBlobUrlRef.current = blobUrl;
      const safeBase = sanitizeFilename(title || 'facenest_slideshow', 'facenest_slideshow');
      const filename = `${safeBase}.webm`;
      setResult({
        kind: 'browser-webm',
        filename,
        durationSeconds: out.durationSeconds,
        resolution,
        sizeBytes: out.blob.size,
        downloadUrl: blobUrl,
      });
      triggerBlobDownload(out.blob, filename);
      setNotice(`Exported ${filename} directly in your browser and started download.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Browser video export failed.');
    } finally {
      setBusy(false);
      setProgressPct(null);
    }
  };

  const estDuration = Math.max(
    0,
    selectedPhotos.length * secondsPerImage -
      Math.max(0, selectedPhotos.length - 1) * Math.min(fadeSeconds, secondsPerImage * 0.45)
  );

  return (
    <div className="space-y-10">
      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="sr-only"
        aria-label="Choose slideshow folder input"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={handleFolderPicked}
      />
      <input
        ref={photosInputRef}
        type="file"
        accept="image/*"
        multiple
        className="sr-only"
        aria-label="Choose slideshow photos input"
        onChange={handlePhotosPicked}
      />
      <input
        ref={musicInputRef}
        type="file"
        accept="audio/*"
        className="sr-only"
        aria-label="Choose slideshow music input"
        onChange={handleMusicPicked}
      />

      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          03 / Make Video
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Cut photos into a downloadable film.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Works on phone and PC browsers: pick photos or a folder, reorder shots, add optional music, and download a WebM slideshow right from the browser — or export H.264 MP4 when the FFmpeg backend is running.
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
                onClick={() => folderInputRef.current?.click()}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
              >
                <FolderOpen className="w-4 h-4" /> Choose folder
              </button>
              <button
                type="button"
                onClick={() => photosInputRef.current?.click()}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
              >
                <Images className="w-4 h-4" /> Choose photos
              </button>
            </div>

            {available.length > 0 && (
              <div className="flex items-center justify-between pt-2 border-t border-[var(--fn-border)] text-xs">
                <span className="tabular-nums text-[var(--fn-muted)]">
                  Selected {selectedPhotos.length} of {available.length} photos
                </span>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setSelectedIds(available.map((p) => p.id))}
                    className="font-medium text-[var(--fn-accent)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedIds([])}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
            )}
          </div>

          {selectedPhotos.length > 0 && (
            <div className="fn-card p-5 space-y-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                Shot order ({selectedPhotos.length})
              </p>
              <div className="divide-y divide-[var(--fn-border)] max-h-[380px] overflow-y-auto">
                {selectedPhotos.map((photo, idx) => (
                  <div key={photo.id} className="flex items-center gap-3 py-2">
                    <span className="text-xs text-[var(--fn-muted)] w-6 tabular-nums">{idx + 1}.</span>
                    <div className="w-12 h-9 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden shrink-0">
                      <img src={photo.previewUrl} alt={photo.name} className="w-full h-full object-cover" />
                    </div>
                    <span className="text-xs truncate flex-1">{photo.name}</span>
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
                        disabled={idx === selectedPhotos.length - 1}
                        className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] disabled:opacity-30 cursor-pointer"
                        aria-label="Move down"
                      >
                        <ArrowDown className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => removeItem(photo.id)}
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
              Title / Download filename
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
                Fade (sec, FFmpeg)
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
              onClick={() => musicInputRef.current?.click()}
              className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              <Music className="w-3.5 h-3.5" />
              {musicFile ? `Music: ${musicFile.name}` : 'Choose optional music'}
            </button>
            {musicFile && (
              <button
                type="button"
                onClick={() => setMusicFile(null)}
                className="w-full text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
              >
                Remove music
              </button>
            )}
          </div>

          <div className="pt-3 border-t border-[var(--fn-border)] flex items-center justify-between text-xs text-[var(--fn-muted)] tabular-nums">
            <span>Estimated runtime</span>
            <span className="text-[var(--fn-ink)] font-medium">{estDuration.toFixed(1)}s</span>
          </div>

          <div className="space-y-2">
            <button
              type="button"
              disabled={busy || selectedPhotos.length === 0}
              onClick={handleExportBrowserWebM}
              className="w-full py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
            >
              <Video className="w-4 h-4" />
              {busy ? `Rendering${progressPct !== null ? ` (${progressPct}%)` : '...'}` : 'Export & download video (Browser WebM)'}
            </button>
            <button
              type="button"
              disabled={!backendOnline || !ffmpegReady || busy || selectedPhotos.length === 0}
              onClick={handleExportBackendMp4}
              className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
            >
              <Download className="w-3.5 h-3.5" /> Export &amp; download MP4 (FFmpeg backend)
            </button>
          </div>

          {error && (
            <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-3 py-2 text-xs">
              {error}
            </div>
          )}
          {notice && (
            <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-3 py-2 text-xs">
              {notice}
            </div>
          )}

          {result && (
            <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-3 py-2.5 text-xs space-y-2">
              <p className="font-medium">
                Ready: {result.filename} ({result.resolution} · {result.durationSeconds}s)
              </p>
              <a
                href={result.downloadUrl}
                download={result.filename}
                className="inline-flex items-center gap-1.5 text-[var(--fn-accent)] font-medium underline"
              >
                <Download className="w-3.5 h-3.5" /> Download again
              </a>
            </div>
          )}
        </aside>
      </section>
    </div>
  );
}
