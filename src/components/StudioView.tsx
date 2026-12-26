import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Download,
  FolderOpen,
  GripVertical,
  Images,
  Music,
  Pause,
  Play,
  Trash2,
  Upload,
  Video,
} from 'lucide-react';
import { backendApi, mediaDownloadUrl } from '../api/backendClient';
import type { BackendHealth } from '../types/facenest';
import type { StoredBrowserRun } from '../utils/facenestDb';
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
  blob: Blob;
  name: string;
  previewUrl: string;
}

interface StudioViewProps {
  health: BackendHealth | null;
  activeBrowserRun: StoredBrowserRun | null;
}

export function StudioView({ health, activeBrowserRun }: StudioViewProps) {
  const [available, setAvailable] = useState<StudioPhoto[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [secondsPerImage, setSecondsPerImage] = useState(2.0);
  const [resolution, setResolution] = useState('720p');
  const [fadeSeconds, setFadeSeconds] = useState(0.4);
  const [musicFile, setMusicFile] = useState<File | null>(null);
  const [title, setTitle] = useState('FaceNest Reel');
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [dragIdx, setDragIdx] = useState<number | null>(null);

  // Live preview player state
  const [isPlayingPreview, setIsPlayingPreview] = useState(false);
  const [previewIdx, setPreviewIdx] = useState(0);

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
  const musicAudioRef = useRef<HTMLAudioElement | null>(null);
  const timerRef = useRef<number | null>(null);

  const acceleratorReady = Boolean(health?.ok && health?.ffmpeg_installed);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      if (musicAudioRef.current) {
        musicAudioRef.current.pause();
        URL.revokeObjectURL(musicAudioRef.current.src);
      }
      for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
      if (resultBlobUrlRef.current) URL.revokeObjectURL(resultBlobUrlRef.current);
    };
  }, []);

  const selectedPhotos = selectedIds
    .map((id) => available.find((p) => p.id === id))
    .filter((p): p is StudioPhoto => Boolean(p));

  // Keep preview player running smoothly
  useEffect(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (!isPlayingPreview || selectedPhotos.length === 0) {
      musicAudioRef.current?.pause();
      return;
    }

    if (musicFile) {
      if (!musicAudioRef.current) {
        musicAudioRef.current = new Audio(URL.createObjectURL(musicFile));
        musicAudioRef.current.loop = true;
      }
      void musicAudioRef.current.play().catch(() => {});
    }

    const ms = Math.max(400, Math.round(secondsPerImage * 1000));
    timerRef.current = window.setInterval(() => {
      setPreviewIdx((prev) => (prev + 1) % selectedPhotos.length);
    }, ms);

    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
  }, [isPlayingPreview, selectedPhotos.length, secondsPerImage, musicFile]);

  const stopPreview = () => {
    setIsPlayingPreview(false);
    if (musicAudioRef.current) {
      musicAudioRef.current.pause();
      musicAudioRef.current.currentTime = 0;
    }
  };

  const replacePhotos = (items: StudioPhoto[], label?: string) => {
    stopPreview();
    for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
    previewUrlsRef.current = items.map((i) => i.previewUrl);
    setAvailable(items);
    setSelectedIds(items.map((i) => i.id));
    setPreviewIdx(0);
    setNotice(label ?? `Loaded ${items.length} photo(s). Preview, reorder, or export below.`);
  };

  const ingestImages = (files: File[]) => {
    setError(null);
    setNotice(null);
    const images = files.filter(isImageFile);
    if (images.length === 0) {
      setError('No supported images found in your selection.');
      return;
    }
    const items: StudioPhoto[] = images.map((file, idx) => ({
      id: `${file.name}-${file.size}-${idx}`,
      blob: file,
      name: file.name,
      previewUrl: URL.createObjectURL(file),
    }));
    replacePhotos(items);
  };

  const loadFromActiveRun = () => {
    if (!activeBrowserRun || activeBrowserRun.items.length === 0) return;
    const items: StudioPhoto[] = activeBrowserRun.items.slice(0, 120).map((it) => ({
      id: it.id,
      blob: it.blob,
      name: it.name,
      previewUrl: URL.createObjectURL(it.blob),
    }));
    replacePhotos(items, `Loaded ${items.length} photo(s) from "${activeBrowserRun.name}".`);
  };

  const handleFolderPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
    if (files.length) ingestImages(files);
  };

  const handlePhotosPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
    if (files.length) ingestImages(files);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingOver(false);
    const files = Array.from(e.dataTransfer.files ?? []);
    const audio = files.find(isAudioFile);
    if (audio && !files.some(isImageFile)) {
      setMusicFile(audio);
      setNotice(`Selected audio: ${audio.name}`);
      return;
    }
    if (files.length) ingestImages(files);
  };

  const handleMusicPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!f) return;
    if (!isAudioFile(f)) {
      setError('Please pick a supported audio file (MP3, WAV, M4A, AAC, FLAC, OGG).');
      return;
    }
    if (musicAudioRef.current) {
      musicAudioRef.current.pause();
      URL.revokeObjectURL(musicAudioRef.current.src);
      musicAudioRef.current = null;
    }
    setError(null);
    setMusicFile(f);
    setNotice(`Selected audio: ${f.name}`);
  };

  const moveItem = (index: number, delta: -1 | 1) => {
    setSelectedIds((prev) => {
      const next = [...prev];
      const target = index + delta;
      if (target < 0 || target >= next.length) return prev;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  };

  const reorderDrop = (targetIdx: number) => {
    if (dragIdx === null || dragIdx === targetIdx) {
      setDragIdx(null);
      return;
    }
    setSelectedIds((prev) => {
      const next = [...prev];
      const [moved] = next.splice(dragIdx, 1);
      next.splice(targetIdx, 0, moved);
      return next;
    });
    setDragIdx(null);
  };

  const removeItem = (id: string) => {
    setSelectedIds((prev) => {
      const next = prev.filter((x) => x !== id);
      if (previewIdx >= next.length) setPreviewIdx(Math.max(0, next.length - 1));
      return next;
    });
  };

  const handleExportBrowserWebM = async () => {
    if (selectedPhotos.length === 0) {
      setError('Choose photos or a folder first.');
      return;
    }
    stopPreview();
    setError(null);
    setNotice(null);
    setBusy(true);
    setProgressPct(0);
    try {
      const out = await renderBrowserSlideshowWebM(
        selectedPhotos.map((p) => p.blob),
        {
          secondsPerImage,
          fadeSeconds,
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

  const handleExportBackendMp4 = async () => {
    if (selectedPhotos.length === 0 || !acceleratorReady) return;
    stopPreview();
    setError(null);
    setBusy(true);
    setProgressPct(10);
    try {
      const files = selectedPhotos.map((p) => new File([p.blob], p.name, { type: p.blob.type || 'image/jpeg' }));
      const uploaded = await backendApi.uploadFiles(files, 'slideshow_photos');
      const imagePaths = uploaded.files.map((f) => f.path);
      let serverMusicPath: string | undefined;
      if (musicFile) {
        const upAudio = await backendApi.uploadFiles([musicFile], 'slideshow_audio');
        serverMusicPath = upAudio.files[0]?.path;
      }
      const safeBase = sanitizeFilename(title || 'facenest_slideshow', 'facenest_slideshow');
      const res = await backendApi.makeVideo({
        image_paths: imagePaths,
        output_path: `${uploaded.upload_dir}/${safeBase}.mp4`,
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
      setNotice(`Exported ${safeBase}.mp4 and started download.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'MP4 export failed.');
    } finally {
      setBusy(false);
      setProgressPct(null);
    }
  };

  const estDuration = selectedPhotos.length * secondsPerImage;
  const activePreviewPhoto = selectedPhotos[previewIdx] ?? selectedPhotos[0] ?? null;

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
          Preview, reorder, then export &amp; download.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Pick or drag photos onto the studio, watch your slideshow with optional music in the live preview player, then download a WebM video right from your browser.
        </p>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          {/* Source picker / Drop zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingOver(true);
            }}
            onDragLeave={() => setIsDraggingOver(false)}
            onDrop={handleDrop}
            className={`fn-card p-6 space-y-4 fn-transition ${
              isDraggingOver ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]' : ''
            }`}
          >
            <div className="flex items-center justify-between">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                Source photos
              </p>
              <span className="text-[11px] text-[var(--fn-muted)] hidden sm:inline-flex items-center gap-1">
                <Upload className="w-3 h-3" /> Drag &amp; drop enabled
              </span>
            </div>
            <div className="flex flex-wrap gap-2.5">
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
              {activeBrowserRun && (
                <button
                  type="button"
                  onClick={loadFromActiveRun}
                  className="px-3.5 py-2.5 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                >
                  Use active run ({activeBrowserRun.items.length})
                </button>
              )}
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
                    onClick={() => {
                      stopPreview();
                      setSelectedIds([]);
                    }}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Live Preview Player */}
          {selectedPhotos.length > 0 && activePreviewPhoto && (
            <div className="fn-card p-5 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
                  Preview Player
                </span>
                <span className="tabular-nums text-[var(--fn-muted)]">
                  Slide {previewIdx + 1} / {selectedPhotos.length} · {((previewIdx + 1) * secondsPerImage).toFixed(1)}s / {estDuration.toFixed(1)}s
                </span>
              </div>
              <div className="aspect-video bg-[#0A0A0B] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                <img
                  key={activePreviewPhoto.id}
                  src={activePreviewPhoto.previewUrl}
                  alt={activePreviewPhoto.name}
                  className="max-h-full max-w-full object-contain fn-transition"
                />
              </div>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => (isPlayingPreview ? stopPreview() : setIsPlayingPreview(true))}
                  className="px-3.5 py-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer shrink-0"
                >
                  {isPlayingPreview ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {isPlayingPreview ? 'Pause' : 'Play preview'}
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, selectedPhotos.length - 1)}
                  value={previewIdx}
                  onChange={(e) => setPreviewIdx(Number(e.target.value))}
                  aria-label="Preview slide scrubber"
                  className="flex-1 fn-range"
                />
              </div>
            </div>
          )}

          {/* Drag-to-reorder shot list */}
          {selectedPhotos.length > 0 && (
            <div className="fn-card p-5 space-y-3">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                Shot order ({selectedPhotos.length}) · drag or use arrows
              </p>
              <div className="divide-y divide-[var(--fn-border)] max-h-[340px] overflow-y-auto">
                {selectedPhotos.map((photo, idx) => (
                  <div
                    key={photo.id}
                    draggable
                    onDragStart={() => setDragIdx(idx)}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={() => reorderDrop(idx)}
                    className={`flex items-center gap-2.5 py-2 px-1 cursor-grab ${
                      dragIdx === idx ? 'opacity-50' : ''
                    }`}
                  >
                    <GripVertical className="w-3.5 h-3.5 text-[var(--fn-muted)] shrink-0" />
                    <span className="text-xs text-[var(--fn-muted)] w-5 tabular-nums">{idx + 1}.</span>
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
                        aria-label={`Move ${photo.name} up`}
                      >
                        <ArrowUp className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => moveItem(idx, 1)}
                        disabled={idx === selectedPhotos.length - 1}
                        className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] disabled:opacity-30 cursor-pointer"
                        aria-label={`Move ${photo.name} down`}
                      >
                        <ArrowDown className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => removeItem(photo.id)}
                        className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                        aria-label={`Remove ${photo.name}`}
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
                onChange={(e) => setSecondsPerImage(Math.max(0.5, Number(e.target.value) || 2))}
                className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="studio-fade" className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5">
                Crossfade (sec)
              </label>
              <input
                id="studio-fade"
                type="number"
                min={0}
                max={3}
                step={0.1}
                value={fadeSeconds}
                onChange={(e) => setFadeSeconds(Math.max(0, Number(e.target.value) || 0))}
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
              <option value="vertical">Vertical (720 × 1280)</option>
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
                onClick={() => {
                  if (musicAudioRef.current) {
                    musicAudioRef.current.pause();
                    URL.revokeObjectURL(musicAudioRef.current.src);
                    musicAudioRef.current = null;
                  }
                  setMusicFile(null);
                }}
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
              {busy ? `Exporting${progressPct !== null ? ` (${progressPct}%)` : '...'}` : 'Export & download video (WebM)'}
            </button>
            {selectedPhotos.length === 0 && (
              <p className="text-[11px] text-[var(--fn-muted)]">Add at least one photo to enable export.</p>
            )}
            {acceleratorReady && (
              <button
                type="button"
                disabled={busy || selectedPhotos.length === 0}
                onClick={handleExportBackendMp4}
                className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Export MP4 (local accelerator)
              </button>
            )}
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
              <video src={result.downloadUrl} controls playsInline className="w-full max-h-40 bg-black" />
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
