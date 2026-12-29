import { useEffect, useRef, useState, type ChangeEvent, type ClipboardEvent, type DragEvent } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ClipboardPaste,
  Download,
  FileArchive,
  Film,
  FolderOpen,
  GripVertical,
  Images,
  Music,
  Pause,
  Play,
  Search,
  Square,
  Trash2,
  Upload,
  Video,
  Volume2,
  X,
} from 'lucide-react';
import {
  buildUnsupportedPasteNote,
  extractFilesFromClipboardEvent,
  markPasteZoneActive,
  readFilesFromClipboardButton,
  registerPasteZone,
} from '../utils/clipboardUpload';
import { backendApi, mediaDownloadUrl } from '../api/backendClient';
import {
  ROYALTY_FREE_TRACKS,
  TRACK_CATEGORIES,
  filterRoyaltyFreeTracks,
  loadRoyaltyFreeTrackAsFile,
  type RoyaltyFreeTrack,
  type TrackCategory,
} from '../data/royaltyFreeTracks';
import { publicAssetUrl } from '../utils/assetUrl';
import { expandZipFiles, formatZipExpandSummary } from '../utils/zipWorkerClient';
import type { BackendHealth } from '../types/facenest';
import {
  getDraftRecord,
  listCustomAudioTracks,
  makeThumbnailDataUrl,
  saveDraftRecord,
  saveMediaHistoryEntry,
  type CustomAudioTrackRecord,
  type MediaHistoryRecord,
  type StoredBrowserRun,
  type StudioDraftRecord,
} from '../utils/facenestDb';
import {
  CUSTOM_AUDIO_CHANGED_EVENT,
  MAX_CUSTOM_AUDIO_TRACKS,
  SELECTED_CUSTOM_AUDIO_KEY,
  formatAudioCountLabel,
} from '../utils/customAudioLibrary';
import { ProgressPanel } from './ProgressPanel';
import {
  formatBytes,
  isAudioFile,
  isImageFile,
  isVideoFile,
  renderBrowserSlideshowWebM,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
} from '../utils/browserMedia';
import { renderBrowserSlideshowMp4Ffmpeg } from '../utils/ffmpegWasmExtractor';
import { renderBrowserSlideshowMp4WebCodecs } from '../utils/webCodecsSlideshowEncoder';
import { extractAudioFromVideoFile } from '../utils/webCodecsExtractor';

interface StudioPhoto {
  id: string;
  blob: Blob;
  name: string;
  previewUrl: string;
}

interface StudioViewProps {
  health: BackendHealth | null;
  activeBrowserRun: StoredBrowserRun | null;
  reopenExport?: MediaHistoryRecord | null;
  onReopenConsumed?: () => void;
  onExportSavedToHistory?: () => void;
}

export function StudioView({
  health,
  activeBrowserRun,
  reopenExport,
  onReopenConsumed,
  onExportSavedToHistory,
}: StudioViewProps) {
  const [available, setAvailable] = useState<StudioPhoto[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [secondsPerImage, setSecondsPerImage] = useState(2.0);
  const [resolution, setResolution] = useState('720p');
  const [fadeSeconds, setFadeSeconds] = useState(0.4);
  const [title, setTitle] = useState('FaceNest Reel');
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [dragIdx, setDragIdx] = useState<number | null>(null);

  // Audio state: built-in royalty-free track, own file, or extracted from video
  const [musicFile, setMusicFile] = useState<File | null>(null);
  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(null);
  const [audioSourceLabel, setAudioSourceLabel] = useState<string | null>(null);
  const [audioDuration, setAudioDuration] = useState(0);
  const [musicStartSec, setMusicStartSec] = useState(0);
  const [musicEndSec, setMusicEndSec] = useState<number>(20);
  const [musicVolume, setMusicVolume] = useState(0.8);
  const [loadingAudio, setLoadingAudio] = useState(false);
  const [previewingAudio, setPreviewingAudio] = useState(false);
  const [trackSearch, setTrackSearch] = useState('');
  const [trackCategory, setTrackCategory] = useState<'All' | TrackCategory>('All');
  const [previewingTrackId, setPreviewingTrackId] = useState<string | null>(null);
  const [customTracks, setCustomTracks] = useState<CustomAudioTrackRecord[]>([]);
  const catalogPreviewRef = useRef<HTMLAudioElement | null>(null);
  const catalogPreviewUrlRef = useRef<string | null>(null);
  const appliedCustomIdRef = useRef<string | null>(null);

  // Live slideshow preview player state
  const [isPlayingPreview, setIsPlayingPreview] = useState(false);
  const [previewIdx, setPreviewIdx] = useState(0);

  // Export progress & Pause/Resume/Cancel state
  const [busy, setBusy] = useState(false);
  const [paused, setPaused] = useState(false);
  const [exportProgress, setExportProgress] = useState<{
    pct: number;
    done: number;
    total: number;
    etaSec: number | null;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [exportLabel, setExportLabel] = useState('Exporting seekable MP4');
  const [result, setResult] = useState<{
    kind: 'browser-mp4' | 'browser-webm' | 'backend-mp4';
    filename: string;
    durationSeconds: number;
    resolution: string;
    sizeBytes: number;
    downloadUrl: string;
  } | null>(null);
  const draftLoadedRef = useRef(false);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const musicInputRef = useRef<HTMLInputElement | null>(null);
  const videoAudioInputRef = useRef<HTMLInputElement | null>(null);
  const previewUrlsRef = useRef<string[]>([]);
  const resultBlobUrlRef = useRef<string | null>(null);
  const musicUrlRef = useRef<string | null>(null);
  const musicAudioRef = useRef<HTMLAudioElement | null>(null);
  const audioPreviewTimerRef = useRef<number | null>(null);
  const timerRef = useRef<number | null>(null);
  const cancelExportRef = useRef(false);
  const pausedRef = useRef(false);
  const pauseResolversRef = useRef<Array<() => void>>([]);

  const acceleratorReady = Boolean(health?.ok && health?.ffmpeg_installed);

  const setPausedState = (next: boolean) => {
    pausedRef.current = next;
    setPaused(next);
    if (!next) {
      for (const r of pauseResolversRef.current.splice(0)) r();
    }
  };

  const waitIfPaused = async () => {
    if (!pausedRef.current) return;
    await new Promise<void>((resolve) => {
      pauseResolversRef.current.push(resolve);
    });
  };

  const clearMusicAudioElement = () => {
    if (audioPreviewTimerRef.current !== null) {
      window.clearInterval(audioPreviewTimerRef.current);
      audioPreviewTimerRef.current = null;
    }
    if (musicAudioRef.current) {
      musicAudioRef.current.pause();
      musicAudioRef.current.src = '';
      musicAudioRef.current = null;
    }
    if (musicUrlRef.current) {
      URL.revokeObjectURL(musicUrlRef.current);
      musicUrlRef.current = null;
    }
    setPreviewingAudio(false);
  };

  useEffect(() => {
    return () => {
      cancelExportRef.current = true;
      pausedRef.current = false;
      for (const r of pauseResolversRef.current.splice(0)) r();
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      if (catalogPreviewRef.current) {
        catalogPreviewRef.current.pause();
        catalogPreviewRef.current.src = '';
        catalogPreviewRef.current = null;
      }
      clearMusicAudioElement();
      for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
      if (resultBlobUrlRef.current) URL.revokeObjectURL(resultBlobUrlRef.current);
    };
  }, []);

  useEffect(() => {
    if (!busy) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [busy]);

  // Restore saved Studio draft after page refresh (no data loss)
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const draft = await getDraftRecord<StudioDraftRecord>('studio_draft');
        if (!active || !draft) return;
        setTitle(draft.title || 'FaceNest Reel');
        setSecondsPerImage(Math.max(0.5, draft.secondsPerImage || 2));
        setFadeSeconds(Math.max(0, draft.fadeSeconds ?? 0.4));
        setResolution(draft.resolution || '720p');
        setMusicVolume(Math.max(0, Math.min(1, draft.musicVolume ?? 0.8)));
        setMusicStartSec(Math.max(0, draft.musicStartSec ?? 0));
        setMusicEndSec(Math.max(0, draft.musicEndSec ?? 20));
        setAudioDuration(Math.max(0, draft.audioDuration ?? 0));
        setSelectedTrackId(draft.selectedTrackId ?? null);
        setAudioSourceLabel(draft.audioSourceLabel ?? null);

        if (draft.musicBlob) {
          const restoredAudio = new File(
            [draft.musicBlob],
            draft.musicName || 'saved_audio.mp3',
            { type: draft.musicMime || draft.musicBlob.type || 'audio/mpeg' }
          );
          setMusicFile(restoredAudio);
          if (musicUrlRef.current) URL.revokeObjectURL(musicUrlRef.current);
          musicUrlRef.current = URL.createObjectURL(restoredAudio);
        }

        if (draft.photos && draft.photos.length > 0) {
          for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
          const restoredPhotos: StudioPhoto[] = draft.photos.map((p) => ({
            id: p.id,
            name: p.name,
            blob: p.blob,
            previewUrl: URL.createObjectURL(p.blob),
          }));
          previewUrlsRef.current = restoredPhotos.map((p) => p.previewUrl);
          setAvailable(restoredPhotos);
          const validIds = new Set(restoredPhotos.map((p) => p.id));
          const orderedIds = (draft.selectedIds || []).filter((id) => validIds.has(id));
          setSelectedIds(orderedIds.length > 0 ? orderedIds : restoredPhotos.map((p) => p.id));
          setNotice(`Restored Studio draft (${restoredPhotos.length} photo${restoredPhotos.length === 1 ? '' : 's'}).`);
        }
      } catch {
        // ignore IndexedDB restore error
      } finally {
        if (active) draftLoadedRef.current = true;
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  // Load saved custom audio library and stay synced with Extras selections
  useEffect(() => {
    let active = true;
    const syncCustomAudio = async (forceApplySelected = false) => {
      try {
        const list = await listCustomAudioTracks();
        if (!active) return;
        setCustomTracks(list);
        let selId: string | null = null;
        try {
          selId = window.localStorage.getItem(SELECTED_CUSTOM_AUDIO_KEY);
        } catch {
          selId = null;
        }
        if (selId) {
          const match = list.find((t) => t.id === selId);
          if (match && (forceApplySelected || appliedCustomIdRef.current !== match.id)) {
            appliedCustomIdRef.current = match.id;
            const file = new File([match.blob], match.name, {
              type: match.mimeType || match.blob.type || 'audio/mpeg',
            });
            await applyMusicFile(file, `${match.name} (Saved)`, `custom:${match.id}`);
          }
        }
      } catch {
        // ignore IndexedDB read errors
      }
    };
    void syncCustomAudio(false);
    const onCustomChanged = () => {
      void syncCustomAudio(true);
    };
    window.addEventListener(CUSTOM_AUDIO_CHANGED_EVENT, onCustomChanged);
    window.addEventListener('storage', onCustomChanged);
    return () => {
      active = false;
      window.removeEventListener(CUSTOM_AUDIO_CHANGED_EVENT, onCustomChanged);
      window.removeEventListener('storage', onCustomChanged);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Persist Studio draft (debounced) so refreshing keeps photos, audio, order, and settings
  useEffect(() => {
    if (!draftLoadedRef.current) return;
    const t = window.setTimeout(() => {
      const totalPhotoBytes = available.reduce((acc, p) => acc + (p.blob?.size ?? 0), 0);
      const savePhotos = totalPhotoBytes <= 40 * 1024 * 1024;
      const saveMusic = Boolean(musicFile && musicFile.size <= 20 * 1024 * 1024);
      const payload: StudioDraftRecord = {
        id: 'studio_draft',
        updatedAt: Date.now(),
        title,
        secondsPerImage,
        fadeSeconds,
        resolution,
        selectedTrackId,
        audioSourceLabel,
        audioDuration,
        musicStartSec,
        musicEndSec,
        musicVolume,
        musicName: saveMusic && musicFile ? musicFile.name : null,
        musicMime: saveMusic && musicFile ? musicFile.type : null,
        musicBlob: saveMusic && musicFile ? musicFile : null,
        selectedIds: savePhotos ? selectedIds : [],
        photos: savePhotos
          ? available.map((p) => ({
              id: p.id,
              name: p.name,
              mime: p.blob.type || 'image/jpeg',
              blob: p.blob,
            }))
          : [],
      };
      void saveDraftRecord(payload).catch(() => {});
    }, 350);
    return () => window.clearTimeout(t);
  }, [
    available,
    selectedIds,
    title,
    secondsPerImage,
    fadeSeconds,
    resolution,
    selectedTrackId,
    audioSourceLabel,
    audioDuration,
    musicStartSec,
    musicEndSec,
    musicVolume,
    musicFile,
  ]);

  // Reopen a saved Studio export when tapped in History
  useEffect(() => {
    if (!reopenExport) return;
    if (!reopenExport.blob) {
      setError('This saved Studio export no longer contains its video file.');
      onReopenConsumed?.();
      return;
    }
    if (resultBlobUrlRef.current) URL.revokeObjectURL(resultBlobUrlRef.current);
    const blobUrl = URL.createObjectURL(reopenExport.blob);
    resultBlobUrlRef.current = blobUrl;
    const ext = reopenExport.mimeType?.includes('mp4') ? 'mp4' : 'webm';
    const filename = reopenExport.title.toLowerCase().endsWith(`.${ext}`)
      ? reopenExport.title
      : `${sanitizeFilename(reopenExport.title, 'facenest_reel')}.${ext}`;
    setResult({
      kind: 'browser-webm',
      filename,
      durationSeconds: reopenExport.durationSeconds,
      resolution: reopenExport.resolution,
      sizeBytes: reopenExport.sizeBytes || reopenExport.blob.size,
      downloadUrl: blobUrl,
    });
    setTitle(reopenExport.title.replace(/\.(webm|mp4)$/i, ''));
    setNotice(`Reopened saved Studio export "${filename}" from History.`);
    setError(null);
    onReopenConsumed?.();
  }, [reopenExport, onReopenConsumed]);

  // Keep volume updated live on any playing audio element
  useEffect(() => {
    if (musicAudioRef.current) {
      musicAudioRef.current.volume = Math.max(0, Math.min(1, musicVolume));
    }
  }, [musicVolume]);

  const applyMusicFile = async (
    file: File,
    label: string,
    trackId: string | null = null
  ) => {
    clearMusicAudioElement();
    const url = URL.createObjectURL(file);
    musicUrlRef.current = url;
    const probe = new Audio();
    probe.preload = 'metadata';
    probe.src = url;
    const dur = await new Promise<number>((resolve) => {
      probe.onloadedmetadata = () =>
        resolve(Number.isFinite(probe.duration) ? probe.duration : 0);
      probe.onerror = () => resolve(0);
    });
    setMusicFile(file);
    setSelectedTrackId(trackId);
    setAudioSourceLabel(label);
    const cleanDur = dur > 0 ? Number(dur.toFixed(1)) : 20;
    setAudioDuration(cleanDur);
    setMusicStartSec(0);
    setMusicEndSec(cleanDur);
  };

  const stopAudioPreview = () => {
    if (audioPreviewTimerRef.current !== null) {
      window.clearInterval(audioPreviewTimerRef.current);
      audioPreviewTimerRef.current = null;
    }
    if (musicAudioRef.current) {
      musicAudioRef.current.pause();
    }
    setPreviewingAudio(false);
  };

  const ensureAudioElement = () => {
    if (!musicFile) return null;
    if (!musicUrlRef.current) {
      musicUrlRef.current = URL.createObjectURL(musicFile);
    }
    if (!musicAudioRef.current) {
      const a = new Audio(musicUrlRef.current);
      a.volume = Math.max(0, Math.min(1, musicVolume));
      musicAudioRef.current = a;
    }
    return musicAudioRef.current;
  };

  const startTrimmedAudioLoop = (el: HTMLAudioElement) => {
    const start = Math.max(0, musicStartSec);
    const end = musicEndSec > start ? musicEndSec : audioDuration || el.duration || 0;
    el.volume = Math.max(0, Math.min(1, musicVolume));
    el.currentTime = start;
    void el.play().catch(() => {});
    if (audioPreviewTimerRef.current !== null) {
      window.clearInterval(audioPreviewTimerRef.current);
    }
    audioPreviewTimerRef.current = window.setInterval(() => {
      const limit = end > start ? end : el.duration;
      if (Number.isFinite(limit) && limit > start && el.currentTime >= limit) {
        el.currentTime = start;
      }
    }, 150);
  };

  const toggleAudioPreview = () => {
    if (previewingAudio) {
      stopAudioPreview();
      return;
    }
    const el = ensureAudioElement();
    if (!el) return;
    startTrimmedAudioLoop(el);
    setPreviewingAudio(true);
  };

  const selectedPhotos = selectedIds
    .map((id) => available.find((p) => p.id === id))
    .filter((p): p is StudioPhoto => Boolean(p));

  // Keep live slideshow preview player running smoothly with trimmed audio & volume
  useEffect(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (!isPlayingPreview || selectedPhotos.length === 0) {
      if (!previewingAudio) musicAudioRef.current?.pause();
      return;
    }

    if (musicFile && musicVolume > 0) {
      const el = ensureAudioElement();
      if (el) startTrimmedAudioLoop(el);
    }

    const ms = Math.max(400, Math.round(secondsPerImage * 1000));
    timerRef.current = window.setInterval(() => {
      setPreviewIdx((prev) => (prev + 1) % selectedPhotos.length);
    }, ms);

    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isPlayingPreview, selectedPhotos.length, secondsPerImage, musicFile, musicStartSec, musicEndSec]);

  const stopPreview = () => {
    setIsPlayingPreview(false);
    stopAudioPreview();
    if (musicAudioRef.current) {
      musicAudioRef.current.pause();
      musicAudioRef.current.currentTime = Math.max(0, musicStartSec);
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

  const ingestImages = async (files: File[]) => {
    setError(null);
    setNotice(null);
    let working = files;
    let zipSummary: string | null = null;
    if (files.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
      setNotice('Opening ZIP safely on your device...');
      try {
        const expanded = await expandZipFiles(files, ['images', 'audio'], (p) => {
          setNotice(`Unpacking ${p.zipName} (${p.done}/${Math.max(1, p.total)}): ${p.currentName}`);
        });
        working = expanded.files;
        zipSummary = formatZipExpandSummary(expanded);
        const zipAudio = working.find(isAudioFile);
        if (zipAudio) {
          void applyMusicFile(zipAudio, zipAudio.name, null);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not open ZIP file.');
        return;
      }
    }
    const images = working.filter(isImageFile);
    if (images.length === 0) {
      setError(`${zipSummary ? `${zipSummary} ` : ''}No supported images found in your selection.`);
      return;
    }
    const items: StudioPhoto[] = images.map((file, idx) => ({
      id: `${file.name}-${file.size}-${idx}`,
      blob: file,
      name: file.name,
      previewUrl: URL.createObjectURL(file),
    }));
    replacePhotos(items, zipSummary ? `Loaded ${items.length} photo(s). ${zipSummary}` : undefined);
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
    if (files.length) void ingestImages(files);
  };

  const handlePhotosPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
    if (files.length) void ingestImages(files);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingOver(false);
    const files = Array.from(e.dataTransfer.files ?? []);
    const audio = files.find(isAudioFile);
    if (audio && !files.some(isImageFile) && !files.some((f) => f.name.toLowerCase().endsWith('.zip'))) {
      void applyMusicFile(audio, audio.name, null);
      setNotice(`Selected audio: ${audio.name}`);
      return;
    }
    if (files.length) void ingestImages(files);
  };

  const handlePasteFiles = (pasted: File[]) => {
    if (pasted.length === 0) return;
    const isZip = (f: File) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip' || f.type === 'application/x-zip-compressed';
    const mediaOrZip = pasted.filter((f) => isImageFile(f) || isZip(f));
    const audioFiles = pasted.filter(isAudioFile);
    if (mediaOrZip.length > 0) {
      void ingestImages(mediaOrZip);
      if (audioFiles.length > 0) {
        void applyMusicFile(audioFiles[0], audioFiles[0].name, null);
      }
      setNotice(
        `Pasted ${mediaOrZip.length} photo/ZIP file(s)${audioFiles.length > 0 ? ` and audio "${audioFiles[0].name}"` : ''} into Studio.`
      );
      return;
    }
    if (audioFiles.length > 0) {
      void applyMusicFile(audioFiles[0], audioFiles[0].name, null);
      setNotice(`Pasted audio: ${audioFiles[0].name}`);
      return;
    }
    const video = pasted.find(isVideoFile);
    if (video) {
      void handleExtractAudioFromVideoFile(video);
      return;
    }
    setNotice(buildUnsupportedPasteNote(['images', 'zips', 'audio', 'videos']));
  };

  const handlePaste = (e: ClipboardEvent<HTMLDivElement>) => {
    const pasted = extractFilesFromClipboardEvent(e, 'pasted_studio');
    if (pasted.length === 0) return;
    e.preventDefault();
    handlePasteFiles(pasted);
  };

  const handlePasteButton = async () => {
    const res = await readFilesFromClipboardButton(['images', 'zips', 'audio'], 'pasted_studio', {
      onFallbackPick: () => photosInputRef.current?.click(),
    });
    if (res.files.length > 0) {
      handlePasteFiles(res.files);
      if (res.notice) setNotice(res.notice);
    } else if (res.notice) {
      setNotice(res.notice);
    }
  };

  const handleExtractAudioFromVideoFile = async (videoFile: File) => {
    if (!isVideoFile(videoFile)) {
      setError('Please choose a video file (MP4, WebM, MOV) containing audio.');
      return;
    }
    setError(null);
    setLoadingAudio(true);
    try {
      const wavFile = await extractAudioFromVideoFile(videoFile);
      await applyMusicFile(wavFile, `From video: ${videoFile.name}`, null);
      setNotice(`Extracted audio from "${videoFile.name}" (${formatBytes(wavFile.size)}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not extract audio from video.');
    } finally {
      setLoadingAudio(false);
    }
  };

  const pastePhotosRef = useRef(handlePasteFiles);
  pastePhotosRef.current = handlePasteFiles;
  const pasteMusicRef = useRef((files: File[]) => {
    const audio = files.find(isAudioFile);
    if (audio) {
      void applyMusicFile(audio, audio.name, null);
      setNotice(`Pasted audio: ${audio.name}`);
      return;
    }
    const video = files.find(isVideoFile);
    if (video) {
      void handleExtractAudioFromVideoFile(video);
      return;
    }
    pastePhotosRef.current(files);
  });
  pasteMusicRef.current = (files: File[]) => {
    const audio = files.find(isAudioFile);
    if (audio) {
      void applyMusicFile(audio, audio.name, null);
      setNotice(`Pasted audio: ${audio.name}`);
      return;
    }
    const video = files.find(isVideoFile);
    if (video) {
      void handleExtractAudioFromVideoFile(video);
      return;
    }
    pastePhotosRef.current(files);
  };
  useEffect(() => {
    const offPhotos = registerPasteZone('studio', 'photos', (files) => pastePhotosRef.current(files), true);
    const offMusic = registerPasteZone('studio', 'music', (files) => pasteMusicRef.current(files), false);
    return () => {
      offPhotos();
      offMusic();
    };
  }, []);

  const handleMusicPicked = async (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!f) return;
    if (!isAudioFile(f)) {
      setError('Please pick a supported audio file (MP3, WAV, M4A, AAC, FLAC, OGG).');
      return;
    }
    setError(null);
    await applyMusicFile(f, f.name, null);
    setNotice(`Selected your audio: ${f.name}`);
  };

  const stopCatalogPreview = () => {
    if (catalogPreviewRef.current) {
      catalogPreviewRef.current.pause();
      catalogPreviewRef.current.src = '';
      catalogPreviewRef.current = null;
    }
    if (catalogPreviewUrlRef.current) {
      URL.revokeObjectURL(catalogPreviewUrlRef.current);
      catalogPreviewUrlRef.current = null;
    }
    setPreviewingTrackId(null);
  };

  const toggleCatalogPreview = (track: RoyaltyFreeTrack) => {
    if (previewingTrackId === track.id) {
      stopCatalogPreview();
      return;
    }
    stopAudioPreview();
    stopCatalogPreview();
    const audio = new Audio(publicAssetUrl(track.assetPath));
    audio.volume = Math.max(0.2, Math.min(1, musicVolume));
    audio.onended = () => setPreviewingTrackId(null);
    audio.onerror = () => {
      setPreviewingTrackId(null);
      setError(`Could not preview "${track.title}".`);
    };
    catalogPreviewRef.current = audio;
    setPreviewingTrackId(track.id);
    void audio.play().catch(() => {
      setPreviewingTrackId(null);
    });
  };

  const toggleCustomTrackPreview = (track: CustomAudioTrackRecord) => {
    const previewKey = `custom:${track.id}`;
    if (previewingTrackId === previewKey) {
      stopCatalogPreview();
      return;
    }
    stopAudioPreview();
    stopCatalogPreview();
    const url = URL.createObjectURL(track.blob);
    catalogPreviewUrlRef.current = url;
    const audio = new Audio(url);
    audio.volume = Math.max(0.2, Math.min(1, musicVolume));
    audio.onended = () => stopCatalogPreview();
    audio.onerror = () => {
      stopCatalogPreview();
      setError(`Could not preview "${track.name}".`);
    };
    catalogPreviewRef.current = audio;
    setPreviewingTrackId(previewKey);
    void audio.play().catch(() => {
      stopCatalogPreview();
    });
  };

  const handleSelectCustomTrack = async (track: CustomAudioTrackRecord) => {
    stopCatalogPreview();
    setError(null);
    const file = new File([track.blob], track.name, {
      type: track.mimeType || track.blob.type || 'audio/mpeg',
    });
    appliedCustomIdRef.current = track.id;
    try {
      window.localStorage.setItem(SELECTED_CUSTOM_AUDIO_KEY, track.id);
      window.dispatchEvent(new Event(CUSTOM_AUDIO_CHANGED_EVENT));
    } catch {
      // ignore storage errors
    }
    await applyMusicFile(file, `${track.name} (Saved)`, `custom:${track.id}`);
    setNotice(`Selected saved audio "${track.name}". Trim, adjust volume, or preview below.`);
  };

  const handleSelectBuiltInTrack = async (track: RoyaltyFreeTrack) => {
    stopCatalogPreview();
    setError(null);
    setLoadingAudio(true);
    try {
      appliedCustomIdRef.current = null;
      try {
        window.localStorage.removeItem(SELECTED_CUSTOM_AUDIO_KEY);
      } catch {
        // ignore
      }
      const file = await loadRoyaltyFreeTrackAsFile(track);
      await applyMusicFile(file, `${track.title} (CC0)`, track.id);
      setNotice(`Loaded built-in track "${track.title}". Trim, adjust volume, or preview below.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load built-in track.');
    } finally {
      setLoadingAudio(false);
    }
  };

  const handleExtractAudioFromVideo = async (e: ChangeEvent<HTMLInputElement>) => {
    const videoFile = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!videoFile) return;
    await handleExtractAudioFromVideoFile(videoFile);
  };

  const removeMusic = () => {
    clearMusicAudioElement();
    if (selectedTrackId?.startsWith('custom:')) {
      appliedCustomIdRef.current = null;
      try {
        window.localStorage.removeItem(SELECTED_CUSTOM_AUDIO_KEY);
        window.dispatchEvent(new Event(CUSTOM_AUDIO_CHANGED_EVENT));
      } catch {
        // ignore
      }
    }
    setMusicFile(null);
    setSelectedTrackId(null);
    setAudioSourceLabel(null);
    setAudioDuration(0);
    setMusicStartSec(0);
    setMusicEndSec(0);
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

  const handleExportBrowserVideo = async () => {
    if (selectedPhotos.length === 0) {
      setError('Choose photos or a folder first.');
      return;
    }
    stopPreview();
    setError(null);
    setNotice(null);
    setBusy(true);
    setPausedState(false);
    cancelExportRef.current = false;
    setExportLabel('Exporting hardware MP4 (WebCodecs)');
    setExportProgress({ pct: 0, done: 0, total: selectedPhotos.length, etaSec: null });

    try {
      const renderStart = performance.now();
      let out: { blob: Blob; durationSeconds: number; mimeType: string; cancelled?: boolean };
      let encoderLabel = 'Hardware MP4 (WebCodecs)';
      let renderSeconds = 0;
      let usedFallbackNotice: string | null = null;

      try {
        const hwOut = await renderBrowserSlideshowMp4WebCodecs(
          selectedPhotos.map((p) => p.blob),
          {
            secondsPerImage,
            fadeSeconds,
            resolution,
            musicFile,
            musicVolume,
            musicStartSec,
            musicEndSec: musicFile && musicEndSec > musicStartSec ? musicEndSec : null,
            waitIfPaused,
            shouldCancel: () => cancelExportRef.current,
            onProgress: (pct, done, total, etaSeconds) =>
              setExportProgress({
                pct,
                done: done ?? 0,
                total: total ?? selectedPhotos.length,
                etaSec: etaSeconds ?? null,
              }),
          }
        );
        out = hwOut;
        renderSeconds = hwOut.renderSeconds;
      } catch (hwErr) {
        if (cancelExportRef.current) {
          setNotice('Export cancelled.');
          return;
        }
        const hwReason = hwErr instanceof Error ? hwErr.message : String(hwErr);
        setExportLabel('Exporting seekable MP4 (FFmpeg backup)');
        setExportProgress({ pct: 0, done: 0, total: selectedPhotos.length, etaSec: null });
        try {
          encoderLabel = 'FFmpeg MP4';
          out = await renderBrowserSlideshowMp4Ffmpeg(
            selectedPhotos.map((p) => p.blob),
            {
              secondsPerImage,
              fadeSeconds,
              resolution,
              musicFile,
              musicVolume,
              musicStartSec,
              musicEndSec: musicFile && musicEndSec > musicStartSec ? musicEndSec : null,
              waitIfPaused,
              shouldCancel: () => cancelExportRef.current,
              onProgress: (pct, done, total, etaSeconds) =>
                setExportProgress({
                  pct,
                  done: done ?? 0,
                  total: total ?? selectedPhotos.length,
                  etaSec: etaSeconds ?? null,
                }),
            }
          );
          renderSeconds = Number(((performance.now() - renderStart) / 1000).toFixed(1));
          usedFallbackNotice = `Hardware encoder unavailable (${hwReason}); rendered with FFmpeg MP4.`;
        } catch (mp4Err) {
          if (cancelExportRef.current) {
            setNotice('Export cancelled.');
            return;
          }
          const reason = mp4Err instanceof Error ? mp4Err.message : String(mp4Err);
          encoderLabel = 'Browser WebM';
          usedFallbackNotice = `MP4 encoders unavailable (${reason}). Switched to real-time browser recording.`;
          setExportLabel('Exporting video (WebM fallback)');
          setExportProgress({ pct: 0, done: 0, total: selectedPhotos.length, etaSec: null });
          out = await renderBrowserSlideshowWebM(
            selectedPhotos.map((p) => p.blob),
            {
              secondsPerImage,
              fadeSeconds,
              resolution,
              musicFile,
              musicVolume,
              musicStartSec,
              musicEndSec: musicFile && musicEndSec > musicStartSec ? musicEndSec : null,
              waitIfPaused,
              shouldCancel: () => cancelExportRef.current,
              onProgress: (pct, done, total, etaSeconds) =>
                setExportProgress({
                  pct,
                  done: done ?? 0,
                  total: total ?? selectedPhotos.length,
                  etaSec: etaSeconds ?? null,
                }),
            }
          );
          renderSeconds = Number(((performance.now() - renderStart) / 1000).toFixed(1));
        }
      }

      if (out.cancelled) {
        setNotice('Export cancelled.');
        return;
      }

      if (resultBlobUrlRef.current) URL.revokeObjectURL(resultBlobUrlRef.current);
      const blobUrl = URL.createObjectURL(out.blob);
      resultBlobUrlRef.current = blobUrl;
      const safeBase = sanitizeFilename(title || 'facenest_slideshow', 'facenest_slideshow');
      const isMp4 = out.mimeType?.includes('mp4');
      const ext = isMp4 ? 'mp4' : 'webm';
      const filename = `${safeBase}.${ext}`;
      setResult({
        kind: isMp4 ? 'browser-mp4' : 'browser-webm',
        filename,
        durationSeconds: out.durationSeconds,
        resolution,
        sizeBytes: out.blob.size,
        downloadUrl: blobUrl,
      });

      // Save Studio export into IndexedDB History so user can reopen & replay after reload
      let thumb = '';
      try {
        thumb = await makeThumbnailDataUrl(selectedPhotos[0].blob, 160);
      } catch {
        // ignore
      }
      await saveMediaHistoryEntry({
        id: `studio_${Date.now().toString(36)}`,
        kind: 'studio-export',
        title: filename,
        createdAt: Date.now(),
        sizeBytes: out.blob.size,
        durationSeconds: out.durationSeconds,
        resolution,
        mimeType: out.mimeType || (isMp4 ? 'video/mp4' : 'video/webm'),
        blob: out.blob,
        thumbnail: thumb,
      });
      onExportSavedToHistory?.();

      triggerBlobDownload(out.blob, filename);
      setNotice(
        usedFallbackNotice
          ? `${usedFallbackNotice} Exported ${filename} (${out.durationSeconds}s video · rendered in ${renderSeconds}s via ${encoderLabel}) and saved to History.`
          : `Exported seekable ${filename}${musicFile ? ' with sound' : ''} (${out.durationSeconds}s video · rendered in ${renderSeconds}s via ${encoderLabel}), saved to History, and started download.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Browser video export failed.');
    } finally {
      setBusy(false);
      setPausedState(false);
      setExportProgress(null);
    }
  };

  const handleExportBackendMp4 = async () => {
    if (selectedPhotos.length === 0 || !acceleratorReady) return;
    stopPreview();
    setError(null);
    setBusy(true);
    setExportProgress({ pct: 10, done: 0, total: selectedPhotos.length, etaSec: null });
    try {
      const files = selectedPhotos.map(
        (p) => new File([p.blob], p.name, { type: p.blob.type || 'image/jpeg' })
      );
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
      setExportProgress(null);
    }
  };

  const estDuration = selectedPhotos.length * secondsPerImage;
  const activePreviewPhoto = selectedPhotos[previewIdx] ?? selectedPhotos[0] ?? null;
  const selectedTrack = ROYALTY_FREE_TRACKS.find((t) => t.id === selectedTrackId) ?? null;
  const filteredTracks = filterRoyaltyFreeTracks(trackSearch, trackCategory);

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
        accept="image/*,.jfif,.jpe,.zip,application/zip"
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
        onChange={(e) => void handleMusicPicked(e)}
      />
      <input
        ref={videoAudioInputRef}
        type="file"
        accept="video/*"
        className="sr-only"
        aria-label="Extract audio from video input"
        onChange={(e) => void handleExtractAudioFromVideo(e)}
      />

      <section className="pb-7 border-b border-[var(--fn-border)] max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
          Make Video
        </p>
        <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
          Preview, reorder, add audio, then export.
        </h1>
        <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
          Pick or drag photos onto the studio, search {ROYALTY_FREE_TRACKS.length} built-in CC0 soundtracks (or add your own audio / extract from a video), then export a seekable MP4 with sound for phones and PCs. Saved drafts and exports reopen right here.
        </p>
      </section>

      {/* Reopened / Freshly Exported Video Card — pinned at TOP so History reopen is immediately visible */}
      {result && (
        <section className="fn-card p-5 border border-[var(--fn-border)] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[#2E7D4F] font-medium">
                Ready to play &amp; download
              </p>
              <h2 className="fn-serif text-2xl font-medium break-all">{result.filename}</h2>
              <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                {result.resolution} · {result.durationSeconds}s · {formatBytes(result.sizeBytes)}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setResult(null)}
              aria-label="Close video preview"
              className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <video
            src={result.downloadUrl}
            controls
            playsInline
            className="w-full max-h-[380px] bg-black"
          />
          <div className="flex flex-wrap items-center gap-3">
            <a
              href={result.downloadUrl}
              download={result.filename}
              className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Download video
            </a>
          </div>
        </section>
      )}

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          {/* Source picker / Drop zone */}
          <div
            tabIndex={0}
            onMouseEnter={() => markPasteZoneActive('studio', 'photos')}
            onFocus={() => markPasteZoneActive('studio', 'photos')}
            onClick={() => markPasteZoneActive('studio', 'photos')}
            onPaste={handlePaste}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingOver(true);
            }}
            onDragLeave={() => setIsDraggingOver(false)}
            onDrop={handleDrop}
            className={`fn-card p-6 space-y-4 fn-transition focus:outline-none focus:ring-1 focus:ring-[var(--fn-accent)] ${
              isDraggingOver ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]' : ''
            }`}
          >
            <div className="flex items-center justify-between">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                Source photos
              </p>
              <span className="text-[11px] text-[var(--fn-muted)] hidden sm:inline-flex items-center gap-1">
                <Upload className="w-3 h-3" /> Drag &amp; drop / Ctrl+V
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
              <button
                type="button"
                onClick={() => photosInputRef.current?.click()}
                className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
              >
                <FileArchive className="w-4 h-4" /> Choose ZIP
              </button>
              <button
                type="button"
                onClick={() => void handlePasteButton()}
                className="px-3.5 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
              >
                <ClipboardPaste className="w-4 h-4" /> Paste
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
            <p className="text-[11px] text-[var(--fn-muted)]">
              {buildUnsupportedPasteNote(['images', 'zips', 'audio'])}
            </p>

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
                  Slide {previewIdx + 1} / {selectedPhotos.length} ·{' '}
                  {((previewIdx + 1) * secondsPerImage).toFixed(1)}s / {estDuration.toFixed(1)}s
                </span>
              </div>
              <div className="aspect-video bg-[#0A0A0B] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                <img decoding="async"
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
                  {isPlayingPreview ? (
                    <Pause className="w-3.5 h-3.5" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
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
                    <span className="text-xs text-[var(--fn-muted)] w-5 tabular-nums">
                      {idx + 1}.
                    </span>
                    <div className="w-12 h-9 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden shrink-0">
                      <img decoding="async"
                        src={photo.previewUrl}
                        alt={photo.name}
                        className="w-full h-full object-cover"
                      />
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
            <label
              htmlFor="studio-title"
              className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5"
            >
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
              <label
                htmlFor="studio-dur"
                className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5"
              >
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
              <label
                htmlFor="studio-fade"
                className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5"
              >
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
            <label
              htmlFor="studio-res"
              className="block text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] mb-1.5"
            >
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

          {/* Audio section: Royalty-free tracks with search, mood filter & preview */}
          <div className="space-y-3 pt-3 border-t border-[var(--fn-border)]">
            <div className="flex items-center justify-between gap-2">
              <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] font-medium">
                Soundtrack ({ROYALTY_FREE_TRACKS.length} CC0 tracks)
              </p>
              <a
                href="https://creativecommons.org/publicdomain/zero/1.0/"
                target="_blank"
                rel="noreferrer"
                className="text-[10px] text-[var(--fn-accent)] underline"
              >
                CC0 1.0 Licence
              </a>
            </div>

            {customTracks.length > 0 && (
              <div className="space-y-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2.5">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="font-medium">
                    My saved audio ({formatAudioCountLabel(customTracks.length, MAX_CUSTOM_AUDIO_TRACKS)})
                  </span>
                  <span className="text-[10px] text-[var(--fn-muted)]">Manage in Extras</span>
                </div>
                <div className="space-y-1 max-h-36 overflow-y-auto pr-0.5">
                  {customTracks.map((track) => {
                    const key = `custom:${track.id}`;
                    const active = selectedTrackId === key;
                    const isPreviewing = previewingTrackId === key;
                    return (
                      <div
                        key={track.id}
                        className={`border text-xs flex items-center gap-2 px-2 py-1.5 bg-[var(--fn-bg)] ${
                          active
                            ? 'border-[var(--fn-accent)]'
                            : 'border-[var(--fn-border)] hover:border-[var(--fn-ink)]'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => toggleCustomTrackPreview(track)}
                          aria-label={isPreviewing ? `Stop preview of ${track.name}` : `Preview ${track.name}`}
                          className="w-8 h-8 border border-[var(--fn-border)] flex items-center justify-center shrink-0 cursor-pointer hover:border-[var(--fn-accent)]"
                        >
                          {isPreviewing ? (
                            <Square className="w-3 h-3 text-[var(--fn-accent)]" />
                          ) : (
                            <Play className="w-3 h-3" />
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleSelectCustomTrack(track)}
                          className="flex-1 min-w-0 text-left cursor-pointer"
                        >
                          <span className="font-medium block truncate">{track.name}</span>
                          <span className="text-[10px] text-[var(--fn-muted)] block tabular-nums">
                            {track.durationSeconds > 0 ? `${track.durationSeconds.toFixed(1)}s · ` : ''}
                            {formatBytes(track.sizeBytes)}
                            {active ? ' · Selected' : ''}
                          </span>
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[var(--fn-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="search"
                value={trackSearch}
                onChange={(e) => setTrackSearch(e.target.value)}
                placeholder="Search tracks (e.g. piano, travel, calm, lofi)..."
                aria-label="Search royalty-free tracks"
                className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] pl-8 pr-3 py-1.5 text-xs focus:outline-none focus:border-[var(--fn-accent)]"
              />
            </div>

            <div className="flex flex-wrap gap-1.5">
              {TRACK_CATEGORIES.map((cat) => {
                const active = trackCategory === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setTrackCategory(cat)}
                    className={`px-2 py-1 border text-[10px] font-medium cursor-pointer ${
                      active
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)]'
                        : 'border-[var(--fn-border)] text-[var(--fn-muted)] hover:border-[var(--fn-ink)]'
                    }`}
                  >
                    {cat}
                  </button>
                );
              })}
            </div>

            <div className="space-y-1.5 max-h-60 overflow-y-auto pr-0.5">
              {filteredTracks.length === 0 ? (
                <p className="text-xs text-[var(--fn-muted)] py-3 text-center">
                  No tracks match &ldquo;{trackSearch}&rdquo;.
                </p>
              ) : (
                filteredTracks.map((track) => {
                  const active = selectedTrackId === track.id;
                  const isPreviewing = previewingTrackId === track.id;
                  return (
                    <div
                      key={track.id}
                      className={`border text-xs flex items-center gap-2 px-2.5 py-2 ${
                        active
                          ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                          : 'border-[var(--fn-border)] hover:border-[var(--fn-ink)]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => toggleCatalogPreview(track)}
                        aria-label={isPreviewing ? `Stop preview of ${track.title}` : `Preview ${track.title}`}
                        className="w-9 h-9 border border-[var(--fn-border)] bg-[var(--fn-bg)] flex items-center justify-center shrink-0 cursor-pointer hover:border-[var(--fn-accent)]"
                      >
                        {isPreviewing ? (
                          <Square className="w-3.5 h-3.5 text-[var(--fn-accent)]" />
                        ) : (
                          <Play className="w-3.5 h-3.5" />
                        )}
                      </button>
                      <button
                        type="button"
                        disabled={loadingAudio}
                        onClick={() => void handleSelectBuiltInTrack(track)}
                        className="flex-1 min-w-0 text-left cursor-pointer disabled:opacity-50"
                      >
                        <span className="font-medium block truncate">
                          {track.title}{' '}
                          <span className="text-[10px] font-normal text-[var(--fn-muted)]">
                            · {track.category}
                          </span>
                        </span>
                        <span className="text-[10px] text-[var(--fn-muted)] block truncate">
                          {track.mood} · {track.durationSeconds}s · {track.licenseName}
                        </span>
                      </button>
                    </div>
                  );
                })
              )}
            </div>

            <div
              className="grid grid-cols-1 sm:grid-cols-2 gap-2"
              onMouseEnter={() => markPasteZoneActive('studio', 'music')}
              onFocus={() => markPasteZoneActive('studio', 'music')}
              onClick={() => markPasteZoneActive('studio', 'music')}
            >
              <button
                type="button"
                disabled={loadingAudio}
                onClick={() => musicInputRef.current?.click()}
                className="py-2 px-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Music className="w-3.5 h-3.5" /> My audio file
              </button>
              <button
                type="button"
                disabled={loadingAudio}
                onClick={() => videoAudioInputRef.current?.click()}
                className="py-2 px-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Film className="w-3.5 h-3.5" /> From my video
              </button>
              <button
                type="button"
                disabled={loadingAudio}
                onClick={async () => {
                  markPasteZoneActive('studio', 'music');
                  const res = await readFilesFromClipboardButton(['audio', 'videos'], 'pasted_audio', {
                    onFallbackPick: () => musicInputRef.current?.click(),
                  });
                  if (res.files.length > 0) pasteMusicRef.current(res.files);
                  else if (res.notice) setNotice(res.notice);
                }}
                className="sm:col-span-2 py-1.5 px-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-[11px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <ClipboardPaste className="w-3.5 h-3.5" /> Paste audio or video
              </button>
            </div>

            {loadingAudio && (
              <p className="text-[11px] text-[var(--fn-muted)]">Loading audio track...</p>
            )}

            {musicFile && (
              <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3 space-y-3 text-xs">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <p className="font-medium truncate">{audioSourceLabel ?? musicFile.name}</p>
                    <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                      Length: {audioDuration.toFixed(1)}s · {formatBytes(musicFile.size)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={removeMusic}
                    className="text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer shrink-0"
                  >
                    Remove
                  </button>
                </div>

                {selectedTrack && (
                  <p className="text-[10px] text-[var(--fn-muted)] leading-snug">
                    {selectedTrack.attribution}
                  </p>
                )}

                <div className="grid grid-cols-2 gap-3">
                  <label className="space-y-1">
                    <span className="text-[10px] text-[var(--fn-muted)] uppercase tracking-[0.1em] block">
                      Trim start (s)
                    </span>
                    <input
                      type="number"
                      min={0}
                      max={Math.max(0, musicEndSec - 0.5)}
                      step={0.5}
                      value={musicStartSec}
                      onChange={(e) => {
                        const v = Math.max(0, Number(e.target.value) || 0);
                        setMusicStartSec(Math.min(v, Math.max(0, musicEndSec - 0.5)));
                      }}
                      className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs tabular-nums"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[10px] text-[var(--fn-muted)] uppercase tracking-[0.1em] block">
                      Trim end (s)
                    </span>
                    <input
                      type="number"
                      min={Math.min(audioDuration, musicStartSec + 0.5)}
                      max={Math.max(1, audioDuration)}
                      step={0.5}
                      value={musicEndSec}
                      onChange={(e) => {
                        const v = Math.max(musicStartSec + 0.5, Number(e.target.value) || audioDuration);
                        setMusicEndSec(Math.min(v, audioDuration || v));
                      }}
                      className="w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs tabular-nums"
                    />
                  </label>
                </div>

                <label className="flex items-center gap-2.5">
                  <Volume2 className="w-3.5 h-3.5 text-[var(--fn-muted)] shrink-0" />
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={musicVolume}
                    onChange={(e) => setMusicVolume(Number(e.target.value))}
                    aria-label="Audio volume"
                    className="flex-1 fn-range"
                  />
                  <span className="w-9 text-right tabular-nums font-medium">
                    {Math.round(musicVolume * 100)}%
                  </span>
                </label>

                <button
                  type="button"
                  onClick={toggleAudioPreview}
                  className="w-full py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] bg-[var(--fn-bg)] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  {previewingAudio ? (
                    <>
                      <Square className="w-3 h-3" /> Stop audio preview
                    </>
                  ) : (
                    <>
                      <Play className="w-3 h-3" /> Preview trimmed audio ({musicStartSec.toFixed(1)}s–{musicEndSec.toFixed(1)}s)
                    </>
                  )}
                </button>
              </div>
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
              onClick={() => void handleExportBrowserVideo()}
              className="w-full min-h-[44px] py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium inline-flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
            >
              <Video className="w-4 h-4" />
              {busy
                ? `Exporting${exportProgress ? ` (${exportProgress.pct}%)` : '...'}`
                : 'Export seekable MP4'}
            </button>
            {selectedPhotos.length === 0 && (
              <p className="text-[11px] text-[var(--fn-muted)]">
                Add at least one photo to enable export.
              </p>
            )}
            {busy && exportProgress && (
              <ProgressPanel
                label={exportLabel}
                message={`Rendering slide ${exportProgress.done} / ${exportProgress.total}`}
                done={exportProgress.done}
                total={exportProgress.total}
                percent={exportProgress.pct}
                etaSeconds={exportProgress.etaSec}
                paused={paused}
                onPause={() => setPausedState(true)}
                onResume={() => setPausedState(false)}
                onCancel={() => {
                  cancelExportRef.current = true;
                  setPausedState(false);
                }}
              />
            )}
            {acceleratorReady && (
              <button
                type="button"
                disabled={busy || selectedPhotos.length === 0}
                onClick={() => void handleExportBackendMp4()}
                className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Export MP4 (local accelerator)
              </button>
            )}
          </div>

          {error && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[var(--fn-accent)] px-3 py-2 text-xs">
              {error}
            </div>
          )}
          {notice && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[#2E7D4F] px-3 py-2 text-xs">
              {notice}
            </div>
          )}
        </aside>
      </section>
    </div>
  );
}
