import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Download,
  Film,
  Maximize2,
  Play,
  ScanFace,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { BackendHealth } from '../types/facenest';
import { ProgressPanel } from './ProgressPanel';
import {
  runBrowserFaceSort,
  type BrowserSortController,
  type BrowserSortInputItem,
  type BrowserSortProgress,
} from '../utils/browserFaceClient';
import {
  clearVideoRunFrames,
  deleteDraftRecord,
  getDraftRecord,
  getVideoFrameBlob,
  makeThumbnailDataUrl,
  saveDraftRecord,
  saveMediaHistoryEntry,
  saveVideoFrameBlob,
  type MediaHistoryRecord,
  type StoredBrowserRun,
  type VideoDraftRecord,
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
import {
  explainUnsupportedVideoFormat,
  extractMp4FramesWithWebCodecs,
  isMp4File,
  isMp4WebCodecsConfigSupported,
  isWebCodecsSupported,
  probeMp4AccurateMeta,
} from '../utils/webCodecsExtractor';
import {
  extractFramesWithFfmpegWasm,
  FileUnreadableError,
  plainUnreadableFileMessage,
  probeVideoWithFfmpegWasm,
  verifyFileIsReadable,
} from '../utils/ffmpegWasmExtractor';
import { estimateVideoExtraction, estimateVideoFrameCount, formatDuration } from '../utils/scrfdMath';
import {
  copyFileToOpfsChunked,
  deleteOpfsFile,
  getAvailableStorageBytes,
  isOpfsSupported,
  readFileFromOpfs,
} from '../utils/opfsStorage';

interface VideoExtractViewProps {
  health: BackendHealth | null;
  reopenEntry?: MediaHistoryRecord | null;
  onReopenConsumed?: () => void;
  onVideoSavedToHistory?: () => void;
  onSortedVideoRun: (run: StoredBrowserRun) => void;
}

const PAGE_SIZE = 48;
const ZIP_BATCH_SIZE = 400;
const MAX_DRAFT_SOURCE_BLOB_BYTES = 150 * 1024 * 1024; // 150 MB

export function VideoExtractView({
  reopenEntry,
  onReopenConsumed,
  onVideoSavedToHistory,
  onSortedVideoRun,
}: VideoExtractViewProps) {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoMetaLabel, setVideoMetaLabel] = useState<string | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [browserMeta, setBrowserMeta] = useState<{
    width: number;
    height: number;
    durationSeconds: number;
    estimatedSourceFps: number;
    exactFrameCount?: number;
    codec?: string;
    accurateMethod?: boolean;
    preferredDecoder?: 'webcodecs' | 'ffmpeg-wasm' | 'browser-video';
    previewPlayable?: boolean;
  } | null>(null);
  const [freeStorageBytes, setFreeStorageBytes] = useState<number | null>(null);
  const [probing, setProbing] = useState(false);

  const [mode, setMode] = useState<'fps' | 'every'>('fps');
  const [browserFps, setBrowserFps] = useState(1);
  const [maxEdge, setMaxEdge] = useState(640);
  const [videoRunId, setVideoRunId] = useState<string | null>(null);
  const [frameMetas, setFrameMetas] = useState<BrowserExtractedFrameMeta[]>([]);
  const [pageUrls, setPageUrls] = useState<Record<number, string>>({});
  const [browserPage, setBrowserPage] = useState(1);
  const [zipBatchIdx, setZipBatchIdx] = useState(0);

  const [extracting, setExtracting] = useState(false);
  const [paused, setPaused] = useState(false);
  const [decoderLabel, setDecoderLabel] = useState<string | null>(null);
  const [decoderStatus, setDecoderStatus] = useState<string | null>(null);
  const [progress, setProgress] = useState<{
    done: number;
    total: number;
    elapsedSec: number;
    etaSec: number | null;
    fpsRate: number;
    lastTimeSec: number;
  } | null>(null);

  // Saved draft state (survives page reload for resume)
  const [savedDraft, setSavedDraft] = useState<VideoDraftRecord | null>(null);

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
  const pausedRef = useRef(false);
  const pauseResolversRef = useRef<Array<() => void>>([]);
  const sortControllerRef = useRef<BrowserSortController | null>(null);
  const pageUrlsRef = useRef<Record<number, string>>({});
  const viewerUrlRef = useRef<string | null>(null);
  const previewUrlRef = useRef<string | null>(null);
  const metasRef = useRef<BrowserExtractedFrameMeta[]>([]);
  const activeRunIdRef = useRef<string | null>(null);
  const lastFlushMsRef = useRef(0);
  const draftLoadedRef = useRef(false);
  const currentHistoryIdRef = useRef<string | null>(null);
  const opfsFileKeyRef = useRef<string | null>(null);
  const [opfsCopyProgress, setOpfsCopyProgress] = useState<{ copied: number; total: number } | null>(null);
  const [storageWarning, setStorageWarning] = useState<string | null>(null);
  const [hasOpfsCopy, setHasOpfsCopy] = useState(false);
  const [keepLocalCopy, setKeepLocalCopy] = useState<boolean>(() => {
    try {
      return localStorage.getItem('facenest_video_keep_copy') === '1';
    } catch {
      return false;
    }
  });

  const setPausedState = (next: boolean) => {
    pausedRef.current = next;
    setPaused(next);
    if (!next) {
      const list = pauseResolversRef.current.splice(0, pauseResolversRef.current.length);
      for (const resolve of list) resolve();
    }
  };

  const waitIfPaused = async () => {
    if (!pausedRef.current) return;
    await new Promise<void>((resolve) => {
      pauseResolversRef.current.push(resolve);
    });
  };

  useEffect(() => {
    const onPageHide = () => {
      if (activeRunIdRef.current && videoFile && browserMeta && metasRef.current.length > 0) {
        void persistVideoDraft(
          activeRunIdRef.current,
          videoFile,
          browserMeta,
          Math.max(metasRef.current.length, savedDraft?.expectedTotal ?? metasRef.current.length),
          metasRef.current[metasRef.current.length - 1]?.timestampSeconds ?? 0
        );
      }
    };
    window.addEventListener('pagehide', onPageHide);
    return () => {
      window.removeEventListener('pagehide', onPageHide);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [videoFile, browserMeta, savedDraft?.expectedTotal]);

  useEffect(() => {
    if (!extracting) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [extracting]);

  useEffect(() => {
    return () => {
      cancelExtractRef.current = true;
      pausedRef.current = false;
      for (const r of pauseResolversRef.current.splice(0)) r();
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
      if (viewerUrlRef.current) URL.revokeObjectURL(viewerUrlRef.current);
      for (const u of Object.values(pageUrlsRef.current)) URL.revokeObjectURL(u);
    };
  }, []);

  // Read available browser storage quota once for pre-extraction estimates
  useEffect(() => {
    if (!navigator.storage?.estimate) return;
    navigator.storage
      .estimate()
      .then((est) => {
        if (typeof est.quota === 'number' && typeof est.usage === 'number') {
          setFreeStorageBytes(Math.max(0, est.quota - est.usage));
        }
      })
      .catch(() => {});
  }, [frameMetas.length === 0]);

  // Restore saved video draft on initial mount so frames survive browser reload
  useEffect(() => {
    if (draftLoadedRef.current) return;
    draftLoadedRef.current = true;
    let active = true;
    const restoreDraft = async () => {
      try {
        const draft = await getDraftRecord<VideoDraftRecord>('video_draft');
        if (!active || !draft || draft.frameMetas.length === 0) return;
        setSavedDraft(draft);
        // Only auto-restore into gallery if no reopenEntry is already active
        if (!activeRunIdRef.current) {
          activeRunIdRef.current = draft.videoRunId;
          metasRef.current = draft.frameMetas;
          setVideoRunId(draft.videoRunId);
          setFrameMetas(draft.frameMetas);
          setMode(draft.mode);
          setBrowserFps(draft.fps);
          setMaxEdge(draft.maxEdge);
          if (typeof draft.keepLocalCopy === 'boolean') {
            setKeepLocalCopy(draft.keepLocalCopy);
          }
          setVideoMetaLabel(`${draft.videoName} (${formatBytes(draft.videoSizeBytes)})`);
          setBrowserMeta({
            width: draft.width,
            height: draft.height,
            durationSeconds: draft.durationSeconds,
            estimatedSourceFps: draft.fps || 30,
          });
          let restoredFile: File | null = null;
          if (draft.opfsFileKey) {
            opfsFileKeyRef.current = draft.opfsFileKey;
            restoredFile = await readFileFromOpfs(
              draft.opfsFileKey,
              draft.videoName,
              draft.videoMime || 'video/mp4'
            );
            if (restoredFile) setHasOpfsCopy(true);
          }
          if (!restoredFile && draft.sourceBlob) {
            restoredFile = new File([draft.sourceBlob], draft.videoName, {
              type: draft.videoMime || 'video/mp4',
            });
          }
          if (restoredFile) {
            setVideoFile(restoredFile);
            if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
            const url = URL.createObjectURL(restoredFile);
            previewUrlRef.current = url;
            setVideoPreviewUrl(url);
          }
          const incomplete = draft.completedCount < draft.expectedTotal;
          setNotice(
            incomplete
              ? `Restored ${draft.completedCount.toLocaleString()} / ~${draft.expectedTotal.toLocaleString()} saved frame(s) from "${draft.videoName}" (up to ${draft.lastTimestampSeconds.toFixed(1)}s). ${restoredFile ? 'Tap Resume to continue right from where it stopped.' : 'Re-pick the video file to resume.'}`
              : `Restored ${draft.completedCount.toLocaleString()} extracted frame(s) from "${draft.videoName}".`
          );
        }
      } catch {
        // ignore storage errors
      }
    };
    void restoreDraft();
    return () => {
      active = false;
    };
  }, []);

  // Reopen a video extraction entry when tapped from History
  useEffect(() => {
    if (!reopenEntry) return;
    let active = true;
    const applyReopen = async () => {
      cancelExtractRef.current = true;
      setPausedState(false);
      for (const u of Object.values(pageUrlsRef.current)) URL.revokeObjectURL(u);
      pageUrlsRef.current = {};
      setPageUrls({});

      const rid = reopenEntry.videoRunId;
      const metas = reopenEntry.videoFramesMeta ?? [];
      if (!rid || metas.length === 0) {
        setError('This saved video entry does not contain stored frames.');
        onReopenConsumed?.();
        return;
      }

      if (!active) return;
      activeRunIdRef.current = rid;
      currentHistoryIdRef.current = reopenEntry.id;
      metasRef.current = metas;
      setVideoRunId(rid);
      setFrameMetas(metas);
      setBrowserPage(1);
      setZipBatchIdx(0);
      setViewerIndex(null);
      setError(null);
      setSavedDraft(null);
      setMode(reopenEntry.mode ?? 'fps');
      if (reopenEntry.fps) setBrowserFps(reopenEntry.fps);
      setVideoMetaLabel(reopenEntry.title);
      const [wStr, hStr] = (reopenEntry.resolution || '0x0').split(/[×x]/);
      setBrowserMeta({
        width: Number(wStr) || 0,
        height: Number(hStr) || 0,
        durationSeconds: reopenEntry.durationSeconds || 0,
        estimatedSourceFps: reopenEntry.fps || 30,
      });
      if (reopenEntry.opfsFileKey) {
        const storedFile = await readFileFromOpfs(
          reopenEntry.opfsFileKey,
          reopenEntry.title,
          reopenEntry.mimeType || 'video/mp4'
        );
        if (storedFile && active) {
          opfsFileKeyRef.current = reopenEntry.opfsFileKey;
          setHasOpfsCopy(true);
          setVideoFile(storedFile);
          if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
          const url = URL.createObjectURL(storedFile);
          previewUrlRef.current = url;
          setVideoPreviewUrl(url);
        }
      }
      setNotice(
        `Reopened "${reopenEntry.title}" with ${metas.length.toLocaleString()} saved frame(s) from History.`
      );
      onReopenConsumed?.();
    };
    void applyReopen();
    return () => {
      active = false;
    };
  }, [reopenEntry, onReopenConsumed]);

  // Load ONLY the current page's Object URLs from IndexedDB so RAM stays flat on 30-60 min videos
  const visiblePageCount = Math.min(frameMetas.length, browserPage * PAGE_SIZE);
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
  }, [videoRunId, browserPage, visiblePageCount]);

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

  const resetFrames = async (oldRunId: string | null, keepIfHistory = true) => {
    for (const u of Object.values(pageUrlsRef.current)) URL.revokeObjectURL(u);
    pageUrlsRef.current = {};
    setPageUrls({});
    metasRef.current = [];
    setFrameMetas([]);
    setBrowserPage(1);
    setZipBatchIdx(0);
    setProgress(null);
    setViewerIndex(null);
    // Do NOT delete frames that belong to a saved History entry
    if (oldRunId && (!keepIfHistory || currentHistoryIdRef.current === null)) {
      await clearVideoRunFrames(oldRunId).catch(() => {});
    }
    currentHistoryIdRef.current = null;
  };

  const ingestVideo = async (file: File | null) => {
    if (!file) return;
    setError(null);
    setNotice(null);
    if (!isVideoFile(file)) {
      setError('Please choose a video file (MP4, MOV, WebM, MKV, AVI, M4V, or 3GP).');
      return;
    }

    // Catch cloud-only stubs, 0-byte files, or revoked permissions right away.
    try {
      await verifyFileIsReadable(file);
    } catch (readErr) {
      setBrowserMeta(null);
      setVideoFile(null);
      setVideoPreviewUrl(null);
      setVideoMetaLabel(null);
      setError(
        readErr instanceof Error ? readErr.message : plainUnreadableFileMessage(file.name)
      );
      return;
    }

    // Check if the user is re-picking the exact same file to resume an incomplete draft
    const isSameDraftFile =
      savedDraft &&
      savedDraft.videoName === file.name &&
      savedDraft.videoSizeBytes === file.size &&
      savedDraft.completedCount < savedDraft.expectedTotal;

    if (!isSameDraftFile) {
      await resetFrames(videoRunId, true);
      activeRunIdRef.current = null;
      setVideoRunId(null);
    }

    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    const previewBlob =
      (!file.type || file.type === 'application/octet-stream') && isMp4File(file)
        ? file.slice(0, file.size, 'video/mp4')
        : file;
    const nextUrl = URL.createObjectURL(previewBlob);
    previewUrlRef.current = nextUrl;
    setVideoFile(file);
    setVideoMetaLabel(`${file.name} (${formatBytes(file.size)})`);
    setVideoPreviewUrl(nextUrl);
    setProbing(true);

    try {
      const [basicRes, accurateRes] = await Promise.allSettled([
        probeBrowserVideo(file),
        isMp4File(file) ? probeMp4AccurateMeta(file) : Promise.resolve(null),
      ]);
      const basicMeta = basicRes.status === 'fulfilled' ? basicRes.value : null;
      const accurateMeta = accurateRes.status === 'fulfilled' ? accurateRes.value : null;

      if (accurateMeta && accurateMeta.durationSeconds > 0) {
        const wcSupported = await isMp4WebCodecsConfigSupported(accurateMeta);
        if (wcSupported || basicMeta) {
          setBrowserMeta({
            width: accurateMeta.width || basicMeta?.width || 0,
            height: accurateMeta.height || basicMeta?.height || 0,
            durationSeconds: accurateMeta.durationSeconds,
            estimatedSourceFps: accurateMeta.fps || basicMeta?.estimatedSourceFps || 30,
            exactFrameCount: accurateMeta.exactFrameCount || undefined,
            codec: accurateMeta.codec || undefined,
            accurateMethod: wcSupported,
            preferredDecoder: wcSupported ? 'webcodecs' : 'browser-video',
            previewPlayable: Boolean(basicMeta),
          });
          if (!basicMeta && wcSupported) {
            setNotice(
              'Preview is unavailable for this format, so FaceNest will extract frames directly using WebCodecs.'
            );
          } else if (isSameDraftFile) {
            setNotice(
              `Matched saved progress for "${file.name}" (${savedDraft.completedCount.toLocaleString()} frames saved). Tap Resume extraction to continue.`
            );
          }
          return;
        }
      }

      if (basicMeta) {
        setBrowserMeta({
          ...basicMeta,
          accurateMethod: false,
          preferredDecoder: 'browser-video',
          previewPlayable: true,
        });
        if (isSameDraftFile) {
          setNotice(
            `Matched saved progress for "${file.name}" (${savedDraft.completedCount.toLocaleString()} frames saved). Tap Resume extraction to continue.`
          );
        }
        return;
      }

      // Automatic fallback: mount via WORKERFS and probe with self-hosted single-thread ffmpeg.wasm
      setNotice('Loading built-in backup video decoder to read this format...');
      try {
        const ffMeta = await probeVideoWithFfmpegWasm(file, (msg) => setNotice(msg));
        setBrowserMeta({
          width: ffMeta.width,
          height: ffMeta.height,
          durationSeconds: ffMeta.durationSeconds,
          estimatedSourceFps: ffMeta.fps || 30,
          exactFrameCount: ffMeta.exactFrameCount,
          codec: ffMeta.codec,
          accurateMethod: false,
          preferredDecoder: 'ffmpeg-wasm',
          previewPlayable: false,
        });
        setNotice(
          isSameDraftFile
            ? `Ready to resume "${file.name}" (${savedDraft.completedCount.toLocaleString()} frames saved) using the built-in backup decoder.`
            : 'Preview is unavailable for this format, so FaceNest will read it directly using the built-in backup decoder.'
        );
        return;
      } catch (ffErr) {
        setBrowserMeta(null);
        setNotice(null);
        setError(
          ffErr instanceof FileUnreadableError
            ? ffErr.message
            : explainUnsupportedVideoFormat(
                file,
                ffErr instanceof Error ? ffErr.message : undefined,
                accurateMeta?.codec
              )
        );
      }
    } finally {
      setProbing(false);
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

  const activeDecoder: 'webcodecs' | 'ffmpeg-wasm' | 'browser-video' =
    browserMeta?.preferredDecoder ??
    (browserMeta?.accurateMethod && isWebCodecsSupported() ? 'webcodecs' : 'browser-video');

  const expectedCount = browserMeta
    ? mode === 'every' && browserMeta.exactFrameCount
      ? browserMeta.exactFrameCount
      : estimateVideoFrameCount(
          browserMeta.durationSeconds,
          mode,
          browserFps,
          browserMeta.estimatedSourceFps
        )
    : 0;

  const extractionEstimate = browserMeta
    ? estimateVideoExtraction({
        durationSeconds: browserMeta.durationSeconds,
        width: browserMeta.width,
        height: browserMeta.height,
        mode,
        fps: browserFps,
        sourceFps: browserMeta.estimatedSourceFps,
        exactFrameCount: browserMeta.exactFrameCount,
        maxEdge,
        decoder: activeDecoder,
        zipBatchSize: ZIP_BATCH_SIZE,
      })
    : null;

  const persistVideoDraft = async (
    runId: string,
    file: File,
    meta: NonNullable<typeof browserMeta>,
    expTotal: number,
    lastTs: number
  ) => {
    try {
      // Only store a private copy of the source video when the user opted in.
      const storeBlob =
        keepLocalCopy && !opfsFileKeyRef.current && file.size <= MAX_DRAFT_SOURCE_BLOB_BYTES
          ? file
          : null;
      const draft: VideoDraftRecord = {
        id: 'video_draft',
        updatedAt: Date.now(),
        videoRunId: runId,
        videoName: file.name,
        videoSizeBytes: file.size,
        videoMime: file.type || 'video/mp4',
        width: meta.width,
        height: meta.height,
        durationSeconds: meta.durationSeconds,
        mode,
        fps: browserFps,
        maxEdge,
        completedCount: metasRef.current.length,
        expectedTotal: expTotal,
        lastTimestampSeconds: lastTs,
        frameMetas: metasRef.current,
        sourceBlob: storeBlob,
        opfsFileKey: opfsFileKeyRef.current,
        keepLocalCopy,
      };
      await saveDraftRecord(draft);
      setSavedDraft(draft);
    } catch {
      // ignore quota error when saving draft metadata
    }
  };

  const persistToHistory = async (
    runId: string,
    title: string,
    meta: NonNullable<typeof browserMeta>
  ) => {
    const metas = metasRef.current;
    if (metas.length === 0) return;
    let thumb = '';
    try {
      const firstRec = await getVideoFrameBlob(runId, metas[0].index);
      if (firstRec) thumb = await makeThumbnailDataUrl(firstRec.blob, 160);
    } catch {
      // ignore
    }
    const histId = currentHistoryIdRef.current ?? `vhist_${runId}`;
    currentHistoryIdRef.current = histId;
    const totalBytes = metas.reduce((acc, m) => acc + (m.sizeBytes || 0), 0);
    await saveMediaHistoryEntry({
      id: histId,
      kind: 'video-extract',
      title,
      createdAt: Date.now(),
      sizeBytes: totalBytes,
      durationSeconds: meta.durationSeconds,
      resolution: `${meta.width}×${meta.height}`,
      frameCount: metas.length,
      videoRunId: runId,
      mode,
      fps: browserFps,
      thumbnail: thumb,
      opfsFileKey: opfsFileKeyRef.current,
      videoFramesMeta: metas,
    });
    onVideoSavedToHistory?.();
  };

  const runExtraction = async (isResume: boolean) => {
    if (!videoFile || !browserMeta) return;
    setError(null);
    setNotice(null);

    let nextRunId = videoRunId;
    let startTimeSeconds = 0;
    let startIndexOffset = 0;

    if (isResume && savedDraft && savedDraft.videoRunId) {
      nextRunId = savedDraft.videoRunId;
      startIndexOffset = metasRef.current.length;
      const step = mode === 'fps' ? 1 / Math.max(0.05, Math.min(60, browserFps)) : 0.001;
      startTimeSeconds = Math.max(0, savedDraft.lastTimestampSeconds + step);
    } else {
      await resetFrames(videoRunId, true);
      nextRunId = `vid_${Date.now().toString(36)}`;
      currentHistoryIdRef.current = null;
    }

    activeRunIdRef.current = nextRunId;
    setVideoRunId(nextRunId);
    setStorageWarning(null);
    setExtracting(true);
    setPausedState(false);
    cancelExtractRef.current = false;

    // Check available device storage before copying into OPFS & saving frames
    const estFramesBytes = extractionEstimate?.estimatedStorageBytes ?? 0;
    const estInfo = await getAvailableStorageBytes();
    if (estInfo) {
      setFreeStorageBytes(estInfo.freeBytes);
      const neededWithVideo = estFramesBytes + (opfsFileKeyRef.current ? 0 : videoFile.size);
      if (estInfo.freeBytes > 0 && neededWithVideo > estInfo.freeBytes * 0.9) {
        setStorageWarning(
          `Storage is tight: this video plus ~${formatBytes(estFramesBytes)} of frames needs ~${formatBytes(neededWithVideo)}, with ~${formatBytes(estInfo.freeBytes)} free. Use 1 frame/sec or 480 px if saving stops early.`
        );
      }
    }

    // Copy source video into OPFS in 4 MB chunks ONLY when user opted in to keeping a private copy
    if (keepLocalCopy && !opfsFileKeyRef.current && isOpfsSupported()) {
      const hasRoomForVideo = !estInfo || estInfo.freeBytes === 0 || videoFile.size < estInfo.freeBytes * 0.85;
      if (hasRoomForVideo) {
        try {
          setDecoderLabel('Saving safe local copy for resume');
          setDecoderStatus('Copying video into private browser storage (OPFS) in small chunks...');
          const key = await copyFileToOpfsChunked(
            nextRunId,
            videoFile,
            (copied, total) => setOpfsCopyProgress({ copied, total }),
            () => cancelExtractRef.current
          );
          opfsFileKeyRef.current = key;
          setHasOpfsCopy(true);
          setOpfsCopyProgress(null);
        } catch (copyErr) {
          setOpfsCopyProgress(null);
          if (!cancelExtractRef.current) {
            setStorageWarning(
              `Could not store a full offline copy in OPFS (${copyErr instanceof Error ? copyErr.message : 'storage full'}). Extraction will still run directly from the file you picked.`
            );
          }
        }
      } else {
        setStorageWarning(
          `Not enough free browser storage to keep a private OPFS copy (${formatBytes(videoFile.size)} video, ~${formatBytes(estInfo.freeBytes)} free). Extraction will still stream directly from the file; keep it available if you reload.`
        );
      }
    }

    if (cancelExtractRef.current) {
      setExtracting(false);
      setDecoderLabel(null);
      setDecoderStatus(null);
      return;
    }

    const t0 = performance.now();
    let lastTs = startTimeSeconds;
    const preferred =
      browserMeta.preferredDecoder ??
      (isWebCodecsSupported() && isMp4File(videoFile) ? 'webcodecs' : 'browser-video');
    const canUseWebCodecs = preferred === 'webcodecs' && isWebCodecsSupported() && isMp4File(videoFile);
    setDecoderLabel(
      preferred === 'ffmpeg-wasm'
        ? 'Built-in backup decoder (ffmpeg.wasm)'
        : canUseWebCodecs
          ? 'WebCodecs (MP4)'
          : 'Browser video decoder'
    );
    setDecoderStatus(null);

    const handleFrame = async (frame: {
      index: number;
      timestampSeconds: number;
      name: string;
      sizeBytes: number;
      blob: Blob;
    }, done: number, total: number) => {
      await saveVideoFrameBlob({
        key: `${nextRunId}:${frame.index}`,
        videoRunId: nextRunId,
        index: frame.index,
        timestampSeconds: frame.timestampSeconds,
        name: frame.name,
        blob: frame.blob,
      });
      const meta: BrowserExtractedFrameMeta = {
        index: frame.index,
        timestampSeconds: frame.timestampSeconds,
        name: frame.name,
        sizeBytes: frame.sizeBytes,
      };
      metasRef.current.push(meta);
      lastTs = frame.timestampSeconds;

      const now = performance.now();
      const elapsedSec = (now - t0) / 1000;
      const gained = Math.max(1, metasRef.current.length - startIndexOffset);
      const fpsRate = elapsedSec > 0.1 ? gained / elapsedSec : 0;
      const effTotal = Math.max(metasRef.current.length, total, expectedCount);
      const etaSec = fpsRate > 0 ? Math.max(0, (effTotal - metasRef.current.length) / fpsRate) : null;

      // Batch React array updates to keep long 30-90 min runs smooth
      if (now - lastFlushMsRef.current >= 120 || done <= 4 || done >= effTotal) {
        lastFlushMsRef.current = now;
        setFrameMetas([...metasRef.current]);
        setProgress({
          done: metasRef.current.length,
          total: effTotal,
          elapsedSec,
          etaSec,
          fpsRate,
          lastTimeSec: lastTs,
        });
      }

      // Checkpoint draft immediately on the first frame, then every 8 frames so reload never loses progress
      if (metasRef.current.length === 1 || metasRef.current.length % 8 === 0) {
        await persistVideoDraft(nextRunId, videoFile, browserMeta, effTotal, lastTs);
      }
    };

    const runFfmpegFallback = async (resumeAt: number) => {
      setDecoderLabel('Built-in backup decoder (ffmpeg.wasm)');
      setDecoderStatus('Switching automatically to built-in backup decoder...');
      return await extractFramesWithFfmpegWasm(videoFile, {
        mode,
        fps: browserFps,
        maxEdge,
        jpegQuality: 0.8,
        durationSeconds: browserMeta.durationSeconds,
        sourceFps: browserMeta.estimatedSourceFps,
        startTimeSeconds: resumeAt,
        startIndexOffset: metasRef.current.length,
        onFrame: handleFrame,
        onStatus: (msg) => setDecoderStatus(msg),
        waitIfPaused,
        shouldCancel: () => cancelExtractRef.current,
      });
    };

    let primaryErrorCause: string | null = null;
    try {
      let result: { extractedCount: number; durationSeconds: number; cancelled: boolean };

      if (preferred === 'ffmpeg-wasm') {
        result = await runFfmpegFallback(startTimeSeconds);
      } else if (canUseWebCodecs) {
        try {
          result = await extractMp4FramesWithWebCodecs(videoFile, {
            mode,
            fps: browserFps,
            maxEdge,
            jpegQuality: 0.8,
            startTimeSeconds,
            startIndexOffset,
            onFrame: handleFrame,
            waitIfPaused,
            shouldCancel: () => cancelExtractRef.current,
          });
        } catch (wcErr) {
          primaryErrorCause = `WebCodecs: ${wcErr instanceof Error ? wcErr.message : String(wcErr)}`;
          if (cancelExtractRef.current) {
            result = {
              extractedCount: metasRef.current.length,
              durationSeconds: browserMeta.durationSeconds,
              cancelled: true,
            };
          } else {
            const resumeStep = mode === 'fps' ? 1 / Math.max(0.05, Math.min(60, browserFps)) : 0.001;
            const fbStart = metasRef.current.length > startIndexOffset ? lastTs + resumeStep : startTimeSeconds;
            result = await runFfmpegFallback(fbStart);
          }
        }
      } else {
        try {
          result = await streamBrowserVideoFrames(videoFile, {
            mode,
            fps: browserFps,
            maxEdge,
            jpegQuality: 0.8,
            expectedTotal: expectedCount,
            startTimeSeconds,
            startIndexOffset,
            onFrame: handleFrame,
            waitIfPaused,
            shouldCancel: () => cancelExtractRef.current,
          });
        } catch (bvErr) {
          primaryErrorCause = `Browser video: ${bvErr instanceof Error ? bvErr.message : String(bvErr)}`;
          if (cancelExtractRef.current) {
            result = {
              extractedCount: metasRef.current.length,
              durationSeconds: browserMeta.durationSeconds,
              cancelled: true,
            };
          } else {
            const resumeStep = mode === 'fps' ? 1 / Math.max(0.05, Math.min(60, browserFps)) : 0.001;
            const fbStart = metasRef.current.length > startIndexOffset ? lastTs + resumeStep : startTimeSeconds;
            result = await runFfmpegFallback(fbStart);
          }
        }
      }

      setFrameMetas([...metasRef.current]);
      const finalTotal = result.cancelled ? Math.max(expectedCount, metasRef.current.length) : metasRef.current.length;
      await persistVideoDraft(nextRunId, videoFile, browserMeta, finalTotal, lastTs);
      await persistToHistory(nextRunId, videoFile.name, browserMeta);

      setNotice(
        result.cancelled
          ? `Paused & saved after ${metasRef.current.length.toLocaleString()} frame(s). You can resume anytime — even after reloading.`
          : `Extracted ${metasRef.current.length.toLocaleString()} frame(s) from 0s to ${formatDuration(result.durationSeconds)} and saved to History.`
      );
    } catch (err) {
      setFrameMetas([...metasRef.current]);
      if (metasRef.current.length > 0) {
        await persistVideoDraft(nextRunId, videoFile, browserMeta, expectedCount, lastTs);
        await persistToHistory(nextRunId, videoFile.name, browserMeta);
      }
      const backupMsg =
        err instanceof FileUnreadableError
          ? err.message
          : explainUnsupportedVideoFormat(
              videoFile,
              err instanceof Error ? err.message : undefined,
              browserMeta.codec
            );
      setError(primaryErrorCause ? `${backupMsg} (First attempt: ${primaryErrorCause})` : backupMsg);
    } finally {
      setExtracting(false);
      setPausedState(false);
      setDecoderLabel(null);
      setDecoderStatus(null);
    }
  };

  const handleDiscardDraft = async () => {
    cancelExtractRef.current = true;
    setPausedState(false);
    const draftRunId = savedDraft?.videoRunId ?? null;
    const oldOpfsKey = savedDraft?.opfsFileKey ?? opfsFileKeyRef.current;
    await deleteDraftRecord('video_draft').catch(() => {});
    if (oldOpfsKey) await deleteOpfsFile(oldOpfsKey).catch(() => {});
    opfsFileKeyRef.current = null;
    setHasOpfsCopy(false);
    setStorageWarning(null);
    setSavedDraft(null);
    await resetFrames(draftRunId ?? videoRunId, true);
    setVideoRunId(null);
    activeRunIdRef.current = null;
    setNotice('Cleared saved video draft and private copy.');
  };

  const handleDeleteTemporaryData = async () => {
    cancelExtractRef.current = true;
    setPausedState(false);
    const targetRunId = videoRunId ?? savedDraft?.videoRunId ?? null;
    const oldOpfsKey = savedDraft?.opfsFileKey ?? opfsFileKeyRef.current;
    await deleteDraftRecord('video_draft').catch(() => {});
    if (oldOpfsKey) await deleteOpfsFile(oldOpfsKey).catch(() => {});
    opfsFileKeyRef.current = null;
    setHasOpfsCopy(false);
    setStorageWarning(null);
    setSavedDraft(null);
    if (targetRunId) {
      await clearVideoRunFrames(targetRunId).catch(() => {});
    }
    await resetFrames(null, true);
    setVideoRunId(null);
    activeRunIdRef.current = null;
    setNotice('Deleted temporary frames and OPFS copy to free browser storage.');
  };

  const totalZipBatches = Math.max(1, Math.ceil(frameMetas.length / ZIP_BATCH_SIZE));

  const handleDownloadFrameZip = async () => {
    if (!videoRunId || frameMetas.length === 0) return;
    setError(null);
    const safeBatch = Math.min(zipBatchIdx, totalZipBatches - 1);
    const start = safeBatch * ZIP_BATCH_SIZE;
    const slice = frameMetas.slice(start, start + ZIP_BATCH_SIZE);
    try {
      const entries: Array<{ name: string; data: Uint8Array }> = [];
      for (const m of slice) {
        const rec = await getVideoFrameBlob(videoRunId, m.index);
        if (rec) {
          entries.push({ name: m.name, data: new Uint8Array(await rec.blob.arrayBuffer()) });
        }
      }
      const rawName = videoFile?.name ?? videoMetaLabel ?? 'video';
      const base = sanitizeFilename(rawName.replace(/\.[^.]+$/, ''), 'video');
      const suffix = totalZipBatches > 1 ? `_part${safeBatch + 1}` : '';
      triggerBlobDownload(createZipBlob(entries), `${base}_frames${suffix}.zip`);
      setNotice(
        `Downloaded ${entries.length} frame(s) (#${start + 1}–#${start + entries.length}) as ${base}_frames${suffix}.zip.`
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
    if (!videoRunId || frameMetas.length === 0) return;
    setError(null);
    setNotice(null);
    setSorting(true);
    const label = videoFile?.name ?? savedDraft?.videoName ?? videoMetaLabel ?? 'Video';

    try {
      const items: BrowserSortInputItem[] = [];
      for (const m of frameMetas) {
        const rec = await getVideoFrameBlob(videoRunId, m.index);
        if (!rec) continue;
        items.push({
          id: m.name,
          name: m.name,
          relPath: `${label}/${m.name}`,
          sourceKind: 'video-frame',
          timestampSeconds: m.timestampSeconds,
          blob: rec.blob,
        });
      }

      const saved = await runBrowserFaceSort(items, {
        runType: 'video',
        sourceLabel: `Video: ${label}`,
        runName: `${label} (frames)`,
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

  const canResumeSavedDraft = Boolean(
    savedDraft &&
      savedDraft.completedCount > 0 &&
      savedDraft.completedCount < savedDraft.expectedTotal &&
      !extracting
  );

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
          Tries WebCodecs first, then automatically falls back to a built-in backup decoder right in your browser (no installs or uploads). Large 4 GB+ and 90-minute videos stream in short segments and survive reloads.
        </p>
      </section>

      {canResumeSavedDraft && savedDraft && (
        <section className="fn-card p-5 border-l-2 border-[var(--fn-accent)] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1 text-xs">
            <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
              Saved progress ready to resume
            </p>
            <p className="font-medium text-sm">
              {savedDraft.videoName} · {savedDraft.completedCount.toLocaleString()} / ~
              {savedDraft.expectedTotal.toLocaleString()} frames saved (up to{' '}
              {savedDraft.lastTimestampSeconds.toFixed(1)}s)
            </p>
            {!videoFile && (
              <p className="text-[var(--fn-muted)]">
                No private copy was saved on this device. Reselect &ldquo;{savedDraft.videoName}&rdquo; to continue from {savedDraft.lastTimestampSeconds.toFixed(1)}s.
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {videoFile ? (
              <button
                type="button"
                onClick={() => void runExtraction(true)}
                className="px-3.5 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Resume extraction
              </button>
            ) : (
              <button
                type="button"
                onClick={() => videoInputRef.current?.click()}
                className="px-3.5 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
              >
                Re-pick file to resume
              </button>
            )}
            <button
              type="button"
              onClick={() => void handleDiscardDraft()}
              className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" /> Discard draft
            </button>
          </div>
        </section>
      )}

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
              className="px-4 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
            >
              <Film className="w-4 h-4" /> Choose video
            </button>
            {videoMetaLabel && (
              <span className="text-xs text-[var(--fn-muted)] break-all">{videoMetaLabel}</span>
            )}
          </div>
          <span className="text-[11px] text-[var(--fn-muted)] hidden sm:inline-flex items-center gap-1">
            <Upload className="w-3 h-3" /> Drag &amp; drop enabled
          </span>
        </div>

        {/* Always visible on Android & iPhone (even before picking a video or when preview fails) */}
        <label className="flex items-start gap-3 text-xs border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3.5 py-3 min-h-[44px] cursor-pointer">
          <input
            type="checkbox"
            checked={keepLocalCopy}
            onChange={(e) => {
              const next = e.target.checked;
              setKeepLocalCopy(next);
              try {
                localStorage.setItem('facenest_video_keep_copy', next ? '1' : '0');
              } catch {
                // ignore
              }
            }}
            className="mt-0.5 w-4 h-4 accent-[var(--fn-accent)] shrink-0"
          />
          <span className="leading-relaxed flex-1 min-w-0">
            <span className="font-medium text-[var(--fn-ink)] flex flex-wrap items-center justify-between gap-2">
              <span>Keep a private local copy (optional)</span>
              <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-accent)] tabular-nums">
                {keepLocalCopy ? 'ON · Instant resume' : 'OFF · Saves storage'}
                {freeStorageBytes !== null ? ` · ~${formatBytes(freeStorageBytes)} free` : ''}
              </span>
            </span>
            <span className="text-[11px] text-[var(--fn-muted)] block mt-0.5">
              {keepLocalCopy
                ? `Stores a private copy on this device (${isOpfsSupported() ? 'OPFS chunked storage' : 'browser storage'}) so refresh resumes without re-picking.`
                : 'Extracted frames are always saved. Leave off to save phone storage — after refresh, just reselect the video to continue from the last second.'}
            </span>
          </span>
        </label>

        {videoPreviewUrl && (
          <div className="grid grid-cols-1 md:grid-cols-12 gap-5 items-start pt-2">
            <div className="md:col-span-6 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden">
              {browserMeta && browserMeta.previewPlayable === false ? (
                <div className="p-6 text-xs text-[var(--fn-muted)] space-y-2 min-h-[160px] flex flex-col items-center justify-center text-center">
                  <Film className="w-6 h-6 text-[var(--fn-accent)]" />
                  <p className="text-[var(--fn-ink)] font-medium">
                    Ready to extract without preview
                  </p>
                  <p>
                    {activeDecoder === 'webcodecs'
                      ? 'Your browser cannot preview this video directly, so FaceNest will read it with WebCodecs.'
                      : 'Your browser cannot preview this format directly, so FaceNest will read it with the built-in backup decoder.'}
                  </p>
                </div>
              ) : (
                <video
                  src={videoPreviewUrl}
                  controls
                  playsInline
                  className="w-full max-h-64 bg-black"
                />
              )}
            </div>

            <div className="md:col-span-6 space-y-4">
              {browserMeta && (
                <div className="grid grid-cols-3 gap-3 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3.5 text-xs">
                  <div>
                    <span className="text-[10px] text-[var(--fn-muted)] block uppercase tracking-[0.12em]">
                      Resolution
                    </span>
                    <span className="fn-serif text-lg tabular-nums mt-0.5 block">
                      {browserMeta.width}×{browserMeta.height}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-[var(--fn-muted)] block uppercase tracking-[0.12em]">
                      Duration
                    </span>
                    <span className="fn-serif text-lg tabular-nums mt-0.5 block">
                      {formatDuration(browserMeta.durationSeconds)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-[var(--fn-muted)] block uppercase tracking-[0.12em]">
                      {browserMeta.exactFrameCount && mode === 'every' ? 'Exact frames' : 'Expected frames'}
                    </span>
                    <span className="fn-serif text-lg tabular-nums text-[var(--fn-accent)] mt-0.5 block">
                      {browserMeta.exactFrameCount && mode === 'every' ? '' : '~'}
                      {expectedCount.toLocaleString()}
                    </span>
                  </div>
                  <div className="col-span-3 pt-2 border-t border-[var(--fn-border)] text-[11px] text-[var(--fn-muted)] flex flex-wrap items-center justify-between gap-2">
                    <span>
                      {activeDecoder === 'webcodecs'
                        ? 'WebCodecs decoder ready'
                        : activeDecoder === 'ffmpeg-wasm'
                          ? 'Built-in backup decoder ready (streams in segments)'
                          : 'Standard browser decoder ready'}
                    </span>
                    {browserMeta.codec && (
                      <span className="tabular-nums">
                        {browserMeta.codec} · {browserMeta.estimatedSourceFps.toFixed(1)} fps
                      </span>
                    )}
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

                {extractionEstimate && (mode === 'every' || extractionEstimate.estimatedFrames >= 300) && (
                  <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-1.5 text-[11px]">
                    <p className="font-medium text-[var(--fn-ink)]">
                      {mode === 'every' ? 'Estimate before extracting every frame' : 'Estimated output'}
                    </p>
                    <p className="text-[var(--fn-muted)] tabular-nums">
                      ~{extractionEstimate.estimatedFrames.toLocaleString()} frames · ~
                      {formatBytes(extractionEstimate.estimatedStorageBytes)} storage
                      {freeStorageBytes !== null ? ` (~${formatBytes(freeStorageBytes)} free)` : ''} · ~
                      {formatDuration(extractionEstimate.estimatedTimeSeconds)}
                      {extractionEstimate.zipPartsCount > 1
                        ? ` · ${extractionEstimate.zipPartsCount} ZIP parts`
                        : ''}
                    </p>
                    {extractionEstimate.shouldSuggest1Fps && (
                      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                        <span className="text-[var(--fn-accent)]">
                          1 frame per second is much faster and uses far less space for long videos.
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            setMode('fps');
                            setBrowserFps(1);
                          }}
                          className="px-2.5 py-1 border border-[var(--fn-accent)] text-[var(--fn-accent)] font-medium cursor-pointer"
                        >
                          Use 1 frame/sec
                        </button>
                      </div>
                    )}
                  </div>
                )}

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
                    <option value={480}>480 px (longest 30–90 min videos)</option>
                    <option value={640}>640 px (balanced)</option>
                    <option value={960}>960 px (high detail)</option>
                    <option value={0}>Original resolution</option>
                  </select>
                </label>

                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={extracting || probing || !browserMeta || !videoFile}
                    onClick={() => void runExtraction(false)}
                    className="px-4 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
                  >
                    {probing
                      ? 'Reading video...'
                      : extracting
                        ? 'Extracting frames...'
                        : 'Extract frames'}
                  </button>
                  {canResumeSavedDraft && videoFile && (
                    <button
                      type="button"
                      disabled={extracting || probing || !browserMeta}
                      onClick={() => void runExtraction(true)}
                      className="px-3.5 py-2 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                    >
                      Resume from {savedDraft?.lastTimestampSeconds.toFixed(1)}s
                    </button>
                  )}
                </div>

                {extracting && (
                  <ProgressPanel
                    label={decoderLabel ?? 'Extracting frames'}
                    message={
                      decoderStatus ??
                      (progress ? `Captured up to ${progress.lastTimeSec.toFixed(1)}s` : 'Starting...')
                    }
                    done={progress?.done ?? metasRef.current.length}
                    total={Math.max(1, progress?.total ?? expectedCount)}
                    elapsedSeconds={progress?.elapsedSec ?? 0}
                    etaSeconds={progress?.etaSec ?? null}
                    paused={paused}
                    speedLabel={
                      progress && progress.fpsRate > 0
                        ? `${progress.fpsRate.toFixed(1)} frames/s`
                        : undefined
                    }
                    onPause={() => setPausedState(true)}
                    onResume={() => setPausedState(false)}
                    onCancel={() => {
                      cancelExtractRef.current = true;
                      setPausedState(false);
                    }}
                  />
                )}
              </div>
            </div>
          </div>
        )}

        {storageWarning && (
          <div className="border-l-2 border-amber-500 bg-[var(--fn-surface)] px-4 py-3 text-xs leading-relaxed">
            {storageWarning}
          </div>
        )}
        {opfsCopyProgress && (
          <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-xs tabular-nums">
            Saving private local copy (OPFS): {formatBytes(opfsCopyProgress.copied)} /{' '}
            {formatBytes(opfsCopyProgress.total)} (
            {Math.round((opfsCopyProgress.copied / Math.max(1, opfsCopyProgress.total)) * 100)}%)
          </div>
        )}
        {hasOpfsCopy && !opfsCopyProgress && (
          <p className="text-[11px] text-[var(--fn-muted)]">
            A private device copy is stored in OPFS so History &amp; reloads can resume cleanly from the last second.
          </p>
        )}
        {error && (
          <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-sm flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <span>{error}</span>
            <button
              type="button"
              onClick={() => videoInputRef.current?.click()}
              className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium shrink-0 cursor-pointer"
            >
              Choose again
            </button>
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
              <h2 className="fn-serif text-xl font-medium">Sort extracted frames by person</h2>
              <p className="text-xs text-[var(--fn-muted)] mt-0.5">
                Runs the local browser face engine over the {frameMetas.length.toLocaleString()} extracted frames and saves the result to History.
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
                onClick={() => void handleSortExtractedFrames()}
                className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <ScanFace className="w-3.5 h-3.5" />
                {sorting ? 'Sorting frames...' : 'Sort by person'}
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
                {sortProgress.done}/{sortProgress.total} · {sortProgress.imagesPerSec.toFixed(1)} img/s · ETA{' '}
                {formatDuration(sortProgress.etaSeconds)}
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
                {frameMetas.length.toLocaleString()} frames extracted
              </h2>
              <p className="text-xs text-[var(--fn-muted)]">
                Stored safely in IndexedDB (persists across reloads &amp; History). Tap any frame for full-screen view.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              {totalZipBatches > 1 && (
                <select
                  aria-label="ZIP batch selector"
                  value={zipBatchIdx}
                  onChange={(e) => setZipBatchIdx(Number(e.target.value))}
                  className="bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-2 text-xs tabular-nums"
                >
                  {Array.from({ length: totalZipBatches }, (_, i) => {
                    const s = i * ZIP_BATCH_SIZE + 1;
                    const e = Math.min(frameMetas.length, (i + 1) * ZIP_BATCH_SIZE);
                    return (
                      <option key={i} value={i}>
                        Frames {s}–{e}
                      </option>
                    );
                  })}
                </select>
              )}
              <button
                type="button"
                onClick={() => void handleDownloadFrameZip()}
                className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                {totalZipBatches > 1 ? `Download ZIP (part ${zipBatchIdx + 1})` : 'Download ZIP'}
              </button>
              <button
                type="button"
                disabled={extracting}
                onClick={() => void handleDeleteTemporaryData()}
                className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 text-xs inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" /> Delete temporary frames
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
                      <img decoding="async" src={thumbUrl} alt={frame.name} className="w-full h-full object-cover" />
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
                onClick={() => void handleDownloadSingleFrame(viewerMeta.index)}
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
              <img decoding="async"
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
              onClick={() =>
                setViewerIndex((cur) => (cur !== null && cur < frameMetas.length ? cur + 1 : cur))
              }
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
