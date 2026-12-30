import { useEffect, useMemo, useRef, useState, type ChangeEvent, type ClipboardEvent, type DragEvent } from 'react';
import {
  Calendar,
  ClipboardPaste,
  Clock,
  Copy,
  Download,
  FileText,
  Film,
  FolderOpen,
  GitMerge,
  Images,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  Users,
  X,
} from 'lucide-react';
import {
  buildUnsupportedPasteNote,
  extractDroppedFiles,
  extractFilesFromClipboardEvent,
  markPasteZoneActive,
  readFilesFromClipboardButton,
  registerPasteZone,
  registerTabPasteNotice,
} from '../utils/clipboardUpload';
import { backendApi, mediaDownloadUrl, mediaUrl } from '../api/backendClient';
import {
  faceConstraintKey,
  mergeEngineClusters,
  renameEngineCluster,
} from '../engine/facenestEngine';
import { recordMergeConstraint } from '../utils/clusteringConstraints';
import { rememberKnownPerson } from '../utils/knownPeople';
import type { BackendHealth, EngineImportResult } from '../types/facenest';
import { analyzeSingleImageInBrowser } from '../utils/browserFaceClient';
import { expandZipFiles, formatZipExpandSummary } from '../utils/zipWorkerClient';
import {
  getBrowserRun,
  getDraftRecord,
  listBrowserRunSummaries,
  saveDraftRecord,
  sha256Blob,
  type ExtrasDraftRecord,
  type StoredBrowserRun,
  type StoredBrowserRunSummary,
} from '../utils/facenestDb';
import {
  createZipBlob,
  findBrowserDuplicates,
  formatBytes,
  generateBrowserContactSheetPdf,
  isImageFile,
  renderBrowserSlideshowWebM,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
  type BrowserDuplicateGroup,
} from '../utils/browserMedia';
import { renderBrowserSlideshowMp4Ffmpeg } from '../utils/ffmpegWasmExtractor';
import { renderBrowserSlideshowMp4WebCodecs } from '../utils/webCodecsSlideshowEncoder';
import {
  computeAllRankedShots,
  computePhotoTimelineByDate,
  computeTogetherAlbums,
  computeVideoTimelines,
  hydrateClusterPhotoPaths,
  matchSelfieEmbedding,
  type BrowserBestShot,
  type BrowserPersonTimeline,
  type BrowserTogetherAlbum,
  type DateTimelineBucket,
  type PersonRankedShots,
  type SelfieSearchMatch,
} from '../utils/scrfdMath';
import { loadRoyaltyFreeTrackAsFile, ROYALTY_FREE_TRACKS } from '../data/royaltyFreeTracks';
import { CUSTOM_AUDIO_CHANGED_EVENT } from '../utils/customAudioLibrary';
import { listCustomAudioTracks, type CustomAudioTrackRecord } from '../utils/facenestDb';
import { convertHeicBlobToJpeg, getUnpreviewableReason, isHeicFileOrName } from '../utils/previewUtils';
import { CustomAudioLibraryPanel } from './CustomAudioLibraryPanel';
import { FindBlurPanel } from './FindBlurPanel';

interface ExtrasViewProps {
  health: BackendHealth | null;
  refreshToken?: number;
  activeRunId: string | null;
  activeResult: EngineImportResult | null;
  activeBrowserRun: StoredBrowserRun | null;
  undoDepth: number;
  onBrowserRunSelected?: (run: StoredBrowserRun) => void;
  onBrowserRunUpdated: (run: StoredBrowserRun) => void;
  onResultUpdated: (result: EngineImportResult, runId: string, undoDepth: number) => void;
  onOpenVideoTab?: () => void;
}

export function ExtrasView({
  health,
  refreshToken = 0,
  activeRunId,
  activeResult,
  activeBrowserRun,
  undoDepth,
  onBrowserRunSelected,
  onBrowserRunUpdated,
  onResultUpdated,
  onOpenVideoTab,
}: ExtrasViewProps) {
  const [selfieFile, setSelfieFile] = useState<File | null>(null);
  const [selfiePreviewUrl, setSelfiePreviewUrl] = useState<string | null>(null);
  const [selfieThreshold, setSelfieThreshold] = useState(0.34);
  const [searchingSelfie, setSearchingSelfie] = useState(false);
  const [selfieMatches, setSelfieMatches] = useState<SelfieSearchMatch[]>([]);
  const [selfieMatchedPeople, setSelfieMatchedPeople] = useState<
    Array<{ cluster_id: string; name: string; similarity: number }>
  >([]);
  const [selfieNaturalDims, setSelfieNaturalDims] = useState<Record<string, { w: number; h: number }>>({});
  const draftLoadedRef = useRef(false);

  const [bestShots, setBestShots] = useState<BrowserBestShot[]>([]);
  const [allRankedShots, setAllRankedShots] = useState<PersonRankedShots[]>([]);
  const [browserDupGroups, setBrowserDupGroups] = useState<BrowserDuplicateGroup[]>([]);
  const [selectedDupRemoveIds, setSelectedDupRemoveIds] = useState<Set<string>>(new Set());
  const [dupCountScanned, setDupCountScanned] = useState(0);
  const [dupRunId, setDupRunId] = useState('');
  const [dupScanNote, setDupScanNote] = useState<string | null>(null);
  const [dupPreviewUrls, setDupPreviewUrls] = useState<Record<string, Array<{ name: string; url: string }>>>({});
  const dupPreviewUrlsRef = useRef<string[]>([]);
  const [dupScanError, setDupScanError] = useState<string | null>(null);
  const [blurThreshold, setBlurThreshold] = useState(75);
  const [hiddenBlurrySnapshot, setHiddenBlurrySnapshot] = useState<EngineImportResult | null>(null);

  const [pdfFiles, setPdfFiles] = useState<File[]>([]);
  const [pdfTitle, setPdfTitle] = useState('FaceNest Contact Sheet');
  const [pdfBusy, setPdfBusy] = useState(false);

  const [togetherAlbums, setTogetherAlbums] = useState<BrowserTogetherAlbum[]>([]);
  const [timelineFps, setTimelineFps] = useState(activeBrowserRun?.videoFps ?? 1);
  const [timelineRunId, setTimelineRunId] = useState('');
  const [timelines, setTimelines] = useState<BrowserPersonTimeline[]>([]);

  const [mergeTarget, setMergeTarget] = useState('');
  const [mergeSource, setMergeSource] = useState('');
  const [selectedPersonId, setSelectedPersonId] = useState('');
  const [renameText, setRenameText] = useState('');
  const [exportingReel, setExportingReel] = useState(false);
  const [reelMusicId, setReelMusicId] = useState<string>('');
  const [customAudioTracks, setCustomAudioTracks] = useState<CustomAudioTrackRecord[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [savedRuns, setSavedRuns] = useState<StoredBrowserRunSummary[]>([]);
  const [loadingRun, setLoadingRun] = useState(false);
  const [brokenThumbs, setBrokenThumbs] = useState<Set<string>>(() => new Set());

  const selfieInputRef = useRef<HTMLInputElement | null>(null);
  const dupFolderRef = useRef<HTMLInputElement | null>(null);
  const dupPhotosRef = useRef<HTMLInputElement | null>(null);
  const pdfPhotosRef = useRef<HTMLInputElement | null>(null);
  const audioPasteRef = useRef<((files: File[]) => Promise<void>) | null>(null);
  const audioPickRef = useRef<(() => void) | null>(null);
  const lastRunIdRef = useRef<string | null>(null);

  const backendOnline = Boolean(health?.ok);
  const clusters = activeResult?.clusters ?? [];
  const indexedFaceCount = activeResult?.all_faces?.length ?? 0;

  useEffect(() => {
    let active = true;
    const loadCustom = async () => {
      try {
        const list = await listCustomAudioTracks();
        if (active) setCustomAudioTracks(list);
      } catch {
        // ignore IndexedDB error for optional reel dropdown
      }
    };
    void loadCustom();
    const onSync = () => void loadCustom();
    window.addEventListener(CUSTOM_AUDIO_CHANGED_EVENT, onSync);
    return () => {
      active = false;
      window.removeEventListener(CUSTOM_AUDIO_CHANGED_EVENT, onSync);
    };
  }, []);
  const hasActiveFaces = Boolean(activeResult && indexedFaceCount > 0);
  const canSearchSelfie = Boolean(
    activeResult && (indexedFaceCount > 0 || clusters.some((c) => (c.centroid?.length ?? 0) > 0))
  );
  const isVideoRun = activeBrowserRun?.runType === 'video' || Boolean(
    activeResult?.all_faces?.some((f) => /frame_\d+/i.test(f.photo_path))
  );
  const savedVideoRuns = useMemo(() => savedRuns.filter((r) => r.runType === 'video'), [savedRuns]);
  const selectedDupRunId = dupRunId || activeBrowserRun?.id || savedRuns[0]?.id || '';
  const selectedTimelineRunId = timelineRunId || (isVideoRun && activeBrowserRun ? activeBrowserRun.id : savedVideoRuns[0]?.id || '');

  // Restore saved Extras draft on mount so thresholds, PDF title/selection, and selfie persist across refresh
  useEffect(() => {
    if (draftLoadedRef.current) return;
    draftLoadedRef.current = true;
    void getDraftRecord<ExtrasDraftRecord>('extras_draft')
      .then((draft) => {
        if (!draft) return;
        if (Number.isFinite(draft.selfieThreshold)) setSelfieThreshold(draft.selfieThreshold);
        if (Number.isFinite(draft.blurThreshold)) setBlurThreshold(draft.blurThreshold);
        if (draft.pdfTitle) setPdfTitle(draft.pdfTitle);
        if (Number.isFinite(draft.timelineFps) && draft.timelineFps > 0) setTimelineFps(draft.timelineFps);
        if (draft.selectedPersonId) setSelectedPersonId(draft.selectedPersonId);
        if (draft.mergeTarget) setMergeTarget(draft.mergeTarget);
        if (draft.mergeSource) setMergeSource(draft.mergeSource);
        if (draft.selfieBlob && draft.selfieName) {
          setSelfieFile(
            new File([draft.selfieBlob], draft.selfieName, {
              type: draft.selfieMime || 'image/jpeg',
            })
          );
        }
        if (draft.pdfFiles && draft.pdfFiles.length > 0) {
          setPdfFiles(
            draft.pdfFiles.map((f) => new File([f.blob], f.name, { type: f.mime || 'image/jpeg' }))
          );
        }
      })
      .catch(() => {});
  }, []);

  // Persist Extras state smoothly whenever inputs change
  useEffect(() => {
    if (!draftLoadedRef.current) return;
    const t = window.setTimeout(() => {
      const totalPdfBytes = pdfFiles.reduce((acc, f) => acc + f.size, 0);
      const keepPdf = totalPdfBytes <= 25 * 1024 * 1024;
      const keepSelfie = Boolean(selfieFile && selfieFile.size <= 15 * 1024 * 1024);
      void saveDraftRecord({
        id: 'extras_draft',
        updatedAt: Date.now(),
        selfieThreshold,
        blurThreshold,
        pdfTitle,
        timelineFps,
        selectedPersonId,
        mergeTarget,
        mergeSource,
        selfieName: keepSelfie ? selfieFile!.name : null,
        selfieMime: keepSelfie ? selfieFile!.type : null,
        selfieBlob: keepSelfie ? selfieFile : null,
        pdfFiles: keepPdf
          ? pdfFiles.map((f) => ({ name: f.name, mime: f.type || 'image/jpeg', blob: f }))
          : [],
      }).catch(() => {});
    }, 450);
    return () => window.clearTimeout(t);
  }, [
    selfieThreshold,
    blurThreshold,
    pdfTitle,
    timelineFps,
    selectedPersonId,
    mergeTarget,
    mergeSource,
    selfieFile,
    pdfFiles,
  ]);

  useEffect(() => {
    let cancelled = false;
    void listBrowserRunSummaries()
      .then((list) => {
        if (!cancelled) setSavedRuns(list);
      })
      .catch(() => {
        // Ignore IDB list error gracefully
      });
    return () => {
      cancelled = true;
    };
  }, [refreshToken, activeBrowserRun?.id]);

  useEffect(() => {
    const currentId = activeBrowserRun?.id ?? activeRunId ?? null;
    if (lastRunIdRef.current !== currentId) {
      const wasInitial = lastRunIdRef.current === null;
      lastRunIdRef.current = currentId;
      setSelfieMatches([]);
      setSelfieMatchedPeople([]);
      setSelfieNaturalDims({});
      setBestShots([]);
      setAllRankedShots([]);
      setHiddenBlurrySnapshot(null);
      setTogetherAlbums([]);
      setTimelines([]);
      setBrokenThumbs(new Set());
      if (!wasInitial) {
        setSelectedPersonId('');
        setRenameText('');
        setMergeTarget('');
        setMergeSource('');
      }
    }
    if (activeBrowserRun?.videoFps) setTimelineFps(activeBrowserRun.videoFps);
  }, [activeBrowserRun?.id, activeBrowserRun?.videoFps, activeRunId]);

  const handleSelectSavedRun = async (id: string) => {
    if (!id) return;
    setError(null);
    setNotice(null);
    setLoadingRun(true);
    try {
      const run = await getBrowserRun(id);
      if (!run) {
        setError('Could not load that saved run from device storage.');
        return;
      }
      onBrowserRunSelected?.(run);
      setNotice(`Loaded saved run "${run.name}" (${run.items.length} item(s), ${run.result.clusters.length} people).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load saved run.');
    } finally {
      setLoadingRun(false);
    }
  };

  // Build Object URL map keyed on stable run identity + item count + edge IDs so rename/merge never flicker thumbnails
  const [itemUrlMap, setItemUrlMap] = useState<Map<string, string>>(() => new Map());
  const runItemsRef = useRef<StoredBrowserRun['items']>([]);
  const runItemsSignature = activeBrowserRun
    ? `${activeBrowserRun.id}:${activeBrowserRun.items.length}:${activeBrowserRun.items[0]?.id ?? ''}:${activeBrowserRun.items[activeBrowserRun.items.length - 1]?.id ?? ''}`
    : '';
  runItemsRef.current = activeBrowserRun?.items ?? [];

  useEffect(() => {
    if (!runItemsSignature) {
      setItemUrlMap(new Map());
      return;
    }
    const map = new Map<string, string>();
    for (const it of runItemsRef.current) {
      if (it.isPreviewable !== false && it.blob && it.blob.size > 0) {
        map.set(it.id, URL.createObjectURL(it.blob));
      }
    }
    setItemUrlMap(map);
    setBrokenThumbs(new Set());
    return () => {
      for (const u of map.values()) URL.revokeObjectURL(u);
    };
  }, [runItemsSignature]);

  useEffect(() => {
    return () => {
      for (const u of dupPreviewUrlsRef.current) URL.revokeObjectURL(u);
      dupPreviewUrlsRef.current = [];
    };
  }, []);

  useEffect(() => {
    if (!selfieFile) {
      setSelfiePreviewUrl(null);
      return;
    }
    let cancelled = false;
    let activeUrl: string | null = null;
    const isHeic = isHeicFileOrName({ name: selfieFile.name, mimeType: selfieFile.type });
    if (isHeic) {
      // Try native preview first on Safari/iOS; otherwise convert HEIC -> JPEG so browsers show the selfie.
      const nativeUrl = URL.createObjectURL(selfieFile);
      activeUrl = nativeUrl;
      setSelfiePreviewUrl(nativeUrl);
      void convertHeicBlobToJpeg(selfieFile).then((jpegBlob) => {
        if (cancelled || !jpegBlob) return;
        const convertedUrl = URL.createObjectURL(jpegBlob);
        URL.revokeObjectURL(nativeUrl);
        activeUrl = convertedUrl;
        setSelfiePreviewUrl(convertedUrl);
      });
    } else {
      activeUrl = URL.createObjectURL(selfieFile);
      setSelfiePreviewUrl(activeUrl);
    }
    return () => {
      cancelled = true;
      if (activeUrl) URL.revokeObjectURL(activeUrl);
    };
  }, [selfieFile]);

  const dateTimelineBuckets: DateTimelineBucket[] = useMemo(() => {
    if (!activeBrowserRun || !activeResult) return [];
    return computePhotoTimelineByDate(
      activeBrowserRun.items.map((it) => ({ id: it.id, name: it.name })),
      activeResult
    );
  }, [activeBrowserRun, activeResult]);

  const clearDupPreviews = () => {
    for (const u of dupPreviewUrlsRef.current) URL.revokeObjectURL(u);
    dupPreviewUrlsRef.current = [];
    setDupPreviewUrls({});
  };

  const itemById = useMemo(() => {
    const map = new Map<string, { name: string; blob: Blob; url: string }>();
    if (!activeBrowserRun) return map;
    for (const it of activeBrowserRun.items) {
      map.set(it.id, { name: it.name, blob: it.blob, url: itemUrlMap.get(it.id) ?? '' });
    }
    return map;
  }, [activeBrowserRun, itemUrlMap]);

  const resolveThumbUrl = (pid: string): string => {
    return itemById.get(pid)?.url || (backendOnline ? mediaUrl(pid) : '');
  };

  const persistBrowserMutation = (action: string, nextResult: EngineImportResult) => {
    if (!activeBrowserRun) return;
    const hydrated: EngineImportResult = {
      ...nextResult,
      clusters: hydrateClusterPhotoPaths(nextResult.clusters, nextResult.all_faces ?? []),
    };
    onBrowserRunUpdated({
      ...activeBrowserRun,
      result: hydrated,
      undoStack: [...activeBrowserRun.undoStack.slice(-19), { action, result: activeBrowserRun.result }],
    });
  };

  const applySelfieFile = (f: File) => {
    setError(null);
    setSelfieFile(f);
    setSelfieMatches([]);
    setSelfieMatchedPeople([]);
    setNotice(
      canSearchSelfie
        ? `Selected selfie "${f.name}". Tap Search to find matching people & photos (${clusters.length} people indexed).`
        : `Selected selfie "${f.name}". Sort photos first or reopen a run from History to search.`
    );
  };

  const handleSelfiePicked = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!f) return;
    applySelfieFile(f);
  };

  const handleSelfiePaste = (e: ClipboardEvent<HTMLElement>) => {
    const pasted = extractFilesFromClipboardEvent(e, 'pasted_selfie');
    const img = pasted.find(isImageFile);
    if (img) {
      e.preventDefault();
      applySelfieFile(img);
    }
  };

  const handleSelfiePasteBtn = async () => {
    const res = await readFilesFromClipboardButton(['images'], 'pasted_selfie', {
      onFallbackPick: () => selfieInputRef.current?.click(),
    });
    const img = res.files.find(isImageFile);
    if (img) applySelfieFile(img);
    else if (res.notice) setNotice(res.notice);
  };

  const pasteSelfieRef = useRef((files: File[]) => {
    const img = files.find(isImageFile);
    if (img) applySelfieFile(img);
  });
  pasteSelfieRef.current = (files: File[]) => {
    const img = files.find(isImageFile);
    if (img) applySelfieFile(img);
  };
  const pasteDupRef = useRef((files: File[]) => void runBrowserDuplicates(files));
  pasteDupRef.current = (files: File[]) => void runBrowserDuplicates(files);
  const pastePdfRef = useRef((files: File[]) => void ingestPdfFiles(files));
  pastePdfRef.current = (files: File[]) => void ingestPdfFiles(files);
  useEffect(() => {
    const offSelfie = registerPasteZone('extras', 'selfie', (files) => pasteSelfieRef.current(files), true);
    const offDup = registerPasteZone('extras', 'duplicates', (files) => pasteDupRef.current(files), false);
    const offPdf = registerPasteZone('extras', 'pdf', (files) => pastePdfRef.current(files), false);
    const offNotice = registerTabPasteNotice('extras', (msg) => {
      setError(null);
      setNotice(msg);
    });
    return () => {
      offSelfie();
      offDup();
      offPdf();
      offNotice();
    };
  }, []);

  const handleSelfieDrop = (e: DragEvent<HTMLElement>) => {
    e.preventDefault();
    const img = extractDroppedFiles(e).find(isImageFile);
    if (img) applySelfieFile(img);
  };

  const handleSelfieSearch = async () => {
    if (!selfieFile || !activeResult) return;
    setError(null);
    setNotice(null);
    setSearchingSelfie(true);
    try {
      if (activeBrowserRun || canSearchSelfie) {
        const res = await analyzeSingleImageInBrowser(selfieFile, 640);
        if (res.faces.length === 0) {
          setError('No clear face was detected in that selfie. Try a brighter, front-facing photo.');
          return;
        }
        const sortedFaces = [...res.faces].sort((a, b) => (b.face_size_px ?? 0) - (a.face_size_px ?? 0));
        const queryEmb = sortedFaces[0].embedding;
        const multiFaceNote =
          sortedFaces.length > 1
            ? ` (Found ${sortedFaces.length} faces in the selfie — matched the largest face.)`
            : '';
        const matched = matchSelfieEmbedding(queryEmb, activeResult, selfieThreshold);
        setSelfieMatches(matched.matches);
        setSelfieMatchedPeople(matched.matchedClusters);
        setNotice(
          matched.usedFallback
            ? `Searched ${clusters.length} person group(s) (summary match): found ${matched.matchedClusters.length} matching person(s) and ${matched.matches.length} photo(s).${multiFaceNote}`
            : `Searched ${clusters.length} people (${indexedFaceCount} indexed faces) with ${res.provider}: found ${matched.matches.length} matching photo(s).${multiFaceNote}`
        );
      } else if (backendOnline && activeRunId) {
        const res = await backendApi.selfieSearch(activeRunId, selfieFile, selfieThreshold);
        setSelfieMatches(
          res.matches.map((m) => ({
            photo_path: m.photo_path,
            similarity: m.similarity,
            det_score: m.det_score,
            source: 'face',
          }))
        );
        setSelfieMatchedPeople([]);
        setNotice(res.message ?? `Found ${res.matches.length} matching photo(s).`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Selfie search failed.');
    } finally {
      setSearchingSelfie(false);
    }
  };

  const runBrowserDuplicates = async (files: File[]) => {
    if (files.length === 0) return;
    setError(null);
    setDupScanError(null);
    setNotice(null);
    setDupScanNote(null);
    clearDupPreviews();
    let working = files;
    let zipSummary: string | null = null;
    if (files.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
      setNotice('Opening ZIP safely on your device...');
      try {
        const expanded = await expandZipFiles(files, ['images'], (p) => {
          setNotice(`Unpacking ${p.zipName} (${p.done}/${Math.max(1, p.total)}): ${p.currentName}`);
        });
        working = expanded.files;
        zipSummary = formatZipExpandSummary(expanded);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Could not open ZIP file.';
        setDupScanError(msg);
        setError(msg);
        return;
      }
    }
    const images = working.filter(isImageFile);
    if (images.length === 0) {
      const msg = `${zipSummary ? `${zipSummary} ` : ''}No supported images found in your selection.`;
      setDupScanError(msg);
      setError(msg);
      return;
    }
    try {
      const groups = await findBrowserDuplicates(images);
      const nextUrls: Record<string, Array<{ name: string; url: string }>> = {};
      const allocated: string[] = [];
      const byNameSize = new Map<string, File>();
      for (const f of images) byNameSize.set(`${f.name}:${f.size}`, f);
      for (const g of groups) {
        const previews: Array<{ name: string; url: string }> = [];
        for (const info of g.files.slice(0, 6)) {
          const match = byNameSize.get(`${info.name}:${info.size}`);
          if (match) {
            const url = URL.createObjectURL(match);
            allocated.push(url);
            previews.push({ name: info.name, url });
          }
        }
        if (previews.length > 0) nextUrls[g.sha256] = previews;
      }
      dupPreviewUrlsRef.current = allocated;
      setDupPreviewUrls(nextUrls);
      setDupCountScanned(images.length);
      setBrowserDupGroups(groups);
      setNotice(
        groups.length === 0
          ? `Scanned ${images.length} photo(s): No duplicates found.`
          : `Scanned ${images.length} photo(s): found ${groups.length} exact duplicate group(s).`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Duplicate scan failed.';
      setDupScanError(msg);
      setError(msg);
    }
  };

  const runSavedRunDuplicates = async (targetId?: string) => {
    setError(null);
    setDupScanError(null);
    setNotice(null);
    setDupScanNote(null);
    clearDupPreviews();
    const desiredId = targetId || selectedDupRunId;
    let targetRun: StoredBrowserRun | null =
      activeBrowserRun && (!desiredId || activeBrowserRun.id === desiredId) ? activeBrowserRun : null;

    if (!targetRun && desiredId) {
      setLoadingRun(true);
      try {
        targetRun = await getBrowserRun(desiredId);
        if (targetRun) onBrowserRunSelected?.(targetRun);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to load that saved run.';
        setDupScanError(msg);
        setError(msg);
        return;
      } finally {
        setLoadingRun(false);
      }
    }

    if (!targetRun) {
      const msg = 'No saved run is selected. Pick a saved run from the list or choose a folder/photos.';
      setDupScanError(msg);
      setError(msg);
      return;
    }

    const items = targetRun.items ?? [];
    if (items.length === 0) {
      const msg = `"${targetRun.name}" has no stored images or thumbnails to compare. Use Choose folder or Choose photos to scan the original files.`;
      setDupScanError(msg);
      setError(msg);
      return;
    }

    const thumbnailOnlyCount = items.filter((it) => it.isThumbnailOnly).length;
    const allocated: string[] = [];
    try {
      const buckets = new Map<string, Array<{ name: string; size: number; blob: Blob | null; isPreviewable: boolean }>>();
      let skippedCount = 0;
      for (const it of items) {
        let hash = it.sha256 || '';
        if (!hash && it.blob && it.blob.size > 0) {
          hash = await sha256Blob(it.blob);
        }
        if (!hash) {
          skippedCount += 1;
          continue;
        }
        const list = buckets.get(hash) ?? [];
        list.push({
          name: it.name,
          size: it.sizeBytes || it.blob?.size || 0,
          blob: it.blob && it.blob.size > 0 ? it.blob : null,
          isPreviewable: it.isPreviewable !== false,
        });
        buckets.set(hash, list);
      }
      const groups: BrowserDuplicateGroup[] = [];
      const nextUrls: Record<string, Array<{ name: string; url: string }>> = {};
      for (const [sha256, list] of buckets.entries()) {
        if (list.length > 1) {
          groups.push({
            sha256,
            count: list.length,
            wastedBytes: list.slice(1).reduce((acc, f) => acc + f.size, 0),
            files: list.map((f) => ({ name: f.name, size: f.size })),
          });
          const previews: Array<{ name: string; url: string }> = [];
          for (const entry of list.slice(0, 6)) {
            if (entry.blob && entry.isPreviewable) {
              const url = URL.createObjectURL(entry.blob);
              allocated.push(url);
              previews.push({ name: entry.name, url });
            }
          }
          if (previews.length > 0) nextUrls[sha256] = previews;
        }
      }
      dupPreviewUrlsRef.current = allocated;
      setDupPreviewUrls(nextUrls);
      setDupCountScanned(items.length - skippedCount);
      setBrowserDupGroups(groups);
      if (thumbnailOnlyCount > 0 || skippedCount > 0) {
        const parts: string[] = [];
        if (thumbnailOnlyCount > 0) {
          parts.push(
            `Compared saved hashes for ${thumbnailOnlyCount} thumbnail-only item(s) (no full local copy needed).`
          );
        }
        if (skippedCount > 0) {
          parts.push(`${skippedCount} item(s) had no readable hash/data and were skipped.`);
        }
        setDupScanNote(parts.join(' '));
      }
      setNotice(
        groups.length === 0
          ? `Scanned ${items.length - skippedCount} item(s) in "${targetRun.name}": No duplicates found.`
          : `Scanned ${items.length - skippedCount} item(s) in "${targetRun.name}": found ${groups.length} duplicate group(s).`
      );
    } catch (err) {
      for (const u of allocated) URL.revokeObjectURL(u);
      const msg = err instanceof Error ? err.message : 'Duplicate scan failed on saved run.';
      setDupScanError(msg);
      setError(msg);
    }
  };

  const handleComputeVideoTimeline = async () => {
    setError(null);
    setNotice(null);
    let targetRun: StoredBrowserRun | null = activeBrowserRun && isVideoRun ? activeBrowserRun : null;
    if ((!targetRun || (timelineRunId && targetRun.id !== timelineRunId)) && selectedTimelineRunId) {
      setLoadingRun(true);
      try {
        const loaded = await getBrowserRun(selectedTimelineRunId);
        if (!loaded) {
          setError('Could not load that saved video run from device storage.');
          return;
        }
        targetRun = loaded;
        onBrowserRunSelected?.(loaded);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load saved video run.');
        return;
      } finally {
        setLoadingRun(false);
      }
    }
    const targetResult = targetRun?.result ?? (isVideoRun ? activeResult : null);
    if (!targetResult) {
      setError('Pick a saved video run first, or extract and sort a video in the Video tab.');
      return;
    }
    const fpsToUse = targetRun?.videoFps && !timelineRunId ? targetRun.videoFps : timelineFps;
    const res = computeVideoTimelines(targetResult, fpsToUse);
    setTimelines(res);
    setNotice(`Computed timestamp ranges for ${res.length} person(s)${targetRun ? ` from "${targetRun.name}"` : ''}.`);
  };

  const handleDownloadDuplicateReport = () => {
    const report = browserDupGroups.map((g) => ({
      sha256: g.sha256,
      count: g.count,
      wasted_bytes: g.wastedBytes,
      files: g.files.map((f) => f.name),
    }));
    triggerBlobDownload(
      new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
      'facenest_duplicates_report.json'
    );
    setNotice('Downloaded duplicate report JSON.');
  };

  const handleSelectDuplicatesKeepFirst = () => {
    const next = new Set<string>();
    for (const g of browserDupGroups) {
      g.files.slice(1).forEach((f, i) => next.add(`${g.sha256}::${i + 1}::${f.name}`));
    }
    setSelectedDupRemoveIds(next);
    setNotice(`Selected ${next.size} duplicate copy/copies to remove (keeping the first in each group).`);
  };

  const handleExportRemovalList = () => {
    const names = Array.from(selectedDupRemoveIds).map((k) => k.split('::').slice(2).join('::'));
    triggerBlobDownload(
      new Blob([names.join('\n')], { type: 'text/plain' }),
      'facenest_duplicates_to_remove.txt'
    );
    setNotice(`Downloaded removal list (${names.length} file name(s)).`);
  };

  const handleExportCleanedZip = async () => {
    if (!activeBrowserRun) {
      handleExportRemovalList();
      return;
    }
    const removeNames = new Set(
      Array.from(selectedDupRemoveIds).map((k) => k.split('::').slice(2).join('::'))
    );
    const seen = new Set<string>();
    const entries: Array<{ name: string; data: Uint8Array }> = [];
    for (const it of activeBrowserRun.items) {
      if (!it.blob || it.blob.size === 0) continue;
      if (removeNames.has(it.name) && seen.has(it.sha256 || it.name)) continue;
      seen.add(it.sha256 || it.name);
      entries.push({ name: it.name, data: new Uint8Array(await it.blob.arrayBuffer()) });
    }
    triggerBlobDownload(
      createZipBlob(entries),
      `${sanitizeFilename(activeBrowserRun.name)}_cleaned.zip`
    );
    setNotice(`Exported cleaned ZIP with ${entries.length} unique file(s).`);
  };

  const handleExcludeSelectedBlurry = (photoPaths: string[]) => {
    if (!activeBrowserRun || photoPaths.length === 0) return;
    setHiddenBlurrySnapshot(activeBrowserRun.result);
    const dropSet = new Set(photoPaths);
    const filteredFaces = (activeBrowserRun.result.all_faces ?? []).filter((f) => !dropSet.has(f.photo_path));
    const keptFaceIds = new Set(filteredFaces.map((f) => f.face_id));
    const nextClusters = activeBrowserRun.result.clusters
      .map((c) => ({ ...c, face_ids: c.face_ids.filter((id) => keptFaceIds.has(id)) }))
      .filter((c) => c.face_ids.length > 0);
    const nextNoFace = (activeBrowserRun.result.no_face_paths ?? []).filter((p) => !dropSet.has(p));
    persistBrowserMutation(`Exclude ${photoPaths.length} blurry photo(s)`, {
      ...activeBrowserRun.result,
      all_faces: filteredFaces,
      clusters: nextClusters,
      no_face_paths: nextNoFace,
    });
    setNotice(`Excluded ${photoPaths.length} selected blurry photo(s) from this run view (originals untouched).`);
  };

  const handleRestoreBlurry = () => {
    if (!activeBrowserRun || !hiddenBlurrySnapshot) return;
    persistBrowserMutation('Restore blurry photos', hiddenBlurrySnapshot);
    setHiddenBlurrySnapshot(null);
    setNotice('Restored excluded blurry photos back into the run.');
  };

  const ingestPdfFiles = async (files: File[]) => {
    if (files.length === 0) return;
    let working = files;
    let zipSummary: string | null = null;
    if (files.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
      setNotice('Opening ZIP safely on your device...');
      try {
        const expanded = await expandZipFiles(files, ['images'], (p) => {
          setNotice(`Unpacking ${p.zipName} (${p.done}/${Math.max(1, p.total)}): ${p.currentName}`);
        });
        working = expanded.files;
        zipSummary = formatZipExpandSummary(expanded);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not open ZIP file.');
        return;
      }
    }
    const imgs = working.filter(isImageFile);
    if (imgs.length === 0) {
      setError(`${zipSummary ? `${zipSummary} ` : ''}No supported images found for the PDF.`);
      return;
    }
    setError(null);
    setPdfFiles((prev) => [...prev, ...imgs]);
    setNotice(`Added ${imgs.length} photo(s) for Contact Sheet PDF.${zipSummary ? ` ${zipSummary}` : ''}`);
  };

  const handlePdfFilesPicked = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
    await ingestPdfFiles(files);
  };

  const handleContactSheetPdf = async () => {
    setError(null);
    setNotice(null);
    const safeName = `${sanitizeFilename(pdfTitle || 'facenest_contact_sheet', 'facenest_contact_sheet')}.pdf`;

    if (pdfFiles.length > 0) {
      setPdfBusy(true);
      try {
        const items = pdfFiles.map((f) => ({ name: f.name, blob: f }));
        const out = await generateBrowserContactSheetPdf(items, pdfTitle.trim() || 'FaceNest Contact Sheet', 4, 5);
        triggerBlobDownload(out.blob, safeName);
        setNotice(`Generated & downloaded ${out.pages}-page PDF (${out.imageCount} images).`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'PDF generation failed.');
      } finally {
        setPdfBusy(false);
      }
      return;
    }

    if (activeBrowserRun) {
      const selectedCluster = selectedPersonId
        ? activeBrowserRun.result.clusters.find((c) => c.cluster_id === selectedPersonId)
        : undefined;
      const targetIds = selectedCluster
        ? selectedCluster.photo_paths ?? []
        : activeBrowserRun.items.map((it) => it.id);
      const items = targetIds
        .slice(0, 120)
        .map((id) => itemById.get(id))
        .filter((v): v is { name: string; blob: Blob; url: string } => Boolean(v))
        .map((v) => ({ name: v.name, blob: v.blob }));
      if (items.length === 0) {
        setError('No photos found in this run to export.');
        return;
      }
      setPdfBusy(true);
      try {
        const out = await generateBrowserContactSheetPdf(items, pdfTitle.trim() || 'FaceNest Contact Sheet', 4, 5);
        triggerBlobDownload(out.blob, safeName);
        setNotice(`Generated & downloaded ${out.pages}-page PDF (${out.imageCount} images) from active run.`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'PDF generation failed.');
      } finally {
        setPdfBusy(false);
      }
      return;
    }

    if (backendOnline && activeResult) {
      const imagePaths = selectedPersonId
        ? activeResult.clusters.find((x) => x.cluster_id === selectedPersonId)?.photo_paths ?? []
        : activeResult.clusters.flatMap((c) => c.photo_paths ?? []).slice(0, 200);
      setPdfBusy(true);
      try {
        const out = await backendApi.contactSheetPdf({
          image_paths: imagePaths,
          output_path: `${activeResult.output_dir}/${safeName}`,
          title: pdfTitle.trim() || 'FaceNest Contact Sheet',
          cols: 4,
          rows: 5,
        });
        triggerUrlDownload(mediaDownloadUrl(out.output_path), safeName);
        setNotice(`Downloaded ${out.pages}-page PDF (${out.image_count} images).`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'PDF generation failed.');
      } finally {
        setPdfBusy(false);
      }
    }
  };

  const handleHighlightVideo = async () => {
    if (!activeResult || clusters.length === 0) return;
    setError(null);
    setNotice(null);
    const cluster = clusters.find((c) => c.cluster_id === selectedPersonId) ?? clusters[0];
    const targetId = cluster.cluster_id;

    if (activeBrowserRun) {
      const blobs = (cluster.photo_paths ?? [])
        .map((pid) => itemById.get(pid)?.blob)
        .filter((b): b is Blob => Boolean(b));
      if (blobs.length === 0) {
        setError(`No stored photos found for ${cluster.name}.`);
        return;
      }
      setExportingReel(true);
      try {
        let musicFile: File | null = null;
        let musicLabel: string | null = null;
        if (reelMusicId.startsWith('custom:')) {
          const cid = reelMusicId.slice('custom:'.length);
          const customTrack = customAudioTracks.find((t) => t.id === cid) ?? null;
          if (customTrack) {
            musicFile = new File([customTrack.blob], customTrack.name, {
              type: customTrack.mimeType || customTrack.blob.type || 'audio/mpeg',
            });
            musicLabel = customTrack.name;
          }
        } else if (reelMusicId) {
          const selectedTrack = ROYALTY_FREE_TRACKS.find((t) => t.id === reelMusicId) ?? null;
          musicFile = selectedTrack ? await loadRoyaltyFreeTrackAsFile(selectedTrack) : null;
          musicLabel = selectedTrack?.title ?? null;
        }
        const musicVolume = musicFile ? 0.75 : 0;
        const renderStart = performance.now();
        let out: { blob: Blob; durationSeconds: number; mimeType: string; cancelled?: boolean };
        let encoderLabel = 'Hardware MP4 (WebCodecs)';
        let renderSec = 0;
        try {
          const hwOut = await renderBrowserSlideshowMp4WebCodecs(blobs.slice(0, 60), {
            secondsPerImage: 1.6,
            fadeSeconds: 0.35,
            resolution: '720p',
            musicFile,
            musicVolume,
          });
          out = hwOut;
          renderSec = hwOut.renderSeconds;
        } catch {
          try {
            encoderLabel = 'FFmpeg MP4';
            out = await renderBrowserSlideshowMp4Ffmpeg(blobs.slice(0, 60), {
              secondsPerImage: 1.6,
              fadeSeconds: 0.35,
              resolution: '720p',
              musicFile,
              musicVolume,
            });
            renderSec = Number(((performance.now() - renderStart) / 1000).toFixed(1));
          } catch {
            encoderLabel = 'Browser WebM';
            out = await renderBrowserSlideshowWebM(blobs.slice(0, 60), {
              secondsPerImage: 1.6,
              fadeSeconds: 0.35,
              resolution: '720p',
              musicFile,
              musicVolume,
            });
            renderSec = Number(((performance.now() - renderStart) / 1000).toFixed(1));
          }
        }
        const ext = out.mimeType.includes('mp4') ? 'mp4' : 'webm';
        const fname = `${sanitizeFilename(cluster.name)}_highlight.${ext}`;
        triggerBlobDownload(out.blob, fname);
        setNotice(
          `Exported highlight reel: ${fname} (${out.durationSeconds}s video${musicLabel ? ` with "${musicLabel}"` : ''} · rendered in ${renderSec}s via ${encoderLabel}).`
        );
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Highlight reel export failed.');
      } finally {
        setExportingReel(false);
      }
      return;
    }

    if (backendOnline && activeRunId) {
      try {
        const out = await backendApi.exportPersonVideo(activeRunId, targetId, {
          resolution: '1080p',
          seconds_per_image: 1.8,
          fade_seconds: 0.35,
        });
        const fname = `${sanitizeFilename(cluster.name)}_highlight.mp4`;
        triggerUrlDownload(mediaDownloadUrl(out.output_path), fname);
        setNotice(`Downloaded highlight video: ${fname}`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Highlight video export failed.');
      }
    }
  };

  const handleUndo = async () => {
    if (activeBrowserRun && activeBrowserRun.undoStack.length > 0) {
      const stack = [...activeBrowserRun.undoStack];
      const prev = stack.pop()!;
      onBrowserRunUpdated({
        ...activeBrowserRun,
        result: prev.result,
        undoStack: stack,
      });
      setNotice(`Undid: ${prev.action}`);
      return;
    }
    if (activeRunId && backendOnline) {
      try {
        const res = await backendApi.undoRun(activeRunId);
        if (res.ok && res.payload) {
          onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth ?? 0);
          setNotice(`Undid: ${res.undone_action ?? 'last action'}`);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Undo failed.');
      }
    }
  };

  const noRunReason = 'Sort a photo folder first or reopen a saved run from History.';

  return (
    <div className="space-y-10">
      <input
        ref={selfieInputRef}
        type="file"
        accept="image/*,.jfif,.jpe"
        className="sr-only"
        aria-label="Choose selfie input"
        onChange={handleSelfiePicked}
      />
      <input
        ref={dupFolderRef}
        type="file"
        multiple
        className="sr-only"
        aria-label="Choose duplicate folder input"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void runBrowserDuplicates(files);
        }}
      />
      <input
        ref={dupPhotosRef}
        type="file"
        accept="image/*,.jfif,.jpe,.zip,application/zip"
        multiple
        className="sr-only"
        aria-label="Choose duplicate photos input"
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void runBrowserDuplicates(files);
        }}
      />
      <input
        ref={pdfPhotosRef}
        type="file"
        accept="image/*,.jfif,.jpe,.zip,application/zip"
        multiple
        className="sr-only"
        aria-label="Choose PDF photos input"
        onChange={(e) => void handlePdfFilesPicked(e)}
      />

      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            Tools &amp; Extras
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Find, clean, print, and curate.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Every tool runs directly inside your browser — including selfie search, blur &amp; duplicate detection, Contact Sheet PDFs, together albums, timelines, and highlight reels — even on runs reopened from History.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 self-start">
          {hiddenBlurrySnapshot && activeBrowserRun && (
            <button
              type="button"
              onClick={handleRestoreBlurry}
              className="px-3.5 py-2 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Restore blurry photos
            </button>
          )}
          {undoDepth > 0 && (
            <button
              type="button"
              onClick={handleUndo}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Undo ({undoDepth})
            </button>
          )}
        </div>
      </section>

      {/* Saved run picker */}
      <section className="fn-card p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] font-medium">
            Active saved run
          </p>
          <p className="text-sm font-medium truncate mt-0.5">
            {activeBrowserRun
              ? `${activeBrowserRun.name} · ${activeBrowserRun.items.length} item(s) · ${activeBrowserRun.result.clusters.length} people`
              : activeResult
                ? `Loaded run · ${activeResult.clusters.length} people`
                : 'No saved run selected'}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0 w-full sm:w-auto">
          <select
            value={activeBrowserRun?.id ?? ''}
            disabled={loadingRun || savedRuns.length === 0}
            onChange={(e) => void handleSelectSavedRun(e.target.value)}
            aria-label="Pick a saved run for Extras tools"
            className="flex-1 sm:flex-none min-w-[200px] max-w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-xs"
          >
            <option value="">
              {savedRuns.length === 0 ? 'No saved runs yet' : 'Choose a saved run...'}
            </option>
            {savedRuns.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} ({r.runType === 'video' ? 'video' : 'photos'} · {r.peopleCount} people)
              </option>
            ))}
          </select>
          {loadingRun && <span className="text-xs text-[var(--fn-muted)]">Loading...</span>}
        </div>
      </section>

      {error && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[var(--fn-accent)] px-4 py-3 text-sm">
          {error}
        </div>
      )}
      {notice && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[#2E7D4F] px-4 py-3 text-sm">
          {notice}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Selfie Search */}
        <section
          tabIndex={0}
          onMouseEnter={() => markPasteZoneActive('extras', 'selfie')}
          onFocus={() => markPasteZoneActive('extras', 'selfie')}
          onClick={() => markPasteZoneActive('extras', 'selfie')}
          onPaste={handleSelfiePaste}
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleSelfieDrop}
          className="fn-card p-6 space-y-4 focus:outline-none focus:ring-1 focus:ring-[var(--fn-accent)]"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Search className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Find person by selfie</h2>
            </div>
            <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
              {clusters.length} people · {indexedFaceCount} indexed faces
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => selfieInputRef.current?.click()}
              className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-3.5 h-3.5" /> Choose selfie
            </button>
            <button
              type="button"
              onClick={() => void handleSelfiePasteBtn()}
              className="px-3 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <ClipboardPaste className="w-3.5 h-3.5" /> Paste
            </button>
            {selfieFile && <span className="text-xs text-[var(--fn-muted)] truncate max-w-[200px]">{selfieFile.name}</span>}
          </div>
          {selfieFile && (
            <div className="flex items-center gap-3 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2.5">
              {selfiePreviewUrl ? (
                <img
                  src={selfiePreviewUrl}
                  alt={selfieFile.name || 'Selected selfie preview'}
                  className="w-20 h-20 object-cover border border-[var(--fn-border)] bg-[var(--fn-card)] shrink-0"
                  onError={() => {
                    if (isHeicFileOrName({ name: selfieFile.name, mimeType: selfieFile.type })) {
                      void convertHeicBlobToJpeg(selfieFile).then((jpegBlob) => {
                        if (jpegBlob) {
                          setSelfiePreviewUrl(URL.createObjectURL(jpegBlob));
                        } else {
                          setSelfiePreviewUrl(null);
                          setNotice(getUnpreviewableReason(selfieFile.name, selfieFile.type, true));
                        }
                      });
                    } else {
                      setSelfiePreviewUrl(null);
                      setNotice(`Could not show preview for "${selfieFile.name}". You can still press Search or pick a JPG/PNG copy.`);
                    }
                  }}
                />
              ) : (
                <div className="w-20 h-20 border border-[var(--fn-border)] bg-[var(--fn-card)] shrink-0 flex items-center justify-center text-[10px] text-[var(--fn-muted)] text-center px-1">
                  Preview unavailable
                </div>
              )}
              <div className="min-w-0 flex-1 space-y-1 text-xs">
                <p className="font-medium truncate">{selfieFile.name}</p>
                <p className="text-[11px] text-[var(--fn-muted)]">
                  {selfiePreviewUrl
                    ? 'Selfie preview ready — press Search to match.'
                    : 'Selected — press Search to match, or pick a JPG/PNG for preview.'}
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setSelfieFile(null);
                    setSelfiePreviewUrl(null);
                    setSelfieMatches([]);
                    setSelfieMatchedPeople([]);
                  }}
                  className="text-[11px] text-[var(--fn-accent)] inline-flex items-center gap-1 cursor-pointer"
                >
                  <X className="w-3 h-3" /> Remove selfie
                </button>
              </div>
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2 text-xs">
              <span className="text-[var(--fn-muted)]">Match</span>
              <input
                type="range"
                min={0.25}
                max={0.85}
                step={0.01}
                value={selfieThreshold}
                onChange={(e) => setSelfieThreshold(Number(e.target.value))}
                className="w-24 fn-range"
              />
              <span className="tabular-nums">{selfieThreshold.toFixed(2)}</span>
            </div>
            <button
              type="button"
              disabled={!selfieFile || !canSearchSelfie || searchingSelfie}
              onClick={handleSelfieSearch}
              className="px-4 py-2 min-h-[42px] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              {searchingSelfie ? 'Matching...' : 'Search'}
            </button>
          </div>
          {(!selfieFile || !canSearchSelfie || searchingSelfie) && (
            <p className="text-[11px] text-[var(--fn-muted)]">
              {searchingSelfie
                ? 'Search disabled: matching selfie against indexed faces...'
                : !canSearchSelfie
                  ? `Search disabled: ${noRunReason}`
                  : 'Search disabled: choose a selfie image above first.'}
            </p>
          )}
          {selfieMatchedPeople.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-1 text-xs">
              {selfieMatchedPeople.map((p) => (
                <span
                  key={p.cluster_id}
                  className="px-2 py-1 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[11px] tabular-nums"
                >
                  {p.name} · {(p.similarity * 100).toFixed(0)}%
                </span>
              ))}
            </div>
          )}
          {selfieMatches.length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5 pt-2">
              {selfieMatches.slice(0, 12).map((m) => {
                const thumb = resolveThumbUrl(m.photo_path);
                const nat = selfieNaturalDims[m.photo_path];
                let boxStyle: { left: string; top: string; width: string; height: string } | null = null;
                if (m.bbox_norm && m.bbox_norm.length === 4) {
                  const [x1, y1, x2, y2] = m.bbox_norm;
                  boxStyle = {
                    left: `${Math.max(0, x1 * 100)}%`,
                    top: `${Math.max(0, y1 * 100)}%`,
                    width: `${Math.max(2, (x2 - x1) * 100)}%`,
                    height: `${Math.max(2, (y2 - y1) * 100)}%`,
                  };
                } else if (m.bbox && m.bbox.length === 4 && nat && nat.w > 0 && nat.h > 0) {
                  const [x1, y1, x2, y2] = m.bbox;
                  boxStyle = {
                    left: `${Math.max(0, (x1 / nat.w) * 100)}%`,
                    top: `${Math.max(0, (y1 / nat.h) * 100)}%`,
                    width: `${Math.max(2, ((x2 - x1) / nat.w) * 100)}%`,
                    height: `${Math.max(2, ((y2 - y1) / nat.h) * 100)}%`,
                  };
                }
                const totalFaces = m.total_faces_in_photo ?? 1;
                return (
                  <div key={`${m.photo_path}:${m.matched_face_id ?? ''}`} className="border border-[var(--fn-border)] p-1.5 bg-[var(--fn-surface)] space-y-1">
                    {thumb ? (
                      <div className="relative w-full aspect-square bg-black/5 overflow-hidden flex items-center justify-center">
                        <div className="relative max-w-full max-h-full inline-flex items-center justify-center">
                          <img
                            decoding="async"
                            src={thumb}
                            alt={m.person_name || m.photo_path}
                            onLoad={(e) => {
                              const img = e.currentTarget;
                              if (img.naturalWidth > 0 && img.naturalHeight > 0 && !selfieNaturalDims[m.photo_path]) {
                                setSelfieNaturalDims((prev) => ({
                                  ...prev,
                                  [m.photo_path]: { w: img.naturalWidth, h: img.naturalHeight },
                                }));
                              }
                            }}
                            className="max-w-full max-h-full object-contain block"
                          />
                          {boxStyle && (
                            <span
                              aria-label="Matched face location"
                              style={boxStyle}
                              className="pointer-events-none absolute border-2 border-[var(--fn-accent)] shadow-[0_0_0_1px_rgba(255,255,255,0.85)]"
                            />
                          )}
                        </div>
                      </div>
                    ) : (
                      <div className="aspect-square flex items-center justify-center p-1 text-[10px] text-[var(--fn-muted)] text-center break-all">
                        {m.person_name || m.photo_path}
                      </div>
                    )}
                    <div className="text-[10px] leading-tight text-center space-y-0.5">
                      <p className="font-medium truncate tabular-nums">
                        {m.person_name ? `${m.person_name} · ` : ''}{(m.similarity * 100).toFixed(0)}% match
                      </p>
                      {totalFaces >= 2 && (
                        <p className="text-[var(--fn-muted)] tabular-nums">
                          Matched 1 of {totalFaces} faces
                        </p>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Duplicate Finder */}
        <section
          tabIndex={0}
          onMouseEnter={() => markPasteZoneActive('extras', 'duplicates')}
          onFocus={() => markPasteZoneActive('extras', 'duplicates')}
          onClick={() => markPasteZoneActive('extras', 'duplicates')}
          onPaste={(e) => {
            const pasted = extractFilesFromClipboardEvent(e, 'pasted_dup');
            if (pasted.length > 0) {
              e.preventDefault();
              void runBrowserDuplicates(pasted);
            }
          }}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const dropped = extractDroppedFiles(e);
            if (dropped.length > 0) void runBrowserDuplicates(dropped);
          }}
          className="fn-card p-6 space-y-4 focus:outline-none focus:ring-1 focus:ring-[var(--fn-accent)]"
        >
          <div className="flex items-center gap-2">
            <Copy className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Duplicate finder</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {savedRuns.length > 0 && (
              <select
                value={selectedDupRunId}
                onChange={(e) => setDupRunId(e.target.value)}
                aria-label="Choose saved run to scan for duplicates"
                className="flex-1 min-w-[160px] max-w-full bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2 text-xs"
              >
                {savedRuns.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} ({r.totalItems} items)
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              disabled={loadingRun || (!selectedDupRunId && !activeBrowserRun)}
              onClick={() => void runSavedRunDuplicates(selectedDupRunId)}
              className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
            >
              <Copy className="w-3.5 h-3.5" /> Scan saved run
            </button>
            <button
              type="button"
              onClick={() => dupFolderRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <FolderOpen className="w-3.5 h-3.5" /> Choose folder
            </button>
            <button
              type="button"
              onClick={() => dupPhotosRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-3.5 h-3.5" /> Choose photos
            </button>
            <button
              type="button"
              onClick={async () => {
                markPasteZoneActive('extras', 'duplicates');
                const res = await readFilesFromClipboardButton(['images', 'zips'], 'pasted_dup', {
                  onFallbackPick: () => dupPhotosRef.current?.click(),
                });
                if (res.files.length > 0) void runBrowserDuplicates(res.files);
                else if (res.notice) setNotice(res.notice);
              }}
              className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <ClipboardPaste className="w-3.5 h-3.5" /> Paste
            </button>
          </div>
          <p className="text-[11px] text-[var(--fn-muted)]">
            {buildUnsupportedPasteNote(['images', 'zips'])}
          </p>
          {savedRuns.length === 0 && !activeBrowserRun && (
            <p className="text-[11px] text-[var(--fn-muted)]">
              Scan saved run disabled: {noRunReason}
            </p>
          )}
          {dupScanError && (
            <p className="text-[11px] text-[var(--fn-accent)] font-medium leading-relaxed">{dupScanError}</p>
          )}
          {dupScanNote && (
            <p className="text-[11px] text-[var(--fn-muted)] leading-relaxed">{dupScanNote}</p>
          )}

          {dupCountScanned > 0 && (
            <div className="space-y-3 text-xs border-t border-[var(--fn-border)] pt-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">
                  {browserDupGroups.length === 0
                    ? `No duplicates found in ${dupCountScanned} scanned photo(s)`
                    : `${browserDupGroups.length} duplicate group(s) in ${dupCountScanned} scanned photo(s)`}
                </span>
                {browserDupGroups.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={handleSelectDuplicatesKeepFirst}
                      className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[11px] cursor-pointer"
                    >
                      Select duplicates (keep first)
                    </button>
                    {selectedDupRemoveIds.size > 0 && (
                      <>
                        <button
                          type="button"
                          onClick={() => void handleExportCleanedZip()}
                          className="px-2.5 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" /> Export cleaned ZIP ({selectedDupRemoveIds.size} removed)
                        </button>
                        <button
                          type="button"
                          onClick={handleExportRemovalList}
                          className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] text-[11px] cursor-pointer"
                        >
                          Removal list
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      onClick={handleDownloadDuplicateReport}
                      className="text-[var(--fn-accent)] inline-flex items-center gap-1 font-medium cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" /> Report
                    </button>
                  </div>
                )}
              </div>
              {browserDupGroups.length > 0 ? (
                <div className="max-h-64 overflow-y-auto space-y-2.5">
                  {browserDupGroups.map((g) => {
                    const previews = dupPreviewUrls[g.sha256] ?? [];
                    return (
                      <div key={g.sha256} className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2.5 space-y-2">
                        <p className="text-[11px] text-[var(--fn-ink)] break-words">
                          <strong className="font-medium tabular-nums">{g.count}×</strong>{' '}
                          <span className="text-[var(--fn-muted)] tabular-nums">({formatBytes(g.wastedBytes)} extra)</span>
                        </p>
                        <div className="space-y-1">
                          {g.files.map((f, idx) => {
                            const key = `${g.sha256}::${idx}::${f.name}`;
                            const checked = selectedDupRemoveIds.has(key);
                            return (
                              <label key={key} className="flex items-center gap-2 text-[11px] cursor-pointer">
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={(e) => {
                                    setSelectedDupRemoveIds((prev) => {
                                      const next = new Set(prev);
                                      if (e.target.checked) next.add(key);
                                      else next.delete(key);
                                      return next;
                                    });
                                  }}
                                  className="accent-[var(--fn-accent)]"
                                />
                                <span className={`truncate ${checked ? 'line-through text-[var(--fn-muted)]' : ''}`}>{f.name}</span>
                                {idx === 0 && <span className="text-[10px] text-[var(--fn-muted)]">(original)</span>}
                              </label>
                            );
                          })}
                        </div>
                        {previews.length > 0 && (
                          <div className="flex flex-wrap gap-2">
                            {previews.map((p, idx) => (
                              <figure key={`${g.sha256}-${idx}`} className="w-16 space-y-0.5">
                                <img
                                  src={p.url}
                                  alt={p.name}
                                  className="w-16 h-16 object-cover border border-[var(--fn-border)] bg-[var(--fn-card)]"
                                  decoding="async"
                                />
                                <figcaption className="text-[9px] text-[var(--fn-muted)] truncate">{p.name}</figcaption>
                              </figure>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="text-[11px] text-[var(--fn-muted)]">
                  Every scanned image has a unique fingerprint.
                </p>
              )}
            </div>
          )}
        </section>

        {/* Find Blurry Photos (whole-photo + face sharpness, grid, full-screen, slider, Select All) */}
        <FindBlurPanel
          activeResult={activeResult}
          activeBrowserRun={activeBrowserRun}
          blurThreshold={blurThreshold}
          onBlurThresholdChange={setBlurThreshold}
          resolveThumbUrl={resolveThumbUrl}
          onExcludeSelectedFromRun={handleExcludeSelectedBlurry}
          canRestoreBlurry={Boolean(hiddenBlurrySnapshot && activeBrowserRun)}
          onRestoreBlurry={handleRestoreBlurry}
          onNotice={setNotice}
          onError={setError}
        />

        {/* Best Shots & Contact Sheet PDF */}
        <section
          tabIndex={0}
          onMouseEnter={() => markPasteZoneActive('extras', 'pdf')}
          onFocus={() => markPasteZoneActive('extras', 'pdf')}
          onClick={() => markPasteZoneActive('extras', 'pdf')}
          onPaste={(e) => {
            const pasted = extractFilesFromClipboardEvent(e, 'pasted_pdf');
            if (pasted.length > 0) {
              e.preventDefault();
              void ingestPdfFiles(pasted);
            }
          }}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const dropped = extractDroppedFiles(e);
            if (dropped.length > 0) void ingestPdfFiles(dropped);
          }}
          className="fn-card p-6 space-y-4 focus:outline-none focus:ring-1 focus:ring-[var(--fn-accent)]"
        >
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Best shots &amp; contact sheet PDF</h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => pdfPhotosRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-3.5 h-3.5" /> Choose photos for PDF
            </button>
            <button
              type="button"
              onClick={async () => {
                markPasteZoneActive('extras', 'pdf');
                const res = await readFilesFromClipboardButton(['images', 'zips'], 'pasted_pdf', {
                  onFallbackPick: () => pdfPhotosRef.current?.click(),
                });
                if (res.files.length > 0) await ingestPdfFiles(res.files);
                else if (res.notice) setNotice(res.notice);
              }}
              className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <ClipboardPaste className="w-3.5 h-3.5" /> Paste
            </button>
            <button
              type="button"
              disabled={!hasActiveFaces}
              onClick={() => {
                if (!activeResult) return;
                const rankedAll = computeAllRankedShots(activeResult);
                setAllRankedShots(rankedAll);
                setBestShots(rankedAll.map((r) => r.shots[0]).filter(Boolean));
                setNotice(`Ranked ALL photos for ${rankedAll.length} person(s) by sharpness, eyes, smile, pose, light, and framing.`);
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
            >
              Rank best shots
            </button>
          </div>
          <p className="text-[11px] text-[var(--fn-muted)]">
            {buildUnsupportedPasteNote(['images', 'zips'])}
          </p>
          {!hasActiveFaces && (
            <p className="text-[11px] text-[var(--fn-muted)]">
              Rank best shots needs an active sorted run. Contact Sheet PDF works anytime with picked photos.
            </p>
          )}
          {pdfFiles.length > 0 && (
            <p className="text-xs text-[var(--fn-muted)] tabular-nums">
              {pdfFiles.length} picked photo(s) ready for PDF export.
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              value={pdfTitle}
              onChange={(e) => setPdfTitle(e.target.value)}
              placeholder="PDF title"
              className="flex-1 min-w-[140px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-1.5 text-xs"
            />
            <button
              type="button"
              disabled={pdfBusy || (pdfFiles.length === 0 && !activeResult)}
              onClick={handleContactSheetPdf}
              className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
            >
              <FileText className="w-3.5 h-3.5" /> {pdfBusy ? 'Building PDF...' : 'Download PDF'}
            </button>
          </div>
          {(pdfBusy || (pdfFiles.length === 0 && !activeResult)) && (
            <p className="text-[11px] text-[var(--fn-muted)]">
              {pdfBusy
                ? 'Generating PDF pages in your browser...'
                : 'Disabled: choose photos for the PDF or sort/reopen a run first.'}
            </p>
          )}
          {allRankedShots.length > 0 ? (
            <div className="space-y-4 pt-2 max-h-96 overflow-y-auto pr-1">
              {allRankedShots.map((person) => (
                <div key={person.cluster_id} className="space-y-2 border-t border-[var(--fn-border)] pt-2">
                  <p className="text-xs font-medium">
                    {person.name} <span className="text-[var(--fn-muted)] font-normal">({person.shots.length} photo(s), best → worst)</span>
                  </p>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                    {person.shots.map((b, rank) => {
                      const url = resolveThumbUrl(b.photo_path);
                      const bd = b.breakdown;
                      return (
                        <div key={`${person.cluster_id}-${b.face_id ?? b.photo_path}-${rank}`} className="border border-[var(--fn-border)] p-1.5 space-y-1">
                          {!url || brokenThumbs.has(url) ? (
                            <div className="aspect-[4/5] w-full bg-[var(--fn-surface)] flex items-center justify-center text-xs text-[var(--fn-muted)] font-medium">
                              #{rank + 1}
                            </div>
                          ) : (
                            <img
                              decoding="async"
                              src={url}
                              alt={`${b.name} #${rank + 1}`}
                              onError={() =>
                                setBrokenThumbs((prev) => {
                                  const next = new Set(prev);
                                  next.add(url);
                                  return next;
                                })
                              }
                              className="aspect-[4/5] object-cover w-full"
                            />
                          )}
                          <p className="text-[10px] font-medium tabular-nums">
                            #{rank + 1} · Total {(b.quality_score * 100).toFixed(0)}%
                          </p>
                          {bd && (
                            <p className="text-[9px] leading-tight text-[var(--fn-muted)] tabular-nums">
                              Sharp {Math.round(bd.sharpness * 100)} · Eyes {Math.round(bd.openEyes * 100)} · Smile {Math.round(bd.smile * 100)} · Pose {Math.round(bd.pose * 100)} · Light {Math.round(bd.light * 100)} · Frame {Math.round(bd.framing * 100)}
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : bestShots.length > 0 && (
            <div className="grid grid-cols-3 sm:grid-cols-4 gap-2 pt-2">
              {bestShots.map((b) => {
                const url = resolveThumbUrl(b.photo_path);
                return (
                  <div key={b.cluster_id} className="border border-[var(--fn-border)] p-1">
                    {!url || brokenThumbs.has(url) ? (
                      <div className="aspect-[4/5] w-full bg-[var(--fn-surface)] flex items-center justify-center text-xs text-[var(--fn-muted)] font-medium">
                        {b.name.slice(0, 2).toUpperCase()}
                      </div>
                    ) : (
                      <img decoding="async" src={url} alt={b.name} className="aspect-[4/5] object-cover w-full" />
                    )}
                    <p className="text-[11px] font-medium truncate mt-1">{b.name}</p>
                    <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">Score {b.quality_score.toFixed(2)}</p>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Who Appears Together */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Who appears together</h2>
            </div>
            <button
              type="button"
              disabled={!hasActiveFaces}
              onClick={() => {
                if (!activeResult) return;
                const albums = computeTogetherAlbums(activeResult);
                setTogetherAlbums(albums);
                setNotice(`Found ${albums.length} shared pair album(s).`);
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
            >
              Build albums
            </button>
          </div>
          {togetherAlbums.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">
              {hasActiveFaces
                ? 'Tap Build albums to find photos containing two or more people together.'
                : noRunReason}
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3 max-h-60 overflow-y-auto">
              {togetherAlbums.map((alb) => {
                const url = alb.photo_paths[0] ? resolveThumbUrl(alb.photo_paths[0]) : '';
                return (
                  <div key={alb.album_id} className="border border-[var(--fn-border)] p-2">
                    {url && !brokenThumbs.has(url) ? (
                      <img
                        decoding="async"
                        src={url}
                        alt={alb.title}
                        onError={() =>
                          setBrokenThumbs((prev) => {
                            const next = new Set(prev);
                            next.add(url);
                            return next;
                          })
                        }
                        className="aspect-video object-cover w-full mb-1.5"
                      />
                    ) : (
                      <div className="aspect-video w-full bg-[var(--fn-surface)] flex items-center justify-center text-[11px] text-[var(--fn-muted)] mb-1.5">
                        {alb.photo_count} shared
                      </div>
                    )}
                    <p className="text-xs font-medium truncate">{alb.title}</p>
                    <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">{alb.photo_count} shared</p>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Video Person Timeline */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Clock className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Video person timeline</h2>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {savedVideoRuns.length > 0 && (
                <select
                  value={selectedTimelineRunId}
                  onChange={(e) => setTimelineRunId(e.target.value)}
                  aria-label="Choose saved video run for timeline"
                  className="max-w-[200px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-1.5 text-xs"
                >
                  {savedVideoRuns.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name} ({r.peopleCount} people)
                    </option>
                  ))}
                </select>
              )}
              <input
                type="number"
                value={timelineFps}
                min={0.1}
                max={120}
                step={0.1}
                onChange={(e) => setTimelineFps(Math.max(0.1, Number(e.target.value) || 1))}
                className="w-16 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1.5 text-xs tabular-nums"
                aria-label="Video FPS"
              />
              {savedVideoRuns.length > 0 || (hasActiveFaces && isVideoRun) ? (
                <button
                  type="button"
                  disabled={loadingRun}
                  onClick={() => void handleComputeVideoTimeline()}
                  className="px-3.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
                >
                  Compute
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => onOpenVideoTab?.()}
                  className="px-3.5 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Film className="w-3.5 h-3.5" /> Open Video tab
                </button>
              )}
            </div>
          </div>
          {timelines.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">
              {savedVideoRuns.length === 0 && !isVideoRun
                ? 'No sorted video run yet. Open the Video tab to extract and sort frames from a video.'
                : 'Pick a saved video run above and tap Compute to see timestamp ranges for every person.'}
            </p>
          ) : (
            <div className="space-y-3 max-h-56 overflow-y-auto text-xs">
              {timelines.map((t) => (
                <div key={t.cluster_id} className="border border-[var(--fn-border)] p-2.5 space-y-1">
                  <div className="flex justify-between font-medium">
                    <span>{t.name}</span>
                    <span className="tabular-nums text-[var(--fn-muted)]">
                      {t.total_duration_seconds}s ({t.total_frames_present} frames)
                    </span>
                  </div>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                    {t.segments.map((s) => `${s.start_seconds}s–${s.end_seconds}s`).join(' · ')}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Upgrade 3: Timeline by date */}
        <section className="fn-card p-6 space-y-4 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Calendar className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Timeline by date</h2>
            </div>
            <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
              {dateTimelineBuckets.length} date bucket(s)
            </span>
          </div>
          {dateTimelineBuckets.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">{noRunReason}</p>
          ) : (
            <div className="space-y-4 max-h-96 overflow-y-auto pr-1">
              {dateTimelineBuckets.map((bucket) => (
                <div key={bucket.dateKey} className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-medium">{bucket.label}</span>
                    <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                      {bucket.photoCount} photo(s){bucket.peopleNames.length > 0 ? ` · ${bucket.peopleNames.join(', ')}` : ''}
                    </span>
                  </div>
                  <div className="flex gap-2 overflow-x-auto pb-1">
                    {bucket.photoIds.slice(0, 12).map((pid) => {
                      const url = resolveThumbUrl(pid);
                      return url ? (
                        <img
                          key={pid}
                          src={url}
                          alt={pid}
                          loading="lazy"
                          decoding="async"
                          className="w-16 h-16 object-cover border border-[var(--fn-border)] shrink-0 bg-[var(--fn-card)]"
                        />
                      ) : null;
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Merge, Rename & Highlight Video with always-visible People List */}
        <section className="fn-card p-6 space-y-5 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <GitMerge className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Merge, rename &amp; highlight video</h2>
            </div>
            <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
              {clusters.length} {clusters.length === 1 ? 'person' : 'people'} in active run
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-5">
            {/* Scrollable All People list directly beside Rename & Merge */}
            <div className="md:col-span-5 border border-[var(--fn-border)] bg-[var(--fn-surface)] flex flex-col max-h-[340px]">
              <div className="px-3 py-2 border-b border-[var(--fn-border)] flex items-center justify-between text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                <span>All people ({clusters.length})</span>
                <span>Tap to select</span>
              </div>
              {clusters.length === 0 ? (
                <p className="p-4 text-xs text-[var(--fn-muted)]">
                  {noRunReason}
                </p>
              ) : (
                <div className="divide-y divide-[var(--fn-border)] overflow-y-auto flex-1">
                  {clusters.map((c) => {
                    const thumbPath = c.photo_paths?.[0] ?? '';
                    const thumbUrl = thumbPath ? resolveThumbUrl(thumbPath) : '';
                    const isSelected = selectedPersonId === c.cluster_id;
                    const isKeep = mergeTarget === c.cluster_id;
                    const isFold = mergeSource === c.cluster_id;
                    return (
                      <div
                        key={c.cluster_id}
                        className={`flex items-center gap-2.5 p-2.5 text-xs ${
                          isSelected ? 'bg-[var(--fn-card)] ring-1 ring-inset ring-[var(--fn-accent)]' : ''
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedPersonId(c.cluster_id);
                            setRenameText(c.name);
                          }}
                          className="flex items-center gap-2.5 flex-1 min-w-0 text-left cursor-pointer min-h-[40px]"
                        >
                          {thumbUrl && !brokenThumbs.has(thumbUrl) ? (
                            <img
                              decoding="async"
                              src={thumbUrl}
                              alt={c.name}
                              onError={() =>
                                setBrokenThumbs((prev) => {
                                  const next = new Set(prev);
                                  next.add(thumbUrl);
                                  return next;
                                })
                              }
                              className="w-10 h-10 object-cover border border-[var(--fn-border)] shrink-0"
                            />
                          ) : (
                            <span className="w-10 h-10 bg-[var(--fn-bg)] border border-[var(--fn-border)] flex items-center justify-center text-[11px] font-medium text-[var(--fn-muted)] shrink-0">
                              {c.name.slice(0, 2).toUpperCase()}
                            </span>
                          )}
                          <span className="min-w-0 flex-1">
                            <span className="font-medium block truncate">{c.name}</span>
                            <span className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                              {c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length} photo(s)
                            </span>
                          </span>
                        </button>
                        <div className="flex flex-col gap-1 shrink-0">
                          <button
                            type="button"
                            onClick={() => setMergeTarget(c.cluster_id)}
                            className={`px-2 py-0.5 border text-[10px] font-medium cursor-pointer ${
                              isKeep
                                ? 'border-[var(--fn-ink)] bg-[var(--fn-ink)] text-[var(--fn-bg)]'
                                : 'border-[var(--fn-border)] text-[var(--fn-muted)] hover:border-[var(--fn-ink)]'
                            }`}
                          >
                            Keep
                          </button>
                          <button
                            type="button"
                            onClick={() => setMergeSource(c.cluster_id)}
                            className={`px-2 py-0.5 border text-[10px] font-medium cursor-pointer ${
                              isFold
                                ? 'border-[var(--fn-accent)] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                                : 'border-[var(--fn-border)] text-[var(--fn-muted)] hover:border-[var(--fn-accent)]'
                            }`}
                          >
                            Fold
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Right Column: Rename, Merge & Highlight Video actions */}
            <div className="md:col-span-7 space-y-4">
              <div className="flex flex-wrap gap-2 text-xs">
                <select
                  value={selectedPersonId}
                  onChange={(e) => setSelectedPersonId(e.target.value)}
                  className="flex-1 min-w-[130px] min-h-[42px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
                >
                  <option value="">Choose person...</option>
                  {clusters.map((c) => (
                    <option key={c.cluster_id} value={c.cluster_id}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <input
                  type="text"
                  value={renameText}
                  onChange={(e) => setRenameText(e.target.value)}
                  placeholder="New name"
                  className="flex-1 min-w-[130px] min-h-[42px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
                />
                <button
                  type="button"
                  disabled={!activeResult || !selectedPersonId || !renameText.trim()}
                  onClick={async () => {
                    if (!selectedPersonId || !activeResult) return;
                    const cleanName = renameText.trim();
                    const targetCluster = activeResult.clusters.find((c) => c.cluster_id === selectedPersonId);
                    if (activeBrowserRun) {
                      if (targetCluster?.centroid?.length) {
                        rememberKnownPerson(cleanName, targetCluster.centroid, targetCluster.face_ids.length);
                      }
                      persistBrowserMutation(
                        `Rename to ${cleanName}`,
                        renameEngineCluster(activeBrowserRun.result, selectedPersonId, cleanName)
                      );
                      setRenameText('');
                      setNotice(`Renamed to "${cleanName}" — remembered across future sorts.`);
                    } else if (backendOnline && activeRunId) {
                      const res = await backendApi.renameCluster(activeRunId, selectedPersonId, cleanName);
                      onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
                      setRenameText('');
                    }
                  }}
                  className="px-4 py-2 min-h-[42px] bg-[var(--fn-ink)] text-[var(--fn-bg)] font-medium disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
                >
                  Rename
                </button>
              </div>
              {(!activeResult || !selectedPersonId || !renameText.trim()) && (
                <p className="text-[11px] text-[var(--fn-muted)]">
                  {!activeResult
                    ? `Rename disabled: ${noRunReason}`
                    : !selectedPersonId
                      ? 'Rename disabled: pick a person from the list or dropdown.'
                      : 'Rename disabled: enter a new name.'}
                </p>
              )}

              <div className="flex flex-wrap gap-2 text-xs pt-3 border-t border-[var(--fn-border)]">
                <select
                  value={mergeTarget}
                  onChange={(e) => setMergeTarget(e.target.value)}
                  className="flex-1 min-w-[130px] min-h-[42px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
                >
                  <option value="">Keep...</option>
                  {clusters.map((c) => (
                    <option key={c.cluster_id} value={c.cluster_id}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <select
                  value={mergeSource}
                  onChange={(e) => setMergeSource(e.target.value)}
                  className="flex-1 min-w-[130px] min-h-[42px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
                >
                  <option value="">Fold in...</option>
                  {clusters.map((c) => (
                    <option key={c.cluster_id} value={c.cluster_id}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={!activeResult || !mergeTarget || !mergeSource || mergeTarget === mergeSource}
                  onClick={async () => {
                    if (!activeResult) return;
                    if (activeBrowserRun) {
                      const allFaces = activeBrowserRun.result.all_faces ?? [];
                      const tCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === mergeTarget);
                      const sCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === mergeSource);
                      if (tCluster && sCluster) {
                        const tKeys = tCluster.face_ids
                          .map((id) => allFaces.find((f) => f.face_id === id))
                          .filter((f): f is NonNullable<typeof f> => Boolean(f))
                          .map(faceConstraintKey);
                        const sKeys = sCluster.face_ids
                          .map((id) => allFaces.find((f) => f.face_id === id))
                          .filter((f): f is NonNullable<typeof f> => Boolean(f))
                          .map(faceConstraintKey);
                        recordMergeConstraint(tKeys, sKeys);
                      }
                      persistBrowserMutation(
                        'Merge people',
                        mergeEngineClusters(activeBrowserRun.result, mergeTarget, mergeSource)
                      );
                      setMergeSource('');
                      setNotice('Merged people, remembered this correction, and saved to History.');
                    } else if (backendOnline && activeRunId) {
                      const res = await backendApi.mergeClusters(activeRunId, mergeTarget, mergeSource);
                      onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
                    }
                  }}
                  className="px-4 py-2 min-h-[42px] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] font-medium disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
                >
                  Merge
                </button>
              </div>
              {(!activeResult || !mergeTarget || !mergeSource || mergeTarget === mergeSource) && (
                <p className="text-[11px] text-[var(--fn-muted)]">
                  {!activeResult
                    ? `Merge disabled: ${noRunReason}`
                    : !mergeTarget || !mergeSource
                      ? 'Merge disabled: tap Keep & Fold in the list or pick from the dropdowns.'
                      : 'Merge disabled: pick two different people.'}
                </p>
              )}

              <div
                tabIndex={0}
                onMouseEnter={() => markPasteZoneActive('extras', 'audio')}
                onFocus={() => markPasteZoneActive('extras', 'audio')}
                onClick={() => markPasteZoneActive('extras', 'audio')}
                onPaste={(e) => {
                  const files = extractFilesFromClipboardEvent(e, 'pasted_reel_audio');
                  if (files.length === 0) return;
                  e.preventDefault();
                  void audioPasteRef.current?.(files);
                }}
                className="space-y-1.5 text-[11px] text-[var(--fn-muted)]"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>Highlight reel music (optional)</span>
                  <button
                    type="button"
                    disabled={exportingReel}
                    onClick={async () => {
                      markPasteZoneActive('extras', 'audio');
                      const res = await readFilesFromClipboardButton(['audio'], 'pasted_reel_audio', {
                        onFallbackPick: () => audioPickRef.current?.(),
                      });
                      if (res.files.length > 0) {
                        await audioPasteRef.current?.(res.files);
                      } else if (res.notice) {
                        setNotice(res.notice);
                      }
                    }}
                    className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 text-[var(--fn-ink)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
                  >
                    <ClipboardPaste className="w-3 h-3" /> Paste audio
                  </button>
                </div>
                <select
                  value={reelMusicId}
                  onChange={(e) => setReelMusicId(e.target.value)}
                  disabled={exportingReel}
                  aria-label="Highlight reel music"
                  className="w-full min-h-[40px] bg-[var(--fn-bg)] border border-[var(--fn-border)] text-[var(--fn-ink)] px-2.5 py-2 text-xs"
                >
                  <option value="">No music</option>
                  {customAudioTracks.length > 0 && (
                    <optgroup label="My saved audio">
                      {customAudioTracks.map((t) => (
                        <option key={`custom:${t.id}`} value={`custom:${t.id}`}>
                          {t.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  <optgroup label="Built-in CC0 tracks">
                    {ROYALTY_FREE_TRACKS.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.title} ({t.category})
                      </option>
                    ))}
                  </optgroup>
                </select>
                <p className="text-[11px] text-[var(--fn-muted)]">
                  {buildUnsupportedPasteNote(['audio'])}
                </p>
              </div>

              <button
                type="button"
                disabled={!activeResult || clusters.length === 0 || exportingReel}
                onClick={handleHighlightVideo}
                className="w-full min-h-[44px] py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer disabled:cursor-not-allowed"
              >
                <Film className="w-3.5 h-3.5" />
                {exportingReel ? 'Rendering seekable highlight MP4...' : 'Download one-person highlight video (MP4)'}
              </button>
              {(clusters.length === 0 || exportingReel) && (
                <p className="text-[11px] text-[var(--fn-muted)]">
                  {exportingReel ? 'Rendering slideshow video in your browser...' : noRunReason}
                </p>
              )}
            </div>
          </div>
        </section>

        {/* Custom Audio Library (up to 100 tracks saved on device) */}
        <CustomAudioLibraryPanel
          externalPasteRef={audioPasteRef}
          externalPickRef={audioPickRef}
          onTracksAdded={(added) => {
            if (added.length > 0 && !reelMusicId) {
              setReelMusicId(`custom:${added[0].id}`);
            }
          }}
        />
      </div>
    </div>
  );
}
