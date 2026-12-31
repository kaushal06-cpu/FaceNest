import { useEffect, useMemo, useRef, useState, type ChangeEvent, type ClipboardEvent, type DragEvent } from 'react';
import { buildResultOffThread } from '../utils/groupWorkerClient';
import {
  AlertTriangle,
  ArrowRightLeft,
  Check,
  ClipboardPaste,
  Columns2,
  Download,
  FileText,
  FolderOpen,
  GitMerge,
  HardDrive,
  History,
  Images,
  Loader2,
  Play,
  RotateCcw,
  Share2,
  SlidersHorizontal,
  Trash2,
  Upload,
  UserX,
  X,
} from 'lucide-react';
import {
  buildUnsupportedPasteNote,
  extractFilesFromClipboardEvent,
  markPasteZoneActive,
  readFilesFromClipboardButton,
  registerPasteZone,
} from '../utils/clipboardUpload';
import { backendApi, runZipUrl } from '../api/backendClient';
import {
  cosineSimilarity,
  faceConstraintKey,
  l2Normalize,
  mergeEngineClusters,
  renameEngineCluster,
  sanitizeFolderName,
  splitFaceToNewCluster,
  type ClusteringConstraints,
} from '../engine/facenestEngine';
import {
  clearClusteringConstraints,
  countClusteringConstraints,
  loadClusteringConstraints,
  recordClusterPairCannotLink,
  recordMergeConstraint,
  recordSplitConstraint,
  removeCannotLinkPair,
  saveClusteringConstraints,
} from '../utils/clusteringConstraints';
import {
  clearKnownPeople,
  forgetKnownPerson,
  loadKnownPeople,
  rememberKnownPerson,
  type KnownPersonRecord,
} from '../utils/knownPeople';
import type { BackendHealth, EngineImportResult } from '../types/facenest';
import {
  matchResumedItems,
  requestScreenWakeLock,
  runBrowserFaceSort,
  type BrowserSortController,
  type BrowserSortInputItem,
  type BrowserSortProgress,
  type SortCheckpointState,
  type SpeedProfile,
} from '../utils/browserFaceClient';
import { expandZipFiles, formatZipExpandSummary } from '../utils/zipWorkerClient';
import { recordUserLearningFeedback } from '../utils/learnerWorkerClient';
import {
  clearAllBrowserData,
  clearFaceCache,
  deleteDraftRecord,
  getDraftRecord,
  getLocalCopiesStorageStats,
  getStorageEstimateInfo,
  saveDraftRecord,
  shrinkStoredLocalCopiesToThumbnails,
  type SortDraftRecord,
  type SortJobCheckpointRecord,
  type StorageEstimateInfo,
  type StoredBrowserRun,
} from '../utils/facenestDb';
import {
  createZipBlob,
  downloadZipInParts,
  formatBytes,
  planZipParts,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
  type ZipSourceItem,
} from '../utils/browserMedia';
import { renderPdfToPages } from '../utils/pdfRender';
import { generateThumbnailInWorker } from '../utils/thumbWorkerClient';
import {
  buildScanFileReport,
  classifyUploadedFiles,
  computePersonTimelineByDate,
  groupUnreadableFiles,
  hydrateClusterPhotoPaths,
  type UploadCategoryStats,
} from '../utils/scrfdMath';
import {
  findSuggestedClusterMerges,
  findSuspiciousMatches,
  forceMoveFaceIntoCluster,
  getGroupPhotoIds,
  moveAllFlaggedFaces,
  moveFaceToCluster,
  runMergeAllFixedPoint,
  type BlockedSamePhotoMove,
  type SuspiciousMatchFlag,
} from '../utils/suspiciousMatches';
import {
  OfflineReadyBadge,
  cacheAllOfflineAssets,
  checkOfflineReady,
} from './PWAControls';
import { ProgressPanel } from './ProgressPanel';
import { ProgressiveThumb } from './ProgressiveThumb';
import { SortedResultsBrowser } from './SortedResultsBrowser';

interface PickedSortItem {
  id: string;
  name: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page';
  blob: Blob;
  sourcePdfName?: string;
}

interface SortViewProps {
  health: BackendHealth | null;
  activeResult: EngineImportResult | null;
  activeRunId: string | null;
  activeBrowserRun: StoredBrowserRun | null;
  undoDepth: number;
  onBrowserRunReady: (run: StoredBrowserRun) => void;
  onBrowserRunUpdated: (run: StoredBrowserRun) => void;
  onResultReady: (result: EngineImportResult, runId?: string, undoDepth?: number) => void;
  onClearActiveRun: () => void;
  onRefreshHealth: () => void;
  focusClusterRequest?: { clusterId: string; nonce: number } | null;
  onFocusClusterConsumed?: () => void;
}

async function collectDroppedFiles(dt: DataTransfer): Promise<File[]> {
  const items = Array.from(dt.items ?? []);
  const collected: File[] = [];

  const readEntry = async (entry: FileSystemEntry, prefix = ''): Promise<void> => {
    if (entry.isFile) {
      await new Promise<void>((resolve) => {
        (entry as FileSystemFileEntry).file(
          (f) => {
            if (prefix) {
              Object.defineProperty(f, 'webkitRelativePath', {
                value: `${prefix}${f.name}`,
                configurable: true,
              });
            }
            collected.push(f);
            resolve();
          },
          () => resolve()
        );
      });
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      const readBatch = async (): Promise<FileSystemEntry[]> =>
        await new Promise((resolve) => reader.readEntries(resolve, () => resolve([])));
      let batch = await readBatch();
      while (batch.length > 0) {
        for (const child of batch) {
          await readEntry(child, `${prefix}${entry.name}/`);
        }
        batch = await readBatch();
      }
    }
  };

  if (items.some((it) => typeof it.webkitGetAsEntry === 'function')) {
    for (const it of items) {
      const entry = it.webkitGetAsEntry?.();
      if (entry) await readEntry(entry);
    }
    if (collected.length > 0) return collected;
  }
  return Array.from(dt.files ?? []);
}

const MATCH_THRESHOLD_STORAGE_KEY = 'facenest_match_threshold_v1';
const MATCH_THRESHOLD_MIGRATION_KEY = 'facenest_match_threshold_migrated_034';
const DEFAULT_MATCH_THRESHOLD = 0.34;

function clampThreshold(v: number): number {
  if (!Number.isFinite(v)) return DEFAULT_MATCH_THRESHOLD;
  return Math.max(0.25, Math.min(0.85, Math.round(v * 100) / 100));
}

function loadSavedMatchThreshold(): number | null {
  if (typeof window === 'undefined' || !window.localStorage) return null;
  try {
    // One-time migration: replace any older saved default (e.g. 0.45) with 0.34 once.
    // After this flag is set, user changes always stay exactly as chosen.
    if (window.localStorage.getItem(MATCH_THRESHOLD_MIGRATION_KEY) !== '1') {
      window.localStorage.setItem(MATCH_THRESHOLD_STORAGE_KEY, DEFAULT_MATCH_THRESHOLD.toFixed(2));
      window.localStorage.setItem(MATCH_THRESHOLD_MIGRATION_KEY, '1');
      return DEFAULT_MATCH_THRESHOLD;
    }
    const raw = window.localStorage.getItem(MATCH_THRESHOLD_STORAGE_KEY);
    if (raw === null || raw.trim() === '') return null;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? clampThreshold(parsed) : null;
  } catch {
    return null;
  }
}

function saveMatchThresholdSync(val: number): number {
  const clean = clampThreshold(val);
  if (typeof window !== 'undefined' && window.localStorage) {
    try {
      window.localStorage.setItem(MATCH_THRESHOLD_STORAGE_KEY, clean.toFixed(2));
      window.localStorage.setItem(MATCH_THRESHOLD_MIGRATION_KEY, '1');
    } catch {
      // ignore
    }
  }
  return clean;
}

export function SortView({
  health,
  activeResult,
  activeRunId,
  activeBrowserRun,
  undoDepth,
  onBrowserRunReady,
  onBrowserRunUpdated,
  onResultReady,
  onClearActiveRun,
  onRefreshHealth,
  focusClusterRequest = null,
  onFocusClusterConsumed,
}: SortViewProps) {
  const autoResumePendingRef = useRef<SortCheckpointState | null>(null);
  const [showScanReport, setShowScanReport] = useState(false);
  const [showPersonTimeline, setShowPersonTimeline] = useState(false);
  const [skippedInputFiles, setSkippedInputFiles] = useState<Array<{ name: string; reason: string }>>([]);
  const [sourceLabel, setSourceLabel] = useState<string | null>(null);
  const [pickedItems, setPickedItems] = useState<PickedSortItem[]>([]);
  const [uploadStats, setUploadStats] = useState<UploadCategoryStats | null>(null);
  const [showUnsupported, setShowUnsupported] = useState(false);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [pickedThumbs, setPickedThumbs] = useState<Map<string, Blob>>(() => new Map());
  const pickedThumbsRequestedRef = useRef<Set<string>>(new Set());
  // Match strictness persists synchronously in localStorage and NEVER changes by itself.
  const [matchThreshold, setMatchThreshold] = useState<number>(() => loadSavedMatchThreshold() ?? DEFAULT_MATCH_THRESHOLD);
  const [fastMode, setFastMode] = useState(false);
  const [crowdMode, setCrowdMode] = useState(false);
  const [retryCloseup, setRetryCloseup] = useState(true);
  const [constraintsState, setConstraintsState] = useState<ClusteringConstraints>(() => loadClusteringConstraints());
  const [savedCorrectionsCount, setSavedCorrectionsCount] = useState(() => countClusteringConstraints());
  const [showConstraintsPanel, setShowConstraintsPanel] = useState(false);
  const [knownPeople, setKnownPeople] = useState<KnownPersonRecord[]>(() => loadKnownPeople());
  const [showKnownPeople, setShowKnownPeople] = useState(false);
  const [showSuggestedMerges, setShowSuggestedMerges] = useState(false);
  const [excludedMergePairIds, setExcludedMergePairIds] = useState<Set<string>>(new Set());
  const [comparePair, setComparePair] = useState<{ targetId: string; sourceId: string } | null>(null);
  const [showSameDiffQueue, setShowSameDiffQueue] = useState(false);
  const [sameDiffIdx, setSameDiffIdx] = useState(0);
  const [skippedSameDiffIds, setSkippedSameDiffIds] = useState<Set<string>>(new Set());
  const [blockedMoves, setBlockedMoves] = useState<BlockedSamePhotoMove[]>([]);
  const [lastRunModeSummary, setLastRunModeSummary] = useState<string | null>(null);
  const [showRecentActions, setShowRecentActions] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [lastRegroupDiff, setLastRegroupDiff] = useState<{
    threshold: number;
    peopleBefore: number;
    peopleAfter: number;
    reviewBefore: number;
    reviewAfter: number;
    groupsBefore: number;
    groupsAfter: number;
  } | null>(null);
  const [showReviewScreen, setShowReviewScreen] = useState(false);
  const [includeGroupInPersonZip, setIncludeGroupInPersonZip] = useState(true);
  const [speedProfile, setSpeedProfile] = useState<SpeedProfile>('responsive');
  // Choices as they are right now; a running sort reads these before every photo.
  const liveSettingsRef = useRef<{
    fastMode?: boolean;
    retryCloseup?: boolean;
    crowdMode?: boolean;
    speedProfile?: 'responsive' | 'fast';
    matchThreshold?: number;
  }>({});
  liveSettingsRef.current = { fastMode, retryCloseup, crowdMode, speedProfile, matchThreshold };
  // Strictness also applies to faces already scanned: regroup them shortly after the slider settles.
  useEffect(() => {
    const timer = window.setTimeout(() => controllerRef.current?.applyLiveSettings?.(), 200);
    return () => window.clearTimeout(timer);
  }, [matchThreshold]);
  const [preferWebGpu, setPreferWebGpu] = useState(false);
  const [keepLocalCopy, setKeepLocalCopy] = useState<boolean>(() => {
    try {
      return localStorage.getItem('facenest_sort_keep_copy') === '1';
    } catch {
      return false;
    }
  });
  const [localCopyStats, setLocalCopyStats] = useState<{ itemCount: number; totalBytes: number }>({
    itemCount: 0,
    totalBytes: 0,
  });
  const [shrinkingCopies, setShrinkingCopies] = useState(false);
  const [partialRun, setPartialRun] = useState<StoredBrowserRun | null>(null);
  const [livePhoto, setLivePhoto] = useState<{
    itemId: string;
    name: string;
    url: string;
    faceBoxes: Array<{ bboxNorm: [number, number, number, number]; detScore: number }>;
    facesCount: number;
  } | null>(null);
  const livePhotoUrlRef = useRef<string | null>(null);
  const [openLiveClusterId, setOpenLiveClusterId] = useState<string | null>(null);
  const [pickedVisibleCount, setPickedVisibleCount] = useState(36);
  const [useAccelerator, setUseAccelerator] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  // Loading & PDF rendering progress
  const [loadProgress, setLoadProgress] = useState<{
    label: string;
    message: string;
    done: number;
    total: number;
    etaSeconds: number | null;
  } | null>(null);
  const cancelLoadRef = useRef(false);

  // Offline caching status
  const [offlineStatus, setOfflineStatus] = useState({ cached: 0, total: 10 });
  const [savingOffline, setSavingOffline] = useState(false);
  const [offlineProgress, setOfflineProgress] = useState<{
    done: number;
    total: number;
    etaSeconds: number | null;
    current: string;
  } | null>(null);
  const cancelOfflineRef = useRef(false);

  // Saved unfinished draft from before reload
  const [savedDraft, setSavedDraft] = useState<SortDraftRecord | null>(null);

  const [progress, setProgress] = useState<BrowserSortProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pendingMultiPartZip, setPendingMultiPartZip] = useState<{
    baseFilename: string;
    parts: ZipSourceItem[][];
    totalFiles: number;
    totalBytes: number;
    usedThumbOnly: boolean;
    groupCount: number;
    reviewInGroupCount: number;
  } | null>(null);
  const [busyZipPart, setBusyZipPart] = useState<number | 'all' | null>(null);

  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(() => {
    try {
      return localStorage.getItem('facenest_selected_cluster') || null;
    } catch {
      return null;
    }
  });
  const [renameDraft, setRenameDraft] = useState('');
  const [suspiciousFlags, setSuspiciousFlags] = useState<SuspiciousMatchFlag[] | null>(null);
  const [storageInfo, setStorageInfo] = useState<StorageEstimateInfo | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const pdfInputRef = useRef<HTMLInputElement | null>(null);
  const zipInputRef = useRef<HTMLInputElement | null>(null);
  const controllerRef = useRef<BrowserSortController | null>(null);
  const autoPausedByBgRef = useRef(false);
  const wasRunningRef = useRef(false);

  const acceleratorReady = Boolean(health?.engine_ready);

  const refreshStorage = async () => {
    try {
      const [est, copies] = await Promise.all([
        getStorageEstimateInfo(),
        getLocalCopiesStorageStats(),
      ]);
      setStorageInfo(est);
      setLocalCopyStats(copies);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    try {
      localStorage.setItem('facenest_sort_keep_copy', keepLocalCopy ? '1' : '0');
    } catch {
      // ignore
    }
  }, [keepLocalCopy]);

  // Restore saved draft & offline cache status on mount
  useEffect(() => {
    void refreshStorage();
    void checkOfflineReady().then(setOfflineStatus);
    void Promise.all([
      getDraftRecord<SortDraftRecord>('sort_draft'),
      getDraftRecord<SortJobCheckpointRecord>('sort_job_checkpoint'),
    ]).then(([draft, jobCp]) => {
      if (draft) {
        const mergedDraft: SortDraftRecord = {
          ...draft,
          pendingJob: jobCp?.pendingJob ?? draft.pendingJob ?? null,
        };
        if (mergedDraft.pendingJob) {
          setSavedDraft(mergedDraft);
        }
        setSourceLabel(draft.sourceLabel);
        // Only seed matchThreshold from draft if user has never saved a value in localStorage.
        if (loadSavedMatchThreshold() === null && Number.isFinite(draft.matchThreshold)) {
          const clean = saveMatchThresholdSync(draft.matchThreshold);
          setMatchThreshold(clean);
        }
        setFastMode(draft.fastMode);
        setCrowdMode(Boolean(draft.crowdMode));
        if (draft.speedProfile === 'fast' || draft.speedProfile === 'responsive') {
          setSpeedProfile(draft.speedProfile);
        }
        if (typeof draft.preferWebGpu === 'boolean') {
          setPreferWebGpu(draft.preferWebGpu);
        }
        setRetryCloseup(draft.retryCloseup);
        setIncludeGroupInPersonZip(
          typeof draft.includeGroupInPersonZip === 'boolean' ? draft.includeGroupInPersonZip : true
        );
      }
    }).catch(() => {});
  }, []);

  // Automatically continue if the browser paused/throttled while tab was in background
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === 'hidden' && wasRunningRef.current) {
        autoPausedByBgRef.current = true;
      } else if (document.visibilityState === 'visible' && autoPausedByBgRef.current) {
        autoPausedByBgRef.current = false;
        controllerRef.current?.resume();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, []);

  // Jump straight to a cluster when linked from Find People.
  useEffect(() => {
    if (!focusClusterRequest) return;
    setSelectedClusterId(focusClusterRequest.clusterId);
    onFocusClusterConsumed?.();
  }, [focusClusterRequest, onFocusClusterConsumed]);

  // Persist settings metadata only (never store original photo copies in drafts).
  useEffect(() => {
    const t = window.setTimeout(() => {
      void saveDraftRecord({
        id: 'sort_draft',
        updatedAt: Date.now(),
        sourceLabel,
        matchThreshold,
        fastMode,
        crowdMode,
        speedProfile,
        preferWebGpu,
        retryCloseup,
        includeGroupInPersonZip,
        checkedIds: Array.from(checkedIds),
        items: [],
        pendingJob: savedDraft?.pendingJob ?? null,
      }).catch(() => {});
    }, 500);
    return () => window.clearTimeout(t);
  }, [checkedIds, sourceLabel, matchThreshold, fastMode, crowdMode, speedProfile, preferWebGpu, retryCloseup, includeGroupInPersonZip, savedDraft?.pendingJob]);

  useEffect(() => {
    setPickedThumbs(new Map());
    pickedThumbsRequestedRef.current.clear();
  }, [pickedItems]);

  // Generate small JPEG preview thumbnails in the background worker only for the visible slice.
  useEffect(() => {
    if (pickedItems.length === 0) return;
    let cancelled = false;
    const slice = pickedItems.slice(0, pickedVisibleCount);
    const pending = slice.filter(
      (p) => !pickedThumbsRequestedRef.current.has(p.id) && p.blob.size > 40_000
    );
    if (pending.length === 0) return;
    for (const p of pending) pickedThumbsRequestedRef.current.add(p.id);
    void (async () => {
      const BATCH = 4;
      for (let i = 0; i < pending.length && !cancelled; i += BATCH) {
        const chunk = pending.slice(i, i + BATCH);
        const results = await Promise.all(
          chunk.map(async (p) => ({
            id: p.id,
            thumb: await generateThumbnailInWorker(p.blob, 260, 0.7),
          }))
        );
        if (cancelled) return;
        const ok = results.filter((r): r is { id: string; thumb: Blob } => Boolean(r.thumb));
        if (ok.length > 0) {
          setPickedThumbs((prev) => {
            const next = new Map(prev);
            for (const r of ok) next.set(r.id, r.thumb);
            return next;
          });
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [pickedItems, pickedVisibleCount]);

  useEffect(() => {
    try {
      if (selectedClusterId) localStorage.setItem('facenest_selected_cluster', selectedClusterId);
      else localStorage.removeItem('facenest_selected_cluster');
    } catch {
      // ignore
    }
  }, [selectedClusterId]);

  // NEVER overwrite the user's chosen Match Strictness when reopening History or switching runs.
  useEffect(() => {
    setSuspiciousFlags(null);
    setExcludedMergePairIds(new Set());
    setComparePair(null);
    setLastRegroupDiff(null);
  }, [activeRunId]);

  // Map full-res picked originals (when still in memory) for sharp lightbox zoom & ZIP downloads.
  const originalBlobById = useMemo(() => {
    const map = new Map<string, Blob>();
    for (const p of pickedItems) {
      map.set(p.id, p.blob);
    }
    return map;
  }, [pickedItems]);

  const itemById = useMemo(() => {
    const map = new Map<string, { name: string; relPath: string; blob: Blob; isThumbnailOnly?: boolean; isPreviewable?: boolean; previewError?: string }>();
    if (activeBrowserRun) {
      for (const it of activeBrowserRun.items) {
        const live = originalBlobById.get(it.id);
        map.set(it.id, {
          name: it.name,
          relPath: it.relPath,
          blob: live ?? it.blob,
          isThumbnailOnly: Boolean(it.isThumbnailOnly && !live),
          isPreviewable: live ? true : it.isPreviewable,
          previewError: it.previewError,
        });
      }
    }
    return map;
  }, [activeBrowserRun, originalBlobById]);

  const groupPhotoIds = useMemo(
    () => (activeResult ? getGroupPhotoIds(activeResult) : new Set<string>()),
    [activeResult]
  );

  // Reconciled counts matching ZIP export rules (Group photos are placed in "Group photos/", not duplicated in Review/Others)
  const reviewAllPhotoIds = useMemo(
    () =>
      activeResult
        ? activeResult.review_paths ?? Array.from(new Set(activeResult.review_faces.map((f) => f.photo_path)))
        : [],
    [activeResult]
  );
  const reviewZipPhotoIds = useMemo(
    () => reviewAllPhotoIds.filter((p) => !groupPhotoIds.has(p)),
    [reviewAllPhotoIds, groupPhotoIds]
  );
  const othersAllPhotoIds = useMemo(
    () =>
      activeResult
        ? activeResult.others_paths ?? Array.from(new Set((activeResult.others_faces ?? []).map((f) => f.photo_path)))
        : [],
    [activeResult]
  );
  const othersZipPhotoIds = useMemo(
    () => othersAllPhotoIds.filter((p) => !groupPhotoIds.has(p)),
    [othersAllPhotoIds, groupPhotoIds]
  );

  const suggestedMerges = useMemo(
    () =>
      activeResult
        ? findSuggestedClusterMerges(activeResult, matchThreshold, Infinity, constraintsState)
        : [],
    [activeResult, matchThreshold, constraintsState]
  );

  const mergeAllPreview = useMemo(() => {
    if (!activeResult || !showSuggestedMerges || suggestedMerges.length === 0) return null;
    return runMergeAllFixedPoint(activeResult, matchThreshold, {
      excludedPairIds: excludedMergePairIds,
      constraints: constraintsState,
    });
  }, [activeResult, showSuggestedMerges, suggestedMerges.length, matchThreshold, excludedMergePairIds, constraintsState]);

  const reviewUncertainFlags = useMemo(
    () => (activeResult && showReviewScreen ? findSuspiciousMatches(activeResult, matchThreshold) : []),
    [activeResult, matchThreshold, showReviewScreen]
  );

  const ingestFiles = async (rawFiles: File[], fromFolder: boolean) => {
    setError(null);
    setNotice(null);
    if (rawFiles.length === 0) return;
    cancelLoadRef.current = false;

    let workingFiles = rawFiles;
    let zipSummary: string | null = null;
    if (rawFiles.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
      setLoadProgress({
        label: 'Opening ZIP',
        message: 'Checking files safely inside ZIP...',
        done: 0,
        total: rawFiles.length,
        etaSeconds: null,
      });
      try {
        const expanded = await expandZipFiles(rawFiles, ['images', 'pdfs'], (p) => {
          setLoadProgress({
            label: 'Opening ZIP',
            message: `Unpacking ${p.zipName}: ${p.currentName}`,
            done: p.done,
            total: Math.max(1, p.total),
            etaSeconds: null,
          });
        });
        workingFiles = expanded.files;
        zipSummary = formatZipExpandSummary(expanded);
      } catch (err) {
        setLoadProgress(null);
        setError(err instanceof Error ? err.message : 'Could not open ZIP file.');
        return;
      }
    }

    const stats = classifyUploadedFiles(workingFiles);
    setUploadStats(stats);

    const startMs = performance.now();
    const totalToLoad = stats.images.files.length + stats.pdfs.files.length;
    setLoadProgress({
      label: 'Loading files',
      message: `Reading ${totalToLoad} file(s)...`,
      done: 0,
      total: totalToLoad,
      etaSeconds: null,
    });

    const nextItems: PickedSortItem[] = [];
    const INGEST_BATCH = 24;
    const imgFiles = stats.images.files;
    for (let idx = 0; idx < imgFiles.length; idx++) {
      if (cancelLoadRef.current) break;
      const file = imgFiles[idx];
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      nextItems.push({
        id: `img_${idx}_${file.name}`,
        name: file.name,
        relPath: rel,
        sourceKind: 'image',
        blob: file,
      });
      if ((idx + 1) % INGEST_BATCH === 0 || idx === imgFiles.length - 1) {
        const elapsed = (performance.now() - startMs) / 1000;
        const rate = elapsed > 0.05 ? (idx + 1) / elapsed : 0;
        setLoadProgress({
          label: 'Loading files',
          message: `Queued ${idx + 1} of ${totalToLoad} file(s)...`,
          done: idx + 1,
          total: totalToLoad,
          etaSeconds: rate > 0 ? Math.max(0, (totalToLoad - (idx + 1)) / rate) : null,
        });
        await new Promise<void>((r) => window.setTimeout(r, 0));
      }
    }

    let loadedCount = nextItems.length;
    if (stats.pdfs.files.length > 0) {
      try {
        for (let pIdx = 0; pIdx < stats.pdfs.files.length; pIdx++) {
          if (cancelLoadRef.current) break;
          const pdfFile = stats.pdfs.files[pIdx];
          const pages = await renderPdfToPages(pdfFile, {
            scale: 1.4,
            maxDim: 1200,
            shouldCancel: () => cancelLoadRef.current,
            onProgress: (pg, total) => {
              const elapsed = (performance.now() - startMs) / 1000;
              const rate = elapsed > 0.05 ? pg / elapsed : 0;
              setLoadProgress({
                label: 'Loading PDF pages',
                message: `Converting ${pdfFile.name}: page ${pg} of ${total}`,
                done: loadedCount + pg,
                total: loadedCount + total,
                etaSeconds: rate > 0 ? Math.max(0, (total - pg) / rate) : null,
              });
            },
          });
          for (const page of pages) {
            nextItems.push({
              id: `pdf_${pIdx}_${page.pageNumber}_${page.name}`,
              name: page.name,
              relPath: `${pdfFile.name}/${page.name}`,
              sourceKind: 'pdf-page',
              blob: page.blob,
              sourcePdfName: pdfFile.name,
            });
          }
          loadedCount += pages.length;
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not open PDF pages.');
      }
    }
    setLoadProgress(null);

    if (nextItems.length === 0) {
      setError(
        stats.videos.count > 0
          ? 'You picked video file(s). Open the Video tab to extract frames first, then sort them.'
          : 'No supported images (JPG, PNG, WEBP, BMP, HEIC) or PDF files found.'
      );
      return;
    }

    setPickedItems(nextItems);
    setPickedVisibleCount(36);
    setCheckedIds(new Set(nextItems.map((p) => p.id)));
    if (!savedDraft?.pendingJob) {
      setSavedDraft(null);
    }

    let label: string;
    if (fromFolder) {
      const rootFolder = nextItems[0].relPath.includes('/')
        ? nextItems[0].relPath.split('/')[0]
        : 'Selected folder';
      label = `Folder: ${rootFolder}`;
    } else if (stats.pdfs.count > 0 && stats.images.count === 0) {
      label = `${stats.pdfs.count} PDF (${nextItems.length} pages)`;
    } else {
      const parts: string[] = [];
      if (stats.images.count > 0) parts.push(`${stats.images.count} photo${stats.images.count === 1 ? '' : 's'}`);
      if (stats.pdfs.count > 0) parts.push(`${stats.pdfs.count} PDF (${nextItems.length - stats.images.count} pages)`);
      label = parts.join(' + ');
    }
    setSourceLabel(label);

    const nextSkipped: Array<{ name: string; reason: string }> = [];
    for (const vf of stats.videos.files) {
      nextSkipped.push({ name: vf.name, reason: 'Video file (use Video tab to extract frames).' });
    }
    for (const uf of stats.unsupported.files) {
      nextSkipped.push({ name: uf.name, reason: 'Unsupported file format.' });
    }
    setSkippedInputFiles(nextSkipped);

    const resumeCp = autoResumePendingRef.current;
    autoResumePendingRef.current = null;
    if (resumeCp) {
      const matched = matchResumedItems(nextItems, resumeCp.completedIds, resumeCp.storedItems);
      setNotice(
        matched.matchedCompletedIds.size > 0
          ? `Resuming sort — skipping ${matched.matchedCompletedIds.size} already finished item(s), scanning ${matched.pendingItems.length} remaining.`
          : `Continuing sort with ${nextItems.length} selected item(s).`
      );
      window.setTimeout(() => {
        void runSortWithOptionalResume(resumeCp, false, false, nextItems);
      }, 40);
      return;
    }

    const resumeHint = savedDraft?.pendingJob
      ? (() => {
          const matched = matchResumedItems(
            nextItems,
            savedDraft.pendingJob.completedIds,
            savedDraft.pendingJob.storedItems
          );
          return matched.matchedCompletedIds.size > 0
            ? ` ${matched.matchedCompletedIds.size} already finished — tap Resume sort to finish the remaining ${matched.pendingItems.length}.`
            : '';
        })()
      : '';

    setNotice(
      `Ready to sort ${nextItems.length} item${nextItems.length === 1 ? '' : 's'} right on your device` +
        (stats.videos.count > 0 ? ` (${stats.videos.count} video(s) skipped — open Video tab for frames)` : '') +
        (zipSummary ? ` ${zipSummary}` : '') +
        resumeHint +
        '.'
    );
  };

  const handlePrepareOffline = async () => {
    setError(null);
    setSavingOffline(true);
    cancelOfflineRef.current = false;
    try {
      const res = await cacheAllOfflineAssets(
        (done, total, etaSeconds, current) => {
          setOfflineProgress({ done, total, etaSeconds, current });
          setOfflineStatus({ cached: done, total });
        },
        () => cancelOfflineRef.current
      );
      if (res.cancelled) {
        setNotice(`Offline download paused at ${res.cached}/${res.total} files.`);
      } else {
        setNotice('All app files, photo sorting data, and music tracks are now saved for offline use.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save files for offline use.');
    } finally {
      setSavingOffline(false);
      setOfflineProgress(null);
      void checkOfflineReady().then(setOfflineStatus);
    }
  };

  const handleDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const files = await collectDroppedFiles(e.dataTransfer);
    void ingestFiles(files, files.some((f) => Boolean((f as File & { webkitRelativePath?: string }).webkitRelativePath)));
  };

  const toggleItem = (id: string) => {
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const checkedItems = pickedItems.filter((p) => checkedIds.has(p.id));

  const handleShowSavedCheckpointResults = async (cp: SortCheckpointState) => {
    const elapsedSec = Math.max(0.1, cp.elapsedBeforeMs / 1000);
    const doneCount = Math.max(cp.storedItems.length, cp.completedIds.length);
    const rebuilt = await buildResultOffThread(
      cp.runId,
      sourceLabel ?? 'Resumed sort (partial)',
      cp.allFaces,
      cp.noFacePaths,
      cp.unreadableFiles,
      doneCount,
      matchThreshold,
      'On-device (partial)',
      cp.cacheHits,
      elapsedSec
    );
    const runRecord: StoredBrowserRun = {
      id: cp.runId,
      name: sourceLabel ? `${sourceLabel} (partial)` : `Partial sort (${doneCount})`,
      runType: 'photos',
      sourceLabel: sourceLabel ?? 'Saved checkpoint',
      createdAt: Date.now(),
      matchThreshold,
      provider: 'On-device (partial)',
      elapsedSeconds: Number(elapsedSec.toFixed(2)),
      imagesPerSec: doneCount > 0 ? Number((doneCount / elapsedSec).toFixed(2)) : 0,
      cacheHits: cp.cacheHits,
      result: rebuilt,
      undoStack: [],
      items: cp.storedItems,
      thumbnails: cp.thumbnails,
    };
    onBrowserRunReady(runRecord);
    setSelectedClusterId(rebuilt.clusters[0]?.cluster_id ?? null);
    setNotice(`Showing ${rebuilt.clusters.length} people from ${doneCount} saved photo(s). Reselect the folder anytime to finish the rest.`);
  };

  const runSortWithOptionalResume = async (
    checkpoint: SortCheckpointState | null,
    forceFreshEngine = false,
    ignoreCache = false,
    overrideItems?: PickedSortItem[]
  ) => {
    const itemsToSort = overrideItems ?? checkedItems;
    if (itemsToSort.length === 0) {
      if (checkpoint) {
        autoResumePendingRef.current = checkpoint;
        photosInputRef.current?.click();
      } else {
        setError('Choose photos, a folder, a PDF, or a ZIP first.');
      }
      return;
    }
    setError(null);
    setNotice(null);
    wasRunningRef.current = true;
    const releaseWakeLock = requestScreenWakeLock();

    if (!checkpoint && useAccelerator && acceleratorReady) {
      try {
        const files = checkedItems.map(
          (p) => new File([p.blob], p.name, { type: p.blob.type || 'image/jpeg' })
        );
        setNotice('Sending photos to local speed boost...');
        const uploaded = await backendApi.uploadFiles(files, sanitizeFilename(sourceLabel ?? 'photos'));
        const snap = await backendApi.startSort({
          folder_path: uploaded.upload_dir,
          match_threshold: matchThreshold,
          fast: fastMode,
          retry_closeup: retryCloseup,
          copy_files: true,
        });
        const timer = window.setInterval(async () => {
          try {
            const cur = await backendApi.getJob(snap.job_id);
            setProgress({
              status: cur.status === 'queued' ? 'loading-model' : cur.status,
              provider: 'WASM',
              done: cur.done,
              total: cur.total,
              percent: cur.percent,
              imagesPerSec: cur.images_per_sec,
              elapsedSeconds: cur.elapsed_seconds,
              etaSeconds: cur.eta_seconds,
              cacheHits: cur.cache_hits,
              currentName: '',
              message: cur.message,
              numThreads: 1,
              workerCount: 1,
              crossOriginIsolated: typeof window !== 'undefined' && Boolean(window.crossOriginIsolated),
              gpuStatus: 'off',
              gpuReason: 'Running on local helper.',
              gpuRecoveredCount: 0,
            });
            if (cur.status === 'completed' && cur.run_id) {
              window.clearInterval(timer);
              wasRunningRef.current = false;
              const detail = await backendApi.getRun(cur.run_id);
              onResultReady(detail.payload as unknown as EngineImportResult, cur.run_id, detail.undo_depth ?? 0);
              onRefreshHealth();
              setNotice('Sort complete.');
            } else if (cur.status === 'error' || cur.status === 'cancelled') {
              window.clearInterval(timer);
              wasRunningRef.current = false;
              if (cur.error) setError(cur.error);
            }
          } catch (err) {
            window.clearInterval(timer);
            wasRunningRef.current = false;
            setError(err instanceof Error ? err.message : 'Speed boost connection interrupted.');
          }
        }, 400);
        return;
      } catch (err) {
        setError(
          `Speed boost unavailable (${err instanceof Error ? err.message : 'error'}). Sorting on device instead.`
        );
      }
    }

    const inputItems: BrowserSortInputItem[] = itemsToSort.map((it) => ({
      id: it.id,
      name: it.name,
      relPath: it.relPath,
      sourceKind: it.sourceKind,
      blob: it.blob,
    }));

    setPartialRun(null);
    try {
      const savedRun = await runBrowserFaceSort(inputItems, {
        runType: 'photos',
        sourceLabel: sourceLabel ?? `${inputItems.length} items`,
        matchThreshold,
        fastMode,
        speedProfile,
        preferWebGpu,
        crowdMode,
        retryCloseup,
        keepLocalCopy,
        resumeCheckpoint: checkpoint,
        forceFreshEngine,
        ignoreCache,
        onPartialResult: (partial) => {
          setPartialRun(partial);
        },
        onLivePhoto: (info) => {
          if (livePhotoUrlRef.current) {
            URL.revokeObjectURL(livePhotoUrlRef.current);
          }
          const url = URL.createObjectURL(info.blob);
          livePhotoUrlRef.current = url;
          setLivePhoto({
            itemId: info.itemId,
            name: info.name,
            url,
            faceBoxes: info.faceBoxes,
            facesCount: info.facesCount,
          });
        },
        onFallbackNotice: (reason) => {
          setNotice(reason);
        },
        onCheckpoint: async (cp) => {
          // Write ONLY the lightweight job checkpoint (never rewrite the pickedItems Blob array!)
          await saveDraftRecord({
            id: 'sort_job_checkpoint',
            updatedAt: Date.now(),
            pendingJob: cp,
          }).catch(() => {});
        },
        onProgress: setProgress,
        controllerRef,
        getLiveSettings: () => liveSettingsRef.current,
      });
      wasRunningRef.current = false;
      setPartialRun(null);
      setOpenLiveClusterId(null);
      if (livePhotoUrlRef.current) {
        URL.revokeObjectURL(livePhotoUrlRef.current);
        livePhotoUrlRef.current = null;
      }
      setLivePhoto(null);
      setSavedDraft(null);
      await deleteDraftRecord('sort_job_checkpoint').catch(() => {});
      onBrowserRunReady(savedRun);
      setSelectedClusterId(savedRun.result.clusters[0]?.cluster_id ?? null);
      setLastRunModeSummary(
        `Speed: ${fastMode ? 'Fast' : speedProfile} · Retry close-up: ${retryCloseup ? 'On' : 'Off'} · Crowd tiles: ${crowdMode ? 'On' : 'Off'} · Graphics: ${savedRun.provider || 'WASM'}${
          progress?.gpuStatus === 'fallback' && progress.gpuReason ? ` (fallback: ${progress.gpuReason})` : ''
        }`
      );
      void refreshStorage();
      setNotice(
        `Sorted ${savedRun.result.total_images_scanned} item(s) into ${savedRun.result.clusters.length} people (${savedRun.imagesPerSec.toFixed(1)} img/s · ${savedRun.elapsedSeconds.toFixed(1)}s total · saved to History).`
      );
    } catch (err) {
      wasRunningRef.current = false;
      setPartialRun(null);
      setOpenLiveClusterId(null);
      if (livePhotoUrlRef.current) {
        URL.revokeObjectURL(livePhotoUrlRef.current);
        livePhotoUrlRef.current = null;
      }
      setLivePhoto(null);
      const msg = err instanceof Error ? err.message : 'Sorting failed.';
      if (msg !== 'Sorting cancelled.') setError(msg);
      else {
        const [refreshedDraft, refreshedCp] = await Promise.all([
          getDraftRecord<SortDraftRecord>('sort_draft').catch(() => null),
          getDraftRecord<SortJobCheckpointRecord>('sort_job_checkpoint').catch(() => null),
        ]);
        if (refreshedDraft && refreshedCp?.pendingJob) {
          setSavedDraft({ ...refreshedDraft, pendingJob: refreshedCp.pendingJob });
        }
      }
    } finally {
      releaseWakeLock();
    }
  };

  const updateConstraints = (next: ClusteringConstraints) => {
    setConstraintsState(next);
    setSavedCorrectionsCount(countClusteringConstraints(next));
  };

  const handleMatchThresholdChange = (raw: number) => {
    const clean = saveMatchThresholdSync(raw);
    setMatchThreshold(clean);
  };

  const flushPaint = () => new Promise<void>((r) => requestAnimationFrame(() => r()));

  const applyBrowserMutation = (
    action: string,
    nextResult: EngineImportResult,
    constraintsSnapshot?: ClusteringConstraints,
    clearPersonThumbs = false
  ) => {
    if (!activeBrowserRun) return;
    const hydrated: EngineImportResult = {
      ...nextResult,
      clusters: hydrateClusterPhotoPaths(nextResult.clusters, nextResult.all_faces ?? []),
    };
    const updated: StoredBrowserRun = {
      ...activeBrowserRun,
      matchThreshold: hydrated.match_threshold ?? activeBrowserRun.matchThreshold,
      result: hydrated,
      ...(clearPersonThumbs ? { personThumbs: {} } : {}),
      undoStack: [
        ...activeBrowserRun.undoStack.slice(-29),
        {
          action,
          result: activeBrowserRun.result,
          timestamp: Date.now(),
          constraintsSnapshot,
        },
      ],
    };
    onBrowserRunUpdated(updated);
    setSuspiciousFlags(null);
  };

  const handleRegroup = async (requestedThreshold: number) => {
    const newThreshold = saveMatchThresholdSync(requestedThreshold);
    setMatchThreshold(newThreshold);
    if (!activeResult) return;

    setBusyAction('apply');
    await flushPaint();
    try {
      const peopleBefore = activeResult.clusters.length;
      const reviewBefore = activeResult.review_paths?.length ?? activeResult.review_faces.length;
      const groupsBefore = getGroupPhotoIds(activeResult).size;

      if (activeBrowserRun) {
        const currentConstraints = loadClusteringConstraints();
        const rebuilt = await buildResultOffThread(
          activeBrowserRun.id,
          activeBrowserRun.sourceLabel,
          activeBrowserRun.result.all_faces ?? [],
          activeBrowserRun.result.no_face_paths,
          activeBrowserRun.result.unreadable_files,
          activeBrowserRun.result.total_images_scanned,
          newThreshold,
          activeBrowserRun.provider,
          activeBrowserRun.cacheHits,
          activeBrowserRun.elapsedSeconds,
          currentConstraints,
          true,
          { exactThreshold: true }
        );
        const peopleAfter = rebuilt.clusters.length;
        const reviewAfter = rebuilt.review_paths?.length ?? rebuilt.review_faces.length;
        const groupsAfter = getGroupPhotoIds(rebuilt).size;
        setLastRegroupDiff({
          threshold: newThreshold,
          peopleBefore,
          peopleAfter,
          reviewBefore,
          reviewAfter,
          groupsBefore,
          groupsAfter,
        });
        applyBrowserMutation(`Apply strictness ${newThreshold.toFixed(2)}`, rebuilt, undefined, true);
        setNotice(
          `Applied ${newThreshold.toFixed(2)}: People ${peopleBefore} → ${peopleAfter}, Review ${reviewBefore} → ${reviewAfter}, Group photos ${groupsBefore} → ${groupsAfter}.`
        );
        return;
      }

      if (activeRunId && health?.ok) {
        const res = await backendApi.regroupRun(activeRunId, newThreshold, false);
        const nextPayload = res.payload as unknown as EngineImportResult;
        setLastRegroupDiff({
          threshold: newThreshold,
          peopleBefore,
          peopleAfter: nextPayload.clusters?.length ?? 0,
          reviewBefore,
          reviewAfter: nextPayload.review_paths?.length ?? nextPayload.review_faces?.length ?? 0,
          groupsBefore,
          groupsAfter: getGroupPhotoIds(nextPayload).size,
        });
        onResultReady(nextPayload, activeRunId, res.undo_depth);
        setNotice(`Applied ${newThreshold.toFixed(2)}.`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Regrouping failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleUndo = async (steps = 1) => {
    setBusyAction('undo');
    await flushPaint();
    try {
      if (activeBrowserRun && activeBrowserRun.undoStack.length > 0) {
        const stack = [...activeBrowserRun.undoStack];
        const count = Math.max(1, Math.min(steps, stack.length));
        let restored = activeBrowserRun.undoStack[stack.length - 1];
        for (let i = 0; i < count; i++) {
          restored = stack.pop()!;
        }
        if (restored.constraintsSnapshot) {
          saveClusteringConstraints(restored.constraintsSnapshot);
          updateConstraints(restored.constraintsSnapshot);
        }
        // Keep the user's Match Strictness slider value intact on Undo.
        onBrowserRunUpdated({
          ...activeBrowserRun,
          result: restored.result,
          matchThreshold: restored.result.match_threshold ?? activeBrowserRun.matchThreshold,
          undoStack: stack,
        });
        setLastRegroupDiff(null);
        setExcludedMergePairIds(new Set());
        setNotice(count > 1 ? `Undid ${count} actions (back to before: ${restored.action}).` : `Undid: ${restored.action}`);
        return;
      }
      if (activeRunId && health?.ok) {
        const res = await backendApi.undoRun(activeRunId);
        if (res.ok && res.payload) {
          onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth ?? 0);
          setNotice(`Undid: ${res.undone_action ?? 'last change'}`);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Undo failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleRenameSelected = async () => {
    if (!activeCluster || !renameDraft.trim()) return;
    const trimmed = renameDraft.trim();
    if (activeBrowserRun) {
      const duplicate = activeBrowserRun.result.clusters.find(
        (c) => c.cluster_id !== activeCluster.cluster_id && c.name.trim().toLowerCase() === trimmed.toLowerCase()
      );
      if (duplicate) {
        setError(
          `Another group is already named "${duplicate.name}". Use Merge to combine them, or pick a different name.`
        );
        return;
      }
      if (activeCluster.centroid?.length) {
        const updatedKnown = rememberKnownPerson(trimmed, activeCluster.centroid, activeCluster.face_ids.length);
        setKnownPeople(updatedKnown);
        recordUserLearningFeedback({
          action: 'rename',
          label: 1,
          sourceRunId: activeBrowserRun.id,
          personId: activeCluster.cluster_id,
          personName: trimmed,
          similarity: 0.9,
          embedding: activeCluster.centroid,
        });
      }
      const next = renameEngineCluster(activeBrowserRun.result, activeCluster.cluster_id, trimmed);
      applyBrowserMutation(`Rename to ${trimmed}`, next);
      setRenameDraft(trimmed);
      setNotice(`Renamed to "${trimmed}" and remembered for future sorts.`);
    } else if (activeRunId && health?.ok) {
      try {
        const res = await backendApi.renameCluster(activeRunId, activeCluster.cluster_id, trimmed);
        onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
        setRenameDraft(trimmed);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Rename failed.');
      }
    }
  };

  const handleMarkNotSamePerson = (clusterIdA: string, clusterIdB: string) => {
    if (!activeBrowserRun || clusterIdA === clusterIdB) return;
    const allFaces = activeBrowserRun.result.all_faces ?? [];
    const cA = activeBrowserRun.result.clusters.find((c) => c.cluster_id === clusterIdA);
    const cB = activeBrowserRun.result.clusters.find((c) => c.cluster_id === clusterIdB);
    if (!cA || !cB) return;
    const prevConstraints = loadClusteringConstraints();
    const keysA = cA.face_ids
      .map((fid) => allFaces.find((f) => f.face_id === fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);
    const keysB = cB.face_ids
      .map((fid) => allFaces.find((f) => f.face_id === fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);
    const nextConstraints = recordClusterPairCannotLink(keysA, keysB);
    updateConstraints(nextConstraints);
    recordUserLearningFeedback({
      action: 'split',
      label: 0,
      sourceRunId: activeBrowserRun.id,
      personId: cA.cluster_id,
      personName: cA.name,
      faceAKey: keysA[0],
      faceBKey: keysB[0],
      similarity: cA.centroid && cB.centroid ? cosineSimilarity(cA.centroid, cB.centroid) : 0.4,
    });
    // Record an Undo entry so "Not the same person" can also be undone in one click.
    applyBrowserMutation(`Mark "${cA.name}" ≠ "${cB.name}"`, activeBrowserRun.result, prevConstraints);
    setComparePair(null);
    setNotice(`Remembered that "${cA.name}" and "${cB.name}" are not the same person.`);
  };

  const handleMergePair = async (targetId: string, sourceId: string, label = 'Merge split groups') => {
    if (!activeBrowserRun || targetId === sourceId) return;
    setBusyAction(`merge:${targetId}:${sourceId}`);
    await flushPaint();
    try {
      const allFaces = activeBrowserRun.result.all_faces ?? [];
      const targetCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === targetId);
      const sourceCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === sourceId);
      if (!targetCluster || !sourceCluster) return;
      const prevConstraints = loadClusteringConstraints();
      const targetKeys = targetCluster.face_ids
        .map((fid) => allFaces.find((f) => f.face_id === fid))
        .filter((f): f is NonNullable<typeof f> => Boolean(f))
        .map(faceConstraintKey);
      const sourceKeys = sourceCluster.face_ids
        .map((fid) => allFaces.find((f) => f.face_id === fid))
        .filter((f): f is NonNullable<typeof f> => Boolean(f))
        .map(faceConstraintKey);
      const updatedConstraints = recordMergeConstraint(targetKeys, sourceKeys);
      updateConstraints(updatedConstraints);
      recordUserLearningFeedback({
        action: 'merge',
        label: 1,
        bulk: false,
        sourceRunId: activeBrowserRun.id,
        personId: targetCluster.cluster_id,
        personName: targetCluster.name,
        faceAKey: targetKeys[0],
        faceBKey: sourceKeys[0],
        similarity:
          targetCluster.centroid && sourceCluster.centroid
            ? cosineSimilarity(targetCluster.centroid, sourceCluster.centroid)
            : 0.5,
        embedding: sourceCluster.centroid,
      });
      const next = mergeEngineClusters(activeBrowserRun.result, targetId, sourceId);
      applyBrowserMutation(label, next, prevConstraints);
      setComparePair(null);
      setNotice(`Merged "${sourceCluster.name}" into "${targetCluster.name}" and remembered this correction.`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleMergeAllSuggested = async () => {
    if (!activeBrowserRun || suggestedMerges.length === 0) return;
    setBusyAction('merge-all');
    await flushPaint();
    try {
      const prevConstraints = loadClusteringConstraints();
      const outcome = runMergeAllFixedPoint(activeBrowserRun.result, matchThreshold, {
        excludedPairIds: excludedMergePairIds,
        constraints: prevConstraints,
      });
      if (outcome.totalMerges === 0) {
        setNotice('No eligible merges selected.');
        return;
      }
      let latestConstraints = prevConstraints;
      for (const rec of outcome.constraintRecords) {
        latestConstraints = recordMergeConstraint(rec.targetKeys, rec.sourceKeys);
        recordUserLearningFeedback({
          action: 'merge',
          label: 1,
          bulk: true,
          sourceRunId: activeBrowserRun.id,
          faceAKey: rec.targetKeys[0],
          faceBKey: rec.sourceKeys[0],
          similarity: Math.max(0.35, matchThreshold),
        });
      }
      updateConstraints(latestConstraints);
      applyBrowserMutation(
        `Merge all (${outcome.totalMerges} merges, ${outcome.peopleBefore} → ${outcome.peopleAfter} people)`,
        outcome.result,
        prevConstraints
      );
      setExcludedMergePairIds(new Set());
      setShowSuggestedMerges(false);
      setNotice(
        `Merged ${outcome.totalMerges} group pair(s) across ${outcome.rounds} pass(es)` +
          (outcome.followUpMerges > 0 ? ` (${outcome.followUpMerges} follow-up merge(s) found after merging)` : '') +
          `. People: ${outcome.peopleBefore} → ${outcome.peopleAfter}. Tap Undo to revert everything in one step.`
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleMoveAllSuggested = async () => {
    if (!activeBrowserRun || !suspiciousFlags) return;
    setBusyAction('move-all');
    await flushPaint();
    try {
      const outcome = moveAllFlaggedFaces(activeBrowserRun.result, suspiciousFlags);
      setBlockedMoves(outcome.blockedMoves);
      if (outcome.movedCount === 0) {
        setNotice(
          outcome.blockedMoves.length > 0
            ? `${outcome.blockedMoves.length} move(s) paused — same photo appears in both groups (photo-in-photo?). Compare both faces below to decide.`
            : 'No flagged faces had a target suggestion.'
        );
        return;
      }
      applyBrowserMutation(`Move ${outcome.movedCount} flagged face(s)`, outcome.result);
      setSuspiciousFlags(null);
      setNotice(
        `Moved ${outcome.movedCount} face(s)` +
          (outcome.blockedMoves.length > 0
            ? ` (${outcome.blockedMoves.length} paused for same-photo comparison below)`
            : '') +
          '. Use Undo if any are wrong.'
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handlePasteFiles = (pasted: File[]) => {
    if (pasted.length === 0) return;
    void ingestFiles(pasted, false);
    setNotice(`Pasted ${pasted.length} file(s).`);
  };

  const pasteSortRef = useRef(handlePasteFiles);
  pasteSortRef.current = handlePasteFiles;
  useEffect(() => registerPasteZone('sort', 'main', (files) => pasteSortRef.current(files), true), []);

  const handlePaste = (e: ClipboardEvent<HTMLDivElement>) => {
    const pasted = extractFilesFromClipboardEvent(e, 'pasted_sort');
    if (pasted.length === 0) return;
    e.preventDefault();
    handlePasteFiles(pasted);
  };

  const handlePasteButton = async () => {
    const res = await readFilesFromClipboardButton(['images', 'videos', 'pdfs', 'zips'], 'pasted_sort', {
      onFallbackPick: () => photosInputRef.current?.click(),
    });
    if (res.files.length > 0) {
      void ingestFiles(res.files, false);
      setNotice(res.notice ?? `Pasted ${res.files.length} photo(s).`);
    } else if (res.notice) {
      setNotice(res.notice);
    }
  };

  const handleBulkAssignUnclearFaces = (faceIds: string[], targetClusterId: string | '__new__') => {
    if (!activeBrowserRun || faceIds.length === 0) return;
    const allFaces = activeBrowserRun.result.all_faces ?? [];
    const faceById = new Map(allFaces.map((f) => [f.face_id, f]));
    const selectedFaces = faceIds
      .map((id) => faceById.get(id))
      .filter((f): f is NonNullable<typeof f> => Boolean(f));
    if (selectedFaces.length === 0) return;

    const prevConstraints = loadClusteringConstraints();
    let updatedConstraints = prevConstraints;
    const assignedIds = new Set<string>();
    let skippedSamePhoto = 0;

    if (targetClusterId === '__new__') {
      const usedPhotos = new Set<string>();
      const accepted: typeof selectedFaces = [];
      for (const f of selectedFaces) {
        if (f.photo_path && usedPhotos.has(f.photo_path)) {
          skippedSamePhoto += 1;
          continue;
        }
        if (f.photo_path) usedPhotos.add(f.photo_path);
        accepted.push(f);
        assignedIds.add(f.face_id);
      }
      if (accepted.length === 0) return;
      const nextNum = activeBrowserRun.result.clusters.length + 1;
      const newCluster = {
        cluster_id: `person-review-${Date.now().toString(36)}`,
        name: `Person ${nextNum}`,
        is_named: false,
        face_ids: accepted.map((f) => f.face_id),
        centroid: accepted[0].embedding,
      };
      const remainingReview = (activeBrowserRun.result.review_faces ?? []).filter((f) => !assignedIds.has(f.face_id));
      const remainingReviewPaths = Array.from(new Set(remainingReview.map((f) => f.photo_path)));
      const remainingOthers = (activeBrowserRun.result.others_faces ?? []).filter((f) => !assignedIds.has(f.face_id));
      const remainingOthersPaths = Array.from(new Set(remainingOthers.map((f) => f.photo_path)));
      applyBrowserMutation(
        `Create "${newCluster.name}" from ${accepted.length} face(s)`,
        {
          ...activeBrowserRun.result,
          clusters: [...activeBrowserRun.result.clusters, newCluster],
          others_faces: remainingOthers,
          others_paths: remainingOthersPaths,
          review_faces: remainingReview,
          review_paths: remainingReviewPaths,
        },
        prevConstraints
      );
      setNotice(
        `Created "${newCluster.name}" with ${accepted.length} face(s)` +
          (skippedSamePhoto > 0 ? ` (${skippedSamePhoto} skipped to keep one face per photo).` : '.')
      );
      return;
    }

    const targetCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === targetClusterId);
    if (!targetCluster) return;
    const targetPhotos = new Set<string>();
    for (const fid of targetCluster.face_ids) {
      const pp = faceById.get(fid)?.photo_path;
      if (pp) targetPhotos.add(pp);
    }
    const targetKeys = targetCluster.face_ids
      .map((fid) => faceById.get(fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);

    const addedIds: string[] = [];
    const addedKeys: string[] = [];
    for (const f of selectedFaces) {
      if (f.photo_path && targetPhotos.has(f.photo_path)) {
        skippedSamePhoto += 1;
        continue;
      }
      if (f.photo_path) targetPhotos.add(f.photo_path);
      addedIds.push(f.face_id);
      addedKeys.push(faceConstraintKey(f));
      assignedIds.add(f.face_id);
    }
    if (addedIds.length === 0) {
      setNotice('Skipped: that person already has a face from the same photo.');
      return;
    }

    updatedConstraints = recordMergeConstraint(targetKeys, addedKeys);
    updateConstraints(updatedConstraints);

    const remainingReview = (activeBrowserRun.result.review_faces ?? []).filter((f) => !assignedIds.has(f.face_id));
    const remainingReviewPaths = Array.from(new Set(remainingReview.map((f) => f.photo_path)));
    const remainingOthers = (activeBrowserRun.result.others_faces ?? []).filter((f) => !assignedIds.has(f.face_id));
    const remainingOthersPaths = Array.from(new Set(remainingOthers.map((f) => f.photo_path)));
    const updatedClusters = activeBrowserRun.result.clusters.map((c) =>
      c.cluster_id === targetClusterId
        ? { ...c, face_ids: Array.from(new Set([...c.face_ids, ...addedIds])) }
        : c
    );
    applyBrowserMutation(
      `Assign ${addedIds.length} face(s) to ${targetCluster.name}`,
      {
        ...activeBrowserRun.result,
        clusters: updatedClusters,
        others_faces: remainingOthers,
        others_paths: remainingOthersPaths,
        review_faces: remainingReview,
        review_paths: remainingReviewPaths,
      },
      prevConstraints
    );
    setNotice(
      `Assigned ${addedIds.length} face(s) to "${targetCluster.name}"` +
        (skippedSamePhoto > 0 ? ` (${skippedSamePhoto} skipped for same-photo safety)` : '') +
        ' and remembered.'
    );
  };

  const handleAssignUnclearFace = (faceId: string, targetClusterId: string | '__new__') => {
    handleBulkAssignUnclearFaces([faceId], targetClusterId);
  };

  const handleMergeIntoSelected = async (sourceId: string) => {
    if (!activeCluster || sourceId === activeCluster.cluster_id) return;
    if (activeBrowserRun) {
      setBusyAction(`merge:${activeCluster.cluster_id}:${sourceId}`);
      await flushPaint();
      try {
        const prevConstraints = loadClusteringConstraints();
        const allFaces = activeBrowserRun.result.all_faces ?? [];
        const targetCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === activeCluster.cluster_id);
        const sourceCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === sourceId);
        if (targetCluster && sourceCluster) {
          const targetKeys = targetCluster.face_ids
            .map((fid) => allFaces.find((f) => f.face_id === fid))
            .filter((f): f is NonNullable<typeof f> => Boolean(f))
            .map(faceConstraintKey);
          const sourceKeys = sourceCluster.face_ids
            .map((fid) => allFaces.find((f) => f.face_id === fid))
            .filter((f): f is NonNullable<typeof f> => Boolean(f))
            .map(faceConstraintKey);
          const updatedConstraints = recordMergeConstraint(targetKeys, sourceKeys);
          updateConstraints(updatedConstraints);
        }
        const next = mergeEngineClusters(activeBrowserRun.result, activeCluster.cluster_id, sourceId);
        applyBrowserMutation('Merge people', next, prevConstraints);
        setComparePair(null);
        setNotice('Merged people together and remembered this correction.');
      } finally {
        setBusyAction(null);
      }
    } else if (activeRunId && health?.ok) {
      setBusyAction(`merge:${activeCluster.cluster_id}:${sourceId}`);
      try {
        const res = await backendApi.mergeClusters(activeRunId, activeCluster.cluster_id, sourceId);
        onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Merge failed.');
      } finally {
        setBusyAction(null);
      }
    }
  };

  const handleSplitPhoto = (clusterId: string, photoPath: string) => {
    if (!activeBrowserRun) return;
    const prevConstraints = loadClusteringConstraints();
    const allFaces = activeBrowserRun.result.all_faces ?? [];
    const cluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === clusterId);
    const face = allFaces.find(
      (f) => f.photo_path === photoPath && cluster?.face_ids.includes(f.face_id)
    );
    if (!face || !cluster) return;
    const remainingKeys = cluster.face_ids
      .filter((fid) => fid !== face.face_id)
      .map((fid) => allFaces.find((f) => f.face_id === fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);
    const updatedConstraints = recordSplitConstraint(faceConstraintKey(face), remainingKeys);
    updateConstraints(updatedConstraints);
    const next = splitFaceToNewCluster(activeBrowserRun.result, clusterId, face.face_id);
    applyBrowserMutation('Split photo to new person', next, prevConstraints);
    setNotice('Split selected photo into its own new person and remembered this correction.');
  };

  const handleDownloadPersonZip = async (clusterId: string) => {
    const cluster = activeResult?.clusters.find((c) => c.cluster_id === clusterId);
    if (!cluster || !activeBrowserRun) return;
    const allPaths = cluster.photo_paths ?? [];
    const paths = includeGroupInPersonZip
      ? allPaths
      : allPaths.filter((p) => !groupPhotoIds.has(p));
    const entries: Array<{ name: string; data: Uint8Array }> = [];
    const used = new Set<string>();
    let usedThumbOnly = false;
    for (const pid of paths) {
      const rec = itemById.get(pid);
      if (!rec || !rec.blob || rec.blob.size === 0) continue;
      if (rec.isThumbnailOnly) usedThumbOnly = true;
      let nm = rec.name;
      let n = 1;
      while (used.has(nm.toLowerCase())) {
        const dot = rec.name.lastIndexOf('.');
        nm = dot >= 0 ? `${rec.name.slice(0, dot)}_${n}${rec.name.slice(dot)}` : `${rec.name}_${n}`;
        n++;
      }
      used.add(nm.toLowerCase());
      entries.push({ name: nm, data: new Uint8Array(await rec.blob.arrayBuffer()) });
    }
    if (entries.length === 0) {
      setNotice(`No previewable photos for ${cluster.name}. Enable "Also copy group photos to each person" or reselect originals.`);
      return;
    }
    triggerBlobDownload(createZipBlob(entries), `${sanitizeFilename(cluster.name)}.zip`);
    setNotice(
      `Downloaded ${entries.length} ${usedThumbOnly ? 'thumbnail preview(s)' : 'photo(s)'} for ${cluster.name}.` +
        (usedThumbOnly ? ' Reselect original files above for full-resolution ZIPs.' : '')
    );
  };

  const handleSharePerson = async (clusterId: string) => {
    const cluster = activeResult?.clusters.find((c) => c.cluster_id === clusterId);
    if (!cluster || !activeBrowserRun) return;
    const allPaths = cluster.photo_paths ?? [];
    const paths = includeGroupInPersonZip
      ? allPaths
      : allPaths.filter((p) => !groupPhotoIds.has(p));
    const entries: Array<{ name: string; data: Uint8Array }> = [];
    const used = new Set<string>();
    for (const pid of paths) {
      const rec = itemById.get(pid);
      if (!rec || !rec.blob || rec.blob.size === 0) continue;
      let nm = rec.name;
      let n = 1;
      while (used.has(nm.toLowerCase())) {
        const dot = rec.name.lastIndexOf('.');
        nm = dot >= 0 ? `${rec.name.slice(0, dot)}_${n}${rec.name.slice(dot)}` : `${rec.name}_${n}`;
        n++;
      }
      used.add(nm.toLowerCase());
      entries.push({ name: nm, data: new Uint8Array(await rec.blob.arrayBuffer()) });
    }
    if (entries.length === 0) {
      setNotice(`No previewable photos available to share for ${cluster.name}.`);
      return;
    }
    const zipBlob = createZipBlob(entries);
    const filename = `${sanitizeFilename(cluster.name)}_photos.zip`;
    const zipFile = new File([zipBlob], filename, { type: 'application/zip' });
    const summaryText = `${cluster.name}: ${entries.length} photo(s) sorted in FaceNest.`;
    try {
      if (typeof navigator !== 'undefined' && typeof navigator.share === 'function' && navigator.canShare?.({ files: [zipFile] })) {
        await navigator.share({ title: `${cluster.name} photos`, text: summaryText, files: [zipFile] });
        setNotice(`Shared ${entries.length} photo(s) for ${cluster.name}.`);
        return;
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') return;
    }
    triggerBlobDownload(zipBlob, filename);
    try {
      await navigator.clipboard?.writeText(summaryText);
    } catch {
      // ignore clipboard refusal
    }
    setNotice(`Downloaded ${filename} and copied summary for ${cluster.name} (browser does not support direct file share).`);
  };

  const handleDownloadAllSortedZip = async (only?: unknown) => {
    if (activeBrowserRun && activeResult) {
      const zipSources: ZipSourceItem[] = [];
      let usedThumbOnly = false;
      const usedFolders = new Set<string>();
      const claimFolder = (folder: string): string => {
        const base = sanitizeFolderName(folder);
        let candidate = base;
        let idx = 2;
        while (usedFolders.has(candidate.toLowerCase())) {
          candidate = `${base} (${idx})`;
          idx++;
        }
        usedFolders.add(candidate.toLowerCase());
        return candidate;
      };
      const addFromList = (folder: string, ids: string[]) => {
        const clean = claimFolder(folder);
        const used = new Set<string>();
        for (const pid of ids) {
          if (only instanceof Set && !only.has(pid)) continue;
          const rec = itemById.get(pid);
          if (!rec || !rec.blob || rec.blob.size === 0) continue;
          if (rec.isThumbnailOnly) usedThumbOnly = true;
          let nm = rec.name;
          let n = 1;
          while (used.has(nm.toLowerCase())) {
            const dot = rec.name.lastIndexOf('.');
            nm = dot >= 0 ? `${rec.name.slice(0, dot)}_${n}${rec.name.slice(dot)}` : `${rec.name}_${n}`;
            n++;
          }
          used.add(nm.toLowerCase());
          const blob = rec.blob;
          zipSources.push({
            name: `${clean}/${nm}`,
            sizeBytes: blob.size || 0,
            readBytes: async () => new Uint8Array(await blob.arrayBuffer()),
          });
        }
      };

      for (const c of activeResult.clusters) {
        const cPaths = c.photo_paths ?? [];
        const chosen = includeGroupInPersonZip
          ? cPaths
          : cPaths.filter((p) => !groupPhotoIds.has(p));
        if (chosen.length > 0) {
          addFromList(c.name, chosen);
        }
      }
      if (groupPhotoIds.size > 0) {
        addFromList('Group photos', Array.from(groupPhotoIds));
      }
      if (othersZipPhotoIds.length > 0) {
        addFromList('Others', othersZipPhotoIds);
      }
      addFromList('Review', reviewZipPhotoIds);
      addFromList('No Face', activeResult.no_face_paths);

      if (zipSources.length === 0) {
        setError('No photos available to zip.');
        return;
      }
      const baseFilename = `${sanitizeFilename(activeBrowserRun.name)}_sorted.zip`;
      const parts = planZipParts(zipSources);
      const reviewInGroupCount = reviewAllPhotoIds.length - reviewZipPhotoIds.length;
      if (parts.length > 1) {
        const totalBytes = zipSources.reduce((sum, item) => sum + (item.sizeBytes || 0), 0);
        setPendingMultiPartZip({
          baseFilename,
          parts,
          totalFiles: zipSources.length,
          totalBytes,
          usedThumbOnly,
          groupCount: groupPhotoIds.size,
          reviewInGroupCount,
        });
        setNotice(
          `Ready to export ${zipSources.length} files (${formatBytes(totalBytes)}) in ${parts.length} ZIP parts. Phone browsers may block later automatic downloads, so you can download all parts or tap each part individually below.`
        );
        return;
      }
      setPendingMultiPartZip(null);
      const { totalParts, totalFiles } = await downloadZipInParts(zipSources, baseFilename, {
        onPart: (idx, total, count) => {
          if (total > 1) {
            setNotice(`Downloading sorted ZIP part ${idx} of ${total} (${count} files)...`);
          }
        },
      });
      setNotice(
        `Downloaded sorted ZIP${totalParts > 1 ? ` in ${totalParts} parts` : ''} (${totalFiles} ${usedThumbOnly ? 'thumbnail previews' : 'files'}` +
          (groupPhotoIds.size > 0
            ? includeGroupInPersonZip
              ? `, ${groupPhotoIds.size} group photo(s) in "Group photos" & each person`
              : `, ${groupPhotoIds.size} group photo(s) placed in "Group photos"`
            : '') +
          (reviewInGroupCount > 0
            ? `; Review folder has ${reviewZipPhotoIds.length} photo(s) because ${reviewInGroupCount} photo(s) with unclear faces are already in "Group photos"`
            : '') +
          ').' +
          (usedThumbOnly ? ' Reselect original files above to export full-resolution photos.' : '')
      );
      return;
    }

    if (activeRunId && health?.ok) {
      triggerUrlDownload(runZipUrl(activeRunId), `facenest_${activeRunId}.zip`);
    }
  };

  const handleCheckMatches = () => {
    if (!activeResult) return;
    const flags = findSuspiciousMatches(activeResult, matchThreshold);
    setSuspiciousFlags(flags);
    setNotice(
      flags.length === 0
        ? 'Match check complete: no obvious wrongly matched faces found.'
        : `Match check found ${flags.length} face(s) worth reviewing below.`
    );
  };

  const handleDownloadSelectedZip = async () => {
    if (checkedItems.length === 0) return;
    // After sorting, the selection is downloaded in person folders.
    if (activeResult && activeBrowserRun) {
      await handleDownloadAllSortedZip(new Set(checkedItems.map((p) => p.id)));
      return;
    }
    const entries = await Promise.all(
      checkedItems.map(async (p) => ({
        name: p.relPath || p.name,
        data: new Uint8Array(await p.blob.arrayBuffer()),
      }))
    );
    triggerBlobDownload(createZipBlob(entries), 'facenest_selected_photos.zip');
    setNotice(`Downloaded ${entries.length} selected item(s).`);
  };

  const activeCluster =
    activeResult?.clusters.find((c) => c.cluster_id === selectedClusterId) ??
    activeResult?.clusters[0] ??
    null;

  useEffect(() => {
    if (activeCluster) setRenameDraft(activeCluster.name);
  }, [activeCluster?.cluster_id]);

  const isWorking =
    Boolean(loadProgress) ||
    progress?.status === 'loading-model' ||
    progress?.status === 'running' ||
    progress?.status === 'paused';

  useEffect(() => {
    if (!isWorking) return;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [isWorking]);

  const unreadableGroups = useMemo(
    () => groupUnreadableFiles(activeResult?.unreadable_files ?? []),
    [activeResult?.unreadable_files]
  );

  const handleRetryUnreadable = async (pathsToRetry: string[]) => {
    if (isWorking) return;
    if (!activeBrowserRun) {
      setError('Re-select the failed files and tap Sort faces to retry.');
      return;
    }
    const targetNames = new Set(pathsToRetry);
    const sourcePool = checkedItems.length > 0 ? checkedItems : activeBrowserRun.items;
    const retryItems: BrowserSortInputItem[] = sourcePool
      .filter((it) => targetNames.has(it.name) || targetNames.has(it.id))
      .map((it) => ({
        id: it.id,
        name: it.name,
        relPath: it.relPath,
        sourceKind: it.sourceKind,
        timestampSeconds: 'timestampSeconds' in it ? it.timestampSeconds : undefined,
        blob: it.blob,
      }));
    if (retryItems.length === 0) {
      setError('Those failed files are not loaded on this page anymore. Re-select them above to retry.');
      return;
    }

    setError(null);
    setNotice(`Retrying ${retryItems.length} failed file(s)...`);
    wasRunningRef.current = true;
    const retryIds = new Set(retryItems.map((i) => i.id));
    const existingItems = activeBrowserRun.items.filter((i) => !retryIds.has(i.id));
    const existingIds = existingItems.map((i) => i.id);
    const remainingUnreadable = activeBrowserRun.result.unreadable_files.filter(
      (u) => !targetNames.has(u.path)
    );
    const combinedInput: BrowserSortInputItem[] = [
      ...existingItems.map((it) => ({
        id: it.id,
        name: it.name,
        relPath: it.relPath,
        sourceKind: it.sourceKind,
        timestampSeconds: it.timestampSeconds,
        blob: it.blob,
      })),
      ...retryItems,
    ];
    const retryCheckpoint: SortCheckpointState = {
      runId: activeBrowserRun.id,
      total: combinedInput.length,
      completedIds: existingIds,
      allFaces: activeBrowserRun.result.all_faces ?? [],
      noFacePaths: activeBrowserRun.result.no_face_paths.filter((p) => !retryIds.has(p)),
      unreadableFiles: remainingUnreadable,
      storedItems: existingItems,
      thumbnails: activeBrowserRun.thumbnails,
      elapsedBeforeMs: Math.max(0, activeBrowserRun.elapsedSeconds * 1000),
      cacheHits: activeBrowserRun.cacheHits,
      faceSeq: (activeBrowserRun.result.all_faces ?? []).length,
    };
    try {
      const updatedRun = await runBrowserFaceSort(combinedInput, {
        runType: activeBrowserRun.runType,
        sourceLabel: activeBrowserRun.sourceLabel,
        matchThreshold,
        fastMode,
        crowdMode,
        retryCloseup,
        resumeCheckpoint: retryCheckpoint,
        onFallbackNotice: (reason) => setNotice(reason),
        onProgress: setProgress,
        controllerRef,
        getLiveSettings: () => liveSettingsRef.current,
      });
      wasRunningRef.current = false;
      onBrowserRunReady(updatedRun);
      setNotice(`Retried ${retryItems.length} file(s). Remaining unreadable: ${updatedRun.result.unreadable_files.length}.`);
    } catch (err) {
      wasRunningRef.current = false;
      const msg = err instanceof Error ? err.message : 'Retry failed.';
      if (msg !== 'Sorting cancelled.') setError(msg);
    }
  };

  const pendingJob = savedDraft?.pendingJob ?? null;

  return (
    <div className="space-y-10">
      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="sr-only"
        aria-label="Choose photo folder input"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void ingestFiles(files, true);
        }}
      />
      <input
        ref={photosInputRef}
        type="file"
        accept="image/*,.jfif,.jpe,application/pdf,.zip,application/zip"
        multiple
        className="sr-only"
        aria-label="Choose photos input"
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void ingestFiles(files, false);
        }}
      />
      <input
        ref={pdfInputRef}
        type="file"
        accept="application/pdf"
        multiple
        className="sr-only"
        aria-label="Choose PDFs input"
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void ingestFiles(files, false);
        }}
      />
      <input
        ref={zipInputRef}
        type="file"
        accept=".zip,application/zip"
        multiple
        className="sr-only"
        aria-label="Choose ZIP input"
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void ingestFiles(files, false);
        }}
      />

      {/* Editorial Header */}
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            Sort Photos &amp; PDFs
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Sort every photo by person, right in your browser.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Runs privately on your device — online or offline, with no setup. Drop photos, folders, or PDFs and your originals are never moved or uploaded.
          </p>
        </div>

        <div className="flex flex-col items-start lg:items-end gap-1.5 text-xs text-[var(--fn-muted)] shrink-0">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-[#2E7D4F]" />
            <span className="text-[var(--fn-ink)] font-medium">
              {progress?.provider && progress.provider !== 'initializing'
                ? progress.provider === 'WebGPU'
                  ? 'Ready · Fast graphics mode'
                  : 'Ready · On-device mode'
                : 'Ready on your device'}
            </span>
          </div>
          <OfflineReadyBadge
            cached={offlineStatus.cached}
            total={offlineStatus.total}
            preparing={savingOffline}
            onClickPrepare={handlePrepareOffline}
          />
          {storageInfo && (
            <span className="tabular-nums">
              Saved: {storageInfo.runsCount} sorts · {formatBytes(storageInfo.usedBytes)}
            </span>
          )}
        </div>
      </section>

      {/* Offline asset caching progress */}
      {savingOffline && offlineProgress && (
        <ProgressPanel
          label="Saving for offline use"
          message={`Downloading ${offlineProgress.current} for offline use...`}
          done={offlineProgress.done}
          total={offlineProgress.total}
          etaSeconds={offlineProgress.etaSeconds}
          onCancel={() => {
            cancelOfflineRef.current = true;
          }}
        />
      )}

      {/* Resume unfinished sort after reload (single clear step, phone-safe) */}
      {pendingJob && !isWorking && pendingJob.completedIds.length < pendingJob.total && (
        <div className="fn-card p-4 border border-[var(--fn-accent)]/60 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="text-xs space-y-0.5">
            <p className="font-medium text-sm">Unfinished sort saved</p>
            <p className="text-[var(--fn-muted)] tabular-nums">
              {pendingJob.completedIds.length} of {pendingJob.total} items finished before closing.{' '}
              {checkedItems.length === 0
                ? 'Tap Continue to re-select your photos, PDF, or ZIP — sorting restarts automatically from where it stopped.'
                : 'Tap Continue to finish the remaining items right away.'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                if (checkedItems.length === 0) {
                  autoResumePendingRef.current = pendingJob;
                  photosInputRef.current?.click();
                  return;
                }
                void runSortWithOptionalResume(pendingJob);
              }}
              className="min-h-[44px] px-4 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              {checkedItems.length === 0 ? 'Continue — re-pick photos' : 'Continue sort'}
            </button>
            {checkedItems.length === 0 && (
              <button
                type="button"
                onClick={() => {
                  autoResumePendingRef.current = pendingJob;
                  folderInputRef.current?.click();
                }}
                className="min-h-[44px] px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5" /> Folder
              </button>
            )}
            {pendingJob.allFaces.length > 0 && (
              <button
                type="button"
                onClick={() => handleShowSavedCheckpointResults(pendingJob)}
                className="min-h-[44px] px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium cursor-pointer"
              >
                Show finished results
              </button>
            )}
            <button
              type="button"
              onClick={async () => {
                autoResumePendingRef.current = null;
                setSavedDraft(null);
                await Promise.all([
                  deleteDraftRecord('sort_draft').catch(() => {}),
                  deleteDraftRecord('sort_job_checkpoint').catch(() => {}),
                ]);
              }}
              className="min-h-[44px] px-3 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
            >
              Discard
            </button>
          </div>
        </div>
      )}

      {/* Drag & Drop + Pickers */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 space-y-5">
          <div
            tabIndex={0}
            onMouseEnter={() => markPasteZoneActive('sort', 'main')}
            onFocus={() => markPasteZoneActive('sort', 'main')}
            onClick={() => markPasteZoneActive('sort', 'main')}
            onPaste={handlePaste}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`fn-card p-6 space-y-5 fn-transition focus:outline-none focus:ring-1 focus:ring-[var(--fn-accent)] ${
              isDragging ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]' : ''
            }`}
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                  Pick, drop, or paste photos, folders, or PDFs
                </p>
                <span className="text-[11px] text-[var(--fn-muted)] hidden sm:inline-flex items-center gap-1">
                  <Upload className="w-3 h-3" /> Drag &amp; drop / Ctrl+V
                </span>
              </div>

              <div className="flex flex-wrap gap-2.5">
                <button
                  type="button"
                  onClick={() => folderInputRef.current?.click()}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <FolderOpen className="w-4 h-4" />
                  Choose folder
                </button>
                <button
                  type="button"
                  onClick={() => photosInputRef.current?.click()}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <Images className="w-4 h-4" />
                  Choose photos
                </button>
                <button
                  type="button"
                  onClick={() => pdfInputRef.current?.click()}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <FileText className="w-4 h-4" />
                  Choose PDF
                </button>
                <button
                  type="button"
                  onClick={() => zipInputRef.current?.click()}
                  className="px-4 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <Upload className="w-4 h-4" />
                  Choose ZIP
                </button>
                <button
                  type="button"
                  onClick={() => void handlePasteButton()}
                  className="px-3.5 py-2.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-sm font-medium inline-flex items-center gap-2 fn-transition cursor-pointer"
                >
                  <ClipboardPaste className="w-4 h-4" />
                  Paste
                </button>
              </div>
              <p className="text-[11px] text-[var(--fn-muted)]">
                On phone browsers where folder picking is unsupported, use <strong>Choose photos</strong> for multi-selection.{' '}
                {buildUnsupportedPasteNote(['images', 'videos', 'pdfs', 'zips'])}
              </p>

              {uploadStats && (
                <div className="mt-3 bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3.5 text-xs space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium break-all">{sourceLabel}</span>
                    <span className="text-[var(--fn-muted)] tabular-nums">
                      Total: {uploadStats.totalCount} files ({formatBytes(uploadStats.totalBytes)})
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 tabular-nums">
                    <div className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-2">
                      <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-muted)] block">Images</span>
                      <span className="font-medium">{uploadStats.images.count}</span>{' '}
                      <span className="text-[11px] text-[var(--fn-muted)]">({formatBytes(uploadStats.images.bytes)})</span>
                    </div>
                    <div className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-2">
                      <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-muted)] block">Videos</span>
                      <span className="font-medium">{uploadStats.videos.count}</span>{' '}
                      <span className="text-[11px] text-[var(--fn-muted)]">({formatBytes(uploadStats.videos.bytes)})</span>
                    </div>
                    <div className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-2">
                      <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-muted)] block">PDFs</span>
                      <span className="font-medium">{uploadStats.pdfs.count}</span>{' '}
                      <span className="text-[11px] text-[var(--fn-muted)]">({formatBytes(uploadStats.pdfs.bytes)})</span>
                    </div>
                    <div className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-2">
                      <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-muted)] block">Unsupported</span>
                      <span className="font-medium">{uploadStats.unsupported.count}</span>{' '}
                      <span className="text-[11px] text-[var(--fn-muted)]">({formatBytes(uploadStats.unsupported.bytes)})</span>
                    </div>
                  </div>
                  {uploadStats.unsupported.count > 0 && (
                    <div>
                      <button
                        type="button"
                        onClick={() => setShowUnsupported((s) => !s)}
                        className="text-[11px] text-[var(--fn-accent)] font-medium cursor-pointer"
                      >
                        {showUnsupported ? 'Hide' : 'Show'} {uploadStats.unsupported.count} unsupported file(s)
                      </button>
                      {showUnsupported && (
                        <p className="text-[11px] text-[var(--fn-muted)] mt-1 break-all">
                          {uploadStats.unsupported.files.map((f) => f.name).join(', ')}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-[var(--fn-border)]">
              <label className="flex items-start gap-2.5 text-sm cursor-pointer">
                <input
                  type="checkbox"
                  checked={fastMode}
                  onChange={(e) => setFastMode(e.target.checked)}
                  className="mt-0.5 accent-[var(--fn-accent)]"
                />
                <span>
                  <span className="font-medium block">Fast scan mode</span>
                  <span className="text-xs text-[var(--fn-muted)]">Quicker on phones &amp; large folders</span>
                </span>
              </label>
              <label className="flex items-start gap-2.5 text-sm cursor-pointer">
                <input
                  type="checkbox"
                  checked={retryCloseup}
                  onChange={(e) => setRetryCloseup(e.target.checked)}
                  className="mt-0.5 accent-[var(--fn-accent)]"
                />
                <span>
                  <span className="font-medium block">Retry close-up portraits</span>
                  <span className="text-xs text-[var(--fn-muted)]">Catches tightly cropped faces</span>
                </span>
              </label>
              <label className="flex items-start gap-2.5 text-sm cursor-pointer sm:col-span-2">
                <input
                  type="checkbox"
                  checked={crowdMode}
                  onChange={(e) => setCrowdMode(e.target.checked)}
                  className="mt-0.5 accent-[var(--fn-accent)]"
                />
                <span>
                  <span className="font-medium block">Crowd / group shot mode (tiled detection)</span>
                  <span className="text-xs text-[var(--fn-muted)]">
                    Scans overlapping high-resolution tiles to catch small faces in large crowds (100–1000+ faces). Uses more time &amp; memory.
                  </span>
                </span>
              </label>
              <div className="sm:col-span-2 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium">Sorting speed</span>
                  <div className="inline-flex border border-[var(--fn-border)] bg-[var(--fn-card)] p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => setSpeedProfile('responsive')}
                      className={`px-3 py-1.5 min-h-[34px] font-medium cursor-pointer fn-transition ${
                        speedProfile === 'responsive'
                          ? 'bg-[var(--fn-ink)] text-[var(--fn-bg)]'
                          : 'text-[var(--fn-muted)] hover:text-[var(--fn-ink)]'
                      }`}
                    >
                      Keep my device responsive
                    </button>
                    <button
                      type="button"
                      onClick={() => setSpeedProfile('fast')}
                      className={`px-3 py-1.5 min-h-[34px] font-medium cursor-pointer fn-transition ${
                        speedProfile === 'fast'
                          ? 'bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                          : 'text-[var(--fn-muted)] hover:text-[var(--fn-ink)]'
                      }`}
                    >
                      Fast
                    </button>
                  </div>
                </div>
                <label className="flex items-start gap-2 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={preferWebGpu}
                    onChange={(e) => setPreferWebGpu(e.target.checked)}
                    className="mt-0.5 accent-[var(--fn-accent)]"
                  />
                  <span className="text-[var(--fn-muted)]">
                    <span className="text-[var(--fn-ink)] font-medium">Try graphics acceleration</span> — falls back automatically to CPU if it errors or finds no faces.
                  </span>
                </label>
                <div className="pt-2 border-t border-[var(--fn-border)] space-y-2">
                  <label className="flex items-start justify-between gap-3 text-xs cursor-pointer">
                    <span className="text-[var(--fn-muted)]">
                      <span className="text-[var(--fn-ink)] font-medium block">Keep private local copy (optional)</span>
                      Off by default: saves only results and small thumbnails. Turn on to keep full photo copies privately in this browser.
                    </span>
                    <input
                      type="checkbox"
                      checked={keepLocalCopy}
                      onChange={(e) => setKeepLocalCopy(e.target.checked)}
                      className="mt-0.5 accent-[var(--fn-accent)] shrink-0"
                    />
                  </label>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] tabular-nums">
                    <span className="text-[var(--fn-muted)]">
                      Local copies stored:{' '}
                      <strong className="text-[var(--fn-ink)] font-medium">
                        {localCopyStats.itemCount > 0
                          ? `${localCopyStats.itemCount} photo(s) · ${formatBytes(localCopyStats.totalBytes)}`
                          : '0 bytes'}
                      </strong>
                    </span>
                    {localCopyStats.itemCount > 0 && (
                      <button
                        type="button"
                        disabled={shrinkingCopies || isWorking}
                        onClick={async () => {
                          setShrinkingCopies(true);
                          setError(null);
                          try {
                            const res = await shrinkStoredLocalCopiesToThumbnails();
                            await refreshStorage();
                            setNotice(
                              `Deleted ${res.shrunkCount} full local copy(ies) and freed ${formatBytes(res.freedBytes)}. Results and thumbnails were kept.`
                            );
                          } catch (err) {
                            setError(err instanceof Error ? err.message : 'Could not delete local copies.');
                          } finally {
                            setShrinkingCopies(false);
                          }
                        }}
                        className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[var(--fn-accent)] font-medium inline-flex items-center gap-1 disabled:opacity-40 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" /> {shrinkingCopies ? 'Deleting...' : 'Delete copies'}
                      </button>
                    )}
                  </div>
                </div>
              </div>
              {acceleratorReady && (
                <label className="flex items-start gap-2.5 text-sm cursor-pointer sm:col-span-2">
                  <input
                    type="checkbox"
                    checked={useAccelerator}
                    onChange={(e) => setUseAccelerator(e.target.checked)}
                    className="mt-0.5 accent-[var(--fn-accent)]"
                  />
                  <span>
                    <span className="font-medium block">Use optional local speed boost ({health?.active_provider})</span>
                    <span className="text-xs text-[var(--fn-muted)]">Uses your computer&apos;s helper if running</span>
                  </span>
                </label>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3 pt-2">
              <button
                type="button"
                onClick={() => void runSortWithOptionalResume(null)}
                disabled={checkedItems.length === 0 || isWorking}
                className="px-5 py-2.5 min-h-[44px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium fn-transition cursor-pointer disabled:cursor-not-allowed"
              >
                {isWorking ? 'Sorting...' : 'Sort faces'}
              </button>
              {checkedItems.length > 0 && (
                <button
                  type="button"
                  onClick={handleDownloadSelectedZip}
                  className="px-4 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" /> {activeResult ? 'Download selected, sorted (.zip)' : 'Download originals, unsorted (.zip)'}
                </button>
              )}
              {checkedItems.length === 0 && (
                <span className="text-xs text-[var(--fn-muted)]">
                  Pick at least one photo or PDF to enable sorting.
                </span>
              )}
            </div>
          </div>

          {/* Progress stays immediately visible under Sort faces on phones and PCs */}
          {loadProgress && (
            <ProgressPanel
              label={loadProgress.label}
              message={loadProgress.message}
              done={loadProgress.done}
              total={loadProgress.total}
              etaSeconds={loadProgress.etaSeconds}
              onCancel={() => {
                cancelLoadRef.current = true;
              }}
            />
          )}

          {progress && (
            <div className="space-y-2.5">
              <ProgressPanel
                label={
                  progress.status === 'loading-model'
                    ? 'Starting up'
                    : progress.status === 'completed'
                    ? 'Completed'
                    : progress.status === 'cancelled'
                    ? 'Stopped'
                    : 'Sorting photos'
                }
                message={progress.message}
                done={progress.done}
                total={progress.total}
                percent={progress.percent}
                elapsedSeconds={progress.elapsedSeconds}
                etaSeconds={progress.etaSeconds}
                paused={progress.status === 'paused'}
                speedLabel={`${progress.imagesPerSec.toFixed(1)}/s`}
                extraText={progress.cacheHits > 0 ? `${progress.cacheHits} cached` : undefined}
                showControls={progress.status === 'running' || progress.status === 'paused'}
                onPause={() => controllerRef.current?.pause()}
                onResume={() => controllerRef.current?.resume()}
                onCancel={() => controllerRef.current?.cancel()}
              />
              <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 grid grid-cols-2 sm:grid-cols-4 gap-3 text-[11px] tabular-nums">
                <div>
                  <span className="text-[var(--fn-muted)] uppercase tracking-[0.1em] block text-[10px]">Threads</span>
                  <span className="font-medium">
                    {progress.totalThreads ?? progress.numThreads * progress.workerCount} total ({progress.numThreads}/w){' '}
                    {progress.crossOriginIsolated ? '(isolated)' : '(single)'}
                  </span>
                </div>
                <div>
                  <span className="text-[var(--fn-muted)] uppercase tracking-[0.1em] block text-[10px]">Workers</span>
                  <span className="font-medium">{progress.workerCount}</span>
                </div>
                <div>
                  <span className="text-[var(--fn-muted)] uppercase tracking-[0.1em] block text-[10px]">Speed</span>
                  <span className="font-medium text-[var(--fn-accent)]">{progress.imagesPerSec.toFixed(2)} photos/s</span>
                </div>
                <div className="col-span-2 sm:col-span-1">
                  <span className="text-[var(--fn-muted)] uppercase tracking-[0.1em] block text-[10px]">Graphics accel.</span>
                  <span className="font-medium">
                    {progress.gpuStatus === 'active'
                      ? 'Active'
                      : progress.gpuStatus === 'off'
                      ? 'Off'
                      : progress.gpuStatus === 'fallback'
                      ? 'Fallback to CPU'
                      : 'Unavailable'}
                  </span>
                </div>
                {(progress.gpuStatus !== 'active' && progress.gpuReason) || progress.gpuRecoveredCount > 0 ? (
                  <p className="col-span-2 sm:col-span-4 text-[var(--fn-muted)] pt-2 border-t border-[var(--fn-border)] leading-relaxed">
                    {progress.gpuStatus === 'active' ? 'Graphics acceleration: Active. ' : progress.gpuReason ? `Graphics acceleration: ${progress.gpuReason} ` : ''}
                    {progress.gpuRecoveredCount > 0
                      ? `(${progress.gpuRecoveredCount} photo(s) automatically redone on CPU.)`
                      : ''}
                  </p>
                ) : null}
              </div>
            </div>
          )}

          {/* Live Preview: current photo with face boxes + clickable person cards + Pause/Cancel */}
          {isWorking && (livePhoto || (partialRun && partialRun.result.clusters.length > 0)) && (
            <div className="fn-card p-5 space-y-4 border border-[var(--fn-border)]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-accent)]">
                    Live preview
                    {partialRun && partialRun.result.clusters.length > 0
                      ? ` · ${partialRun.result.clusters.length} people so far`
                      : ''}
                  </p>
                  {partialRun && (
                    <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                      {partialRun.result.total_images_scanned} scanned · {partialRun.imagesPerSec.toFixed(1)} photos/s
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      progress?.status === 'paused'
                        ? controllerRef.current?.resume()
                        : controllerRef.current?.pause()
                    }
                    className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                  >
                    {progress?.status === 'paused' ? 'Resume' : 'Pause'}
                  </button>
                  <button
                    type="button"
                    onClick={() => controllerRef.current?.cancel()}
                    className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                  >
                    Cancel
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-start">
                {livePhoto && (
                  <div className="md:col-span-5 space-y-1.5">
                    <div className="w-full bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                      <div className="relative inline-block max-w-full">
                        <img
                          src={livePhoto.url}
                          alt={livePhoto.name}
                          className="block max-h-64 w-auto h-auto max-w-full"
                        />
                        {livePhoto.faceBoxes.map((fb, idx) => {
                          const [x1, y1, x2, y2] = fb.bboxNorm;
                          return (
                            <div
                              key={idx}
                              className="absolute border-2 border-[var(--fn-accent)] pointer-events-none"
                              style={{
                                left: `${Math.max(0, x1 * 100)}%`,
                                top: `${Math.max(0, y1 * 100)}%`,
                                width: `${Math.max(2, (x2 - x1) * 100)}%`,
                                height: `${Math.max(2, (y2 - y1) * 100)}%`,
                              }}
                            />
                          );
                        })}
                      </div>
                    </div>
                    <p className="text-[11px] text-[var(--fn-muted)] truncate tabular-nums">
                      {livePhoto.name} · {livePhoto.facesCount} face{livePhoto.facesCount === 1 ? '' : 's'}
                    </p>
                  </div>
                )}

                {partialRun && partialRun.result.clusters.length > 0 && (
                  <div className={livePhoto ? 'md:col-span-7' : 'md:col-span-12'}>
                    <div className="grid grid-cols-3 sm:grid-cols-4 gap-2.5 max-h-72 overflow-y-auto pr-0.5">
                      {partialRun.result.clusters.map((c) => {
                        const thumb = partialRun.personThumbs?.[c.cluster_id];
                        const count = c.photo_paths?.length ?? c.face_ids.length;
                        return (
                          <button
                            key={c.cluster_id}
                            type="button"
                            onClick={() => setOpenLiveClusterId(c.cluster_id)}
                            className="border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] p-1.5 text-center space-y-1 cursor-pointer fn-transition"
                          >
                            <div className="aspect-square w-full bg-[var(--fn-card)] overflow-hidden flex items-center justify-center">
                              {thumb ? (
                                <img src={thumb} alt={c.name} className="w-full h-full object-cover" decoding="async" />
                              ) : (
                                <span className="text-[10px] text-[var(--fn-muted)]">{count}</span>
                              )}
                            </div>
                            <p className="text-[11px] font-medium truncate">{c.name}</p>
                            <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                              {count} photo{count === 1 ? '' : 's'}
                            </p>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Live Person Preview Modal (open a person while sorting is still running) */}
          {isWorking && openLiveClusterId && partialRun && (() => {
            const cluster = partialRun.result.clusters.find((c) => c.cluster_id === openLiveClusterId);
            if (!cluster) return null;
            const liveItemMap = new Map(partialRun.items.map((it) => [it.id, it]));
            const paths = cluster.photo_paths ?? [];
            return (
              <div
                className="fixed inset-0 z-50 bg-black/65 flex items-center justify-center p-4"
                role="dialog"
                aria-modal="true"
                onClick={() => setOpenLiveClusterId(null)}
              >
                <div
                  className="fn-card w-full max-w-2xl max-h-[85vh] overflow-y-auto p-5 space-y-4"
                  onClick={(e) => e.stopPropagation()}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                        Live preview · Still scanning
                      </p>
                      <h3 className="fn-serif text-2xl font-medium">
                        {cluster.name} ({paths.length} photo{paths.length === 1 ? '' : 's'} so far)
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={() => setOpenLiveClusterId(null)}
                      className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                      aria-label="Close live person preview"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-4 gap-2">
                    {paths.map((pid) => {
                      const it = liveItemMap.get(pid);
                      return (
                        <div key={pid} className="aspect-square border border-[var(--fn-border)] bg-[var(--fn-surface)] overflow-hidden">
                          <ProgressiveThumb
                            blob={it?.isPreviewable === false ? null : it?.blob}
                            name={it?.name || pid}
                            compact
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            );
          })()}

          {/* Multi-select Thumbnail Grid */}
          {pickedItems.length > 0 && (
            <div className="fn-card p-5 space-y-4">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium tabular-nums">
                  {checkedItems.length} / {pickedItems.length} selected
                </span>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setCheckedIds(new Set(pickedItems.map((p) => p.id)))}
                    className="font-medium text-[var(--fn-accent)] cursor-pointer"
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    onClick={() => setCheckedIds(new Set())}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 max-h-72 overflow-y-auto">
                {pickedItems.slice(0, pickedVisibleCount).map((p) => {
                  const isChecked = checkedIds.has(p.id);
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => toggleItem(p.id)}
                      className={`relative border p-0.5 cursor-pointer fn-transition ${
                        isChecked ? 'border-[var(--fn-accent)]' : 'border-[var(--fn-border)] opacity-55'
                      }`}
                    >
                      <div className="aspect-square w-full overflow-hidden">
                        <ProgressiveThumb
                          blob={pickedThumbs.get(p.id) ?? p.blob}
                          name={p.name}
                          mimeType={pickedThumbs.has(p.id) ? 'image/jpeg' : p.blob.type}
                          compact
                        />
                      </div>
                      {p.sourceKind === 'pdf-page' && (
                        <span className="absolute bottom-1 left-1 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-[9px] px-1 uppercase tracking-wider">
                          PDF
                        </span>
                      )}
                      {isChecked && (
                        <span className="absolute top-1 right-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] p-0.5">
                          <Check className="w-2.5 h-2.5" />
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
              {pickedItems.length > pickedVisibleCount && (
                <div className="flex justify-center pt-1">
                  <button
                    type="button"
                    onClick={() => setPickedVisibleCount((c) => Math.min(pickedItems.length, c + 36))}
                    className="px-3.5 py-2 min-h-[38px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                  >
                    Show more ({pickedItems.length - pickedVisibleCount} remaining)
                  </button>
                </div>
              )}
            </div>
          )}

          {error && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[var(--fn-accent)] px-4 py-3 text-sm flex flex-wrap items-center justify-between gap-3">
              <span>{error}</span>
              {checkedItems.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setError(null);
                    void runSortWithOptionalResume(null, true, true);
                  }}
                  className="px-3 py-1.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer shrink-0"
                >
                  Retry (fresh scan)
                </button>
              )}
            </div>
          )}
          {notice && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[#2E7D4F] px-4 py-3 text-sm">
              {notice}
            </div>
          )}
        </div>

        {/* Right Column: Threshold Slider & Storage */}
        <aside className="lg:col-span-5 space-y-5">
          <div className="fn-card p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-medium">
                <SlidersHorizontal className="w-4 h-4 text-[var(--fn-accent)]" />
                <span>Match strictness</span>
              </div>
              <span className="fn-serif text-2xl tabular-nums text-[var(--fn-accent)]">
                {matchThreshold.toFixed(2)}
              </span>
            </div>

            <input
              type="range"
              min={0.25}
              max={0.85}
              step={0.01}
              value={matchThreshold}
              onChange={(e) => handleMatchThresholdChange(Number(e.target.value))}
              aria-label="Match strictness slider"
              className="w-full fn-range cursor-pointer"
            />

            <div className="flex justify-between text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">
              <span>0.25 looser</span>
              <span>0.34 default</span>
              <span>0.85 strict</span>
            </div>

            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Your strictness stays locked until you change it. Tap Apply to regroup from the original face data with this exact value.
            </p>

            {activeResult &&
              typeof activeResult.match_threshold === 'number' &&
              Math.abs(activeResult.match_threshold - matchThreshold) > 0.001 && (
                <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3 py-2 text-[11px] text-[var(--fn-muted)] tabular-nums">
                  Current groups were made at <span className="font-medium text-[var(--fn-ink)]">{activeResult.match_threshold.toFixed(2)}</span>. Slider stays at{' '}
                  <span className="font-medium text-[var(--fn-ink)]">{matchThreshold.toFixed(2)}</span> — tap Apply to regroup.
                </div>
              )}

            {lastRegroupDiff && (
              <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2.5 text-[11px] tabular-nums space-y-1">
                <p className="font-medium text-[var(--fn-ink)]">
                  Applied {lastRegroupDiff.threshold.toFixed(2)} (exact)
                </p>
                <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[var(--fn-muted)]">
                  <span>
                    People: <strong className="text-[var(--fn-ink)]">{lastRegroupDiff.peopleBefore} → {lastRegroupDiff.peopleAfter}</strong>
                  </span>
                  <span>
                    Review: <strong className="text-[var(--fn-ink)]">{lastRegroupDiff.reviewBefore} → {lastRegroupDiff.reviewAfter}</strong>
                  </span>
                  <span>
                    Group photos: <strong className="text-[var(--fn-ink)]">{lastRegroupDiff.groupsBefore} → {lastRegroupDiff.groupsAfter}</strong>
                  </span>
                </div>
              </div>
            )}

            {(savedCorrectionsCount > 0 || constraintsState.cannotLink.length > 0) && (
              <div className="pt-2 border-t border-[var(--fn-border)] text-xs space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setShowConstraintsPanel((s) => !s)}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] tabular-nums cursor-pointer"
                  >
                    {savedCorrectionsCount} saved correction{savedCorrectionsCount === 1 ? '' : 's'} ({constraintsState.cannotLink.length} &ldquo;Not the same&rdquo;) {showConstraintsPanel ? '−' : '+'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      clearClusteringConstraints();
                      updateConstraints({ mustLink: [], cannotLink: [] });
                      setShowConstraintsPanel(false);
                      setNotice('Forgot saved merge/split and "Not the same person" memory.');
                    }}
                    className="text-[var(--fn-accent)] hover:underline cursor-pointer"
                  >
                    Forget all
                  </button>
                </div>
                {showConstraintsPanel && (
                  <div className="space-y-1.5 max-h-40 overflow-y-auto border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2">
                    {constraintsState.cannotLink.length === 0 ? (
                      <p className="text-[11px] text-[var(--fn-muted)]">No &ldquo;Not the same person&rdquo; pairs saved yet.</p>
                    ) : (
                      constraintsState.cannotLink.map(([a, b]) => {
                        const shortLabel = (key: string) => {
                          const f = activeResult?.all_faces?.find((af) => faceConstraintKey(af) === key);
                          if (f?.photo_path) return itemById.get(f.photo_path)?.name || f.photo_path;
                          return key.slice(0, 14);
                        };
                        return (
                          <div key={`${a}::${b}`} className="flex items-center justify-between gap-2 text-[11px]">
                            <span className="truncate text-[var(--fn-ink)]">
                              {shortLabel(a)} <span className="text-[var(--fn-muted)]">≠</span> {shortLabel(b)}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                const next = removeCannotLinkPair(a, b);
                                updateConstraints(next);
                              }}
                              aria-label="Remove not same person rule"
                              className="text-[var(--fn-muted)] hover:text-[var(--fn-accent)] shrink-0 cursor-pointer"
                            >
                              <X className="w-3 h-3" />
                            </button>
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
              </div>
            )}

            {activeResult && (
              <div className="space-y-2.5 pt-2 border-t border-[var(--fn-border)]">
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => void handleRegroup(matchThreshold)}
                    className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-50 cursor-pointer"
                  >
                    {busyAction === 'apply' && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                    {busyAction === 'apply' ? 'Applying...' : 'Apply'}
                  </button>
                  {undoDepth > 0 && (
                    <>
                      <button
                        type="button"
                        disabled={busyAction !== null}
                        onClick={() => void handleUndo(1)}
                        className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 disabled:opacity-50 cursor-pointer"
                      >
                        {busyAction === 'undo' ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <RotateCcw className="w-3.5 h-3.5" />
                        )}
                        Undo ({undoDepth})
                      </button>
                      {activeBrowserRun && activeBrowserRun.undoStack.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setShowRecentActions((s) => !s)}
                          className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
                        >
                          <History className="w-3.5 h-3.5" />
                          Recent ({activeBrowserRun.undoStack.length})
                        </button>
                      )}
                    </>
                  )}
                </div>
                {showRecentActions && activeBrowserRun && activeBrowserRun.undoStack.length > 0 && (
                  <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] divide-y divide-[var(--fn-border)] max-h-48 overflow-y-auto text-[11px]">
                    {[...activeBrowserRun.undoStack].reverse().map((entry, idx) => (
                      <div key={`${entry.timestamp ?? idx}-${entry.action}`} className="flex items-center justify-between gap-2 px-2.5 py-2">
                        <div className="min-w-0">
                          <p className="font-medium truncate text-[var(--fn-ink)]">{entry.action}</p>
                          {entry.timestamp && (
                            <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                              {new Date(entry.timestamp).toLocaleTimeString()}
                            </p>
                          )}
                        </div>
                        <button
                          type="button"
                          disabled={busyAction !== null}
                          onClick={() => void handleUndo(idx + 1)}
                          className="px-2 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[10px] font-medium shrink-0 cursor-pointer disabled:opacity-40"
                        >
                          {idx === 0 ? 'Undo' : `Undo ${idx + 1}`}
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="fn-card p-6 space-y-3">
            <div className="flex items-center gap-2 text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
              <HardDrive className="w-3.5 h-3.5" />
              <span>Copy-only &amp; browser storage</span>
            </div>
            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Your work, saved runs, and unfinished progress stay privately in this browser so you can pick up anytime — even after restarting. Originals are never modified.
            </p>
            {storageInfo && (
              <div className="space-y-2 pt-2 border-t border-[var(--fn-border)] text-xs tabular-nums">
                <div className="flex justify-between">
                  <span className="text-[var(--fn-muted)]">Storage used</span>
                  <span className="font-medium">
                    {formatBytes(storageInfo.usedBytes)}
                    {storageInfo.quotaBytes > 0 ? ` / ${formatBytes(storageInfo.quotaBytes)}` : ''}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[var(--fn-muted)]">Saved sorts / videos &amp; exports</span>
                  <span>{storageInfo.runsCount} / {storageInfo.mediaHistoryCount}</span>
                </div>
                <div className="flex flex-wrap gap-3 pt-1">
                  <button
                    type="button"
                    onClick={async () => {
                      await clearFaceCache();
                      await refreshStorage();
                      setNotice('Cleared quick-scan cache.');
                    }}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" /> Clear cache
                  </button>
                  {!confirmClearAll ? (
                    <button
                      type="button"
                      onClick={() => setConfirmClearAll(true)}
                      className="text-[var(--fn-accent)] inline-flex items-center gap-1 cursor-pointer"
                    >
                      Clear all data
                    </button>
                  ) : (
                    <span className="inline-flex items-center gap-2">
                      <button
                        type="button"
                        onClick={async () => {
                          await clearAllBrowserData();
                          clearClusteringConstraints();
                          clearKnownPeople();
                          updateConstraints({ mustLink: [], cannotLink: [] });
                          setKnownPeople([]);
                          onClearActiveRun();
                          setSavedDraft(null);
                          setConfirmClearAll(false);
                          await refreshStorage();
                          setNotice('All saved runs, people memory, drafts, cache, corrections, and video frames cleared.');
                        }}
                        className="text-[var(--fn-accent)] font-medium underline cursor-pointer"
                      >
                        Confirm delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmClearAll(false)}
                        className="text-[var(--fn-muted)] cursor-pointer"
                      >
                        Cancel
                      </button>
                    </span>
                  )}
                </div>
              </div>
            )}
            {knownPeople.length > 0 && (
              <div className="pt-2 border-t border-[var(--fn-border)] text-xs space-y-2">
                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setShowKnownPeople((s) => !s)}
                    className="font-medium text-[var(--fn-ink)] cursor-pointer hover:text-[var(--fn-accent)]"
                  >
                    Remembered people ({knownPeople.length}) {showKnownPeople ? '−' : '+'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      clearKnownPeople();
                      setKnownPeople([]);
                      setNotice('Cleared remembered named people.');
                    }}
                    className="text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                  >
                    Forget all
                  </button>
                </div>
                {showKnownPeople && (
                  <div className="flex flex-wrap gap-1.5">
                    {knownPeople.map((kp) => (
                      <span
                        key={kp.id}
                        className="inline-flex items-center gap-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] px-2 py-1 text-[11px]"
                      >
                        {kp.name}
                        <button
                          type="button"
                          aria-label={`Forget ${kp.name}`}
                          onClick={() => setKnownPeople(forgetKnownPerson(kp.id))}
                          className="text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      </section>

      {/* Active Run Results */}
      {activeResult && (
        <section className="pt-8 border-t border-[var(--fn-border)] space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
                Active Run · {activeResult.provider || 'On-device'}
                {activeBrowserRun?.appVersion ? ` · v${activeBrowserRun.appVersion}` : ''}
              </p>
              <h2 className="fn-serif text-3xl font-medium mt-1">
                {activeResult.clusters.length} people across {activeResult.total_images_scanned} items
              </h2>
              <p className="text-xs text-[var(--fn-muted)] mt-1 tabular-nums">
                Group photos: {groupPhotoIds.size} · Others: {othersZipPhotoIds.length} in ZIP
                {othersAllPhotoIds.length > othersZipPhotoIds.length
                  ? ` (${othersAllPhotoIds.length - othersZipPhotoIds.length} also in Group)`
                  : ''}{' '}
                · Review: {reviewZipPhotoIds.length} photo(s) in ZIP
                {activeResult.review_faces.length !== reviewZipPhotoIds.length
                  ? ` (${activeResult.review_faces.length} unclear face(s)${
                      reviewAllPhotoIds.length > reviewZipPhotoIds.length
                        ? `, ${reviewAllPhotoIds.length - reviewZipPhotoIds.length} photo(s) in Group`
                        : ''
                    })`
                  : ''}{' '}
                · No Face: {activeResult.no_face_paths.length} · Unreadable: {activeResult.unreadable_files.length}
                {typeof activeResult.images_per_sec === 'number' && activeResult.images_per_sec > 0
                  ? ` · ${activeResult.images_per_sec.toFixed(1)}/s`
                  : ''}
              </p>
              <p className="text-[11px] text-[var(--fn-muted)] mt-0.5 tabular-nums">
                {lastRunModeSummary ??
                  `Speed: ${fastMode ? 'Fast' : speedProfile} · Retry close-up: ${retryCloseup ? 'On' : 'Off'} · Crowd tiles: ${crowdMode ? 'On' : 'Off'} · Graphics: ${activeResult.provider || 'WASM'}`}
              </p>
              <div className="mt-2 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setShowScanReport((v) => !v)}
                  className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[11px] font-medium cursor-pointer tabular-nums"
                >
                  {showScanReport ? 'Hide scan report' : `Scan report (${activeResult.total_images_scanned})`}
                </button>
                <button
                  type="button"
                  onClick={() => setShowPersonTimeline((v) => !v)}
                  className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[11px] font-medium cursor-pointer"
                >
                  {showPersonTimeline ? 'Hide timeline' : 'Timeline by date'}
                </button>
              </div>
              {showScanReport && (() => {
                const report = buildScanFileReport(activeResult, skippedInputFiles);
                return (
                  <div className="mt-2 p-3 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-xs space-y-2 max-w-2xl">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="font-medium">
                        File scan report — {report.totalScanned} scanned · {report.withFacesCount} with faces · {report.noFaceCount} no face · {report.skippedCount} skipped · {report.failedCount} failed
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          triggerBlobDownload(
                            new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
                            `facenest_scan_report_${sanitizeFilename(activeResult.run_id ?? 'run')}.json`
                          );
                        }}
                        className="px-2 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[11px] cursor-pointer"
                      >
                        Download JSON
                      </button>
                    </div>
                    {report.failedFiles.length > 0 && (
                      <div className="space-y-1">
                        <p className="text-[11px] font-medium text-rose-600">Failed ({report.failedFiles.length})</p>
                        <ul className="max-h-28 overflow-y-auto text-[11px] text-[var(--fn-muted)] space-y-0.5 list-disc list-inside">
                          {report.failedFiles.slice(0, 50).map((f, idx) => (
                            <li key={`${f.path}-${idx}`}>{f.path}: {f.reason}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {report.skippedFiles.length > 0 && (
                      <div className="space-y-1">
                        <p className="text-[11px] font-medium text-amber-700 dark:text-amber-400">Skipped ({report.skippedFiles.length})</p>
                        <ul className="max-h-28 overflow-y-auto text-[11px] text-[var(--fn-muted)] space-y-0.5 list-disc list-inside">
                          {report.skippedFiles.slice(0, 50).map((f, idx) => (
                            <li key={`${f.name}-${idx}`}>{f.name}: {f.reason}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {report.failedFiles.length === 0 && report.skippedFiles.length === 0 && (
                      <p className="text-[11px] text-[var(--fn-muted)]">No skipped or failed files in this run.</p>
                    )}
                  </div>
                );
              })()}
              {showPersonTimeline && (() => {
                const timelineItems = (activeBrowserRun?.items ?? []).map((it) => ({
                  id: it.id,
                  name: it.name,
                }));
                const entries = computePersonTimelineByDate(timelineItems, activeResult);
                return (
                  <div className="mt-2 p-3 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-xs space-y-2 max-w-2xl">
                    <p className="text-[11px] text-[var(--fn-muted)]">
                      Ordered oldest to newest using photo filename dates (never guesses ages).
                    </p>
                    <div className="max-h-60 overflow-y-auto space-y-2">
                      {entries.map((entry) => (
                        <div key={entry.clusterId} className="border-b border-[var(--fn-border)] pb-2 last:border-b-0">
                          <p className="font-medium">
                            {entry.name} <span className="text-[11px] text-[var(--fn-muted)] font-normal tabular-nums">({entry.datedCount} dated{entry.unknownDateCount > 0 ? `, ${entry.unknownDateCount} undated` : ''})</span>
                          </p>
                          <div className="flex flex-wrap gap-1.5 mt-1">
                            {entry.buckets.map((b) => (
                              <span key={b.dateKey} className="px-2 py-0.5 border border-[var(--fn-border)] bg-[var(--fn-card)] text-[10px] tabular-nums">
                                {b.dateKey}: {b.photoIds.length}
                              </span>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}
              {activeBrowserRun &&
                activeResult.total_images_scanned > activeResult.unreadable_files.length &&
                activeResult.clusters.length === 0 &&
                activeResult.review_faces.length === 0 &&
                (activeResult.others_faces?.length ?? 0) === 0 && (
                  <div className="mt-3 p-3 border border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs space-y-2 max-w-xl">
                    <p className="font-medium text-[var(--fn-ink)] flex items-center gap-1.5">
                      <AlertTriangle className="w-4 h-4 text-[var(--fn-accent)] shrink-0" />
                      No faces were found in any of the {activeResult.total_images_scanned - activeResult.unreadable_files.length} decoded photo(s).
                    </p>
                    <p className="text-[var(--fn-muted)] leading-relaxed">
                      If these photos contain real people, an older saved scan may have cached an empty result. Rescan fresh without using saved faces.
                    </p>
                    <button
                      type="button"
                      disabled={isWorking}
                      onClick={() => void runSortWithOptionalResume(null, true, true)}
                      className="px-3.5 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer disabled:opacity-40"
                    >
                      Rescan ignoring saved faces
                    </button>
                  </div>
                )}
            </div>

            <div className="flex flex-col items-start lg:items-end gap-2.5">
              <div className="flex flex-wrap items-center gap-2 text-xs bg-[var(--fn-surface)] border border-[var(--fn-border)] px-3 py-2">
                <span className="font-medium text-[var(--fn-ink)] mr-1">Group photos in ZIP:</span>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="radio"
                    name="group-zip-mode"
                    checked={!includeGroupInPersonZip}
                    onChange={() => setIncludeGroupInPersonZip(false)}
                    className="accent-[var(--fn-accent)]"
                  />
                  <span>&ldquo;Group photos&rdquo; folder only</span>
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer ml-2">
                  <input
                    type="radio"
                    name="group-zip-mode"
                    checked={includeGroupInPersonZip}
                    onChange={() => setIncludeGroupInPersonZip(true)}
                    className="accent-[var(--fn-accent)]"
                  />
                  <span>Also copy into each person</span>
                </label>
              </div>
              <div className="flex flex-wrap gap-2">
                {activeBrowserRun && (
                  <button
                    type="button"
                    onClick={() => setShowReviewScreen((s) => !s)}
                    className={`px-3.5 py-2 border text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer ${
                      showReviewScreen
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)]'
                        : 'border-[var(--fn-border)] hover:border-[var(--fn-accent)]'
                    }`}
                  >
                    <AlertTriangle className="w-3.5 h-3.5" />
                    Review ({reviewZipPhotoIds.length} ZIP
                    {activeResult.review_faces.length !== reviewZipPhotoIds.length
                      ? ` · ${activeResult.review_faces.length} faces`
                      : ''}
                    )
                  </button>
                )}
                {activeBrowserRun && suggestedMerges.length > 0 && (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        setShowSameDiffQueue((s) => !s);
                        setSameDiffIdx(0);
                      }}
                      className={`px-3.5 py-2 border text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer ${
                        showSameDiffQueue
                          ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)]'
                          : 'border-[var(--fn-border)] hover:border-[var(--fn-accent)]'
                      }`}
                    >
                      <Columns2 className="w-3.5 h-3.5" /> Same or different? ({suggestedMerges.filter((p) => !skippedSameDiffIds.has(p.id)).length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowSuggestedMerges((s) => !s)}
                      className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    >
                      <GitMerge className="w-3.5 h-3.5" /> Merge split groups ({suggestedMerges.length})
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={handleCheckMatches}
                  className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <AlertTriangle className="w-3.5 h-3.5" /> Check matches
                </button>
                <button
                  type="button"
                  onClick={handleDownloadAllSortedZip}
                  className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" /> Download all sorted (.zip)
                </button>
              </div>
            </div>
            {pendingMultiPartZip && (
              <div className="mt-4 p-4 border border-[var(--fn-accent)]/50 bg-[var(--fn-bg)] space-y-3 text-xs">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="space-y-1">
                    <p className="font-medium text-[var(--fn-ink)]">
                      This export splits into {pendingMultiPartZip.parts.length} ZIP parts ({pendingMultiPartZip.totalFiles} {pendingMultiPartZip.usedThumbOnly ? 'thumbnail previews' : 'files'} · {formatBytes(pendingMultiPartZip.totalBytes)}).
                    </p>
                    <p className="text-[11px] text-[var(--fn-muted)]">
                      Phone browsers often block automatic downloads after the first file. You can download all parts at once or tap each part individually below.
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={busyZipPart !== null}
                    onClick={() => setPendingMultiPartZip(null)}
                    className="text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    Close
                  </button>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={busyZipPart !== null}
                    onClick={async () => {
                      setBusyZipPart('all');
                      try {
                        const flat = pendingMultiPartZip.parts.flat();
                        const { totalParts, totalFiles } = await downloadZipInParts(
                          flat,
                          pendingMultiPartZip.baseFilename,
                          {
                            onPart: (idx, total, count) => {
                              setNotice(`Downloading sorted ZIP part ${idx} of ${total} (${count} files)...`);
                            },
                          }
                        );
                        setNotice(`Triggered download for ${totalParts} ZIP parts (${totalFiles} files). If any part was blocked, tap its button below.`);
                      } finally {
                        setBusyZipPart(null);
                      }
                    }}
                    className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    {busyZipPart === 'all' ? 'Preparing all parts...' : `Download all ${pendingMultiPartZip.parts.length} parts`}
                  </button>
                  {pendingMultiPartZip.parts.map((part, idx) => {
                    const partBytes = part.reduce((s, it) => s + (it.sizeBytes || 0), 0);
                    return (
                      <button
                        key={idx}
                        type="button"
                        disabled={busyZipPart !== null}
                        onClick={async () => {
                          setBusyZipPart(idx);
                          try {
                            const entries = [];
                            for (const item of part) {
                              entries.push({ name: item.name, data: await item.readBytes() });
                            }
                            const cleanBase = pendingMultiPartZip.baseFilename.replace(/\.zip$/i, '');
                            triggerBlobDownload(
                              createZipBlob(entries),
                              `${cleanBase}_part${idx + 1}of${pendingMultiPartZip.parts.length}.zip`
                            );
                            setNotice(`Downloaded part ${idx + 1} of ${pendingMultiPartZip.parts.length} (${entries.length} files · ${formatBytes(partBytes)}).`);
                          } finally {
                            setBusyZipPart(null);
                          }
                        }}
                        className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 font-medium inline-flex items-center gap-1.5 cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5" />
                        {busyZipPart === idx
                          ? `Packing part ${idx + 1}...`
                          : `Part ${idx + 1} of ${pendingMultiPartZip.parts.length} (${part.length} · ${formatBytes(partBytes)})`}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Upgrade 2: "Same or different?" pair-review queue */}
          {showSameDiffQueue && activeBrowserRun && (() => {
            const queue = suggestedMerges.filter((p) => !skippedSameDiffIds.has(p.id));
            if (queue.length === 0) {
              return (
                <div className="fn-card p-4 border border-[var(--fn-border)] flex items-center justify-between gap-2 text-xs">
                  <span>All suggested pairs have been reviewed.</span>
                  <button
                    type="button"
                    onClick={() => setShowSameDiffQueue(false)}
                    className="text-[var(--fn-muted)] cursor-pointer"
                  >
                    Close
                  </button>
                </div>
              );
            }
            const pair = queue[Math.min(sameDiffIdx, queue.length - 1)];
            const allFaces = activeResult.all_faces ?? [];
            const cA = activeResult.clusters.find((c) => c.cluster_id === pair.targetClusterId);
            const cB = activeResult.clusters.find((c) => c.cluster_id === pair.sourceClusterId);
            const fA = cA ? allFaces.find((f) => cA.face_ids.includes(f.face_id)) : undefined;
            const fB = cB ? allFaces.find((f) => cB.face_ids.includes(f.face_id)) : undefined;
            const recA = fA ? itemById.get(fA.photo_path) : undefined;
            const recB = fB ? itemById.get(fB.photo_path) : undefined;
            return (
              <div className="fn-card p-4 border border-[var(--fn-accent)] space-y-3">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium">
                    Same or different? ({Math.min(sameDiffIdx + 1, queue.length)} of {queue.length}) · {(pair.similarity * 100).toFixed(0)}% match
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowSameDiffQueue(false)}
                    className="text-[var(--fn-muted)] cursor-pointer"
                  >
                    Close
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3 max-w-md">
                  <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2 space-y-1 text-center">
                    <div className="aspect-square w-full overflow-hidden border border-[var(--fn-border)]">
                      <ProgressiveThumb
                        blob={recA?.isPreviewable === false ? null : recA?.blob}
                        name={pair.targetName}
                        knownError={recA?.isPreviewable === false ? recA.previewError : null}
                        compact
                      />
                    </div>
                    <p className="text-xs font-medium truncate">{pair.targetName}</p>
                    <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">{pair.targetCount} face(s)</p>
                  </div>
                  <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2 space-y-1 text-center">
                    <div className="aspect-square w-full overflow-hidden border border-[var(--fn-border)]">
                      <ProgressiveThumb
                        blob={recB?.isPreviewable === false ? null : recB?.blob}
                        name={pair.sourceName}
                        knownError={recB?.isPreviewable === false ? recB.previewError : null}
                        compact
                      />
                    </div>
                    <p className="text-xs font-medium truncate">{pair.sourceName}</p>
                    <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">{pair.sourceCount} face(s)</p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => void handleMergePair(pair.targetClusterId, pair.sourceClusterId, `Merge ${pair.sourceName} into ${pair.targetName}`)}
                    className="px-3.5 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                  >
                    <Check className="w-3.5 h-3.5" /> Same person (merge)
                  </button>
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => handleMarkNotSamePerson(pair.targetClusterId, pair.sourceClusterId)}
                    className="px-3.5 py-2 border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                  >
                    <UserX className="w-3.5 h-3.5" /> Different person
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setSkippedSameDiffIds((prev) => new Set(prev).add(pair.id));
                      setSameDiffIdx(0);
                    }}
                    className="px-3 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
                  >
                    Skip
                  </button>
                </div>
              </div>
            );
          })()}

          {/* Suggested Split-Group Merges */}
          {showSuggestedMerges && activeBrowserRun && suggestedMerges.length > 0 && (
            <div className="fn-card p-4 space-y-3 border border-[var(--fn-border)]">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1 min-w-0 flex-1">
                  <p className="text-xs font-medium">
                    Suggested split-group merges ({suggestedMerges.length} pairs found — no limit)
                  </p>
                  {mergeAllPreview && (
                    <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                      Preview: <strong className="text-[var(--fn-ink)]">{mergeAllPreview.totalMerges}</strong> merge{mergeAllPreview.totalMerges === 1 ? '' : 's'} across{' '}
                      {mergeAllPreview.rounds} pass{mergeAllPreview.rounds === 1 ? '' : 'es'}
                      {mergeAllPreview.followUpMerges > 0 ? ` (${mergeAllPreview.followUpMerges} follow-up)` : ''}
                      {mergeAllPreview.doubtfulCount > 0 ? ` · ${mergeAllPreview.doubtfulCount} doubtful included` : ''}
                      {' · '}People: <strong className="text-[var(--fn-ink)]">{mergeAllPreview.peopleBefore} → {mergeAllPreview.peopleAfter}</strong>
                      {' · '}Single-step Undo available.
                    </p>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => setExcludedMergePairIds(new Set())}
                    className="px-2.5 py-1.5 border border-[var(--fn-border)] text-[11px] cursor-pointer disabled:opacity-40"
                  >
                    Tick all
                  </button>
                  {suggestedMerges.some((p) => p.doubtful) && (
                    <button
                      type="button"
                      disabled={busyAction !== null}
                      onClick={() =>
                        setExcludedMergePairIds(new Set(suggestedMerges.filter((p) => p.doubtful).map((p) => p.id)))
                      }
                      className="px-2.5 py-1.5 border border-[var(--fn-border)] text-[11px] cursor-pointer disabled:opacity-40"
                    >
                      Confident only
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={busyAction !== null || (mergeAllPreview?.totalMerges ?? 0) === 0}
                    onClick={() => void handleMergeAllSuggested()}
                    className="px-3 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                  >
                    {busyAction === 'merge-all' && <Loader2 className="w-3 h-3 animate-spin" />}
                    {busyAction === 'merge-all'
                      ? 'Merging...'
                      : `Merge all (${mergeAllPreview?.totalMerges ?? suggestedMerges.filter((p) => !excludedMergePairIds.has(p.id)).length})`}
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowSuggestedMerges(false)}
                    className="text-xs text-[var(--fn-muted)] cursor-pointer px-1"
                  >
                    Close
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 max-h-[28rem] overflow-y-auto pr-0.5">
                {suggestedMerges.map((pair) => {
                  const isExcluded = excludedMergePairIds.has(pair.id);
                  const isBusyPair = busyAction === `merge:${pair.targetClusterId}:${pair.sourceClusterId}`;
                  const allFaces = activeResult.all_faces ?? [];
                  const tCluster = activeResult.clusters.find((c) => c.cluster_id === pair.targetClusterId);
                  const sCluster = activeResult.clusters.find((c) => c.cluster_id === pair.sourceClusterId);
                  const tFace = tCluster ? allFaces.find((f) => tCluster.face_ids.includes(f.face_id)) : undefined;
                  const sFace = sCluster ? allFaces.find((f) => sCluster.face_ids.includes(f.face_id)) : undefined;
                  const tRec = tFace ? itemById.get(tFace.photo_path) : undefined;
                  const sRec = sFace ? itemById.get(sFace.photo_path) : undefined;
                  return (
                    <div
                      key={pair.id}
                      className={`border p-2.5 text-xs space-y-2 ${
                        isExcluded
                          ? 'border-[var(--fn-border)] bg-[var(--fn-card)] opacity-60'
                          : pair.doubtful
                          ? 'border-amber-500/70 bg-[var(--fn-surface)]'
                          : 'border-[var(--fn-border)] bg-[var(--fn-surface)]'
                      }`}
                    >
                      <div className="flex items-start gap-2">
                        <input
                          type="checkbox"
                          checked={!isExcluded}
                          disabled={busyAction !== null}
                          onChange={(e) => {
                            setExcludedMergePairIds((prev) => {
                              const next = new Set(prev);
                              if (e.target.checked) next.delete(pair.id);
                              else next.add(pair.id);
                              return next;
                            });
                          }}
                          aria-label={`Include merge ${pair.targetName} and ${pair.sourceName}`}
                          className="mt-0.5 accent-[var(--fn-accent)] cursor-pointer"
                        />
                        <div className="min-w-0 flex-1 space-y-1.5">
                          <div className="grid grid-cols-2 gap-1.5">
                            <div className="aspect-square overflow-hidden border border-[var(--fn-border)] bg-[var(--fn-card)]">
                              <ProgressiveThumb
                                blob={tRec?.isPreviewable === false ? null : tRec?.blob}
                                name={pair.targetName}
                                knownError={tRec?.isPreviewable === false ? tRec.previewError : null}
                                compact
                              />
                            </div>
                            <div className="aspect-square overflow-hidden border border-[var(--fn-border)] bg-[var(--fn-card)]">
                              <ProgressiveThumb
                                blob={sRec?.isPreviewable === false ? null : sRec?.blob}
                                name={pair.sourceName}
                                knownError={sRec?.isPreviewable === false ? sRec.previewError : null}
                                compact
                              />
                            </div>
                          </div>
                          <div>
                            <p className="font-medium truncate">
                              {pair.targetName} + {pair.sourceName}
                            </p>
                            <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                              {(pair.similarity * 100).toFixed(0)}% match · {pair.targetCount + pair.sourceCount} faces
                            </p>
                            {pair.doubtful && (
                              <p className="text-[10px] font-medium text-amber-700 dark:text-amber-400 mt-0.5">
                                Doubtful{pair.doubtfulReason ? `: ${pair.doubtfulReason}` : ''}
                              </p>
                            )}
                          </div>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          disabled={busyAction !== null}
                          onClick={() => void handleMergePair(pair.targetClusterId, pair.sourceClusterId, `Merge ${pair.sourceName} into ${pair.targetName}`)}
                          className="px-2.5 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-45"
                        >
                          {isBusyPair && <Loader2 className="w-3 h-3 animate-spin" />}
                          {isBusyPair ? 'Merging...' : 'Merge'}
                        </button>
                        <button
                          type="button"
                          disabled={busyAction !== null}
                          onClick={() => setComparePair({ targetId: pair.targetClusterId, sourceId: pair.sourceClusterId })}
                          className="px-2 py-1 border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] text-[11px] inline-flex items-center gap-1 cursor-pointer disabled:opacity-45"
                        >
                          <Columns2 className="w-3 h-3" /> Compare
                        </button>
                        <button
                          type="button"
                          disabled={busyAction !== null}
                          onClick={() => handleMarkNotSamePerson(pair.targetClusterId, pair.sourceClusterId)}
                          className="px-2 py-1 border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] text-[11px] inline-flex items-center gap-1 cursor-pointer disabled:opacity-45"
                        >
                          <UserX className="w-3 h-3" /> Not the same
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Wrong-Match Check Report */}
          {suspiciousFlags && (
            <div className="fn-card p-4 space-y-3 border border-[var(--fn-border)]">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-medium">
                  {suspiciousFlags.length === 0
                    ? 'Match check: every face looks well matched.'
                    : `Match check: ${suspiciousFlags.length} potentially mis-matched face(s)`}
                </p>
                {suspiciousFlags.some((f) => f.closestOtherClusterId) && (
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => void handleMoveAllSuggested()}
                    className="ml-auto px-3 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                  >
                    {busyAction === 'move-all' && <Loader2 className="w-3 h-3 animate-spin" />}
                    {busyAction === 'move-all'
                      ? 'Moving...'
                      : `Move all (${suspiciousFlags.filter((f) => f.closestOtherClusterId).length})`}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setSuspiciousFlags(null)}
                  className="text-xs text-[var(--fn-muted)] cursor-pointer"
                >
                  Dismiss
                </button>
              </div>
              {suspiciousFlags.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                  {suspiciousFlags.map((flag) => {
                    const rec = itemById.get(flag.photoPath);
                    const label = rec?.name || flag.photoPath;
                    return (
                      <div key={`${flag.faceId}-${flag.clusterId}`} className="flex items-center gap-2.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2 text-xs">
                        <div className="w-12 h-12 shrink-0 border border-[var(--fn-border)] overflow-hidden">
                          <ProgressiveThumb
                            blob={rec?.isPreviewable === false ? null : rec?.blob}
                            name={label}
                            knownError={rec?.isPreviewable === false ? rec.previewError : null}
                            compact
                          />
                        </div>
                        <div className="min-w-0 flex-1 space-y-1">
                          <p className="font-medium truncate">{label}</p>
                          <p className="text-[11px] text-[var(--fn-muted)]">{flag.reason}</p>
                          <div className="flex flex-wrap gap-1.5">
                            {flag.closestOtherClusterId && activeBrowserRun && (
                              <button
                                type="button"
                                onClick={() => {
                                  const prevConstraints = loadClusteringConstraints();
                                  const allFaces = activeBrowserRun.result.all_faces ?? [];
                                  const moved = allFaces.find((f) => f.face_id === flag.faceId);
                                  const srcCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === flag.clusterId);
                                  const dstCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === flag.closestOtherClusterId);
                                  if (moved) {
                                    const mk = faceConstraintKey(moved);
                                    if (srcCluster) {
                                      const srcKeys = srcCluster.face_ids
                                        .filter((fid) => fid !== flag.faceId)
                                        .map((fid) => allFaces.find((f) => f.face_id === fid))
                                        .filter((f): f is NonNullable<typeof f> => Boolean(f))
                                        .map(faceConstraintKey);
                                      const updatedSplit = recordSplitConstraint(mk, srcKeys);
                                      updateConstraints(updatedSplit);
                                    }
                                    if (dstCluster) {
                                      const dstKeys = dstCluster.face_ids
                                        .map((fid) => allFaces.find((f) => f.face_id === fid))
                                        .filter((f): f is NonNullable<typeof f> => Boolean(f))
                                        .map(faceConstraintKey);
                                      const updated = recordMergeConstraint([mk], dstKeys);
                                      updateConstraints(updated);
                                    }
                                  }
                                  const next = moveFaceToCluster(
                                    activeBrowserRun.result,
                                    flag.clusterId,
                                    flag.closestOtherClusterId!,
                                    flag.faceId
                                  );
                                  applyBrowserMutation(`Move face to ${flag.closestOtherClusterName}`, next, prevConstraints);
                                }}
                                className="px-2 py-0.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium inline-flex items-center gap-1 cursor-pointer"
                              >
                                <ArrowRightLeft className="w-2.5 h-2.5" /> Move to {flag.closestOtherClusterName}
                              </button>
                            )}
                            {activeBrowserRun && (
                              <button
                                type="button"
                                onClick={() => {
                                  const prevConstraints = loadClusteringConstraints();
                                  const allFaces = activeBrowserRun.result.all_faces ?? [];
                                  const splitFace = allFaces.find((f) => f.face_id === flag.faceId);
                                  const srcCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === flag.clusterId);
                                  if (splitFace && srcCluster) {
                                    const remKeys = srcCluster.face_ids
                                      .filter((fid) => fid !== flag.faceId)
                                      .map((fid) => allFaces.find((f) => f.face_id === fid))
                                      .filter((f): f is NonNullable<typeof f> => Boolean(f))
                                      .map(faceConstraintKey);
                                    const updated = recordSplitConstraint(faceConstraintKey(splitFace), remKeys);
                                    updateConstraints(updated);
                                  }
                                  const next = splitFaceToNewCluster(activeBrowserRun.result, flag.clusterId, flag.faceId);
                                  applyBrowserMutation('Split flagged face', next, prevConstraints);
                                }}
                                className="px-2 py-0.5 border border-[var(--fn-border)] bg-[var(--fn-card)] text-[10px] cursor-pointer"
                              >
                                Split out
                              </button>
                            )}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Fix 4: Blocked moves (same-photo collision / photo-in-photo?) with distinct face highlights */}
          {blockedMoves.length > 0 && activeBrowserRun && (
            <div className="fn-card p-4 space-y-3 border border-amber-500/70">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-medium">
                  Blocked moves — same photo has two different faces ({blockedMoves.length})
                </p>
                <button
                  type="button"
                  onClick={() => setBlockedMoves([])}
                  className="text-xs text-[var(--fn-muted)] cursor-pointer"
                >
                  Dismiss
                </button>
              </div>
              <p className="text-[11px] text-[var(--fn-muted)]">
                FaceNest never puts two faces from the same photo into one folder automatically. Compare the highlighted faces below: keep them separate if they are two people, or allow only if it is a photo-in-photo / reflection.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {blockedMoves.map((bm, idx) => {
                  const rec = itemById.get(bm.photoPath);
                  const label = rec?.name || bm.photoPath;
                  const moveFace = (activeBrowserRun.result.all_faces ?? []).find((f) => f.face_id === bm.flag.faceId);
                  const existingFace = (activeBrowserRun.result.all_faces ?? []).find((f) => f.face_id === bm.existingFaceId);
                  const renderHighlightBox = (bboxNorm: [number, number, number, number] | undefined, color: string) => {
                    if (!bboxNorm || bboxNorm.length !== 4) return null;
                    const [x1, y1, x2, y2] = bboxNorm;
                    return (
                      <div
                        className={`absolute border-2 ${color} pointer-events-none shadow-[0_0_0_1px_rgba(0,0,0,0.5)]`}
                        style={{
                          left: `${Math.max(0, Math.min(100, x1 * 100))}%`,
                          top: `${Math.max(0, Math.min(100, y1 * 100))}%`,
                          width: `${Math.max(4, Math.min(100, (x2 - x1) * 100))}%`,
                          height: `${Math.max(4, Math.min(100, (y2 - y1) * 100))}%`,
                        }}
                      />
                    );
                  };
                  return (
                    <div key={`${bm.flag.faceId}-${bm.existingFaceId}-${idx}`} className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-2 text-xs">
                      <p className="font-medium truncate">{label}</p>
                      <p className="text-[11px] text-[var(--fn-muted)]">
                        Moving face into <strong>{bm.targetClusterName}</strong> conflicted with another face already in <strong>{bm.targetClusterName}</strong> from the same photo.
                      </p>
                      <div className="grid grid-cols-2 gap-2">
                        <div className="space-y-1 text-center">
                          <div className="relative aspect-square overflow-hidden border border-[var(--fn-accent)]">
                            <ProgressiveThumb
                              blob={rec?.isPreviewable === false ? null : rec?.blob}
                              name={`Face to move (${bm.flag.faceId})`}
                              knownError={rec?.isPreviewable === false ? rec.previewError : null}
                              compact
                            />
                            {renderHighlightBox(moveFace?.bbox_norm, 'border-[var(--fn-accent)]')}
                          </div>
                          <span className="text-[10px] text-[var(--fn-muted)] block truncate">Face being moved</span>
                        </div>
                        <div className="space-y-1 text-center">
                          <div className="relative aspect-square overflow-hidden border border-amber-500">
                            <ProgressiveThumb
                              blob={rec?.isPreviewable === false ? null : rec?.blob}
                              name={`Already in ${bm.targetClusterName} (${bm.existingFaceId})`}
                              knownError={rec?.isPreviewable === false ? rec.previewError : null}
                              compact
                            />
                            {renderHighlightBox(existingFace?.bbox_norm, 'border-amber-400')}
                          </div>
                          <span className="text-[10px] text-[var(--fn-muted)] block truncate">Already in {bm.targetClusterName}</span>
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <button
                          type="button"
                          onClick={() => setBlockedMoves((prev) => prev.filter((_, i) => i !== idx))}
                          className="px-2.5 py-1 bg-[var(--fn-surface)] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-[11px] font-medium cursor-pointer"
                        >
                          Keep separate
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            const next = forceMoveFaceIntoCluster(
                              activeBrowserRun.result,
                              bm.flag.clusterId,
                              bm.targetClusterId,
                              bm.flag.faceId
                            );
                            applyBrowserMutation(`Allow photo-in-photo move into ${bm.targetClusterName}`, next);
                            setBlockedMoves((prev) => prev.filter((_, i) => i !== idx));
                            setNotice(`Moved face into ${bm.targetClusterName} (2 faces from same photo allowed).`);
                          }}
                          className="px-2.5 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium cursor-pointer"
                        >
                          Same person (photo-in-photo)
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Sorted Results Browser: People cards + Group/Review/No Face cards + Progressive Grids + Full-screen Lightbox */}
          <SortedResultsBrowser
            activeResult={activeResult}
            activeBrowserRun={activeBrowserRun}
            backendOnline={Boolean(health?.ok)}
            groupPhotoIds={groupPhotoIds}
            originalBlobById={originalBlobById}
            selectedClusterId={selectedClusterId}
            onSelectClusterId={setSelectedClusterId}
            renameDraft={renameDraft}
            onChangeRenameDraft={setRenameDraft}
            onRenameSelected={() => void handleRenameSelected()}
            onMergeIntoSelected={(sourceId) => void handleMergeIntoSelected(sourceId)}
            onDownloadPersonZip={(clusterId) => void handleDownloadPersonZip(clusterId)}
            onSharePerson={(clusterId) => void handleSharePerson(clusterId)}
            onSplitPhoto={handleSplitPhoto}
            onAssignReviewFace={handleAssignUnclearFace}
            onBulkAssignReviewFaces={handleBulkAssignUnclearFaces}
            onCompareClusters={(targetId, sourceId) => setComparePair({ targetId, sourceId })}
            onMarkNotSamePerson={handleMarkNotSamePerson}
            constraints={constraintsState}
            forceReviewOpen={showReviewScreen}
            onReviewClose={() => setShowReviewScreen(false)}
          />

          {/* Uncertain assigned matches panel (when Review is toggled open) */}
          {showReviewScreen && activeBrowserRun && reviewUncertainFlags.length > 0 && (
            <div className="fn-card p-4 space-y-3 border border-[var(--fn-border)]">
              <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)]">
                Uncertain assigned matches ({reviewUncertainFlags.length})
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                {reviewUncertainFlags.map((flag) => {
                  const rec = itemById.get(flag.photoPath);
                  const label = rec?.name || flag.photoPath;
                  return (
                    <div key={`rv-${flag.faceId}`} className="flex items-center gap-2.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2 text-xs">
                      <div className="w-12 h-12 shrink-0 border border-[var(--fn-border)] overflow-hidden">
                        <ProgressiveThumb
                          blob={rec?.isPreviewable === false ? null : rec?.blob}
                          name={label}
                          knownError={rec?.isPreviewable === false ? rec.previewError : null}
                          compact
                        />
                      </div>
                      <div className="min-w-0 flex-1 space-y-1">
                        <p className="font-medium truncate">{label}</p>
                        <p className="text-[11px] text-[var(--fn-muted)]">{flag.reason}</p>
                        <div className="flex flex-wrap gap-1.5">
                          {flag.closestOtherClusterId && (
                            <button
                              type="button"
                              onClick={() => {
                                const next = moveFaceToCluster(
                                  activeBrowserRun.result,
                                  flag.clusterId,
                                  flag.closestOtherClusterId!,
                                  flag.faceId
                                );
                                applyBrowserMutation(`Move face to ${flag.closestOtherClusterName}`, next);
                              }}
                              className="px-2 py-0.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium cursor-pointer"
                            >
                              Move to {flag.closestOtherClusterName}
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => {
                              const next = splitFaceToNewCluster(activeBrowserRun.result, flag.clusterId, flag.faceId);
                              applyBrowserMutation('Split uncertain face', next);
                            }}
                            className="px-2 py-0.5 border border-[var(--fn-border)] bg-[var(--fn-card)] text-[10px] cursor-pointer"
                          >
                            Split out
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {unreadableGroups.length > 0 && (
            <div className="fn-card p-4 text-xs space-y-3 border border-[var(--fn-border)]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-medium text-[var(--fn-accent)]">
                  Unreadable files ({activeResult.unreadable_files.length} across {unreadableGroups.length}{' '}
                  {unreadableGroups.length === 1 ? 'reason' : 'reasons'})
                </p>
                {unreadableGroups.length > 1 && (
                  <button
                    type="button"
                    disabled={isWorking}
                    onClick={() =>
                      void handleRetryUnreadable(activeResult.unreadable_files.map((u) => u.path))
                    }
                    className="px-3 py-1.5 min-h-[36px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Retry all failed
                  </button>
                )}
              </div>
              <div className="divide-y divide-[var(--fn-border)]">
                {unreadableGroups.map((group) => (
                  <div key={group.reason} className="py-2.5 first:pt-0 last:pb-0 space-y-1.5">
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <p className="text-[var(--fn-ink)] flex-1 min-w-0">
                        <span className="font-medium tabular-nums">
                          {group.count} {group.count === 1 ? 'file' : 'files'}:
                        </span>{' '}
                        <span className="text-[var(--fn-muted)]">{group.reason}</span>
                      </p>
                      <button
                        type="button"
                        disabled={isWorking}
                        onClick={() => void handleRetryUnreadable(group.paths)}
                        className="px-3 py-1.5 min-h-[36px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[11px] font-medium inline-flex items-center gap-1 shrink-0 disabled:opacity-40 cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" /> Retry
                      </button>
                    </div>
                    <details className="text-[11px] text-[var(--fn-muted)]">
                      <summary className="cursor-pointer select-none hover:text-[var(--fn-ink)]">
                        Show affected filenames ({group.count})
                      </summary>
                      <p className="mt-1 break-words leading-relaxed">
                        {group.paths.slice(0, 40).join(', ')}
                        {group.paths.length > 40 ? `, and ${group.paths.length - 40} more` : ''}
                      </p>
                    </details>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Side-by-Side Compare Modal */}
      {comparePair && activeResult && (() => {
        const target = activeResult.clusters.find((c) => c.cluster_id === comparePair.targetId);
        const source = activeResult.clusters.find((c) => c.cluster_id === comparePair.sourceId);
        if (!target || !source) return null;
        const sim =
          target.centroid?.length && source.centroid?.length
            ? cosineSimilarity(l2Normalize(target.centroid), l2Normalize(source.centroid))
            : 0;
        const allFaces = activeResult.all_faces ?? [];
        const faceById = new Map(allFaces.map((f) => [f.face_id, f]));
        const targetPhotos = new Set(
          target.face_ids.map((fid) => faceById.get(fid)?.photo_path).filter((p): p is string => Boolean(p))
        );
        const sourcePhotos = new Set(
          source.face_ids.map((fid) => faceById.get(fid)?.photo_path).filter((p): p is string => Boolean(p))
        );
        const sharedPhotos = Array.from(targetPhotos).filter((p) => sourcePhotos.has(p));
        const hasSamePhotoConflict = sharedPhotos.length > 0;
        const renderPhotoStrip = (paths: string[], label: string) => (
          <div className="space-y-2 min-w-0">
            <div className="flex items-baseline justify-between gap-2">
              <h4 className="fn-serif text-lg font-medium truncate">{label}</h4>
              <span className="text-[11px] text-[var(--fn-muted)] tabular-nums shrink-0">
                {paths.length} photo{paths.length === 1 ? '' : 's'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1.5 max-h-72 overflow-y-auto">
              {paths.slice(0, 12).map((p) => {
                const rec = itemById.get(p);
                const blob = originalBlobById.get(p) ?? (rec?.isPreviewable === false ? null : rec?.blob);
                const shared = sharedPhotos.includes(p);
                return (
                  <div
                    key={p}
                    className={`aspect-square overflow-hidden border bg-[var(--fn-surface)] relative ${
                      shared ? 'border-amber-500 border-2' : 'border-[var(--fn-border)]'
                    }`}
                  >
                    <ProgressiveThumb
                      blob={blob}
                      name={rec?.name || p}
                      knownError={rec?.isPreviewable === false ? rec.previewError : null}
                      compact
                    />
                    {shared && (
                      <span className="absolute bottom-0.5 left-0.5 bg-amber-600 text-white text-[9px] px-1">
                        Shared
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        );

        return (
          <div
            className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
            role="dialog"
            aria-modal="true"
            aria-label="Compare two people side by side"
          >
            <div className="fn-card w-full max-w-3xl max-h-[90vh] overflow-y-auto p-5 space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                    Side-by-side compare
                  </p>
                  <p className="text-sm font-medium mt-0.5 tabular-nums">
                    {(sim * 100).toFixed(0)}% visual match
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setComparePair(null)}
                  aria-label="Close compare modal"
                  className="p-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {hasSamePhotoConflict && (
                <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3 py-2 text-xs">
                  These groups share {sharedPhotos.length} photo{sharedPhotos.length === 1 ? '' : 's'} (highlighted). Two faces from the same photo cannot be the same person, so merging is blocked.
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {renderPhotoStrip(Array.from(targetPhotos), target.name)}
                {renderPhotoStrip(Array.from(sourcePhotos), source.name)}
              </div>

              <div className="flex flex-wrap items-center justify-end gap-2 pt-3 border-t border-[var(--fn-border)]">
                <button
                  type="button"
                  onClick={() => setComparePair(null)}
                  className="px-3.5 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
                >
                  Close
                </button>
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() => handleMarkNotSamePerson(target.cluster_id, source.cluster_id)}
                  className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                >
                  <UserX className="w-3.5 h-3.5" /> Not the same person
                </button>
                <button
                  type="button"
                  disabled={busyAction !== null || hasSamePhotoConflict}
                  onClick={() => void handleMergePair(target.cluster_id, source.cluster_id, `Merge ${source.name} into ${target.name}`)}
                  className="px-4 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                >
                  {busyAction === `merge:${target.cluster_id}:${source.cluster_id}` && (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  )}
                  <GitMerge className="w-3.5 h-3.5" /> Merge into {target.name}
                </button>
              </div>
            </div>
          </div>
        );
      })()}
    </div>
  );
}
