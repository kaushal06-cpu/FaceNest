import { useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  AlertTriangle,
  ArrowRightLeft,
  Check,
  Download,
  FileText,
  FolderOpen,
  GitMerge,
  HardDrive,
  Images,
  Pencil,
  Play,
  RotateCcw,
  Scissors,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { backendApi, mediaUrl, runZipUrl } from '../api/backendClient';
import {
  faceConstraintKey,
  mergeEngineClusters,
  renameEngineCluster,
  sanitizeFolderName,
  splitFaceToNewCluster,
} from '../engine/facenestEngine';
import {
  clearClusteringConstraints,
  countClusteringConstraints,
  loadClusteringConstraints,
  recordMergeConstraint,
  recordSplitConstraint,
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
  buildResultFromObservations,
  runBrowserFaceSort,
  type BrowserSortController,
  type BrowserSortInputItem,
  type BrowserSortProgress,
  type SortCheckpointState,
} from '../utils/browserFaceClient';
import {
  clearAllBrowserData,
  clearFaceCache,
  deleteDraftRecord,
  getDraftRecord,
  getStorageEstimateInfo,
  saveDraftRecord,
  type SortDraftRecord,
  type SortJobCheckpointRecord,
  type StorageEstimateInfo,
  type StoredBrowserRun,
} from '../utils/facenestDb';
import {
  createZipBlob,
  formatBytes,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
} from '../utils/browserMedia';
import { renderPdfToPages } from '../utils/pdfRender';
import {
  classifyUploadedFiles,
  groupUnreadableFiles,
  hydrateClusterPhotoPaths,
  type UploadCategoryStats,
} from '../utils/scrfdMath';
import {
  findSuggestedClusterMerges,
  findSuspiciousMatches,
  getGroupPhotoIds,
  moveFaceToCluster,
  type SuspiciousMatchFlag,
} from '../utils/suspiciousMatches';
import {
  OfflineReadyBadge,
  cacheAllOfflineAssets,
  checkOfflineReady,
} from './PWAControls';
import { ProgressPanel } from './ProgressPanel';

interface PickedSortItem {
  id: string;
  name: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page';
  blob: Blob;
  previewUrl: string;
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
}: SortViewProps) {
  const [sourceLabel, setSourceLabel] = useState<string | null>(null);
  const [pickedItems, setPickedItems] = useState<PickedSortItem[]>([]);
  const [uploadStats, setUploadStats] = useState<UploadCategoryStats | null>(null);
  const [showUnsupported, setShowUnsupported] = useState(false);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [matchThreshold, setMatchThreshold] = useState(activeResult?.match_threshold ?? 0.45);
  const [fastMode, setFastMode] = useState(false);
  const [crowdMode, setCrowdMode] = useState(false);
  const [retryCloseup, setRetryCloseup] = useState(true);
  const [savedCorrectionsCount, setSavedCorrectionsCount] = useState(() => countClusteringConstraints());
  const [knownPeople, setKnownPeople] = useState<KnownPersonRecord[]>(() => loadKnownPeople());
  const [showKnownPeople, setShowKnownPeople] = useState(false);
  const [showSuggestedMerges, setShowSuggestedMerges] = useState(false);
  const [showReviewScreen, setShowReviewScreen] = useState(false);
  const [includeGroupInPersonZip, setIncludeGroupInPersonZip] = useState(true);
  const [keepLocalCopy, setKeepLocalCopy] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('facenest_sort_keep_copy');
      return saved === null ? true : saved === '1';
    } catch {
      return true;
    }
  });
  const [brokenPreviewUrls, setBrokenPreviewUrls] = useState<Set<string>>(() => new Set());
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

  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(() => {
    try {
      return localStorage.getItem('facenest_selected_cluster') || null;
    } catch {
      return null;
    }
  });
  const [renameDraft, setRenameDraft] = useState('');
  const [showMergePicker, setShowMergePicker] = useState(false);
  const [suspiciousFlags, setSuspiciousFlags] = useState<SuspiciousMatchFlag[] | null>(null);
  const [storageInfo, setStorageInfo] = useState<StorageEstimateInfo | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const pdfInputRef = useRef<HTMLInputElement | null>(null);
  const previewUrlsRef = useRef<string[]>([]);
  const controllerRef = useRef<BrowserSortController | null>(null);
  const autoPausedByBgRef = useRef(false);
  const wasRunningRef = useRef(false);

  const acceleratorReady = Boolean(health?.engine_ready);

  const refreshStorage = async () => {
    try {
      setStorageInfo(await getStorageEstimateInfo());
    } catch {
      // ignore
    }
  };

  // Restore saved draft & offline cache status on mount
  useEffect(() => {
    void refreshStorage();
    void checkOfflineReady().then(setOfflineStatus);
    void Promise.all([
      getDraftRecord<SortDraftRecord>('sort_draft'),
      getDraftRecord<SortJobCheckpointRecord>('sort_job_checkpoint'),
    ]).then(([draft, jobCp]) => {
      if (draft && draft.items.length > 0) {
        const mergedDraft: SortDraftRecord = {
          ...draft,
          pendingJob: jobCp?.pendingJob ?? draft.pendingJob ?? null,
        };
        setSavedDraft(mergedDraft);
        // Restore settings & items silently so work is never lost after reload
        const restored: PickedSortItem[] = draft.items.map((it) => ({
          id: it.id,
          name: it.name,
          relPath: it.relPath,
          sourceKind: it.sourceKind,
          sourcePdfName: it.sourcePdfName,
          blob: it.blob,
          previewUrl: URL.createObjectURL(it.blob),
        }));
        previewUrlsRef.current = restored.map((r) => r.previewUrl);
        setPickedItems(restored);
        setCheckedIds(new Set(draft.checkedIds));
        setSourceLabel(draft.sourceLabel);
        setMatchThreshold(draft.matchThreshold);
        setFastMode(draft.fastMode);
        setCrowdMode(Boolean(draft.crowdMode));
        setRetryCloseup(draft.retryCloseup);
        setIncludeGroupInPersonZip(
          typeof draft.includeGroupInPersonZip === 'boolean' ? draft.includeGroupInPersonZip : true
        );
        if (typeof draft.keepLocalCopy === 'boolean') {
          setKeepLocalCopy(draft.keepLocalCopy);
        }
      }
    }).catch(() => {});

    return () => {
      for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
    };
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

  // Persist settings updates (and optional local photo copies) to draft whenever items exist
  useEffect(() => {
    if (pickedItems.length === 0) return;
    const t = window.setTimeout(() => {
      void saveDraftRecord({
        id: 'sort_draft',
        updatedAt: Date.now(),
        sourceLabel,
        matchThreshold,
        fastMode,
        crowdMode,
        retryCloseup,
        includeGroupInPersonZip,
        keepLocalCopy,
        checkedIds: Array.from(checkedIds),
        items: keepLocalCopy
          ? pickedItems.map((p) => ({
              id: p.id,
              name: p.name,
              relPath: p.relPath,
              sourceKind: p.sourceKind,
              sourcePdfName: p.sourcePdfName,
              blob: p.blob,
            }))
          : [],
        pendingJob: savedDraft?.pendingJob ?? null,
      }).catch(() => {});
    }, 500);
    return () => window.clearTimeout(t);
  }, [pickedItems, checkedIds, sourceLabel, matchThreshold, fastMode, crowdMode, retryCloseup, includeGroupInPersonZip, keepLocalCopy, savedDraft?.pendingJob]);

  useEffect(() => {
    try {
      if (selectedClusterId) localStorage.setItem('facenest_selected_cluster', selectedClusterId);
      else localStorage.removeItem('facenest_selected_cluster');
    } catch {
      // ignore
    }
  }, [selectedClusterId]);

  useEffect(() => {
    if (activeResult?.match_threshold) {
      setMatchThreshold(activeResult.match_threshold);
    }
    setSuspiciousFlags(null);
  }, [activeRunId]);

  // StrictMode-safe Object URLs for reopened runs — only rebuild when the run or its item list changes,
  // NOT on rename/merge/split/regroup mutations (prevents blank flashing previews on phones).
  const [runItemUrlMap, setRunItemUrlMap] = useState<Map<string, string>>(() => new Map());
  const runItemsRef = useRef<StoredBrowserRun['items']>([]);
  const runItemsSignature = activeBrowserRun
    ? `${activeBrowserRun.id}:${activeBrowserRun.items.length}:${activeBrowserRun.items[0]?.id ?? ''}:${activeBrowserRun.items[activeBrowserRun.items.length - 1]?.id ?? ''}`
    : '';
  runItemsRef.current = activeBrowserRun?.items ?? [];

  useEffect(() => {
    if (!runItemsSignature) {
      setRunItemUrlMap(new Map());
      return;
    }
    const map = new Map<string, string>();
    for (const item of runItemsRef.current) {
      map.set(item.id, URL.createObjectURL(item.blob));
    }
    setRunItemUrlMap(map);
    setBrokenPreviewUrls(new Set());
    return () => {
      for (const u of map.values()) URL.revokeObjectURL(u);
    };
  }, [runItemsSignature]);

  const itemById = useMemo(() => {
    const map = new Map<string, { name: string; relPath: string; blob: Blob; previewUrl: string }>();
    if (activeBrowserRun) {
      for (const it of activeBrowserRun.items) {
        const u = runItemUrlMap.get(it.id) ?? '';
        map.set(it.id, { name: it.name, relPath: it.relPath, blob: it.blob, previewUrl: u });
      }
    }
    return map;
  }, [activeBrowserRun, runItemUrlMap]);

  const groupPhotoIds = useMemo(
    () => (activeResult ? getGroupPhotoIds(activeResult) : new Set<string>()),
    [activeResult]
  );

  const suggestedMerges = useMemo(
    () => (activeResult ? findSuggestedClusterMerges(activeResult, matchThreshold) : []),
    [activeResult, matchThreshold]
  );

  const reviewUncertainFlags = useMemo(
    () => (activeResult && showReviewScreen ? findSuspiciousMatches(activeResult, matchThreshold) : []),
    [activeResult, matchThreshold, showReviewScreen]
  );

  const revokePickedPreviews = (next: PickedSortItem[]) => {
    for (const u of previewUrlsRef.current) URL.revokeObjectURL(u);
    previewUrlsRef.current = next.map((p) => p.previewUrl);
  };

  const ingestFiles = async (rawFiles: File[], fromFolder: boolean) => {
    setError(null);
    setNotice(null);
    if (rawFiles.length === 0) return;
    cancelLoadRef.current = false;

    const stats = classifyUploadedFiles(rawFiles);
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

    const nextItems: PickedSortItem[] = stats.images.files.map((file, idx) => {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      return {
        id: `img_${idx}_${file.name}`,
        name: file.name,
        relPath: rel,
        sourceKind: 'image',
        blob: file,
        previewUrl: URL.createObjectURL(file),
      };
    });

    let loadedCount = stats.images.files.length;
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
              previewUrl: URL.createObjectURL(page.blob),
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

    revokePickedPreviews(nextItems);
    setPickedItems(nextItems);
    setCheckedIds(new Set(nextItems.map((p) => p.id)));
    setSavedDraft(null);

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

    setNotice(
      `Ready to sort ${nextItems.length} item${nextItems.length === 1 ? '' : 's'} right on your device` +
        (stats.videos.count > 0 ? ` (${stats.videos.count} video(s) skipped — open Video tab for frames)` : '') +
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

  const runSortWithOptionalResume = async (checkpoint: SortCheckpointState | null) => {
    if (checkedItems.length === 0) {
      setError('Choose photos, a folder, or a PDF first.');
      return;
    }
    setError(null);
    setNotice(null);
    wasRunningRef.current = true;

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

    const inputItems: BrowserSortInputItem[] = checkedItems.map((it) => ({
      id: it.id,
      name: it.name,
      relPath: it.relPath,
      sourceKind: it.sourceKind,
      blob: it.blob,
    }));

    try {
      const savedRun = await runBrowserFaceSort(inputItems, {
        runType: 'photos',
        sourceLabel: sourceLabel ?? `${inputItems.length} items`,
        matchThreshold,
        fastMode,
        crowdMode,
        retryCloseup,
        resumeCheckpoint: checkpoint,
        onFallbackNotice: (reason) => {
          setError(reason);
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
      });
      wasRunningRef.current = false;
      setSavedDraft(null);
      await deleteDraftRecord('sort_job_checkpoint').catch(() => {});
      onBrowserRunReady(savedRun);
      setSelectedClusterId(savedRun.result.clusters[0]?.cluster_id ?? null);
      void refreshStorage();
      setNotice(
        `Sorted ${savedRun.result.total_images_scanned} item(s) into ${savedRun.result.clusters.length} people (${savedRun.imagesPerSec.toFixed(1)} img/s · saved to History).`
      );
    } catch (err) {
      wasRunningRef.current = false;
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
    }
  };

  const applyBrowserMutation = (action: string, nextResult: EngineImportResult) => {
    if (!activeBrowserRun) return;
    const hydrated: EngineImportResult = {
      ...nextResult,
      clusters: hydrateClusterPhotoPaths(nextResult.clusters, nextResult.all_faces ?? []),
    };
    const updated: StoredBrowserRun = {
      ...activeBrowserRun,
      matchThreshold: hydrated.match_threshold ?? activeBrowserRun.matchThreshold,
      result: hydrated,
      undoStack: [...activeBrowserRun.undoStack.slice(-19), { action, result: activeBrowserRun.result }],
    };
    onBrowserRunUpdated(updated);
    setSuspiciousFlags(null);
  };

  const handleRegroup = async (newThreshold: number) => {
    setMatchThreshold(newThreshold);
    if (!activeResult) return;

    if (activeBrowserRun) {
      const rebuilt = buildResultFromObservations(
        activeBrowserRun.id,
        activeBrowserRun.sourceLabel,
        activeBrowserRun.result.all_faces ?? [],
        activeBrowserRun.result.no_face_paths,
        activeBrowserRun.result.unreadable_files,
        activeBrowserRun.result.total_images_scanned,
        newThreshold,
        activeBrowserRun.provider,
        activeBrowserRun.cacheHits,
        activeBrowserRun.elapsedSeconds
      );
      applyBrowserMutation(`Regroup at ${newThreshold.toFixed(2)}`, rebuilt);
      setNotice(`Regrouped instantly at ${newThreshold.toFixed(2)} without rescanning.`);
      return;
    }

    if (activeRunId && health?.ok) {
      try {
        const res = await backendApi.regroupRun(activeRunId, newThreshold, false);
        onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
        setNotice(`Regrouped at ${newThreshold.toFixed(2)}.`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Regrouping failed.');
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
        matchThreshold: prev.result.match_threshold ?? activeBrowserRun.matchThreshold,
        undoStack: stack,
      });
      setNotice(`Undid: ${prev.action}`);
      return;
    }
    if (activeRunId && health?.ok) {
      try {
        const res = await backendApi.undoRun(activeRunId);
        if (res.ok && res.payload) {
          onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth ?? 0);
          setNotice(`Undid: ${res.undone_action ?? 'last change'}`);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Undo failed.');
      }
    }
  };

  const handleRenameSelected = async () => {
    if (!activeCluster || !renameDraft.trim()) return;
    const trimmed = renameDraft.trim();
    if (activeBrowserRun) {
      if (activeCluster.centroid?.length) {
        const updatedKnown = rememberKnownPerson(trimmed, activeCluster.centroid, activeCluster.face_ids.length);
        setKnownPeople(updatedKnown);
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

  const handleMergePair = (targetId: string, sourceId: string, label = 'Merge split groups') => {
    if (!activeBrowserRun || targetId === sourceId) return;
    const allFaces = activeBrowserRun.result.all_faces ?? [];
    const targetCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === targetId);
    const sourceCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === sourceId);
    if (!targetCluster || !sourceCluster) return;
    const targetKeys = targetCluster.face_ids
      .map((fid) => allFaces.find((f) => f.face_id === fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);
    const sourceKeys = sourceCluster.face_ids
      .map((fid) => allFaces.find((f) => f.face_id === fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);
    const updatedConstraints = recordMergeConstraint(targetKeys, sourceKeys);
    setSavedCorrectionsCount(countClusteringConstraints(updatedConstraints));
    const next = mergeEngineClusters(activeBrowserRun.result, targetId, sourceId);
    applyBrowserMutation(label, next);
    setNotice(`Merged "${sourceCluster.name}" into "${targetCluster.name}" and remembered this correction.`);
  };

  const handleMergeAllSuggested = () => {
    if (!activeBrowserRun || suggestedMerges.length === 0) return;
    let current = activeBrowserRun.result;
    let mergedCount = 0;
    const allFaces = activeBrowserRun.result.all_faces ?? [];
    const redirected = new Map<string, string>();
    const resolveId = (id: string) => {
      let cur = id;
      const seen = new Set<string>();
      while (redirected.has(cur) && !seen.has(cur)) {
        seen.add(cur);
        cur = redirected.get(cur)!;
      }
      return cur;
    };
    let latestConstraints = loadClusteringConstraints();
    for (const pair of suggestedMerges) {
      const targetId = resolveId(pair.targetClusterId);
      const sourceId = resolveId(pair.sourceClusterId);
      if (targetId === sourceId) continue;
      const targetCluster = current.clusters.find((c) => c.cluster_id === targetId);
      const sourceCluster = current.clusters.find((c) => c.cluster_id === sourceId);
      if (!targetCluster || !sourceCluster) continue;
      const targetKeys = targetCluster.face_ids
        .map((fid) => allFaces.find((f) => f.face_id === fid))
        .filter((f): f is NonNullable<typeof f> => Boolean(f))
        .map(faceConstraintKey);
      const sourceKeys = sourceCluster.face_ids
        .map((fid) => allFaces.find((f) => f.face_id === fid))
        .filter((f): f is NonNullable<typeof f> => Boolean(f))
        .map(faceConstraintKey);
      latestConstraints = recordMergeConstraint(targetKeys, sourceKeys);
      current = mergeEngineClusters(current, targetId, sourceId);
      redirected.set(sourceId, targetId);
      mergedCount += 1;
    }
    if (mergedCount === 0) return;
    setSavedCorrectionsCount(countClusteringConstraints(latestConstraints));
    applyBrowserMutation(`Merge ${mergedCount} split group(s)`, current);
    setShowSuggestedMerges(false);
    setNotice(`Merged ${mergedCount} split group(s) and remembered these corrections.`);
  };

  const handleMoveAllSuggested = () => {
    if (!activeBrowserRun || !suspiciousFlags) return;
    let current = activeBrowserRun.result;
    let moved = 0;
    for (const flag of suspiciousFlags) {
      const to = flag.closestOtherClusterId;
      const has = (id: string) => current.clusters.some((c) => c.cluster_id === id);
      if (!to || !has(to) || !has(flag.clusterId)) continue;
      current = moveFaceToCluster(current, flag.clusterId, to, flag.faceId);
      moved += 1;
    }
    if (moved === 0) return;
    applyBrowserMutation(`Move ${moved} face(s)`, current);
    setSuspiciousFlags(null);
    setNotice(`Moved ${moved} face(s). Use Undo if any are wrong.`);
  };

  const handleAssignUnclearFace = (faceId: string, targetClusterId: string | '__new__') => {
    if (!activeBrowserRun) return;
    const allFaces = activeBrowserRun.result.all_faces ?? [];
    const face = allFaces.find((f) => f.face_id === faceId);
    if (!face) return;

    const remainingReview = (activeBrowserRun.result.review_faces ?? []).filter((f) => f.face_id !== faceId);
    const remainingReviewPaths = Array.from(new Set(remainingReview.map((f) => f.photo_path)));

    if (targetClusterId === '__new__') {
      const nextNum = activeBrowserRun.result.clusters.length + 1;
      const newCluster = {
        cluster_id: `person-review-${Date.now().toString(36)}`,
        name: `Person ${nextNum}`,
        is_named: false,
        face_ids: [faceId],
        centroid: face.embedding,
      };
      applyBrowserMutation('Create person from Review face', {
        ...activeBrowserRun.result,
        clusters: [...activeBrowserRun.result.clusters, newCluster],
        review_faces: remainingReview,
        review_paths: remainingReviewPaths,
      });
      setNotice(`Created "${newCluster.name}" from Review face.`);
      return;
    }

    const targetCluster = activeBrowserRun.result.clusters.find((c) => c.cluster_id === targetClusterId);
    if (!targetCluster) return;
    const targetKeys = targetCluster.face_ids
      .map((fid) => allFaces.find((f) => f.face_id === fid))
      .filter((f): f is NonNullable<typeof f> => Boolean(f))
      .map(faceConstraintKey);
    const updatedConstraints = recordMergeConstraint(targetKeys, [faceConstraintKey(face)]);
    setSavedCorrectionsCount(countClusteringConstraints(updatedConstraints));

    const updatedClusters = activeBrowserRun.result.clusters.map((c) =>
      c.cluster_id === targetClusterId
        ? { ...c, face_ids: Array.from(new Set([...c.face_ids, faceId])) }
        : c
    );
    applyBrowserMutation(`Assign Review face to ${targetCluster.name}`, {
      ...activeBrowserRun.result,
      clusters: updatedClusters,
      review_faces: remainingReview,
      review_paths: remainingReviewPaths,
    });
    setNotice(`Assigned Review face to "${targetCluster.name}" and remembered this correction.`);
  };

  const handleMergeIntoSelected = async (sourceId: string) => {
    if (!activeCluster || sourceId === activeCluster.cluster_id) return;
    if (activeBrowserRun) {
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
        setSavedCorrectionsCount(countClusteringConstraints(updatedConstraints));
      }
      const next = mergeEngineClusters(activeBrowserRun.result, activeCluster.cluster_id, sourceId);
      applyBrowserMutation('Merge people', next);
      setShowMergePicker(false);
      setNotice('Merged people together and remembered this correction.');
    } else if (activeRunId && health?.ok) {
      try {
        const res = await backendApi.mergeClusters(activeRunId, activeCluster.cluster_id, sourceId);
        onResultReady(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
        setShowMergePicker(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Merge failed.');
      }
    }
  };

  const handleSplitPhoto = (clusterId: string, photoPath: string) => {
    if (!activeBrowserRun) return;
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
    setSavedCorrectionsCount(countClusteringConstraints(updatedConstraints));
    const next = splitFaceToNewCluster(activeBrowserRun.result, clusterId, face.face_id);
    applyBrowserMutation('Split photo to new person', next);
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
    for (const pid of paths) {
      const rec = itemById.get(pid);
      if (!rec) continue;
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
      setNotice(`No solo photos for ${cluster.name}. Enable "Also copy group photos to each person" to include group shots.`);
      return;
    }
    triggerBlobDownload(createZipBlob(entries), `${sanitizeFilename(cluster.name)}.zip`);
    setNotice(`Downloaded ${entries.length} photo(s) for ${cluster.name}.`);
  };

  const handleDownloadAllSortedZip = async (only?: unknown) => {
    if (activeBrowserRun && activeResult) {
      const entries: Array<{ name: string; data: Uint8Array }> = [];
      const addFromList = async (folder: string, ids: string[]) => {
        const clean = sanitizeFolderName(folder);
        const used = new Set<string>();
        for (const pid of ids) {
          if (only instanceof Set && !only.has(pid)) continue;
          const rec = itemById.get(pid);
          if (!rec) continue;
          let nm = rec.name;
          let n = 1;
          while (used.has(nm.toLowerCase())) {
            const dot = rec.name.lastIndexOf('.');
            nm = dot >= 0 ? `${rec.name.slice(0, dot)}_${n}${rec.name.slice(dot)}` : `${rec.name}_${n}`;
            n++;
          }
          used.add(nm.toLowerCase());
          entries.push({ name: `${clean}/${nm}`, data: new Uint8Array(await rec.blob.arrayBuffer()) });
        }
      };

      for (const c of activeResult.clusters) {
        const cPaths = c.photo_paths ?? [];
        const chosen = includeGroupInPersonZip
          ? cPaths
          : cPaths.filter((p) => !groupPhotoIds.has(p));
        if (chosen.length > 0) {
          await addFromList(c.name, chosen);
        }
      }
      if (groupPhotoIds.size > 0) {
        await addFromList('Group photos', Array.from(groupPhotoIds));
      }
      const reviewIds = (activeResult.review_paths ?? Array.from(new Set(activeResult.review_faces.map((f) => f.photo_path))))
        .filter((p) => !groupPhotoIds.has(p));
      await addFromList('Review', reviewIds);
      await addFromList('No Face', activeResult.no_face_paths);

      if (entries.length === 0) {
        setError('No photos available to zip.');
        return;
      }
      triggerBlobDownload(createZipBlob(entries), `${sanitizeFilename(activeBrowserRun.name)}_sorted.zip`);
      setNotice(
        `Downloaded sorted ZIP (${entries.length} files` +
          (groupPhotoIds.size > 0
            ? includeGroupInPersonZip
              ? `, ${groupPhotoIds.size} group photo(s) in "Group photos" & each person`
              : `, ${groupPhotoIds.size} group photo(s) placed in "Group photos"`
            : '') +
          ').'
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
        onFallbackNotice: (reason) => setError(reason),
        onProgress: setProgress,
        controllerRef,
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
        accept="image/*,application/pdf"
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

      {/* Editorial Header */}
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            01 / Sort Photos &amp; PDFs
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

      {/* Resume unfinished sort after reload */}
      {pendingJob && !isWorking && pendingJob.completedIds.length < pendingJob.total && (
        <div className="fn-card p-4 border-l-2 border-[var(--fn-accent)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="text-xs space-y-0.5">
            <p className="font-medium text-sm">Unfinished sort saved</p>
            <p className="text-[var(--fn-muted)] tabular-nums">
              {pendingJob.completedIds.length} of {pendingJob.total} items completed before closing. Pick up right where you left off.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => void runSortWithOptionalResume(pendingJob)}
              className="px-3.5 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" /> Resume sort
            </button>
            <button
              type="button"
              onClick={async () => {
                setSavedDraft(null);
                await Promise.all([
                  deleteDraftRecord('sort_draft').catch(() => {}),
                  deleteDraftRecord('sort_job_checkpoint').catch(() => {}),
                ]);
              }}
              className="px-3 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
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
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
                  Pick or drop photos, folders, or PDFs
                </p>
                <span className="text-[11px] text-[var(--fn-muted)] hidden sm:inline-flex items-center gap-1">
                  <Upload className="w-3 h-3" /> Drag &amp; drop enabled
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
              </div>
              <p className="text-[11px] text-[var(--fn-muted)]">
                On phone browsers where folder picking is unsupported, use <strong>Choose photos</strong> for multi-selection.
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
              <label className="flex items-start gap-2.5 text-sm cursor-pointer sm:col-span-2 border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3 py-2.5 min-h-[44px]">
                <input
                  type="checkbox"
                  checked={keepLocalCopy}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setKeepLocalCopy(next);
                    try {
                      localStorage.setItem('facenest_sort_keep_copy', next ? '1' : '0');
                    } catch {
                      // ignore
                    }
                  }}
                  className="mt-0.5 w-4 h-4 accent-[var(--fn-accent)] shrink-0"
                />
                <span className="flex-1 min-w-0">
                  <span className="font-medium flex flex-wrap items-center justify-between gap-2">
                    <span>Keep a private local copy for refresh resume (optional)</span>
                    <span className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-accent)]">
                      {keepLocalCopy ? 'ON · Instant resume' : 'OFF · Saves phone storage'}
                    </span>
                  </span>
                  <span className="text-xs text-[var(--fn-muted)] block mt-0.5">
                    {keepLocalCopy
                      ? 'Saves selected photos privately in browser storage so refreshing resumes immediately.'
                      : 'Saves only your progress & settings; turn off on low-storage phones and reselect photos after refresh.'}
                  </span>
                </span>
              </label>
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
          )}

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
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 max-h-64 overflow-y-auto">
                {pickedItems.slice(0, 120).map((p) => {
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
                      {brokenPreviewUrls.has(p.previewUrl) ? (
                        <div className="aspect-square w-full bg-[var(--fn-surface)] flex items-center justify-center p-1 text-[9px] text-[var(--fn-muted)] text-center break-all">
                          {p.name}
                        </div>
                      ) : (
                        <img
                          src={p.previewUrl}
                          alt={p.name}
                          decoding="async"
                          onError={() =>
                            setBrokenPreviewUrls((prev) => {
                              const next = new Set(prev);
                              next.add(p.previewUrl);
                              return next;
                            })
                          }
                          className="aspect-square w-full object-cover"
                        />
                      )}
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
              onChange={(e) => setMatchThreshold(Number(e.target.value))}
              aria-label="Match strictness slider"
              className="w-full fn-range cursor-pointer"
            />

            <div className="flex justify-between text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">
              <span>0.25 looser</span>
              <span>0.45 default</span>
              <span>0.85 strict</span>
            </div>

            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Regroup people instantly without rescanning. Raise if different people mix together; lower if one person splits into two.
            </p>

            {savedCorrectionsCount > 0 && (
              <div className="flex items-center justify-between gap-2 pt-2 border-t border-[var(--fn-border)] text-xs">
                <span className="text-[var(--fn-muted)] tabular-nums">
                  {savedCorrectionsCount} saved merge/split correction{savedCorrectionsCount === 1 ? '' : 's'} active
                </span>
                <button
                  type="button"
                  onClick={() => {
                    clearClusteringConstraints();
                    setSavedCorrectionsCount(0);
                    setNotice('Forgot saved merge/split corrections.');
                  }}
                  className="text-[var(--fn-accent)] hover:underline cursor-pointer"
                >
                  Forget corrections
                </button>
              </div>
            )}

            {activeResult && (
              <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--fn-border)]">
                <button
                  type="button"
                  onClick={() => handleRegroup(matchThreshold)}
                  className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                >
                  Regroup now
                </button>
                {undoDepth > 0 && (
                  <button
                    type="button"
                    onClick={handleUndo}
                    className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" /> Undo ({undoDepth})
                  </button>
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
                          setSavedCorrectionsCount(0);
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
              </p>
              <h2 className="fn-serif text-3xl font-medium mt-1">
                {activeResult.clusters.length} people across {activeResult.total_images_scanned} items
              </h2>
              <p className="text-xs text-[var(--fn-muted)] mt-1 tabular-nums">
                Group photos: {groupPhotoIds.size} · Review:{' '}
                {activeResult.review_paths?.length ?? activeResult.review_faces.length} · No Face:{' '}
                {activeResult.no_face_paths.length} · Unreadable: {activeResult.unreadable_files.length}
                {typeof activeResult.images_per_sec === 'number' && activeResult.images_per_sec > 0
                  ? ` · ${activeResult.images_per_sec.toFixed(1)}/s`
                  : ''}
              </p>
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
                    Review ({activeResult.review_faces.length})
                  </button>
                )}
                {activeBrowserRun && suggestedMerges.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowSuggestedMerges((s) => !s)}
                    className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <GitMerge className="w-3.5 h-3.5" /> Merge split groups ({suggestedMerges.length})
                  </button>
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
          </div>

          {/* Suggested Split-Group Merges */}
          {showSuggestedMerges && activeBrowserRun && suggestedMerges.length > 0 && (
            <div className="fn-card p-4 space-y-3 border-l-2 border-[var(--fn-accent)]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs font-medium">
                  Possible split groups for the same person — tap Merge to keep each person in one folder.
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleMergeAllSuggested}
                    className="px-3 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium cursor-pointer"
                  >
                    Merge all ({suggestedMerges.length})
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
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                {suggestedMerges.map((pair) => (
                  <div
                    key={`${pair.targetClusterId}-${pair.sourceClusterId}`}
                    className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2.5 text-xs flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <p className="font-medium truncate">
                        {pair.targetName} + {pair.sourceName}
                      </p>
                      <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                        {(pair.similarity * 100).toFixed(0)}% match · {pair.targetCount + pair.sourceCount} photos total
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleMergePair(pair.targetClusterId, pair.sourceClusterId, `Merge ${pair.sourceName} into ${pair.targetName}`)}
                      className="px-2.5 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium shrink-0 cursor-pointer"
                    >
                      Merge
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Dedicated Review Uncertain Matches & Unclear Faces Screen */}
          {showReviewScreen && activeBrowserRun && (
            <div className="fn-card p-5 space-y-5 border-l-2 border-[var(--fn-accent)]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--fn-border)] pb-3">
                <div>
                  <h3 className="fn-serif text-2xl font-medium">Review uncertain matches &amp; blurry faces</h3>
                  <p className="text-xs text-[var(--fn-muted)]">
                    Blurry, tiny, low-confidence, or ambiguous faces stay in Review instead of guessing. Assign them once and FaceNest remembers.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowReviewScreen(false)}
                  className="px-3 py-1.5 border border-[var(--fn-border)] text-xs cursor-pointer"
                >
                  Close review
                </button>
              </div>

              <div className="space-y-3">
                <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)]">
                  Review faces ({activeResult.review_faces.length})
                </p>
                {activeResult.review_faces.length === 0 ? (
                  <p className="text-xs text-[var(--fn-muted)]">No blurry or unclear faces left to review.</p>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                    {activeResult.review_faces.map((face) => {
                      const rec = itemById.get(face.photo_path);
                      const src = rec?.previewUrl || '';
                      const label = rec?.name || face.photo_path;
                      return (
                        <div key={face.face_id} className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2.5 text-xs space-y-2">
                          <div className="flex items-center gap-2.5">
                            {src && (
                              <img decoding="async" src={src} alt={label} className="w-14 h-14 object-cover shrink-0 border border-[var(--fn-border)]" />
                            )}
                            <div className="min-w-0">
                              <p className="font-medium truncate">{label}</p>
                              <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                                Sharpness {face.blur_score.toFixed(0)} · Confidence {(face.det_score * 100).toFixed(0)}%
                              </p>
                              <p className="text-[10px] text-[var(--fn-accent)]">
                                {face.blur_score < 45
                                  ? 'Blurry face — kept in Review'
                                  : face.det_score < 0.55
                                    ? 'Low confidence — kept in Review'
                                    : face.face_size_px < 40
                                      ? 'Very small face — kept in Review'
                                      : 'Ambiguous match — kept in Review'}
                              </p>
                            </div>
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {activeResult.clusters.slice(0, 4).map((c) => (
                              <button
                                key={c.cluster_id}
                                type="button"
                                onClick={() => handleAssignUnclearFace(face.face_id, c.cluster_id)}
                                className="px-2 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-card)] text-[10px] cursor-pointer"
                              >
                                Assign: {c.name}
                              </button>
                            ))}
                            <button
                              type="button"
                              onClick={() => handleAssignUnclearFace(face.face_id, '__new__')}
                              className="px-2 py-1 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-[10px] cursor-pointer"
                            >
                              New person
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="space-y-3 pt-3 border-t border-[var(--fn-border)]">
                <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)]">
                  Uncertain assigned matches ({reviewUncertainFlags.length})
                </p>
                {reviewUncertainFlags.length === 0 ? (
                  <p className="text-xs text-[var(--fn-muted)]">No uncertain matches detected among assigned people.</p>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                    {reviewUncertainFlags.map((flag) => {
                      const src = itemById.get(flag.photoPath)?.previewUrl || '';
                      const label = itemById.get(flag.photoPath)?.name || flag.photoPath;
                      return (
                        <div key={`rv-${flag.faceId}`} className="flex items-center gap-2.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2 text-xs">
                          {src && <img decoding="async" src={src} alt={label} className="w-12 h-12 object-cover shrink-0 border border-[var(--fn-border)]" />}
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
                )}
              </div>
            </div>
          )}

          {/* Wrong-Match Check Report */}
          {suspiciousFlags && (
            <div className="fn-card p-4 space-y-3 border-l-2 border-[var(--fn-accent)]">
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-medium">
                  {suspiciousFlags.length === 0
                    ? 'Match check: every face looks well matched.'
                    : `Match check: ${suspiciousFlags.length} potentially mis-matched face(s)`}
                </p>
                {suspiciousFlags.some((f) => f.closestOtherClusterId) && (
                  <button
                    type="button"
                    onClick={handleMoveAllSuggested}
                    className="ml-auto px-3 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[11px] font-medium cursor-pointer"
                  >
                    Move all ({suspiciousFlags.filter((f) => f.closestOtherClusterId).length})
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
                    const src = itemById.get(flag.photoPath)?.previewUrl || '';
                    const label = itemById.get(flag.photoPath)?.name || flag.photoPath;
                    return (
                      <div key={`${flag.faceId}-${flag.clusterId}`} className="flex items-center gap-2.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-2 text-xs">
                        {src && <img decoding="async" src={src} alt={label} className="w-12 h-12 object-cover shrink-0 border border-[var(--fn-border)]" />}
                        <div className="min-w-0 flex-1 space-y-1">
                          <p className="font-medium truncate">{label}</p>
                          <p className="text-[11px] text-[var(--fn-muted)]">{flag.reason}</p>
                          <div className="flex flex-wrap gap-1.5">
                            {flag.closestOtherClusterId && activeBrowserRun && (
                              <button
                                type="button"
                                onClick={() => {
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
                                      recordSplitConstraint(mk, srcKeys);
                                    }
                                    if (dstCluster) {
                                      const dstKeys = dstCluster.face_ids
                                        .map((fid) => allFaces.find((f) => f.face_id === fid))
                                        .filter((f): f is NonNullable<typeof f> => Boolean(f))
                                        .map(faceConstraintKey);
                                      const updated = recordMergeConstraint([mk], dstKeys);
                                      setSavedCorrectionsCount(countClusteringConstraints(updated));
                                    }
                                  }
                                  const next = moveFaceToCluster(
                                    activeBrowserRun.result,
                                    flag.clusterId,
                                    flag.closestOtherClusterId!,
                                    flag.faceId
                                  );
                                  applyBrowserMutation(`Move face to ${flag.closestOtherClusterName}`, next);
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
                                    setSavedCorrectionsCount(countClusteringConstraints(updated));
                                  }
                                  const next = splitFaceToNewCluster(activeBrowserRun.result, flag.clusterId, flag.faceId);
                                  applyBrowserMutation('Split flagged face', next);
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

          {/* People Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3 sm:gap-4">
            {activeResult.clusters.map((cluster) => {
              const firstPath = cluster.photo_paths?.[0];
              const thumbSrc = firstPath
                ? itemById.get(firstPath)?.previewUrl || (health?.ok ? mediaUrl(firstPath) : '')
                : '';
              const canShowImg = Boolean(thumbSrc && !brokenPreviewUrls.has(thumbSrc));
              const isSelected = activeCluster?.cluster_id === cluster.cluster_id;
              return (
                <button
                  key={cluster.cluster_id}
                  type="button"
                  onClick={() => {
                    setSelectedClusterId(cluster.cluster_id);
                    setShowMergePicker(false);
                  }}
                  className={`text-left border p-2 fn-transition cursor-pointer min-w-0 ${
                    isSelected
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                      : 'border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-ink)]'
                  }`}
                >
                  <div className="aspect-[4/5] bg-[var(--fn-surface)] overflow-hidden mb-2 flex items-center justify-center">
                    {canShowImg ? (
                      <img
                        src={thumbSrc}
                        alt={cluster.name}
                        decoding="async"
                        className="w-full h-full object-cover"
                        onError={() =>
                          setBrokenPreviewUrls((prev) => {
                            const next = new Set(prev);
                            next.add(thumbSrc);
                            return next;
                          })
                        }
                      />
                    ) : (
                      <span className="fn-serif text-xl text-[var(--fn-muted)]">
                        {cluster.name.slice(0, 2).toUpperCase()}
                      </span>
                    )}
                  </div>
                  <p className="text-xs font-medium truncate">{cluster.name}</p>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                    {cluster.photo_count ?? cluster.photo_paths?.length ?? cluster.face_ids.length} item(s)
                  </p>
                </button>
              );
            })}
          </div>

          {/* Selected Person Detail — Always-visible list of ALL people beside Rename & Merge */}
          {activeCluster && (
            <div className="fn-card p-4 sm:p-5">
              <div className="flex flex-col lg:flex-row gap-5">
                {/* All People Sidebar (always visible beside Rename and Merge) */}
                <div className="lg:w-64 xl:w-72 shrink-0 border-b lg:border-b-0 lg:border-r border-[var(--fn-border)] pb-4 lg:pb-0 lg:pr-4 space-y-2">
                  <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] font-medium">
                    <span>All people ({activeResult.clusters.length})</span>
                  </div>
                  <div className="max-h-56 lg:max-h-[420px] overflow-y-auto space-y-1 pr-1">
                    {activeResult.clusters.map((c) => {
                      const cFirst = c.photo_paths?.[0];
                      const cThumb = cFirst
                        ? itemById.get(cFirst)?.previewUrl || (health?.ok ? mediaUrl(cFirst) : '')
                        : '';
                      const cOk = Boolean(cThumb && !brokenPreviewUrls.has(cThumb));
                      const selected = c.cluster_id === activeCluster.cluster_id;
                      const count = c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length;
                      return (
                        <button
                          key={c.cluster_id}
                          type="button"
                          onClick={() => {
                            setSelectedClusterId(c.cluster_id);
                            setShowMergePicker(false);
                          }}
                          className={`w-full min-h-[44px] flex items-center gap-2.5 p-2 text-left border fn-transition cursor-pointer ${
                            selected
                              ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                              : 'border-transparent hover:border-[var(--fn-border)] bg-transparent'
                          }`}
                        >
                          <div className="w-9 h-9 shrink-0 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                            {cOk ? (
                              <img
                                src={cThumb}
                                alt=""
                                decoding="async"
                                className="w-full h-full object-cover"
                                onError={() =>
                                  setBrokenPreviewUrls((prev) => {
                                    const next = new Set(prev);
                                    next.add(cThumb);
                                    return next;
                                  })
                                }
                              />
                            ) : (
                              <span className="text-[10px] font-medium text-[var(--fn-muted)]">
                                {c.name.slice(0, 2).toUpperCase()}
                              </span>
                            )}
                          </div>
                          <div className="min-w-0 flex-1">
                            <p className="text-xs font-medium truncate">{c.name}</p>
                            <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                              {count} item(s)
                            </p>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Right Pane: Rename, Merge (with visible inline list), ZIP, and Photos */}
                <div className="flex-1 min-w-0 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[var(--fn-border)]">
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="text"
                        value={renameDraft}
                        onChange={(e) => setRenameDraft(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && handleRenameSelected()}
                        aria-label="Person name"
                        className="bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm font-medium min-w-[160px] flex-1 sm:flex-none min-h-[42px]"
                      />
                      <button
                        type="button"
                        onClick={handleRenameSelected}
                        className="px-3.5 py-2 min-h-[42px] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                      >
                        <Pencil className="w-3.5 h-3.5" /> Rename
                      </button>
                      {activeResult.clusters.length > 1 && (
                        <button
                          type="button"
                          onClick={() => setShowMergePicker((s) => !s)}
                          className={`px-3.5 py-2 min-h-[42px] border text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer ${
                            showMergePicker
                              ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)]'
                              : 'border-[var(--fn-border)] hover:border-[var(--fn-ink)]'
                          }`}
                        >
                          <GitMerge className="w-3.5 h-3.5" /> Merge
                        </button>
                      )}
                    </div>

                    {activeBrowserRun && (
                      <button
                        type="button"
                        onClick={() => handleDownloadPersonZip(activeCluster.cluster_id)}
                        className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer self-start"
                      >
                        <Download className="w-3.5 h-3.5" /> ZIP for {activeCluster.name}
                      </button>
                    )}
                  </div>

                  {showMergePicker && activeResult.clusters.length > 1 && (
                    <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3 space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium">Tap a person to merge into {activeCluster.name}:</span>
                        <button
                          type="button"
                          onClick={() => setShowMergePicker(false)}
                          className="text-[var(--fn-muted)] cursor-pointer p-1"
                          aria-label="Close merge picker"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {activeResult.clusters
                          .filter((c) => c.cluster_id !== activeCluster.cluster_id)
                          .map((c) => (
                            <button
                              key={c.cluster_id}
                              type="button"
                              onClick={() => handleMergeIntoSelected(c.cluster_id)}
                              className="px-3 py-2 min-h-[38px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-card)] text-xs font-medium cursor-pointer"
                            >
                              {c.name} ({c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length})
                            </button>
                          ))}
                      </div>
                    </div>
                  )}

                  {(activeCluster.photo_paths?.length ?? 0) > 0 && (
                    <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6 gap-2.5">
                      {(activeCluster.photo_paths ?? []).slice(0, 48).map((pid) => {
                        const src = itemById.get(pid)?.previewUrl || (health?.ok ? mediaUrl(pid) : '');
                        const ok = Boolean(src && !brokenPreviewUrls.has(src));
                        const label = itemById.get(pid)?.name || pid;
                        const isGroup = groupPhotoIds.has(pid);
                        return (
                          <div key={pid} className="group relative border border-[var(--fn-border)] bg-[var(--fn-surface)] min-w-0">
                            <div className="aspect-square overflow-hidden relative flex items-center justify-center">
                              {ok ? (
                                <img
                                  src={src}
                                  alt={label}
                                  decoding="async"
                                  className="w-full h-full object-cover"
                                  onError={() =>
                                    setBrokenPreviewUrls((prev) => {
                                      const next = new Set(prev);
                                      next.add(src);
                                      return next;
                                    })
                                  }
                                />
                              ) : (
                                <span className="text-[10px] p-2 block text-center break-all text-[var(--fn-muted)]">
                                  {label}
                                </span>
                              )}
                              {isGroup && (
                                <span className="absolute bottom-1 left-1 bg-[var(--fn-ink)]/85 text-[var(--fn-bg)] text-[9px] px-1 uppercase tracking-wider">
                                  Group
                                </span>
                              )}
                            </div>
                            {activeBrowserRun && (activeCluster.photo_paths?.length ?? 0) > 1 && (
                              <button
                                type="button"
                                onClick={() => handleSplitPhoto(activeCluster.cluster_id, pid)}
                                title="Split this photo into a new person"
                                className="w-full py-1.5 min-h-[34px] text-[10px] border-t border-[var(--fn-border)] bg-[var(--fn-card)] hover:text-[var(--fn-accent)] inline-flex items-center justify-center gap-1 cursor-pointer"
                              >
                                <Scissors className="w-2.5 h-2.5" /> Split
                              </button>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {unreadableGroups.length > 0 && (
            <div className="fn-card p-4 text-xs space-y-3 border-l-2 border-[var(--fn-accent)]">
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
    </div>
  );
}
