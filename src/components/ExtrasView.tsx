import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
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
  Users,
  X,
} from 'lucide-react';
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
  computeBestShots,
  computeTogetherAlbums,
  computeVideoTimelines,
  hydrateClusterPhotoPaths,
  matchSelfieEmbedding,
  type BrowserBestShot,
  type BrowserPersonTimeline,
  type BrowserTogetherAlbum,
  type SelfieSearchMatch,
} from '../utils/scrfdMath';
import { loadRoyaltyFreeTrackAsFile, ROYALTY_FREE_TRACKS } from '../data/royaltyFreeTracks';
import { CUSTOM_AUDIO_CHANGED_EVENT } from '../utils/customAudioLibrary';
import { listCustomAudioTracks, type CustomAudioTrackRecord } from '../utils/facenestDb';
import { CustomAudioLibraryPanel } from './CustomAudioLibraryPanel';
import { FindBlurPanel } from './FindBlurPanel';
import { makeFaceCropDataUrl } from '../utils/previewUtils';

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
  const [selfieThreshold, setSelfieThreshold] = useState(0.34);
  const [searchingSelfie, setSearchingSelfie] = useState(false);
  const [selfieMatches, setSelfieMatches] = useState<SelfieSearchMatch[]>([]);
  const [selfieMatchedPeople, setSelfieMatchedPeople] = useState<
    Array<{ cluster_id: string; name: string; similarity: number }>
  >([]);
  const [selfieNaturalDims, setSelfieNaturalDims] = useState<Record<string, { w: number; h: number }>>({});
  const [selfieDetectedFaces, setSelfieDetectedFaces] = useState<
    Array<{
      embedding: number[];
      cropUrl: string;
      faceSizePx: number;
      detScore: number;
      bboxNorm?: [number, number, number, number];
      provider: string;
    }>
  >([]);
  const [selectedSelfieFaceIdx, setSelectedSelfieFaceIdx] = useState(0);
  const [selfieLightboxMatch, setSelfieLightboxMatch] = useState<SelfieSearchMatch | null>(null);
  const draftLoadedRef = useRef(false);

  const [bestShots, setBestShots] = useState<BrowserBestShot[]>([]);
  const [browserDupGroups, setBrowserDupGroups] = useState<BrowserDuplicateGroup[]>([]);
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
      setSelfieDetectedFaces([]);
      setSelectedSelfieFaceIdx(0);
      setSelfieLightboxMatch(null);
      setBestShots([]);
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

  const runMatchForDetectedSelfie = (
    faces: Array<{ embedding: number[]; provider: string }>,
    faceIdx: number,
    threshold: number
  ) => {
    if (!activeResult || faces.length === 0) return;
    const clampedIdx = Math.max(0, Math.min(faces.length - 1, faceIdx));
    const chosen = faces[clampedIdx];
    const matched = matchSelfieEmbedding(chosen.embedding, activeResult, threshold);
    setSelfieMatches(matched.matches);
    setSelfieMatchedPeople(matched.matchedClusters);
    const multiFaceNote =
      faces.length > 1
        ? ` (Showing face ${clampedIdx + 1} of ${faces.length} — tap another face thumbnail above to switch.)`
        : '';
    setNotice(
      matched.usedFallback
        ? `Searched ${clusters.length} person group(s) (summary match): found ${matched.matchedClusters.length} matching person(s) and ${matched.matches.length} photo(s).${multiFaceNote}`
        : `Searched ${clusters.length} people (${indexedFaceCount} indexed faces) with ${chosen.provider}: found ${matched.matches.length} matching photo(s).${multiFaceNote}`
    );
  };

  const handleSelfiePicked = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!f) return;
    setError(null);
    setSelfieFile(f);
    setSelfieMatches([]);
    setSelfieMatchedPeople([]);
    setSelfieDetectedFaces([]);
    setSelectedSelfieFaceIdx(0);
    setSelfieLightboxMatch(null);
    setNotice(
      canSearchSelfie
        ? `Selected selfie "${f.name}". Tap Search to find matching people & photos (${clusters.length} people indexed).`
        : `Selected selfie "${f.name}". Sort photos first or reopen a run from History to search.`
    );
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
          setSelfieDetectedFaces([]);
          setError('No clear face was detected in that selfie. Try a brighter, front-facing photo.');
          return;
        }
        // Prefer larger, non-edge faces first so a cut-off person at the image border isn't picked by default.
        const sortedFaces = [...res.faces].sort((a, b) => {
          const edgePenalty = (bn?: [number, number, number, number]) =>
            bn && (bn[0] <= 0.015 || bn[2] >= 0.985 || bn[1] <= 0.015 || bn[3] >= 0.985) ? 0.65 : 1;
          const scoreA = (a.face_size_px ?? 0) * edgePenalty(a.bbox_norm);
          const scoreB = (b.face_size_px ?? 0) * edgePenalty(b.bbox_norm);
          return scoreB - scoreA;
        });
        const detectedWithCrops = await Promise.all(
          sortedFaces.slice(0, 8).map(async (f) => ({
            embedding: f.embedding,
            cropUrl: await makeFaceCropDataUrl(selfieFile, f.bbox_norm, 128, 0.8),
            faceSizePx: Math.round(f.face_size_px ?? 0),
            detScore: f.det_score ?? 0,
            bboxNorm: f.bbox_norm,
            provider: res.provider,
          }))
        );
        setSelfieDetectedFaces(detectedWithCrops);
        setSelectedSelfieFaceIdx(0);
        runMatchForDetectedSelfie(detectedWithCrops, 0, selfieThreshold);
      } else if (backendOnline && activeRunId) {
        const res = await backendApi.selfieSearch(activeRunId, selfieFile, selfieThreshold);
        setSelfieDetectedFaces([]);
        setSelfieMatches(
          res.matches.map((m) => ({
            photo_path: m.photo_path,
            similarity: m.similarity,
            det_score: m.det_score,
            source: 'face',
            tier: m.similarity >= Math.max(selfieThreshold + 0.08, 0.45) ? 'confident' : 'possible',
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

  const handlePdfFilesPicked = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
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
    setPdfFiles(imgs);
    setNotice(`Selected ${imgs.length} photo(s) for Contact Sheet PDF.${zipSummary ? ` ${zipSummary}` : ''}`);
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
        accept="image/*"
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
        accept="image/*,.zip,application/zip"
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
        accept="image/*,.zip,application/zip"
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
        <section className="fn-card p-6 space-y-4">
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
            {selfieFile && <span className="text-xs text-[var(--fn-muted)] truncate max-w-[200px]">{selfieFile.name}</span>}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2 text-xs">
              <span className="text-[var(--fn-muted)]">Match</span>
              <input
                type="range"
                min={0.25}
                max={0.85}
                step={0.01}
                value={selfieThreshold}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  setSelfieThreshold(next);
                  if (selfieDetectedFaces.length > 0) {
                    runMatchForDetectedSelfie(selfieDetectedFaces, selectedSelfieFaceIdx, next);
                  }
                }}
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
          {selfieDetectedFaces.length > 1 && (
            <div className="space-y-1.5 pt-1">
              <p className="text-[11px] text-[var(--fn-muted)]">
                Found {selfieDetectedFaces.length} faces in this photo — choose who to search:
              </p>
              <div className="flex flex-wrap gap-2">
                {selfieDetectedFaces.map((df, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setSelectedSelfieFaceIdx(idx);
                      runMatchForDetectedSelfie(selfieDetectedFaces, idx, selfieThreshold);
                    }}
                    className={`border p-1 flex items-center gap-1.5 text-[11px] cursor-pointer ${
                      idx === selectedSelfieFaceIdx
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-accent)]/10 font-medium'
                        : 'border-[var(--fn-border)] bg-[var(--fn-surface)] hover:border-[var(--fn-ink)]'
                    }`}
                  >
                    {df.cropUrl ? (
                      <img src={df.cropUrl} alt={`Face ${idx + 1}`} className="w-10 h-10 object-cover block" />
                    ) : (
                      <span className="w-10 h-10 flex items-center justify-center bg-black/5 text-[10px]">#{idx + 1}</span>
                    )}
                    <span className="pr-1 tabular-nums">Face {idx + 1}</span>
                  </button>
                ))}
              </div>
            </div>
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
          {selfieMatches.length > 0 && (() => {
            const confidentMatches = selfieMatches.filter((m) => m.tier !== 'possible');
            const possibleMatches = selfieMatches.filter((m) => m.tier === 'possible');
            const renderSelfieCard = (m: SelfieSearchMatch) => {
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
              const label = m.person_name || 'Review / unclustered';
              return (
                <button
                  key={`${m.photo_path}:${m.matched_face_id ?? ''}`}
                  type="button"
                  onClick={() => setSelfieLightboxMatch(m)}
                  className={`border p-1.5 bg-[var(--fn-surface)] space-y-1 text-left cursor-pointer hover:border-[var(--fn-accent)] ${
                    m.tier === 'possible' ? 'border-amber-500/60' : 'border-[var(--fn-border)]'
                  }`}
                >
                  {thumb ? (
                    <div className="relative w-full aspect-square bg-black/5 overflow-hidden flex items-center justify-center">
                      <div className="relative max-w-full max-h-full inline-flex items-center justify-center">
                        <img
                          decoding="async"
                          src={thumb}
                          alt={label}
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
                      {label}
                    </div>
                  )}
                  <div className="text-[10px] leading-tight text-center space-y-0.5">
                    <p className="font-medium truncate tabular-nums">
                      {label} · {(m.similarity * 100).toFixed(0)}%
                    </p>
                    {totalFaces >= 2 && (
                      <p className="text-[var(--fn-muted)] tabular-nums">
                        Matched 1 of {totalFaces} faces
                      </p>
                    )}
                  </div>
                </button>
              );
            };
            return (
              <div className="space-y-3 pt-2">
                {confidentMatches.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[11px] font-medium text-[var(--fn-ink)]">
                      Confident ({confidentMatches.length})
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
                      {confidentMatches.slice(0, 24).map(renderSelfieCard)}
                    </div>
                  </div>
                )}
                {possibleMatches.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[11px] font-medium text-amber-700 dark:text-amber-400">
                      Possible ({possibleMatches.length})
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
                      {possibleMatches.slice(0, 24).map(renderSelfieCard)}
                    </div>
                  </div>
                )}
              </div>
            );
          })()}
        </section>

        {/* Duplicate Finder */}
        <section className="fn-card p-6 space-y-4">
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
          </div>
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
                  <button
                    type="button"
                    onClick={handleDownloadDuplicateReport}
                    className="text-[var(--fn-accent)] inline-flex items-center gap-1 font-medium cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> Download report
                  </button>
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
                          {g.files.map((f) => f.name).join(' · ')}{' '}
                          <span className="text-[var(--fn-muted)] tabular-nums">({formatBytes(g.wastedBytes)} extra)</span>
                        </p>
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
        <section className="fn-card p-6 space-y-4">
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
              disabled={!hasActiveFaces}
              onClick={() => {
                if (!activeResult) return;
                const ranked = computeBestShots(activeResult);
                setBestShots(ranked);
                setNotice(`Ranked best shot for ${ranked.length} person(s).`);
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer disabled:cursor-not-allowed"
            >
              Rank best shots
            </button>
          </div>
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
          {bestShots.length > 0 && (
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
                      <img
                        decoding="async"
                        src={url}
                        alt={b.name}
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
                    <p className="text-[11px] font-medium truncate mt-1">{b.name}</p>
                    <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                      Score {b.quality_score.toFixed(2)}
                    </p>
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

              <label className="block space-y-1 text-[11px] text-[var(--fn-muted)]">
                <span>Highlight reel music (optional)</span>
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
              </label>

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
        <CustomAudioLibraryPanel />
      </div>

      {selfieLightboxMatch && (() => {
        const thumb = resolveThumbUrl(selfieLightboxMatch.photo_path);
        const nat = selfieNaturalDims[selfieLightboxMatch.photo_path];
        let boxStyle: { left: string; top: string; width: string; height: string } | null = null;
        if (selfieLightboxMatch.bbox_norm && selfieLightboxMatch.bbox_norm.length === 4) {
          const [x1, y1, x2, y2] = selfieLightboxMatch.bbox_norm;
          boxStyle = {
            left: `${Math.max(0, x1 * 100)}%`,
            top: `${Math.max(0, y1 * 100)}%`,
            width: `${Math.max(2, (x2 - x1) * 100)}%`,
            height: `${Math.max(2, (y2 - y1) * 100)}%`,
          };
        } else if (selfieLightboxMatch.bbox && selfieLightboxMatch.bbox.length === 4 && nat && nat.w > 0 && nat.h > 0) {
          const [x1, y1, x2, y2] = selfieLightboxMatch.bbox;
          boxStyle = {
            left: `${Math.max(0, (x1 / nat.w) * 100)}%`,
            top: `${Math.max(0, (y1 / nat.h) * 100)}%`,
            width: `${Math.max(2, ((x2 - x1) / nat.w) * 100)}%`,
            height: `${Math.max(2, ((y2 - y1) / nat.h) * 100)}%`,
          };
        }
        const label = selfieLightboxMatch.person_name || 'Review / unclustered';
        return (
          <div
            className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
            onClick={() => setSelfieLightboxMatch(null)}
          >
            <div
              className="bg-[var(--fn-bg)] border border-[var(--fn-border)] max-w-2xl w-full p-4 space-y-3"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between gap-2 text-xs">
                <div className="min-w-0">
                  <p className="font-medium truncate">
                    {label} · {(selfieLightboxMatch.similarity * 100).toFixed(0)}% match
                    {selfieLightboxMatch.tier === 'possible' ? ' (Possible)' : ' (Confident)'}
                  </p>
                  <p className="text-[11px] text-[var(--fn-muted)] truncate">
                    {selfieLightboxMatch.photo_path}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setSelfieLightboxMatch(null)}
                  className="p-1.5 border border-[var(--fn-border)] cursor-pointer shrink-0"
                  aria-label="Close selfie match preview"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              {thumb ? (
                <div className="bg-black/10 flex justify-center overflow-hidden">
                  <div className="relative inline-block max-w-full">
                    <img
                      src={thumb}
                      alt={label}
                      className="max-h-[70vh] w-auto h-auto block"
                    />
                    {boxStyle && (
                      <span
                        aria-label="Matched face location"
                        style={boxStyle}
                        className="pointer-events-none absolute border-2 border-[var(--fn-accent)] shadow-[0_0_0_1px_rgba(255,255,255,0.9)]"
                      />
                    )}
                  </div>
                </div>
              ) : (
                <div className="aspect-[4/3] bg-black/5 flex items-center justify-center text-xs text-[var(--fn-muted)] px-4 text-center">
                  Preview unavailable for {selfieLightboxMatch.photo_path}. Re-open or re-sort the photos to view full size.
                </div>
              )}
            </div>
          </div>
        );
      })()}
    </div>
  );
}
