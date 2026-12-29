import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Columns2,
  Download,
  GitMerge,
  ImageOff,
  Pencil,
  Scissors,
  Search,
  Share2,
  UserX,
  Users,
  X,
} from 'lucide-react';
import { mediaUrl } from '../api/backendClient';
import { isSideOrProfileFace, type ClusteringConstraints } from '../engine/facenestEngine';
import type { EngineImportResult, EnginePersonCluster, ReviewReasonCode } from '../types/facenest';
import type { StoredBrowserRun, StoredRunItem } from '../utils/facenestDb';
import { makeFaceCropDataUrl } from '../utils/previewUtils';
import { scoreFaceShotFactors } from '../utils/scrfdMath';
import { getReviewTopSuggestions } from '../utils/suspiciousMatches';
import { PhotoLightbox, type LightboxPhotoItem } from './PhotoLightbox';
import { ProgressiveThumb } from './ProgressiveThumb';

export type ResultsCollectionView =
  | null
  | { kind: 'person'; clusterId: string }
  | { kind: 'group' }
  | { kind: 'others' }
  | { kind: 'review' }
  | { kind: 'no-face' };

interface SortedResultsBrowserProps {
  activeResult: EngineImportResult;
  activeBrowserRun: StoredBrowserRun | null;
  backendOnline: boolean;
  groupPhotoIds: Set<string>;
  /** Full-res original blobs picked in this session (if not reloaded yet), keyed by item id. */
  originalBlobById: Map<string, Blob>;
  selectedClusterId: string | null;
  onSelectClusterId: (id: string | null) => void;
  renameDraft: string;
  onChangeRenameDraft: (v: string) => void;
  onRenameSelected: () => void;
  onMergeIntoSelected: (sourceId: string) => void;
  onDownloadPersonZip: (clusterId: string) => void;
  onSharePerson?: (clusterId: string) => void;
  onSplitPhoto: (clusterId: string, photoPath: string) => void;
  onAssignReviewFace: (faceId: string, targetClusterId: string | '__new__') => void;
  onBulkAssignReviewFaces?: (faceIds: string[], targetClusterId: string | '__new__') => void;
  onCompareClusters?: (targetId: string, sourceId: string) => void;
  onMarkNotSamePerson?: (clusterIdA: string, clusterIdB: string) => void;
  constraints?: ClusteringConstraints;
  /** Controlled toggle from the Review header button in SortView. */
  forceReviewOpen?: boolean;
  onReviewClose?: () => void;
}

const INITIAL_BATCH = 24;
const BATCH_STEP = 24;

function useProgressiveCount(total: number, resetKey: string) {
  const [visibleCount, setVisibleCount] = useState(INITIAL_BATCH);
  const sentinelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setVisibleCount(Math.min(INITIAL_BATCH, total || INITIAL_BATCH));
  }, [resetKey, total]);

  useEffect(() => {
    if (visibleCount >= total) return;
    const node = sentinelRef.current;
    if (!node || typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setVisibleCount((prev) => Math.min(total, prev + BATCH_STEP));
        }
      },
      { rootMargin: '320px 0px' }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [visibleCount, total]);

  return {
    visibleCount,
    hasMore: visibleCount < total,
    remaining: Math.max(0, total - visibleCount),
    loadMore: () => setVisibleCount((prev) => Math.min(total, prev + BATCH_STEP)),
    loadAll: () => setVisibleCount(total),
    sentinelRef,
  };
}

export function SortedResultsBrowser({
  activeResult,
  activeBrowserRun,
  backendOnline,
  groupPhotoIds,
  originalBlobById,
  selectedClusterId,
  onSelectClusterId,
  renameDraft,
  onChangeRenameDraft,
  onRenameSelected,
  onMergeIntoSelected,
  onDownloadPersonZip,
  onSharePerson,
  onSplitPhoto,
  onAssignReviewFace,
  onBulkAssignReviewFaces,
  onCompareClusters,
  onMarkNotSamePerson,
  constraints,
  forceReviewOpen = false,
  onReviewClose,
}: SortedResultsBrowserProps) {
  const [activeCollection, setActiveCollection] = useState<ResultsCollectionView>(null);
  const [showMergePicker, setShowMergePicker] = useState(false);
  const [peopleSearch, setPeopleSearch] = useState('');
  const [selectedReviewFaceIds, setSelectedReviewFaceIds] = useState<Set<string>>(new Set());
  const [bulkReviewTarget, setBulkReviewTarget] = useState<string>('');
  const [lightboxState, setLightboxState] = useState<{
    items: LightboxPhotoItem[];
    index: number;
    title: string;
    clusterId?: string;
  } | null>(null);

  // Sync if user taps the top "Review (N)" button
  useEffect(() => {
    if (forceReviewOpen) {
      setActiveCollection({ kind: 'review' });
    }
  }, [forceReviewOpen]);

  // Reset collection view only when switching to a completely different run
  const runIdKey = activeBrowserRun?.id ?? activeResult.run_id ?? 'run';
  useEffect(() => {
    setActiveCollection(null);
    setShowMergePicker(false);
    setLightboxState(null);
    setSelectedReviewFaceIds(new Set());
    setBulkReviewTarget('');
  }, [runIdKey]);

  const storedItemById = useMemo(() => {
    const map = new Map<string, StoredRunItem>();
    if (activeBrowserRun) {
      for (const it of activeBrowserRun.items) {
        map.set(it.id, it);
      }
    }
    return map;
  }, [activeBrowserRun]);

  const personThumbs = activeBrowserRun?.personThumbs ?? {};

  const getThumbProps = (pid: string) => {
    const stored = storedItemById.get(pid);
    const liveBlob = originalBlobById.get(pid);
    const backendSrc = !activeBrowserRun && backendOnline ? mediaUrl(pid) : null;
    if (stored) {
      const useStored = stored.isPreviewable !== false && stored.blob && stored.blob.size > 0;
      return {
        src: backendSrc,
        blob: useStored ? stored.blob : liveBlob ?? null,
        name: stored.name,
        mimeType: useStored ? stored.mimeType : liveBlob?.type || stored.mimeType,
        knownError: !useStored && !liveBlob ? stored.previewError ?? 'Preview not available for this format.' : null,
        isThumbnailOnly: Boolean(stored.isThumbnailOnly && !liveBlob),
        lightboxBlob: liveBlob ?? (useStored ? stored.blob : null),
      };
    }
    return {
      src: backendSrc,
      blob: liveBlob ?? null,
      name: pid.split(/[/\\]/).pop() || pid,
      mimeType: liveBlob?.type,
      knownError: !backendSrc && !liveBlob ? 'Preview not stored — reselect original photos to view.' : null,
      isThumbnailOnly: false,
      lightboxBlob: liveBlob ?? null,
    };
  };

  const getClusterCardThumb = (cluster: EnginePersonCluster) => {
    const faceDataUrl = personThumbs[cluster.cluster_id];
    if (faceDataUrl) {
      return { src: faceDataUrl, blob: null, name: cluster.name, mimeType: 'image/jpeg', knownError: null };
    }
    const firstPid = cluster.photo_paths?.[0];
    if (firstPid) {
      const t = getThumbProps(firstPid);
      return { src: t.src, blob: t.blob, name: t.name, mimeType: t.mimeType, knownError: t.knownError };
    }
    return {
      src: null,
      blob: null,
      name: cluster.name,
      mimeType: undefined,
      knownError: 'No preview available yet.',
    };
  };

  // Lists for special categories
  const groupPhotoList = useMemo(() => Array.from(groupPhotoIds), [groupPhotoIds]);
  const othersFaces = activeResult.others_faces ?? [];
  const othersPhotoIds = useMemo(
    () =>
      activeResult.others_paths && activeResult.others_paths.length > 0
        ? activeResult.others_paths
        : Array.from(new Set(othersFaces.map((f) => f.photo_path))),
    [activeResult.others_paths, othersFaces]
  );
  const reviewFaces = activeResult.review_faces ?? [];
  const reviewPhotoIds = useMemo(
    () =>
      activeResult.review_paths && activeResult.review_paths.length > 0
        ? activeResult.review_paths
        : Array.from(new Set(reviewFaces.map((f) => f.photo_path))),
    [activeResult.review_paths, reviewFaces]
  );
  const noFaceIds = activeResult.no_face_paths ?? [];
  const groupPhotoIdSet = useMemo(() => new Set(groupPhotoList), [groupPhotoList]);
  const othersZipCount = useMemo(
    () => othersPhotoIds.filter((p) => !groupPhotoIdSet.has(p)).length,
    [othersPhotoIds, groupPhotoIdSet]
  );
  const reviewZipCount = useMemo(
    () => reviewPhotoIds.filter((p) => !groupPhotoIdSet.has(p)).length,
    [reviewPhotoIds, groupPhotoIdSet]
  );

  // Map photo_id -> cluster names for Group photo badges
  const photoPeopleNames = useMemo(() => {
    const m = new Map<string, string[]>();
    for (const c of activeResult.clusters) {
      for (const pid of c.photo_paths ?? []) {
        const list = m.get(pid) ?? [];
        list.push(c.name);
        m.set(pid, list);
      }
    }
    return m;
  }, [activeResult.clusters]);

  const activeCluster =
    activeCollection?.kind === 'person'
      ? activeResult.clusters.find((c) => c.cluster_id === activeCollection.clusterId) ??
        activeResult.clusters.find((c) => c.cluster_id === selectedClusterId) ??
        activeResult.clusters[0] ??
        null
      : activeResult.clusters.find((c) => c.cluster_id === selectedClusterId) ??
        activeResult.clusters[0] ??
        null;

  // Filter people by search query (case-insensitive substring match)
  const filteredClusters = useMemo(() => {
    const q = peopleSearch.trim().toLowerCase();
    if (!q) return activeResult.clusters;
    return activeResult.clusters.filter((c) => c.name.toLowerCase().includes(q));
  }, [activeResult.clusters, peopleSearch]);

  // Progressive batching for the People cards grid
  const peoplePager = useProgressiveCount(filteredClusters.length, `people:${runIdKey}:${peopleSearch.trim().toLowerCase()}`);

  // Active collection items for progressive grid
  const activePersonPaths = activeCluster?.photo_paths ?? [];

  // Best photo per person (sharpness + face size + detection confidence + framing)
  const bestPhotoByCluster = useMemo(() => {
    const faceById = new Map((activeResult.all_faces ?? []).map((f) => [f.face_id, f]));
    const best = new Map<
      string,
      {
        photoPath: string;
        faceId: string;
        bboxNorm?: [number, number, number, number];
        score: number;
      }
    >();
    for (const c of activeResult.clusters) {
      let bestEntry: {
        photoPath: string;
        faceId: string;
        bboxNorm?: [number, number, number, number];
        score: number;
      } | null = null;
      for (const fid of c.face_ids ?? []) {
        const f = faceById.get(fid);
        if (!f) continue;
        const total = scoreFaceShotFactors(f).total;
        if (!bestEntry || total > bestEntry.score) {
          bestEntry = {
            photoPath: f.photo_path,
            faceId: f.face_id,
            bboxNorm: f.bbox_norm,
            score: total,
          };
        }
      }
      if (bestEntry) best.set(c.cluster_id, bestEntry);
    }
    return best;
  }, [activeResult.all_faces, activeResult.clusters]);
  const activeBestEntry = activeCluster ? bestPhotoByCluster.get(activeCluster.cluster_id) ?? null : null;
  const activeBestPhotoId = activeBestEntry?.photoPath ?? null;
  const [bestFaceCropUrl, setBestFaceCropUrl] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setBestFaceCropUrl(null);
    if (!activeBestEntry?.bboxNorm) return;
    const rec = storedItemById.get(activeBestEntry.photoPath);
    const liveBlob = originalBlobById.get(activeBestEntry.photoPath);
    const blob = liveBlob ?? (rec && rec.isPreviewable !== false ? rec.blob : null);
    if (!blob || blob.size === 0) return;
    void makeFaceCropDataUrl(blob, activeBestEntry.bboxNorm, 160, 0.82).then((url) => {
      if (!cancelled && url) setBestFaceCropUrl(url);
    });
    return () => {
      cancelled = true;
    };
  }, [activeBestEntry, storedItemById, originalBlobById]);
  const personPager = useProgressiveCount(
    activePersonPaths.length,
    `person:${runIdKey}:${activeCluster?.cluster_id ?? ''}`
  );
  const groupPager = useProgressiveCount(groupPhotoList.length, `group:${runIdKey}`);
  const othersPager = useProgressiveCount(
    othersFaces.length > 0 ? othersFaces.length : othersPhotoIds.length,
    `others:${runIdKey}`
  );
  const reviewPager = useProgressiveCount(
    reviewFaces.length > 0 ? reviewFaces.length : reviewPhotoIds.length,
    `review:${runIdKey}`
  );
  const noFacePager = useProgressiveCount(noFaceIds.length, `noface:${runIdKey}`);

  // Keep selectedReviewFaceIds in sync with remaining review faces
  useEffect(() => {
    if (selectedReviewFaceIds.size === 0) return;
    const valid = new Set(reviewFaces.map((f) => f.face_id));
    let changed = false;
    for (const id of selectedReviewFaceIds) {
      if (!valid.has(id)) changed = true;
    }
    if (changed) {
      setSelectedReviewFaceIds((prev) => new Set(Array.from(prev).filter((id) => valid.has(id))));
    }
  }, [reviewFaces, selectedReviewFaceIds]);

  const toggleReviewFaceSelect = (faceId: string) => {
    setSelectedReviewFaceIds((prev) => {
      const next = new Set(prev);
      if (next.has(faceId)) next.delete(faceId);
      else next.add(faceId);
      return next;
    });
  };

  const openPersonCollection = (clusterId: string) => {
    onSelectClusterId(clusterId);
    setShowMergePicker(false);
    setActiveCollection({ kind: 'person', clusterId });
    if (onReviewClose && forceReviewOpen) onReviewClose();
  };

  const closeCollection = () => {
    setActiveCollection(null);
    setShowMergePicker(false);
    if (onReviewClose && forceReviewOpen) onReviewClose();
  };

  const openLightboxForIds = (
    ids: string[],
    startIdx: number,
    title: string,
    opts?: { clusterId?: string; showGroupBadge?: boolean }
  ) => {
    const items: LightboxPhotoItem[] = ids.map((pid) => {
      const t = getThumbProps(pid);
      const isGroup = groupPhotoIds.has(pid);
      const people = photoPeopleNames.get(pid);
      return {
        id: pid,
        name: t.name,
        src: t.src,
        blob: t.lightboxBlob,
        mimeType: t.mimeType,
        isThumbnailOnly: t.isThumbnailOnly,
        knownError: t.knownError,
        badge: opts?.showGroupBadge && isGroup ? 'Group' : undefined,
        subtitle:
          opts?.showGroupBadge && isGroup && people && people.length > 1
            ? `People: ${people.join(', ')}`
            : undefined,
      };
    });
    setLightboxState({ items, index: startIdx, title, clusterId: opts?.clusterId });
  };

  const REVIEW_REASON_LABELS: Record<ReviewReasonCode, string> = {
    low_score: 'Low score',
    blur: 'Blur',
    small: 'Small',
    side_angle: 'Side angle',
    ambiguous: 'Two possible people',
  };

  const getReviewReasonText = (face: {
    blur_score: number;
    det_score: number;
    face_size_px: number;
    landmarks_5?: number[][];
    review_reasons?: ReviewReasonCode[];
  }) => {
    if (face.review_reasons && face.review_reasons.length > 0) {
      return `${face.review_reasons.map((r) => REVIEW_REASON_LABELS[r] ?? r).join(' · ')} — kept in Review`;
    }
    const tags: string[] = [];
    if (face.det_score < 0.52) tags.push('Low score');
    if (face.blur_score < 45) tags.push('Blur');
    if (face.face_size_px < 40) tags.push('Small');
    if (isSideOrProfileFace(face as Parameters<typeof isSideOrProfileFace>[0], 0.35)) tags.push('Side angle');
    if (tags.length === 0) return 'Two possible people — kept in Review';
    return `${tags.join(' · ')} — kept in Review`;
  };

  // =========================================================================
  // OVERVIEW MODE: People cards (face crop + name + count) + Category cards
  // =========================================================================
  if (activeCollection === null) {
    const groupPreview = groupPhotoList[0] ? getThumbProps(groupPhotoList[0]) : null;
    const othersPreviewId = othersFaces[0]?.photo_path ?? othersPhotoIds[0];
    const othersPreview = othersPreviewId ? getThumbProps(othersPreviewId) : null;
    const reviewPreviewId = reviewFaces[0]?.photo_path ?? reviewPhotoIds[0];
    const reviewPreview = reviewPreviewId ? getThumbProps(reviewPreviewId) : null;
    const noFacePreview = noFaceIds[0] ? getThumbProps(noFaceIds[0]) : null;

    return (
      <div className="space-y-6">
        {/* People Cards Grid */}
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] font-medium">
              People ({filteredClusters.length}
              {peopleSearch.trim() ? ` of ${activeResult.clusters.length}` : ''}) — tap a card to view all photos
            </h3>
            {activeResult.clusters.length > 0 && (
              <div className="relative flex items-center w-full sm:w-56">
                <Search className="w-3.5 h-3.5 text-[var(--fn-muted)] absolute left-2.5 pointer-events-none" />
                <input
                  type="text"
                  value={peopleSearch}
                  onChange={(e) => setPeopleSearch(e.target.value)}
                  placeholder="Search by name..."
                  aria-label="Search people by name"
                  className="w-full pl-8 pr-7 py-1.5 min-h-[36px] bg-[var(--fn-bg)] border border-[var(--fn-border)] text-xs focus:outline-none focus:border-[var(--fn-accent)]"
                />
                {peopleSearch && (
                  <button
                    type="button"
                    onClick={() => setPeopleSearch('')}
                    aria-label="Clear search"
                    className="absolute right-2 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>
            )}
          </div>

          {activeResult.clusters.length === 0 ? (
            <div className="fn-card p-6 text-center text-xs text-[var(--fn-muted)]">
              No clear people were grouped yet. Check Review or No Face below.
            </div>
          ) : filteredClusters.length === 0 ? (
            <div className="fn-card p-6 text-center text-xs text-[var(--fn-muted)]">
              No people match &ldquo;{peopleSearch.trim()}&rdquo;.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 lg:grid-cols-6 gap-3 sm:gap-4">
                {filteredClusters.slice(0, peoplePager.visibleCount).map((cluster, idx) => {
                  const thumb = getClusterCardThumb(cluster);
                  const count =
                    cluster.photo_count ?? cluster.photo_paths?.length ?? cluster.face_ids.length;
                  return (
                    <button
                      key={cluster.cluster_id}
                      type="button"
                      onClick={() => openPersonCollection(cluster.cluster_id)}
                      className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] active:scale-[0.99] p-2 fn-transition cursor-pointer min-w-0 flex flex-col"
                    >
                      <div className="aspect-square w-full bg-[var(--fn-surface)] overflow-hidden mb-2 border border-[var(--fn-border)]">
                        <ProgressiveThumb
                          src={thumb.src}
                          blob={thumb.blob}
                          name={thumb.name}
                          mimeType={thumb.mimeType}
                          knownError={thumb.knownError}
                          alt={cluster.name}
                          eager={idx < 8}
                          fallbackLabel={cluster.name.slice(0, 2).toUpperCase()}
                          compact
                        />
                      </div>
                      <p className="text-sm font-medium truncate">{cluster.name}</p>
                      <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                        {count} {count === 1 ? 'photo' : 'photos'}
                      </p>
                    </button>
                  );
                })}
              </div>

              {peoplePager.hasMore && (
                <div ref={peoplePager.sentinelRef} className="flex items-center justify-center gap-2 pt-2">
                  <button
                    type="button"
                    onClick={peoplePager.loadMore}
                    className="px-4 py-2 min-h-[40px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium cursor-pointer"
                  >
                    Load more people ({peoplePager.remaining} left)
                  </button>
                </div>
              )}
            </>
          )}
        </div>

        {/* Special Collections: Group photos, Others, Review, No Face */}
        <div className="space-y-3 pt-4 border-t border-[var(--fn-border)]">
          <h3 className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] font-medium">
            More folders
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
            {/* Group photos */}
            <button
              type="button"
              onClick={() => setActiveCollection({ kind: 'group' })}
              className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] p-3 flex items-center gap-3 fn-transition cursor-pointer min-h-[82px]"
            >
              <div className="w-16 h-16 shrink-0 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                {groupPreview ? (
                  <ProgressiveThumb
                    src={groupPreview.src}
                    blob={groupPreview.blob}
                    name={groupPreview.name}
                    mimeType={groupPreview.mimeType}
                    knownError={groupPreview.knownError}
                    compact
                  />
                ) : (
                  <Users className="w-5 h-5 text-[var(--fn-muted)]" />
                )}
              </div>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium">Group photos</p>
                <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                  {groupPhotoList.length} {groupPhotoList.length === 1 ? 'photo' : 'photos'}
                </p>
                <p className="text-[11px] text-[var(--fn-muted)] mt-0.5 truncate">
                  {groupPhotoList.length > 0 ? 'Tap to preview all' : 'None found'}
                </p>
              </div>
            </button>

            {/* Others (one-off background faces) */}
            <button
              type="button"
              onClick={() => setActiveCollection({ kind: 'others' })}
              className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] p-3 flex items-center gap-3 fn-transition cursor-pointer min-h-[82px]"
            >
              <div className="w-16 h-16 shrink-0 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                {othersPreview ? (
                  <ProgressiveThumb
                    src={othersPreview.src}
                    blob={othersPreview.blob}
                    name={othersPreview.name}
                    mimeType={othersPreview.mimeType}
                    knownError={othersPreview.knownError}
                    compact
                  />
                ) : (
                  <Users className="w-5 h-5 text-[var(--fn-muted)]" />
                )}
              </div>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium">Others</p>
                <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                  {othersZipCount} in ZIP
                  {othersPhotoIds.length > othersZipCount ? ` (${othersPhotoIds.length} total)` : ''}
                  {othersFaces.length > 0 ? ` · ${othersFaces.length} faces` : ''}
                </p>
                <p className="text-[11px] text-[var(--fn-muted)] mt-0.5 truncate">
                  {othersPhotoIds.length > 0
                    ? othersPhotoIds.length > othersZipCount
                      ? `${othersPhotoIds.length - othersZipCount} also in Group photos`
                      : 'One-off background faces'
                    : 'None separated'}
                </p>
              </div>
            </button>

            {/* Review */}
            <button
              type="button"
              onClick={() => setActiveCollection({ kind: 'review' })}
              className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] p-3 flex items-center gap-3 fn-transition cursor-pointer min-h-[82px]"
            >
              <div className="w-16 h-16 shrink-0 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                {reviewPreview ? (
                  <ProgressiveThumb
                    src={reviewPreview.src}
                    blob={reviewPreview.blob}
                    name={reviewPreview.name}
                    mimeType={reviewPreview.mimeType}
                    knownError={reviewPreview.knownError}
                    compact
                  />
                ) : (
                  <AlertTriangle className="w-5 h-5 text-[var(--fn-muted)]" />
                )}
              </div>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium">Review</p>
                <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                  {reviewZipCount} in ZIP
                  {reviewPhotoIds.length > reviewZipCount ? ` (${reviewPhotoIds.length} total)` : ''}
                  {reviewFaces.length > 0 ? ` · ${reviewFaces.length} faces` : ''}
                </p>
                <p className="text-[11px] text-[var(--fn-muted)] mt-0.5 truncate">
                  {reviewPhotoIds.length > 0
                    ? reviewPhotoIds.length > reviewZipCount
                      ? `${reviewPhotoIds.length - reviewZipCount} also in Group photos`
                      : 'Blurry, small, or uncertain'
                    : 'None left to review'}
                </p>
              </div>
            </button>

            {/* No Face */}
            <button
              type="button"
              onClick={() => setActiveCollection({ kind: 'no-face' })}
              className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] p-3 flex items-center gap-3 fn-transition cursor-pointer min-h-[82px]"
            >
              <div className="w-16 h-16 shrink-0 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden flex items-center justify-center">
                {noFacePreview ? (
                  <ProgressiveThumb
                    src={noFacePreview.src}
                    blob={noFacePreview.blob}
                    name={noFacePreview.name}
                    mimeType={noFacePreview.mimeType}
                    knownError={noFacePreview.knownError}
                    compact
                  />
                ) : (
                  <ImageOff className="w-5 h-5 text-[var(--fn-muted)]" />
                )}
              </div>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium">No Face</p>
                <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                  {noFaceIds.length} {noFaceIds.length === 1 ? 'photo' : 'photos'}
                </p>
                <p className="text-[11px] text-[var(--fn-muted)] mt-0.5 truncate">
                  {noFaceIds.length > 0 ? 'Scenery, objects, animals' : 'None found'}
                </p>
              </div>
            </button>
          </div>
        </div>
      </div>
    );
  }

  // =========================================================================
  // DETAIL MODE: Person / Group / Review / No Face grid + Lightbox
  // =========================================================================
  const renderBackBar = (title: string, subtitle: string) => (
    <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--fn-border)]">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={closeCollection}
          className="min-h-[44px] px-3.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] bg-[var(--fn-card)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer shrink-0"
        >
          <ArrowLeft className="w-4 h-4" /> Back
        </button>
        <div className="min-w-0">
          <h3 className="fn-serif text-2xl font-medium truncate leading-tight">{title}</h3>
          <p className="text-xs text-[var(--fn-muted)] tabular-nums">{subtitle}</p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="fn-card p-4 sm:p-5 space-y-5">
      {/* ---------------- PERSON DETAIL ---------------- */}
      {activeCollection.kind === 'person' && activeCluster && (
        <>
          {renderBackBar(
            activeCluster.name,
            `${activePersonPaths.length} ${activePersonPaths.length === 1 ? 'photo' : 'photos'} · tap any photo for full screen`
          )}

          <div className="flex flex-col lg:flex-row gap-5">
            {/* All People List beside Rename & Merge */}
            <div className="lg:w-64 xl:w-72 shrink-0 border-b lg:border-b-0 lg:border-r border-[var(--fn-border)] pb-4 lg:pb-0 lg:pr-4 space-y-2">
              <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)] font-medium">
                All people ({filteredClusters.length}
                {peopleSearch.trim() ? ` / ${activeResult.clusters.length}` : ''})
              </p>
              <div className="relative flex items-center">
                <Search className="w-3 h-3 text-[var(--fn-muted)] absolute left-2 pointer-events-none" />
                <input
                  type="text"
                  value={peopleSearch}
                  onChange={(e) => setPeopleSearch(e.target.value)}
                  placeholder="Filter people..."
                  aria-label="Filter people by name"
                  className="w-full pl-7 pr-6 py-1 min-h-[32px] bg-[var(--fn-bg)] border border-[var(--fn-border)] text-xs focus:outline-none focus:border-[var(--fn-accent)]"
                />
                {peopleSearch && (
                  <button
                    type="button"
                    onClick={() => setPeopleSearch('')}
                    aria-label="Clear filter"
                    className="absolute right-1.5 text-[var(--fn-muted)] cursor-pointer"
                  >
                    <X className="w-3 h-3" />
                  </button>
                )}
              </div>
              <div className="max-h-48 lg:max-h-[460px] overflow-y-auto space-y-1 pr-1">
                {filteredClusters.map((c) => {
                  const ct = getClusterCardThumb(c);
                  const selected = c.cluster_id === activeCluster.cluster_id;
                  const count = c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length;
                  return (
                    <button
                      key={c.cluster_id}
                      type="button"
                      onClick={() => openPersonCollection(c.cluster_id)}
                      className={`w-full min-h-[44px] flex items-center gap-2.5 p-2 text-left border fn-transition cursor-pointer ${
                        selected
                          ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                          : 'border-transparent hover:border-[var(--fn-border)] bg-transparent'
                      }`}
                    >
                      <div className="w-9 h-9 shrink-0 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden">
                        <ProgressiveThumb
                          src={ct.src}
                          blob={ct.blob}
                          name={ct.name}
                          mimeType={ct.mimeType}
                          knownError={ct.knownError}
                          fallbackLabel={c.name.slice(0, 2).toUpperCase()}
                          compact
                        />
                      </div>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium truncate">{c.name}</p>
                        <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                          {count} {count === 1 ? 'photo' : 'photos'}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Right Pane: Rename / Merge / ZIP + All Photos Grid (loaded progressively) */}
            <div className="flex-1 min-w-0 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[var(--fn-border)]">
                <div className="flex flex-wrap items-center gap-2">
                  {activeBestEntry && (
                    <button
                      type="button"
                      onClick={() => {
                        const idx = activePersonPaths.indexOf(activeBestEntry.photoPath);
                        openLightboxForIds(activePersonPaths, idx >= 0 ? idx : 0, activeCluster.name, {
                          clusterId: activeCluster.cluster_id,
                          showGroupBadge: true,
                        });
                      }}
                      title="Open best photo for this person"
                      className="w-12 h-12 shrink-0 border border-[var(--fn-accent)] bg-[var(--fn-surface)] overflow-hidden relative cursor-pointer"
                      aria-label={`Best face crop for ${activeCluster.name}`}
                    >
                      <ProgressiveThumb
                        src={bestFaceCropUrl ?? personThumbs[activeCluster.cluster_id] ?? null}
                        blob={
                          bestFaceCropUrl || personThumbs[activeCluster.cluster_id]
                            ? null
                            : getThumbProps(activeBestEntry.photoPath).blob
                        }
                        name={activeCluster.name}
                        eager
                        compact
                      />
                    </button>
                  )}
                  <input
                    type="text"
                    value={renameDraft}
                    onChange={(e) => onChangeRenameDraft(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && onRenameSelected()}
                    aria-label="Person name"
                    className="bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-sm font-medium min-w-[150px] flex-1 sm:flex-none min-h-[44px]"
                  />
                  <button
                    type="button"
                    onClick={onRenameSelected}
                    className="px-3.5 py-2 min-h-[44px] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Pencil className="w-3.5 h-3.5" /> Rename
                  </button>
                  {activeResult.clusters.length > 1 && (
                    <button
                      type="button"
                      onClick={() => setShowMergePicker((s) => !s)}
                      className={`px-3.5 py-2 min-h-[44px] border text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer ${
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
                  <div className="flex flex-wrap items-center gap-2 self-start">
                    <button
                      type="button"
                      onClick={() => onDownloadPersonZip(activeCluster.cluster_id)}
                      className="px-3.5 py-2 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" /> ZIP for {activeCluster.name}
                    </button>
                    {onSharePerson && (
                      <button
                        type="button"
                        onClick={() => onSharePerson(activeCluster.cluster_id)}
                        className="px-3.5 py-2 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                      >
                        <Share2 className="w-3.5 h-3.5" /> Share
                      </button>
                    )}
                  </div>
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
                        <div
                          key={c.cluster_id}
                          className="inline-flex items-stretch border border-[var(--fn-border)] bg-[var(--fn-card)]"
                        >
                          <button
                            type="button"
                            onClick={() => {
                              onMergeIntoSelected(c.cluster_id);
                              setShowMergePicker(false);
                            }}
                            className="px-3 py-2 min-h-[38px] hover:text-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                          >
                            {c.name} ({c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length})
                          </button>
                          {onCompareClusters && (
                            <button
                              type="button"
                              onClick={() => onCompareClusters(activeCluster.cluster_id, c.cluster_id)}
                              title={`Compare ${activeCluster.name} and ${c.name} side by side`}
                              aria-label={`Compare ${activeCluster.name} and ${c.name}`}
                              className="px-2 border-l border-[var(--fn-border)] hover:bg-[var(--fn-surface)] text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer inline-flex items-center"
                            >
                              <Columns2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                          {onMarkNotSamePerson && activeBrowserRun && (
                            <button
                              type="button"
                              onClick={() => {
                                onMarkNotSamePerson(activeCluster.cluster_id, c.cluster_id);
                              }}
                              title={`Remember ${activeCluster.name} and ${c.name} are not the same person`}
                              aria-label={`Not the same person as ${c.name}`}
                              className="px-2 border-l border-[var(--fn-border)] hover:bg-[var(--fn-surface)] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer inline-flex items-center"
                            >
                              <UserX className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      ))}
                  </div>
                </div>
              )}

              {activePersonPaths.length === 0 ? (
                <p className="text-xs text-[var(--fn-muted)] py-6 text-center">No photos in this group.</p>
              ) : (
                <>
                  <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 gap-2">
                    {activePersonPaths.slice(0, personPager.visibleCount).map((pid, idx) => {
                      const t = getThumbProps(pid);
                      const isGroup = groupPhotoIds.has(pid);
                      return (
                        <div
                          key={pid}
                          className="relative border border-[var(--fn-border)] bg-[var(--fn-surface)] min-w-0 flex flex-col"
                        >
                          <button
                            type="button"
                            onClick={() =>
                              openLightboxForIds(activePersonPaths, idx, activeCluster.name, {
                                clusterId: activeCluster.cluster_id,
                                showGroupBadge: true,
                              })
                            }
                            className="aspect-square w-full overflow-hidden relative cursor-pointer block"
                            aria-label={`Open ${t.name} full screen`}
                          >
                            <ProgressiveThumb
                              src={t.src}
                              blob={t.blob}
                              name={t.name}
                              mimeType={t.mimeType}
                              knownError={t.knownError}
                              eager={idx < 9}
                              compact
                            />
                            {isGroup && (
                              <span className="absolute bottom-1 left-1 bg-[var(--fn-ink)]/85 text-[var(--fn-bg)] text-[9px] px-1 uppercase tracking-wider">
                                Group
                              </span>
                            )}
                            {activeBestPhotoId === pid && activePersonPaths.length > 1 && (
                              <span className="absolute top-1 left-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[9px] font-medium px-1.5 py-0.5 uppercase tracking-wider">
                                Best photo
                              </span>
                            )}
                          </button>
                          {activeBrowserRun && activePersonPaths.length > 1 && (
                            <button
                              type="button"
                              onClick={() => onSplitPhoto(activeCluster.cluster_id, pid)}
                              title="Split this photo into a new person"
                              className="w-full py-1.5 min-h-[36px] text-[10px] border-t border-[var(--fn-border)] bg-[var(--fn-card)] hover:text-[var(--fn-accent)] inline-flex items-center justify-center gap-1 cursor-pointer"
                            >
                              <Scissors className="w-2.5 h-2.5" /> Split
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {personPager.hasMore && (
                    <div ref={personPager.sentinelRef} className="flex flex-wrap items-center justify-center gap-2 pt-2">
                      <button
                        type="button"
                        onClick={personPager.loadMore}
                        className="px-4 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium cursor-pointer"
                      >
                        Load more ({personPager.remaining} left)
                      </button>
                      <button
                        type="button"
                        onClick={personPager.loadAll}
                        className="px-3 py-2 min-h-[42px] text-xs text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                      >
                        Show all {activePersonPaths.length}
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </>
      )}

      {/* ---------------- GROUP PHOTOS DETAIL ---------------- */}
      {activeCollection.kind === 'group' && (
        <>
          {renderBackBar(
            'Group photos',
            `${groupPhotoList.length} ${groupPhotoList.length === 1 ? 'photo' : 'photos'} with 2+ people · tap any photo for full screen`
          )}
          {groupPhotoList.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)] py-8 text-center">No group photos found in this sort.</p>
          ) : (
            <>
              <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
                {groupPhotoList.slice(0, groupPager.visibleCount).map((pid, idx) => {
                  const t = getThumbProps(pid);
                  const names = photoPeopleNames.get(pid) ?? [];
                  return (
                    <button
                      key={pid}
                      type="button"
                      onClick={() =>
                        openLightboxForIds(groupPhotoList, idx, 'Group photos', { showGroupBadge: true })
                      }
                      className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] overflow-hidden cursor-pointer flex flex-col"
                    >
                      <div className="aspect-square w-full bg-[var(--fn-surface)] relative">
                        <ProgressiveThumb
                          src={t.src}
                          blob={t.blob}
                          name={t.name}
                          mimeType={t.mimeType}
                          knownError={t.knownError}
                          eager={idx < 12}
                          compact
                        />
                        <span className="absolute bottom-1 left-1 bg-[var(--fn-ink)]/85 text-[var(--fn-bg)] text-[9px] px-1 tabular-nums">
                          {names.length} people
                        </span>
                      </div>
                      <p className="p-1.5 text-[10px] text-[var(--fn-muted)] truncate">
                        {names.join(', ') || t.name}
                      </p>
                    </button>
                  );
                })}
              </div>
              {groupPager.hasMore && (
                <div ref={groupPager.sentinelRef} className="flex justify-center pt-2">
                  <button
                    type="button"
                    onClick={groupPager.loadMore}
                    className="px-4 py-2 min-h-[42px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                  >
                    Load more ({groupPager.remaining} left)
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}

      {/* ---------------- REVIEW DETAIL ---------------- */}
      {activeCollection.kind === 'review' && (
        <>
          {renderBackBar(
            'Review',
            `${reviewPhotoIds.length} ${reviewPhotoIds.length === 1 ? 'photo' : 'photos'} · blurry, tiny, or uncertain faces`
          )}
          {reviewFaces.length === 0 && reviewPhotoIds.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)] py-8 text-center">
              No blurry or unclear faces left to review.
            </p>
          ) : reviewFaces.length > 0 ? (
            <>
              {activeBrowserRun && onBulkAssignReviewFaces && (
                <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium tabular-nums">
                      {selectedReviewFaceIds.size > 0
                        ? `${selectedReviewFaceIds.size} selected`
                        : 'Select faces to assign together'}
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedReviewFaceIds(new Set(reviewFaces.map((f) => f.face_id)))
                      }
                      className="text-[var(--fn-accent)] hover:underline cursor-pointer"
                    >
                      Select all ({reviewFaces.length})
                    </button>
                    {selectedReviewFaceIds.size > 0 && (
                      <button
                        type="button"
                        onClick={() => setSelectedReviewFaceIds(new Set())}
                        className="text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                  {selectedReviewFaceIds.size > 0 && (
                    <div className="flex flex-wrap items-center gap-2">
                      <select
                        value={bulkReviewTarget}
                        onChange={(e) => setBulkReviewTarget(e.target.value)}
                        aria-label="Target person for selected Review faces"
                        className="bg-[var(--fn-card)] border border-[var(--fn-border)] px-2 py-1.5 min-h-[34px] text-xs"
                      >
                        <option value="">Choose person...</option>
                        {activeResult.clusters.map((c) => (
                          <option key={c.cluster_id} value={c.cluster_id}>
                            {c.name} ({c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={!bulkReviewTarget}
                        onClick={() => {
                          if (!bulkReviewTarget) return;
                          onBulkAssignReviewFaces(Array.from(selectedReviewFaceIds), bulkReviewTarget);
                          setSelectedReviewFaceIds(new Set());
                        }}
                        className="px-3 py-1.5 min-h-[34px] bg-[var(--fn-accent)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
                      >
                        Assign ({selectedReviewFaceIds.size})
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          onBulkAssignReviewFaces(Array.from(selectedReviewFaceIds), '__new__');
                          setSelectedReviewFaceIds(new Set());
                        }}
                        className="px-3 py-1.5 min-h-[34px] bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                      >
                        New person
                      </button>
                    </div>
                  )}
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {reviewFaces.slice(0, reviewPager.visibleCount).map((face) => {
                  const t = getThumbProps(face.photo_path);
                  const photoIdx = reviewPhotoIds.indexOf(face.photo_path);
                  const isSelected = selectedReviewFaceIds.has(face.face_id);
                  const topSuggestions = getReviewTopSuggestions(
                    face,
                    activeResult.clusters,
                    activeResult.all_faces ?? [],
                    3,
                    constraints
                  );
                  return (
                    <div
                      key={face.face_id}
                      className={`border p-2.5 text-xs space-y-2.5 fn-transition ${
                        isSelected
                          ? 'border-[var(--fn-accent)] bg-[var(--fn-card)]'
                          : 'border-[var(--fn-border)] bg-[var(--fn-surface)]'
                      }`}
                    >
                      <div className="flex items-start gap-2.5">
                        {activeBrowserRun && onBulkAssignReviewFaces && (
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => toggleReviewFaceSelect(face.face_id)}
                            aria-label={`Select ${t.name}`}
                            className="mt-1 accent-[var(--fn-accent)] shrink-0 cursor-pointer"
                          />
                        )}
                        <button
                          type="button"
                          onClick={() =>
                            openLightboxForIds(
                              reviewPhotoIds,
                              photoIdx >= 0 ? photoIdx : 0,
                              'Review'
                            )
                          }
                          className="w-16 h-16 shrink-0 border border-[var(--fn-border)] bg-[var(--fn-card)] overflow-hidden cursor-pointer"
                          aria-label={`Open ${t.name} full screen`}
                        >
                          <ProgressiveThumb
                            src={t.src}
                            blob={t.blob}
                            name={t.name}
                            mimeType={t.mimeType}
                            knownError={t.knownError}
                            compact
                          />
                        </button>
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <p className="font-medium truncate">{t.name}</p>
                          <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                            Sharpness {face.blur_score.toFixed(0)} · Size {Math.round(face.face_size_px)}px · Conf {(face.det_score * 100).toFixed(0)}%
                          </p>
                          <p className="text-[11px] text-[var(--fn-accent)]">{getReviewReasonText(face)}</p>
                        </div>
                      </div>
                      {activeBrowserRun && (
                        <div className="space-y-1.5">
                          {topSuggestions.length > 0 && (
                            <p className="text-[10px] uppercase tracking-[0.1em] text-[var(--fn-muted)]">
                              Top suggestions (one-tap assign)
                            </p>
                          )}
                          <div className="flex flex-wrap gap-1.5">
                            {topSuggestions.map((s) => (
                              <button
                                key={s.clusterId}
                                type="button"
                                onClick={() => onAssignReviewFace(face.face_id, s.clusterId)}
                                className="px-2.5 py-1.5 min-h-[34px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-card)] text-[11px] font-medium cursor-pointer tabular-nums"
                              >
                                {s.clusterName} ({Math.round(Math.max(0, s.similarity) * 100)}%)
                              </button>
                            ))}
                            <button
                              type="button"
                              onClick={() => onAssignReviewFace(face.face_id, '__new__')}
                              className="px-2.5 py-1.5 min-h-[34px] bg-[var(--fn-ink)] text-[var(--fn-bg)] text-[11px] cursor-pointer"
                            >
                              New person
                            </button>
                          </div>
                          {activeResult.clusters.length > topSuggestions.length && (
                            <select
                              defaultValue=""
                              aria-label={`Assign ${t.name} to another person`}
                              onChange={(e) => {
                                const val = e.target.value;
                                if (val) onAssignReviewFace(face.face_id, val);
                                e.target.value = '';
                              }}
                              className="w-full bg-[var(--fn-card)] border border-[var(--fn-border)] px-2 py-1 min-h-[32px] text-[11px] text-[var(--fn-muted)]"
                            >
                              <option value="">Or assign to another person...</option>
                              {activeResult.clusters.map((c) => (
                                <option key={c.cluster_id} value={c.cluster_id}>
                                  {c.name} ({c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length})
                                </option>
                              ))}
                            </select>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
              {reviewPager.hasMore && (
                <div ref={reviewPager.sentinelRef} className="flex justify-center pt-2">
                  <button
                    type="button"
                    onClick={reviewPager.loadMore}
                    className="px-4 py-2 min-h-[42px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                  >
                    Load more ({reviewPager.remaining} left)
                  </button>
                </div>
              )}
            </>
          ) : (
            <>
              <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
                {reviewPhotoIds.slice(0, reviewPager.visibleCount).map((pid, idx) => {
                  const t = getThumbProps(pid);
                  return (
                    <button
                      key={pid}
                      type="button"
                      onClick={() => openLightboxForIds(reviewPhotoIds, idx, 'Review')}
                      className="aspect-square w-full border border-[var(--fn-border)] bg-[var(--fn-surface)] overflow-hidden cursor-pointer"
                    >
                      <ProgressiveThumb
                        src={t.src}
                        blob={t.blob}
                        name={t.name}
                        mimeType={t.mimeType}
                        knownError={t.knownError}
                        eager={idx < 12}
                        compact
                      />
                    </button>
                  );
                })}
              </div>
              {reviewPager.hasMore && (
                <div ref={reviewPager.sentinelRef} className="flex justify-center pt-2">
                  <button
                    type="button"
                    onClick={reviewPager.loadMore}
                    className="px-4 py-2 min-h-[42px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                  >
                    Load more ({reviewPager.remaining} left)
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}

      {/* ---------------- OTHERS DETAIL ---------------- */}
      {activeCollection.kind === 'others' && (
        <>
          {renderBackBar(
            'Others',
            `${othersPhotoIds.length} ${othersPhotoIds.length === 1 ? 'photo' : 'photos'} · ${othersFaces.length} one-off background face(s)`
          )}
          <p className="text-xs text-[var(--fn-muted)]">
            Clear one-off faces seen in the background or only once. Tap any photo to inspect, or assign a face to a person or a new group.
          </p>
          {othersFaces.length === 0 && othersPhotoIds.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)] py-8 text-center">No one-off background faces in Others.</p>
          ) : (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {othersFaces.slice(0, othersPager.visibleCount).map((face) => {
                  const t = getThumbProps(face.photo_path);
                  const photoIdx = othersPhotoIds.indexOf(face.photo_path);
                  const topSuggestions = activeBrowserRun
                    ? getReviewTopSuggestions(
                        face,
                        activeResult.clusters,
                        activeResult.all_faces ?? [],
                        2,
                        constraints
                      )
                    : [];
                  return (
                    <div
                      key={face.face_id}
                      className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-2.5 text-xs"
                    >
                      <div className="flex items-start gap-2.5">
                        <button
                          type="button"
                          onClick={() =>
                            openLightboxForIds(
                              othersPhotoIds,
                              photoIdx >= 0 ? photoIdx : 0,
                              'Others'
                            )
                          }
                          className="w-16 h-16 shrink-0 border border-[var(--fn-border)] bg-[var(--fn-card)] overflow-hidden cursor-pointer"
                          aria-label={`Open ${t.name} full screen`}
                        >
                          <ProgressiveThumb
                            src={t.src}
                            blob={t.blob}
                            name={t.name}
                            mimeType={t.mimeType}
                            knownError={t.knownError}
                            compact
                          />
                        </button>
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <p className="font-medium truncate">{t.name}</p>
                          <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                            Sharpness {face.blur_score.toFixed(0)} · Size {Math.round(face.face_size_px)}px · Conf {(face.det_score * 100).toFixed(0)}%
                          </p>
                          <p className="text-[11px] text-[var(--fn-muted)]">One-off background face</p>
                        </div>
                      </div>
                      {activeBrowserRun && (
                        <div className="flex flex-wrap gap-1.5">
                          {topSuggestions.map((s) => (
                            <button
                              key={s.clusterId}
                              type="button"
                              onClick={() => onAssignReviewFace(face.face_id, s.clusterId)}
                              className="px-2.5 py-1.5 min-h-[34px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-card)] text-[11px] font-medium cursor-pointer tabular-nums"
                            >
                              {s.clusterName} ({Math.round(Math.max(0, s.similarity) * 100)}%)
                            </button>
                          ))}
                          <button
                            type="button"
                            onClick={() => onAssignReviewFace(face.face_id, '__new__')}
                            className="px-2.5 py-1.5 min-h-[34px] bg-[var(--fn-ink)] text-[var(--fn-bg)] text-[11px] cursor-pointer"
                          >
                            New person
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
              {othersPager.hasMore && (
                <div ref={othersPager.sentinelRef} className="flex justify-center pt-2">
                  <button
                    type="button"
                    onClick={othersPager.loadMore}
                    className="px-4 py-2 min-h-[42px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                  >
                    Load more ({othersPager.remaining} left)
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}

      {/* ---------------- NO FACE DETAIL ---------------- */}
      {activeCollection.kind === 'no-face' && (
        <>
          {renderBackBar(
            'No Face',
            `${noFaceIds.length} ${noFaceIds.length === 1 ? 'photo' : 'photos'} · tap any photo for full screen`
          )}
          {noFaceIds.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)] py-8 text-center">No photos without faces in this sort.</p>
          ) : (
            <>
              <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
                {noFaceIds.slice(0, noFacePager.visibleCount).map((pid, idx) => {
                  const t = getThumbProps(pid);
                  return (
                    <button
                      key={pid}
                      type="button"
                      onClick={() => openLightboxForIds(noFaceIds, idx, 'No Face')}
                      className="text-left border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] overflow-hidden cursor-pointer flex flex-col"
                    >
                      <div className="aspect-square w-full bg-[var(--fn-surface)]">
                        <ProgressiveThumb
                          src={t.src}
                          blob={t.blob}
                          name={t.name}
                          mimeType={t.mimeType}
                          knownError={t.knownError}
                          eager={idx < 12}
                          compact
                        />
                      </div>
                      <p className="p-1 text-[10px] text-[var(--fn-muted)] truncate">{t.name}</p>
                    </button>
                  );
                })}
              </div>
              {noFacePager.hasMore && (
                <div ref={noFacePager.sentinelRef} className="flex justify-center pt-2">
                  <button
                    type="button"
                    onClick={noFacePager.loadMore}
                    className="px-4 py-2 min-h-[42px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                  >
                    Load more ({noFacePager.remaining} left)
                  </button>
                </div>
              )}
            </>
          )}
        </>
      )}

      {/* ---------------- FULLSCREEN LIGHTBOX ---------------- */}
      {lightboxState && (
        <PhotoLightbox
          items={lightboxState.items}
          initialIndex={lightboxState.index}
          collectionTitle={lightboxState.title}
          onClose={() => setLightboxState(null)}
          onSplitItem={
            activeBrowserRun && lightboxState.clusterId && lightboxState.items.length > 1
              ? (item) => {
                  onSplitPhoto(lightboxState.clusterId!, item.id);
                  setLightboxState(null);
                }
              : undefined
          }
        />
      )}
    </div>
  );
}
