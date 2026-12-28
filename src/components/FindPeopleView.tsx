import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  AlertTriangle,
  Check,
  ClipboardPaste,
  Download,
  Eye,
  EyeOff,
  Film,
  FileText,
  FolderOpen,
  Images,
  Loader2,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Trash2,
  Undo2,
  Upload,
  UserPlus,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { sanitizeFolderName } from '../engine/facenestEngine';
import {
  analyzeBlobWithSlot,
  ensureFindPeopleWorkerPool,
  type SpeedProfile,
} from '../utils/browserFaceClient';
import {
  createZipBlob,
  formatBytes,
  isImageFile,
  isPdfFile,
  isVideoFile,
  sanitizeFilename,
  streamBrowserVideoFrames,
  triggerBlobDownload,
} from '../utils/browserMedia';
import {
  applyDecisionToMatches,
  applyPersonFeedback,
  assessFaceQuality,
  buildAllDetectedFaceGroups,
  buildFaceGroupSuggestions,
  buildFindMatchId,
  buildFindPeopleCsv,
  categorizeFindResults,
  checkPersonReferenceConsistency,
  computeFindMatchCounts,
  computeRecheckPlan,
  computeVideoTimeRanges,
  DEFAULT_FIND_CONFIDENT_THRESHOLD,
  DEFAULT_FIND_POSSIBLE_THRESHOLD,
  formatTimecode,
  rematchAllSources,
  sortMatchesRanked,
  type AllDetectedFaceGroup,
  type FaceGroupSuggestion,
  type FindDetectedFace,
  type FindMatchEntry,
  type FindPerson,
  type FindPersonRef,
  type FindRecheckPlan,
  type FindSearchSourceItem,
} from '../utils/findPeopleEngine';
import { loadKnownPeople } from '../utils/knownPeople';
import {
  buildUnsupportedPasteNote,
  extractDroppedFiles,
  extractFilesFromClipboardEvent,
  readFilesFromClipboardButton,
} from '../utils/clipboardUpload';
import {
  clearSavedFindPeople,
  loadSavedFindPeople,
  saveFindPeople,
} from '../utils/findPeopleStorage';
import { renderPdfToPages } from '../utils/pdfRender';
import { makeFaceCropDataUrl, normalizeBbox } from '../utils/previewUtils';
import {
  getDraftRecord,
  listMediaHistoryEntries,
  makePreviewThumbnailBlob,
  makeThumbnailDataUrl,
  saveDraftRecord,
  saveMediaHistoryEntry,
  type FindPeopleDraftRecord,
  type MediaHistoryRecord,
} from '../utils/facenestDb';
import { expandZipFiles, formatZipExpandSummary } from '../utils/zipWorkerClient';
import {
  recordBulkUserLearningFeedback,
  recordUserLearningFeedback,
  restoreLearningState,
  snapshotLearningState,
} from '../utils/learnerWorkerClient';
import type { LocalLearningState, RejectReason } from '../utils/localLearner';
import { ProgressPanel } from './ProgressPanel';

interface FindPeopleViewProps {
  reopenEntry?: MediaHistoryRecord | null;
  onReopenConsumed?: () => void;
  onSavedToHistory?: () => void;
}

interface QueuedSearchFile {
  id: string;
  file: File;
  relPath: string;
  kind: 'image' | 'pdf' | 'video';
}

interface PendingRefFaceChoice {
  face: FindDetectedFace;
  selected: boolean;
  name: string;
  cropDataUrl?: string;
  warnings: string[];
}

interface PendingRefPicker {
  personId: string;
  personName: string;
  isNewPerson?: boolean;
  file: File;
  previewUrl: string;
  faces: PendingRefFaceChoice[];
}

interface LiveFaceBox {
  bboxNorm: [number, number, number, number];
  label?: string;
  variant: 'confident' | 'possible' | 'neutral';
}

interface LiveScanPreviewState {
  sourceKind: 'image' | 'pdf-page' | 'video-frame';
  fileName: string;
  label: string;
  url: string;
  faceBoxes: LiveFaceBox[];
  facesCount: number;
}

interface BulkFeedbackUndoState {
  label: string;
  prevMatches: FindMatchEntry[];
  prevOverrides: Map<string, 'confirmed' | 'rejected'>;
  prevPeople: FindPerson[];
  prevLearningState: LocalLearningState;
  prevLastHistoryEntry: MediaHistoryRecord | null;
  prevReopenedHistory: MediaHistoryRecord | null;
  prevStrictnessAtFreeze: number;
}

interface ScannedSourceRecord {
  sourceItem: FindSearchSourceItem;
  faces: FindDetectedFace[];
}

function FaceBoxOverlay({
  bboxNorm,
  label,
  variant = 'confident',
  selected = false,
  compact = false,
  onClick,
}: {
  bboxNorm: [number, number, number, number];
  label?: string;
  variant?: 'confident' | 'possible' | 'neutral';
  selected?: boolean;
  compact?: boolean;
  onClick?: () => void;
}) {
  const [x1, y1, x2, y2] = bboxNorm;
  const left = Math.max(0, Math.min(100, x1 * 100));
  const top = Math.max(0, Math.min(100, y1 * 100));
  const width = Math.max(2, Math.min(100 - left, (x2 - x1) * 100));
  const height = Math.max(2, Math.min(100 - top, (y2 - y1) * 100));
  const boxClass =
    variant === 'neutral'
      ? 'border border-white/75 border-dashed shadow-[0_0_0_1px_rgba(0,0,0,0.4)]'
      : variant === 'possible'
        ? `${selected ? 'border-[3px] ring-2 ring-white/90' : 'border-2'} border-amber-400 shadow-[0_0_0_1px_rgba(0,0,0,0.45)]`
        : `${selected ? 'border-[3px] ring-2 ring-white/90' : 'border-2'} border-[var(--fn-accent)] shadow-[0_0_0_1px_rgba(0,0,0,0.45)]`;
  const badgeClass =
    variant === 'possible'
      ? 'bg-amber-400 text-black'
      : 'bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]';
  const placeInside = top < 11;
  const sharedStyle = {
    left: `${left}%`,
    top: `${top}%`,
    width: `${width}%`,
    height: `${height}%`,
  };
  const badge = label ? (
    <span
      className={`absolute ${placeInside ? 'top-0' : '-top-5'} left-0 ${badgeClass} ${
        compact ? 'text-[9px] px-1 py-0.5' : 'text-[10px] px-1.5 py-0.5'
      } font-medium whitespace-nowrap leading-none tabular-nums max-w-[140px] truncate`}
    >
      {label}
    </span>
  ) : null;

  if (onClick) {
    return (
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          onClick();
        }}
        title={label ? `${label} — tap for actions` : 'Tap face'}
        className={`absolute cursor-pointer bg-transparent hover:bg-white/10 fn-transition ${boxClass}`}
        style={sharedStyle}
      >
        {badge}
      </button>
    );
  }
  return (
    <div className={`absolute pointer-events-none ${boxClass}`} style={sharedStyle}>
      {badge}
    </div>
  );
}

function normalizeDetectedFaces(
  rawFaces: Array<{
    bbox?: number[];
    bbox_norm?: [number, number, number, number];
    landmarks_5?: number[][];
    det_score: number;
    blur_score: number;
    face_size_px: number;
    embedding: number[];
  }>,
  imgWidth: number,
  imgHeight: number
): FindDetectedFace[] {
  return rawFaces.map((f, idx) => {
    const norm =
      f.bbox_norm && f.bbox_norm.length === 4
        ? f.bbox_norm
        : normalizeBbox(f.bbox, imgWidth || 1, imgHeight || 1) ?? [0, 0, 0, 0];
    return {
      faceIndex: idx,
      bboxNorm: norm,
      detScore: f.det_score,
      blurScore: f.blur_score,
      faceSizePx: f.face_size_px,
      landmarks_5: f.landmarks_5,
      embedding: f.embedding,
    };
  });
}

export function FindPeopleView({
  reopenEntry = null,
  onReopenConsumed,
  onSavedToHistory,
}: FindPeopleViewProps = {}) {
  const [people, setPeople] = useState<FindPerson[]>(() => loadSavedFindPeople());
  const [newPersonName, setNewPersonName] = useState('');
  const [pendingRefQueue, setPendingRefQueue] = useState<PendingRefPicker[]>([]);
  const [addingRefFor, setAddingRefFor] = useState<string | null>(null);

  const [queuedFiles, setQueuedFiles] = useState<QueuedSearchFile[]>([]);
  const [crowdTilesEnabled, setCrowdTilesEnabled] = useState(true);
  const [videoFps, setVideoFps] = useState<number>(2);
  const [speedProfile, setSpeedProfile] = useState<SpeedProfile>('fast');
  const [confidentThreshold, setConfidentThreshold] = useState<number>(
    DEFAULT_FIND_CONFIDENT_THRESHOLD
  );
  const [includePossibleInExport, setIncludePossibleInExport] = useState(false);

  const [isScanning, setIsScanning] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [scanProgress, setScanProgress] = useState<{
    label: string;
    message: string;
    done: number;
    total: number;
    elapsedSeconds: number;
    workerCount: number;
    totalThreads: number;
    crossOriginIsolated: boolean;
  } | null>(null);
  const [liveScanPreview, setLiveScanPreview] = useState<LiveScanPreviewState | null>(null);
  const liveScanUrlRef = useRef<string | null>(null);
  const liveScanBlobRef = useRef<{ blob: Blob; fileName: string } | null>(null);
  const livePreviewAtRef = useRef<number>(0);
  const liveFlushAtRef = useRef<number>(0);
  const cancelScanRef = useRef(false);
  const pauseScanRef = useRef(false);
  const userStartedScanRef = useRef(false);

  const [scannedSources, setScannedSources] = useState<ScannedSourceRecord[]>([]);
  const [frozenMatches, setFrozenMatches] = useState<FindMatchEntry[]>([]);
  const [strictnessAtFreeze, setStrictnessAtFreeze] = useState<number>(
    DEFAULT_FIND_CONFIDENT_THRESHOLD
  );
  const [recheckPlan, setRecheckPlan] = useState<FindRecheckPlan | null>(null);
  const [lastHistoryEntry, setLastHistoryEntry] = useState<MediaHistoryRecord | null>(null);
  const [reopenedHistory, setReopenedHistory] = useState<MediaHistoryRecord | null>(null);
  const [matchOverrides, setMatchOverrides] = useState<Map<string, 'confirmed' | 'rejected'>>(
    () => new Map()
  );
  const [lastBulkFeedbackUndo, setLastBulkFeedbackUndo] = useState<BulkFeedbackUndoState | null>(null);
  const [isApplyingAction, setIsApplyingAction] = useState(false);
  const isApplyingActionRef = useRef(false);
  const [visibleLimitByBucket, setVisibleLimitByBucket] = useState<Record<string, number>>({});
  const [pendingRejectReason, setPendingRejectReason] = useState<FindMatchEntry | null>(null);
  const [sourcePreviewUrls, setSourcePreviewUrls] = useState<Map<string, string>>(
    () => new Map()
  );
  const [fallbackPreviewUrls, setFallbackPreviewUrls] = useState<Map<string, string>>(
    () => new Map()
  );
  const [failedPreviewIds, setFailedPreviewIds] = useState<Set<string>>(() => new Set());
  const previewRecoveryInFlightRef = useRef<Set<string>>(new Set());
  const fallbackPreviewUrlsRef = useRef<Map<string, string>>(new Map());
  const sourceBlobsRef = useRef<Map<string, Blob>>(new Map());
  const videoFilesRef = useRef<Map<string, File>>(new Map());
  const previewUrlsToRevokeRef = useRef<string[]>([]);

  const [activeResultFilter, setActiveResultFilter] = useState<
    'all' | 'pending' | 'confident' | 'possible' | 'confirmed' | 'rejected' | 'not-found'
  >('all');
  const [resultLayout, setResultLayout] = useState<'ranked' | 'grouped'>('ranked');
  const [pickingGroupId, setPickingGroupId] = useState<string | null>(null);
  const [pickedGroupMatchIds, setPickedGroupMatchIds] = useState<Set<string>>(() => new Set());
  const [dismissedGroupIds, setDismissedGroupIds] = useState<Set<string>>(() => new Set());
  const [pickingAllGroupId, setPickingAllGroupId] = useState<string | null>(null);
  const [pickedAllGroupKeys, setPickedAllGroupKeys] = useState<Set<string>>(() => new Set());
  const [dismissedAllGroupIds, setDismissedAllGroupIds] = useState<Set<string>>(() => new Set());
  const [lastEngineSummary, setLastEngineSummary] = useState<{
    speedProfile: SpeedProfile;
    crowdMode: boolean;
    retryCloseup: boolean;
    provider: 'WebGPU' | 'WASM';
    fallbackReason: string | null;
    workers: number;
    threads: number;
    elapsedSeconds: number;
    failedFiles: number;
  } | null>(null);
  const knownPeopleList = useMemo(() => loadKnownPeople(), [people.length]);
  const [videoScanSummaries, setVideoScanSummaries] = useState<
    Array<{
      fileName: string;
      fps: number;
      durationSeconds: number;
      expectedFrames: number;
      scannedFrames: number;
      facesFound: number;
    }>
  >([]);
  const [showSquares, setShowSquares] = useState(true);
  const [lightboxMatch, setLightboxMatch] = useState<FindMatchEntry | null>(null);
  const [selectedSquareId, setSelectedSquareId] = useState<string | null>(null);
  const [zoomedFaceId, setZoomedFaceId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [isEditingSquareName, setIsEditingSquareName] = useState(false);
  const [videoPlayerState, setVideoPlayerState] = useState<{
    url: string;
    fileName: string;
    startSeconds: number;
    personName: string;
  } | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const [isExporting, setIsExporting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const newRefInputRef = useRef<HTMLInputElement | null>(null);
  const addMoreRefInputRef = useRef<HTMLInputElement | null>(null);
  const addMoreTargetIdRef = useRef<string | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const pdfsInputRef = useRef<HTMLInputElement | null>(null);
  const videosInputRef = useRef<HTMLInputElement | null>(null);
  const zipInputRef = useRef<HTMLInputElement | null>(null);

  const draftRestoredRef = useRef(false);

  useEffect(() => {
    saveFindPeople(people);
  }, [people]);

  // Restore saved Find My People draft after reload (settings, scanned metadata, overrides).
  useEffect(() => {
    if (draftRestoredRef.current) return;
    draftRestoredRef.current = true;
    void getDraftRecord<FindPeopleDraftRecord>('find_draft')
      .then((draft) => {
        if (!draft) return;
        setCrowdTilesEnabled(Boolean(draft.crowdTilesEnabled));
        if (Number.isFinite(draft.videoFps) && draft.videoFps > 0) setVideoFps(draft.videoFps);
        if (draft.speedProfile === 'fast' || draft.speedProfile === 'responsive') {
          setSpeedProfile(draft.speedProfile);
        }
        if (Number.isFinite(draft.confidentThreshold)) {
          setConfidentThreshold(draft.confidentThreshold);
        }
        setIncludePossibleInExport(Boolean(draft.includePossibleInExport));
        if (draft.people.length > 0 && people.length === 0) {
          setPeople(
            draft.people.map((p) => ({
              id: p.id,
              name: p.name,
              createdAt: draft.updatedAt,
              confirmedEmbeddings: [],
              rejectedEmbeddings: [],
              references: p.embeddings.map((emb, idx) => ({
                id: `${p.id}_r${idx}`,
                fileName: `Saved ref ${idx + 1}`,
                cropDataUrl: idx === 0 ? p.previewDataUrl : undefined,
                embedding: emb,
                bboxNorm: [0, 0, 1, 1],
                blurScore: 100,
                faceSizePx: 112,
                detScore: 0.99,
                isBlurry: false,
                isSmall: false,
                isSide: false,
                warnings: [],
              })),
            }))
          );
        }
        if (draft.scannedSources.length > 0) {
          const restoredSources: ScannedSourceRecord[] = draft.scannedSources.map((s) => ({
            sourceItem: {
              id: s.id,
              sourceKind:
                s.kind === 'pdf'
                  ? 'pdf-page'
                  : s.kind === 'video'
                    ? 'video-frame'
                    : 'image',
              fileName: s.fileName,
              relPath: s.label || s.fileName,
              pageNumber: s.pageNumber,
              timestampSeconds: s.timestampSeconds,
            },
            faces: s.faces.map((f, idx) => ({
              faceIndex: idx,
              bboxNorm: f.bboxNorm,
              detScore: f.detScore,
              blurScore: f.blurScore,
              faceSizePx: f.faceSizePx,
              embedding: f.embedding,
            })),
          }));
          setScannedSources(restoredSources);

          const restoredOverrides = new Map<string, 'confirmed' | 'rejected'>(
            draft.matchOverrides
              .filter(([, v]) => v.status === 'confirmed' || v.status === 'rejected')
              .map(([k, v]) => [k, v.status as 'confirmed' | 'rejected'])
          );
          if (restoredOverrides.size > 0) {
            setMatchOverrides(restoredOverrides);
          }
          const freezeThresh = Number.isFinite(draft.strictnessAtFreeze)
            ? (draft.strictnessAtFreeze as number)
            : Number.isFinite(draft.confidentThreshold)
              ? draft.confidentThreshold
              : DEFAULT_FIND_CONFIDENT_THRESHOLD;
          setStrictnessAtFreeze(freezeThresh);

          if (draft.frozenMatches && draft.frozenMatches.length > 0) {
            const sourceById = new Map(restoredSources.map((r) => [r.sourceItem.id, r]));
            const hydrated: FindMatchEntry[] = [];
            for (const fm of draft.frozenMatches) {
              const src = sourceById.get(fm.sourceId);
              const face = src?.faces[fm.faceIndex];
              const status = restoredOverrides.get(fm.id) ?? fm.status;
              hydrated.push({
                id: fm.id,
                personId: fm.personId,
                sourceItem: src?.sourceItem ?? {
                  id: fm.sourceId,
                  sourceKind: 'image',
                  fileName: fm.sourceId,
                  relPath: fm.sourceId,
                },
                faceIndex: fm.faceIndex,
                faceCountInSource: fm.faceCountInSource,
                bboxNorm: fm.bboxNorm,
                score: fm.score,
                rawScore: fm.rawScore,
                status,
                autoStatus: fm.autoStatus,
                reasonTags: fm.reasonTags,
                blurScore: fm.blurScore,
                faceSizePx: fm.faceSizePx,
                embedding: face?.embedding ?? [],
              });
            }
            setFrozenMatches(hydrated);
          } else {
            const restoredPeople =
              draft.people.length > 0 && people.length === 0
                ? draft.people.map((p) => ({
                    id: p.id,
                    name: p.name,
                    createdAt: draft.updatedAt,
                    confirmedEmbeddings: [],
                    rejectedEmbeddings: [],
                    references: p.embeddings.map((emb, idx) => ({
                      id: `${p.id}_r${idx}`,
                      fileName: `Saved ref ${idx + 1}`,
                      cropDataUrl: idx === 0 ? p.previewDataUrl : undefined,
                      embedding: emb,
                      bboxNorm: [0, 0, 1, 1] as [number, number, number, number],
                      blurScore: 100,
                      faceSizePx: 112,
                      detScore: 0.99,
                      isBlurry: false,
                      isSmall: false,
                      isSide: false,
                      warnings: [],
                    })),
                  }))
                : people;
            if (restoredPeople.length > 0) {
              const possibleThresh = Math.max(
                0.28,
                Math.min(DEFAULT_FIND_POSSIBLE_THRESHOLD, freezeThresh - 0.14)
              );
              setFrozenMatches(
                rematchAllSources(restoredSources, restoredPeople, {
                  confidentThreshold: freezeThresh,
                  possibleThreshold: possibleThresh,
                  overrides: restoredOverrides,
                })
              );
            }
          }
          setNotice(
            `Restored ${draft.scannedSources.length} scanned item(s) and frozen decisions from your last Find People session.`
          );
          // Reconnect saved History thumbnails so restored match cards show previews after reload.
          void listMediaHistoryEntries()
            .then((entries) => {
              if (userStartedScanRef.current) return;
              const matchWithPreviews = entries.find(
                (entry) =>
                  entry.kind === 'find-people' &&
                  entry.findPayload?.matches?.some((m) => Boolean(m.previewDataUrl || m.thumbDataUrl))
              );
              if (matchWithPreviews) {
                setLastHistoryEntry((prev) => prev ?? matchWithPreviews);
              }
            })
            .catch(() => {});
        }
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Reopen a Find My People entry selected from History with its saved previews and decisions.
  useEffect(() => {
    if (!reopenEntry || reopenEntry.kind !== 'find-people' || !reopenEntry.findPayload) return;
    const fp = reopenEntry.findPayload;
    setConfidentThreshold(fp.confidentThreshold);
    setReopenedHistory(reopenEntry);
    setNotice(
      `Opened "${reopenEntry.title}" from History — ${fp.people.length} people, ${fp.matchedCount} sure & ${fp.possibleCount} maybe matches across ${fp.totalSources} item(s).`
    );
    onReopenConsumed?.();
  }, [reopenEntry, onReopenConsumed]);

  const buildFindDraftRecord = (
    overrideMatches: FindMatchEntry[] = frozenMatches,
    overrideDecisions: Map<string, 'confirmed' | 'rejected'> = matchOverrides,
    overrideFreezeThresh: number = strictnessAtFreeze
  ): FindPeopleDraftRecord => ({
    id: 'find_draft',
    updatedAt: Date.now(),
    crowdTilesEnabled,
    videoFps,
    speedProfile,
    confidentThreshold,
    includePossibleInExport,
    people: people.map((p) => ({
      id: p.id,
      name: p.name,
      referenceCount: p.references.length,
      faceCount: p.references.length,
      previewDataUrl: p.references[0]?.cropDataUrl,
      embeddings: p.references.slice(0, 12).map((r) => r.embedding),
    })),
    queuedFileMetas: queuedFiles.slice(0, 500).map((f) => ({
      id: f.id,
      name: f.file.name,
      kind: f.kind,
      sizeBytes: f.file.size,
    })),
    scannedSources: scannedSources.slice(0, 800).map((s) => ({
      id: s.sourceItem.id,
      fileKey: s.sourceItem.relPath || s.sourceItem.fileName,
      fileName: s.sourceItem.fileName,
      kind:
        s.sourceItem.sourceKind === 'pdf-page'
          ? 'pdf'
          : s.sourceItem.sourceKind === 'video-frame'
            ? 'video'
            : 'image',
      pageNumber: s.sourceItem.pageNumber,
      timestampSeconds: s.sourceItem.timestampSeconds,
      label: s.sourceItem.relPath || s.sourceItem.fileName,
      width: 0,
      height: 0,
      faces: s.faces.map((f) => ({
        faceId: `${s.sourceItem.id}_f${f.faceIndex}`,
        bboxNorm: f.bboxNorm,
        detScore: f.detScore,
        blurScore: f.blurScore,
        faceSizePx: f.faceSizePx,
        embedding: f.embedding,
      })),
    })),
    matchOverrides: Array.from(overrideDecisions.entries()).map(([k, v]) => [
      k,
      { status: v, personId: k.split('::')[0] ?? '', autoMatched: true },
    ]),
    frozenMatches: overrideMatches.map((m) => ({
      id: m.id,
      personId: m.personId,
      sourceId: m.sourceItem.id,
      faceIndex: m.faceIndex,
      faceCountInSource: m.faceCountInSource,
      bboxNorm: m.bboxNorm,
      score: m.score,
      rawScore: m.rawScore,
      status: m.status,
      autoStatus: m.autoStatus,
      reasonTags: m.reasonTags,
      blurScore: m.blurScore,
      faceSizePx: m.faceSizePx,
    })),
    strictnessAtFreeze: overrideFreezeThresh,
    completedIds: scannedSources.map((s) => s.sourceItem.id),
    isComplete: !isScanning && scannedSources.length > 0,
    totalFiles: queuedFiles.length,
  });

  // Persist lightweight Find My People draft when results or settings change.
  useEffect(() => {
    if (!draftRestoredRef.current) return;
    const timer = window.setTimeout(() => {
      void saveDraftRecord(buildFindDraftRecord()).catch(() => {});
    }, 350);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    crowdTilesEnabled,
    videoFps,
    speedProfile,
    confidentThreshold,
    includePossibleInExport,
    people,
    queuedFiles,
    scannedSources,
    frozenMatches,
    strictnessAtFreeze,
    matchOverrides,
    isScanning,
  ]);

  useEffect(() => {
    return () => {
      if (liveScanUrlRef.current) {
        URL.revokeObjectURL(liveScanUrlRef.current);
        liveScanUrlRef.current = null;
      }
      liveScanBlobRef.current = null;
      for (const u of fallbackPreviewUrlsRef.current.values()) {
        URL.revokeObjectURL(u);
      }
      fallbackPreviewUrlsRef.current = new Map();
      for (const u of previewUrlsToRevokeRef.current) {
        URL.revokeObjectURL(u);
      }
      previewUrlsToRevokeRef.current = [];
    };
  }, []);

  const currentRefPicker = pendingRefQueue[0] ?? null;

  // Frozen results: NEVER re-score or move matches automatically when user clicks Confirm/Reject,
  // learns feedback, or drags the strictness slider. Only a new scan or manual "Re-check matches" updates them.
  const matches = frozenMatches;

  const matchCounts = useMemo(() => computeFindMatchCounts(matches), [matches]);

  const { confidentByPerson, possibleByPerson, notFoundPeople } = useMemo(
    () => categorizeFindResults(people, matches),
    [people, matches]
  );

  const bucketsByPerson = useMemo(() => {
    const map = new Map<
      string,
      {
        surePending: FindMatchEntry[];
        maybePending: FindMatchEntry[];
        confirmed: FindMatchEntry[];
        rejected: FindMatchEntry[];
      }
    >();
    for (const p of people) {
      map.set(p.id, { surePending: [], maybePending: [], confirmed: [], rejected: [] });
    }
    for (const m of matches) {
      const b = map.get(m.personId);
      if (!b) continue;
      if (m.status === 'confirmed') b.confirmed.push(m);
      else if (m.status === 'rejected') b.rejected.push(m);
      else if (m.status === 'confident') b.surePending.push(m);
      else b.maybePending.push(m);
    }
    for (const b of map.values()) {
      b.surePending.sort((a, b2) => b2.score - a.score);
      b.maybePending.sort((a, b2) => b2.score - a.score);
      b.confirmed.sort((a, b2) => b2.score - a.score);
      b.rejected.sort((a, b2) => b2.score - a.score);
    }
    return map;
  }, [people, matches]);

  const personNameMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const p of people) map.set(p.id, p.name);
    return map;
  }, [people]);

  const { historyPreviewByMatchId, historyPreviewBySourceId } = useMemo(() => {
    const byMatchId = new Map<string, string>();
    const bySourceId = new Map<string, string>();
    const rows = lastHistoryEntry?.findPayload?.matches ?? [];
    for (const hm of rows) {
      const thumb = hm.previewDataUrl || hm.thumbDataUrl;
      if (!thumb) continue;
      if (hm.matchId && !byMatchId.has(hm.matchId)) byMatchId.set(hm.matchId, thumb);
      if (hm.sourceId && !bySourceId.has(hm.sourceId)) bySourceId.set(hm.sourceId, thumb);
    }
    return { historyPreviewByMatchId: byMatchId, historyPreviewBySourceId: bySourceId };
  }, [lastHistoryEntry]);

  const resolveResultPreviewUrl = (sourceId: string, matchId?: string): string | undefined => {
    const fallbackUrl = fallbackPreviewUrls.get(sourceId);
    if (fallbackUrl && !failedPreviewIds.has(`fb:${sourceId}`)) return fallbackUrl;
    const rawUrl = sourcePreviewUrls.get(sourceId);
    if (rawUrl && !failedPreviewIds.has(`raw:${sourceId}`)) return rawUrl;
    const histUrl =
      (matchId ? historyPreviewByMatchId.get(matchId) : undefined) ||
      historyPreviewBySourceId.get(sourceId);
    if (histUrl && !failedPreviewIds.has(`hist:${sourceId}`)) return histUrl;
    return undefined;
  };

  const handlePreviewDecodeError = (
    sourceId: string,
    fileName: string,
    failedUrl: string,
    historyFallbackUrl?: string
  ) => {
    const isFallbackUrl = fallbackPreviewUrls.get(sourceId) === failedUrl;
    const isRawUrl = sourcePreviewUrls.get(sourceId) === failedUrl;
    const isHistUrl = Boolean(historyFallbackUrl && historyFallbackUrl === failedUrl);

    if (isHistUrl) {
      setFailedPreviewIds((prev) => {
        if (prev.has(`hist:${sourceId}`)) return prev;
        const next = new Set(prev);
        next.add(`hist:${sourceId}`);
        return next;
      });
      return;
    }

    if (isFallbackUrl) {
      setFailedPreviewIds((prev) => {
        const next = new Set(prev);
        next.add(`fb:${sourceId}`);
        return next;
      });
      return;
    }

    if (isRawUrl) {
      setFailedPreviewIds((prev) => {
        if (prev.has(`raw:${sourceId}`)) return prev;
        const next = new Set(prev);
        next.add(`raw:${sourceId}`);
        return next;
      });
    }

    if (previewRecoveryInFlightRef.current.has(sourceId) || fallbackPreviewUrls.has(sourceId)) {
      return;
    }
    const rawBlob = sourceBlobsRef.current.get(sourceId);
    if (!rawBlob) return;

    previewRecoveryInFlightRef.current.add(sourceId);
    void makePreviewThumbnailBlob(rawBlob, fileName, 960, 0.82)
      .then((res) => {
        if (!res.isPreviewable || res.blob.size === 0) return;
        const nextUrl = URL.createObjectURL(res.blob);
        fallbackPreviewUrlsRef.current.set(sourceId, nextUrl);
        setFallbackPreviewUrls((prev) => {
          const next = new Map(prev);
          next.set(sourceId, nextUrl);
          return next;
        });
      })
      .catch(() => {})
      .finally(() => {
        previewRecoveryInFlightRef.current.delete(sourceId);
      });
  };

  const handleLivePreviewError = () => {
    const cur = liveScanBlobRef.current;
    if (!cur) return;
    const capturedUrl = liveScanUrlRef.current;
    const key = `live:${cur.fileName}:${cur.blob.size}`;
    if (previewRecoveryInFlightRef.current.has(key)) return;
    previewRecoveryInFlightRef.current.add(key);
    void makePreviewThumbnailBlob(cur.blob, cur.fileName, 960, 0.78)
      .then((res) => {
        if (!res.isPreviewable || res.blob.size === 0) return;
        if (liveScanUrlRef.current !== capturedUrl) return;
        const nextUrl = URL.createObjectURL(res.blob);
        if (liveScanUrlRef.current) URL.revokeObjectURL(liveScanUrlRef.current);
        liveScanUrlRef.current = nextUrl;
        setLiveScanPreview((prev) => (prev && prev.url === capturedUrl ? { ...prev, url: nextUrl } : prev));
      })
      .catch(() => {})
      .finally(() => {
        previewRecoveryInFlightRef.current.delete(key);
      });
  };

  const handleRefPickerPreviewError = (picker: PendingRefPicker) => {
    const key = `ref:${picker.personId}:${picker.file.name}:${picker.file.size}`;
    if (previewRecoveryInFlightRef.current.has(key)) return;
    previewRecoveryInFlightRef.current.add(key);
    void makePreviewThumbnailBlob(picker.file, picker.file.name, 960, 0.82)
      .then((res) => {
        if (!res.isPreviewable || res.blob.size === 0) return;
        const nextUrl = URL.createObjectURL(res.blob);
        previewUrlsToRevokeRef.current.push(nextUrl);
        setPendingRefQueue((prev) =>
          prev.map((item) =>
            item.previewUrl === picker.previewUrl ? { ...item, previewUrl: nextUrl } : item
          )
        );
      })
      .catch(() => {})
      .finally(() => {
        previewRecoveryInFlightRef.current.delete(key);
      });
  };

  const matchesBySourceId = useMemo(() => {
    const map = new Map<string, FindMatchEntry[]>();
    for (const m of matches) {
      if (m.status === 'rejected') continue;
      const list = map.get(m.sourceItem.id) ?? [];
      list.push(m);
      map.set(m.sourceItem.id, list);
    }
    return map;
  }, [matches]);

  const queueStats = useMemo(() => {
    let images = 0;
    let pdfs = 0;
    let videos = 0;
    let bytes = 0;
    for (const q of queuedFiles) {
      bytes += q.file.size;
      if (q.kind === 'image') images += 1;
      else if (q.kind === 'pdf') pdfs += 1;
      else videos += 1;
    }
    return { images, pdfs, videos, total: queuedFiles.length, bytes };
  }, [queuedFiles]);

  const totalConfidentCount = useMemo(() => {
    let n = 0;
    for (const list of confidentByPerson.values()) n += list.length;
    return n;
  }, [confidentByPerson]);

  const totalPossibleCount = matchCounts.maybePending;
  const pendingMatchesAll = useMemo(
    () => matches.filter((m) => m.status === 'confident' || m.status === 'possible'),
    [matches]
  );
  const surePendingAll = useMemo(
    () => matches.filter((m) => m.status === 'confident'),
    [matches]
  );
  const maybePendingAll = useMemo(
    () => matches.filter((m) => m.status === 'possible'),
    [matches]
  );
  const faceGroupSuggestions = useMemo<FaceGroupSuggestion[]>(
    () =>
      buildFaceGroupSuggestions(matches, people, 0.42).filter(
        (g) => !dismissedGroupIds.has(g.id)
      ),
    [matches, people, dismissedGroupIds]
  );
  const allDetectedGroups = useMemo<AllDetectedFaceGroup[]>(
    () =>
      buildAllDetectedFaceGroups(scannedSources, matches, people, {
        groupSimilarityThreshold: 0.44,
        groupMatchThreshold: 0.36,
      }).filter((g) => !dismissedAllGroupIds.has(g.id)),
    [scannedSources, matches, people, dismissedAllGroupIds]
  );
  const strictnessChangedSinceFreeze =
    frozenMatches.length > 0 && Math.abs(confidentThreshold - strictnessAtFreeze) >= 0.005;

  const buildRefFromFace = async (
    file: File,
    face: FindDetectedFace
  ): Promise<FindPersonRef> => {
    const quality = assessFaceQuality(face);
    let cropDataUrl: string | undefined;
    try {
      cropDataUrl = await makeFaceCropDataUrl(file, face.bboxNorm, 160, 0.78);
    } catch {
      cropDataUrl = undefined;
    }
    return {
      id: `ref_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`,
      fileName: file.name,
      cropDataUrl,
      embedding: face.embedding,
      bboxNorm: face.bboxNorm,
      blurScore: face.blurScore,
      faceSizePx: face.faceSizePx,
      detScore: face.detScore,
      isBlurry: quality.isBlurry,
      isSmall: quality.isSmall,
      isSide: quality.isSide,
      warnings: quality.warnings,
    };
  };

  const attachReferenceFiles = async (
    personId: string,
    personName: string,
    files: File[],
    isNewPerson = false
  ) => {
    const valid = files.filter((f) => isImageFile(f));
    if (valid.length === 0) {
      setError('Please pick image files (JPG, PNG, WEBP, or HEIC) for reference photos.');
      return;
    }
    setError(null);
    setAddingRefFor(personId);
    try {
      const pool = await ensureFindPeopleWorkerPool('responsive', 'mbf');
      const slot = pool.slots[0];
      const addedRefs: FindPersonRef[] = [];
      const pickersToShow: PendingRefPicker[] = [];
      let noFaceCount = 0;
      let blurryWarnCount = 0;

      for (const file of valid) {
        const res = await analyzeBlobWithSlot(slot, file, {
          name: file.name,
          inputSize: 640,
          maxDecodeSide: 1280,
          crowdMode: false,
          detScoreThreshold: 0.4,
          retryCloseup: true,
          useCache: true,
        });
        const detected = normalizeDetectedFaces(res.faces, res.width, res.height);
        if (detected.length === 0) {
          noFaceCount += 1;
          continue;
        }
        if (detected.length === 1) {
          const refObj = await buildRefFromFace(file, detected[0]);
          if (refObj.warnings.length > 0) blurryWarnCount += 1;
          addedRefs.push(refObj);
        } else {
          const previewUrl = URL.createObjectURL(file);
          previewUrlsToRevokeRef.current.push(previewUrl);
          const choices: PendingRefFaceChoice[] = await Promise.all(
            detected.map(async (face, idx) => {
              const q = assessFaceQuality(face);
              let cropDataUrl: string | undefined;
              try {
                cropDataUrl = await makeFaceCropDataUrl(file, face.bboxNorm, 128, 0.78);
              } catch {
                cropDataUrl = undefined;
              }
              return {
                face,
                selected: true,
                name: idx === 0 ? personName : `${personName} ${idx + 1}`,
                cropDataUrl,
                warnings: q.warnings,
              };
            })
          );
          pickersToShow.push({
            personId,
            personName,
            isNewPerson,
            file,
            previewUrl,
            faces: choices,
          });
        }
      }

      if (addedRefs.length > 0) {
        setPeople((prev) =>
          prev.map((p) =>
            p.id === personId
              ? { ...p, references: [...p.references, ...addedRefs] }
              : p
          )
        );
      }
      if (pickersToShow.length > 0) {
        setPendingRefQueue((prev) => [...prev, ...pickersToShow]);
      }

      const msgs: string[] = [];
      if (addedRefs.length > 0) msgs.push(`Added ${addedRefs.length} reference photo(s) to "${personName}".`);
      if (pickersToShow.length > 0) {
        const faceTotal = pickersToShow.reduce((sum, p) => sum + p.faces.length, 0);
        msgs.push(`Detected ${faceTotal} faces across ${pickersToShow.length} group photo(s) — all selected by default so you can name or untick each person.`);
      }
      if (blurryWarnCount > 0) msgs.push(`${blurryWarnCount} reference(s) look blurry/small/side — consider adding a sharper front shot.`);
      if (noFaceCount > 0) msgs.push(`No face found in ${noFaceCount} photo(s).`);
      if (msgs.length > 0) setNotice(msgs.join(' '));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not analyze reference photo(s).');
    } finally {
      setAddingRefFor(null);
    }
  };

  const handleAddPerson = async (files?: File[]) => {
    const trimmed = newPersonName.trim();
    if (!trimmed) {
      setError('Enter a name before adding a person.');
      return;
    }
    const existing = people.find((p) => p.name.toLowerCase() === trimmed.toLowerCase());
    const targetPerson: FindPerson = existing ?? {
      id: `person_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      name: trimmed,
      references: [],
      confirmedEmbeddings: [],
      rejectedEmbeddings: [],
      createdAt: Date.now(),
    };
    if (!existing) {
      setPeople((prev) => [...prev, targetPerson]);
    }
    setNewPersonName('');
    setError(null);
    if (files && files.length > 0) {
      await attachReferenceFiles(targetPerson.id, targetPerson.name, files, !existing);
    } else {
      setNotice(`Added "${targetPerson.name}". Now add 1 or more reference photos.`);
    }
  };

  const updateCurrentPickerFace = (
    faceIndex: number,
    patch: Partial<Pick<PendingRefFaceChoice, 'selected' | 'name'>>
  ) => {
    setPendingRefQueue((prev) => {
      if (prev.length === 0) return prev;
      const first = prev[0];
      const nextFaces = first.faces.map((c) =>
        c.face.faceIndex === faceIndex ? { ...c, ...patch } : c
      );
      return [{ ...first, faces: nextFaces }, ...prev.slice(1)];
    });
  };

  const setAllCurrentPickerFaces = (selected: boolean) => {
    setPendingRefQueue((prev) => {
      if (prev.length === 0) return prev;
      const first = prev[0];
      return [
        { ...first, faces: first.faces.map((c) => ({ ...c, selected })) },
        ...prev.slice(1),
      ];
    });
  };

  const handleConfirmPicker = async (picker: PendingRefPicker) => {
    const selectedChoices = picker.faces.filter((c) => c.selected);
    if (selectedChoices.length === 0) {
      setError('Select at least one face, or click Skip this photo.');
      return;
    }
    setError(null);
    try {
      const built: Array<{ name: string; refObj: FindPersonRef }> = [];
      let warningCount = 0;
      for (let i = 0; i < selectedChoices.length; i += 1) {
        const choice = selectedChoices[i];
        const refObj = await buildRefFromFace(picker.file, choice.face);
        if (refObj.warnings.length > 0) warningCount += 1;
        const cleanName = choice.name.trim() || `${picker.personName} ${i + 1}`;
        built.push({ name: cleanName, refObj });
      }

      setPeople((prev) => {
        const next = prev.map((p) => ({ ...p, references: [...p.references] }));
        let touchedPlaceholder = false;

        for (const item of built) {
          const lower = item.name.toLowerCase();
          const byName = next.find((p) => p.name.toLowerCase() === lower);
          if (byName) {
            byName.references.push(item.refObj);
            if (byName.id === picker.personId) touchedPlaceholder = true;
          } else {
            next.push({
              id: `person_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}_${next.length}`,
              name: item.name,
              references: [item.refObj],
              confirmedEmbeddings: [],
              rejectedEmbeddings: [],
              createdAt: Date.now(),
            });
          }
        }

        if (picker.isNewPerson && !touchedPlaceholder) {
          return next.filter((p) => p.id !== picker.personId || p.references.length > 0);
        }
        return next;
      });

      const namesSummary =
        built.length <= 4
          ? built.map((b) => b.name).join(', ')
          : `${built.slice(0, 3).map((b) => b.name).join(', ')} + ${built.length - 3} more`;
      setNotice(
        `Added ${built.length} person${built.length === 1 ? '' : 's'} from group photo (${namesSummary}).${
          warningCount > 0 ? ` ${warningCount} face(s) have blur/size/side warnings.` : ''
        }`
      );
    } finally {
      URL.revokeObjectURL(picker.previewUrl);
      setPendingRefQueue((prev) => prev.slice(1));
    }
  };

  const handleSkipPicker = (picker: PendingRefPicker) => {
    if (picker.isNewPerson) {
      setPeople((prev) =>
        prev.filter((p) => p.id !== picker.personId || p.references.length > 0)
      );
    }
    URL.revokeObjectURL(picker.previewUrl);
    setPendingRefQueue((prev) => prev.slice(1));
  };

  const appendSearchFiles = async (fileList: FileList | File[] | null) => {
    if (!fileList || fileList.length === 0) return;
    const rawFiles = Array.from(fileList);
    let workingFiles = rawFiles;
    let zipSummary: string | null = null;
    if (rawFiles.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
      setError(null);
      setNotice('Opening ZIP safely on your device...');
      try {
        const expanded = await expandZipFiles(rawFiles, ['images', 'pdfs', 'videos'], (p) => {
          setNotice(`Unpacking ${p.zipName} (${p.done}/${Math.max(1, p.total)}): ${p.currentName}`);
        });
        workingFiles = expanded.files;
        zipSummary = formatZipExpandSummary(expanded);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not open ZIP file.');
        return;
      }
    }

    const incoming: QueuedSearchFile[] = [];
    for (const file of workingFiles) {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      if (rel.includes('FaceNest_Sorted')) continue;
      if (isImageFile(file)) {
        incoming.push({
          id: `q_img_${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`,
          file,
          relPath: rel,
          kind: 'image',
        });
      } else if (isPdfFile(file)) {
        incoming.push({
          id: `q_pdf_${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`,
          file,
          relPath: rel,
          kind: 'pdf',
        });
      } else if (isVideoFile(file)) {
        incoming.push({
          id: `q_vid_${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`,
          file,
          relPath: rel,
          kind: 'video',
        });
      }
    }
    if (incoming.length === 0) {
      setNotice(
        zipSummary
          ? `${zipSummary} No supported images, PDFs, or videos found.`
          : 'No supported images, PDFs, or videos found in that selection.'
      );
      return;
    }
    setQueuedFiles((prev) => {
      const existingKeys = new Set(prev.map((q) => `${q.relPath}|${q.file.size}|${q.file.lastModified}`));
      const deduped = incoming.filter(
        (q) => !existingKeys.has(`${q.relPath}|${q.file.size}|${q.file.lastModified}`)
      );
      if (deduped.length > 0) {
        setNotice(`Added ${deduped.length} item(s) to search queue.${zipSummary ? ` ${zipSummary}` : ''}`);
      }
      return [...prev, ...deduped];
    });
  };

  const clearLivePreview = () => {
    if (liveScanUrlRef.current) {
      URL.revokeObjectURL(liveScanUrlRef.current);
      liveScanUrlRef.current = null;
    }
    liveScanBlobRef.current = null;
    setLiveScanPreview(null);
  };

  const resetPreviousScanPreviews = () => {
    clearLivePreview();
    for (const url of sourcePreviewUrls.values()) {
      URL.revokeObjectURL(url);
    }
    for (const url of fallbackPreviewUrlsRef.current.values()) {
      URL.revokeObjectURL(url);
    }
    fallbackPreviewUrlsRef.current = new Map();
    previewRecoveryInFlightRef.current.clear();
    setSourcePreviewUrls(new Map());
    setFallbackPreviewUrls(new Map());
    setFailedPreviewIds(new Set());
    sourceBlobsRef.current = new Map();
    videoFilesRef.current = new Map();
    setScannedSources([]);
    setFrozenMatches([]);
    setRecheckPlan(null);
    setVisibleLimitByBucket({});
    setMatchOverrides(new Map());
    setLastBulkFeedbackUndo(null);
    setPickingGroupId(null);
    setPickedGroupMatchIds(new Set());
    setDismissedGroupIds(new Set());
    setPickingAllGroupId(null);
    setPickedAllGroupKeys(new Set());
    setDismissedAllGroupIds(new Set());
    setLastEngineSummary(null);
    setVideoScanSummaries([]);
    setLightboxMatch(null);
  };

  const handleStartSearch = async (forceFreshEngine = false) => {
    const readyPeople = people.filter(
      (p) => p.references.length > 0 || p.confirmedEmbeddings.length > 0
    );
    if (readyPeople.length === 0) {
      setError('Add at least one person with a reference photo first.');
      return;
    }
    if (queuedFiles.length === 0) {
      setError('Add images, a folder, PDFs, or videos to search in.');
      return;
    }

    setError(null);
    setNotice(null);
    cancelScanRef.current = false;
    pauseScanRef.current = false;
    setIsPaused(false);
    userStartedScanRef.current = true;
    setIsScanning(true);
    livePreviewAtRef.current = 0;
    liveFlushAtRef.current = 0;
    resetPreviousScanPreviews();

    const startMs = performance.now();
    const collectedSources: ScannedSourceRecord[] = [];
    const nextPreviewUrls = new Map<string, string>();
    const nextBlobs = new Map<string, Blob>();
    const nextVideoFiles = new Map<string, File>();
    const livePossibleThresh = Math.max(
      0.28,
      Math.min(DEFAULT_FIND_POSSIBLE_THRESHOLD, confidentThreshold - 0.14)
    );

    const waitIfPaused = async () => {
      while (pauseScanRef.current && !cancelScanRef.current) {
        await new Promise((r) => setTimeout(r, 120));
      }
    };

    const trackBlob = (id: string, blob: Blob, makeUrl: boolean) => {
      nextBlobs.set(id, blob);
      if (makeUrl) {
        const u = URL.createObjectURL(blob);
        nextPreviewUrls.set(id, u);
        previewUrlsToRevokeRef.current.push(u);
      }
    };

    const personNameById = new Map(readyPeople.map((p) => [p.id, p.name]));

    const buildLiveFaceBoxes = (
      faces: FindDetectedFace[],
      sourceMatches: FindMatchEntry[]
    ): LiveFaceBox[] => {
      const bestMatchByFaceIdx = new Map<number, FindMatchEntry>();
      for (const m of sourceMatches) {
        const prev = bestMatchByFaceIdx.get(m.faceIndex);
        if (!prev || m.score > prev.score) {
          bestMatchByFaceIdx.set(m.faceIndex, m);
        }
      }
      return faces.slice(0, 60).map((f) => {
        const match = bestMatchByFaceIdx.get(f.faceIndex);
        if (match) {
          const nm = personNameById.get(match.personId);
          const pct = `${(match.score * 100).toFixed(0)}%`;
          return {
            bboxNorm: f.bboxNorm,
            label: nm ? `${nm} ${pct}` : pct,
            variant: match.status === 'possible' ? 'possible' : 'confident',
          };
        }
        return {
          bboxNorm: f.bboxNorm,
          variant: 'neutral',
        };
      });
    };

    const pushLivePreview = (
      blob: Blob,
      meta: {
        sourceKind: 'image' | 'pdf-page' | 'video-frame';
        fileName: string;
        label: string;
        faces: FindDetectedFace[];
        sourceMatches?: FindMatchEntry[];
      },
      force = false
    ) => {
      const now = performance.now();
      if (!force && now - livePreviewAtRef.current < 260) return;
      livePreviewAtRef.current = now;
      if (liveScanUrlRef.current) {
        URL.revokeObjectURL(liveScanUrlRef.current);
      }
      const u = URL.createObjectURL(blob);
      liveScanUrlRef.current = u;
      liveScanBlobRef.current = { blob, fileName: meta.fileName };
      setLiveScanPreview({
        sourceKind: meta.sourceKind,
        fileName: meta.fileName,
        label: meta.label,
        url: u,
        faceBoxes: buildLiveFaceBoxes(meta.faces, meta.sourceMatches ?? []),
        facesCount: meta.faces.length,
      });
    };

    const flushLiveResults = (hasNewMatch: boolean, force = false) => {
      const now = performance.now();
      const minGap = hasNewMatch ? 220 : 500;
      if (!force && now - liveFlushAtRef.current < minGap) return;
      liveFlushAtRef.current = now;
      sourceBlobsRef.current = nextBlobs;
      videoFilesRef.current = nextVideoFiles;
      setSourcePreviewUrls(new Map(nextPreviewUrls));
      setScannedSources([...collectedSources]);
      if (collectedSources.length > 0 && readyPeople.length > 0) {
        const snapshot = rematchAllSources(collectedSources, readyPeople, {
          confidentThreshold,
          possibleThreshold: livePossibleThresh,
          overrides: matchOverrides,
        });
        setFrozenMatches(snapshot);
        setStrictnessAtFreeze(confidentThreshold);
      }
    };

    try {
      const activeHistoryId = `find_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
      const titleNames = readyPeople.slice(0, 3).map((p) => p.name).join(', ');
      const extraCount = readyPeople.length > 3 ? ` +${readyPeople.length - 3}` : '';
      const historyThumbMemo = new Map<string, string>();
      const completedSourceIds: string[] = [];
      const failedFiles: Array<{ name: string; reason: string }> = [];
      let lastHistorySaveMs = 0;
      let lastHistorySaveCount = 0;
      let maxScanPct = 0;

      const setMonotonicProgress = (info: {
        label: string;
        message: string;
        done: number;
        total: number;
        elapsedSeconds: number;
        workerCount: number;
        totalThreads: number;
        crossOriginIsolated: boolean;
      }) => {
        const rawPct = info.total > 0 ? (info.done / info.total) * 100 : 0;
        if (rawPct < maxScanPct && info.total > 0) {
          const clampedDone = Math.max(info.done, Math.floor((maxScanPct / 100) * info.total));
          setScanProgress({ ...info, done: clampedDone });
          return;
        }
        maxScanPct = Math.max(maxScanPct, rawPct);
        setScanProgress(info);
      };

      const persistHistorySnapshot = async (
        status: 'running' | 'paused' | 'stopped' | 'completed',
        force = false
      ) => {
        const now = performance.now();
        if (
          !force &&
          now - lastHistorySaveMs < 3000 &&
          completedSourceIds.length - lastHistorySaveCount < 8
        ) {
          return;
        }
        lastHistorySaveMs = now;
        lastHistorySaveCount = completedSourceIds.length;
        try {
          const currentMatches =
            collectedSources.length > 0
              ? rematchAllSources(collectedSources, readyPeople, {
                  confidentThreshold,
                  possibleThreshold: livePossibleThresh,
                  overrides: matchOverrides,
                })
              : [];
          const counts = computeFindMatchCounts(currentMatches);
          const peopleById = new Map(readyPeople.map((p) => [p.id, p]));
          const savedMatches: NonNullable<MediaHistoryRecord['findPayload']>['matches'] = [];
          for (const m of currentMatches) {
            let previewDataUrl: string | undefined;
            const memoKey = m.sourceItem.id;
            if (historyThumbMemo.has(memoKey)) {
              previewDataUrl = historyThumbMemo.get(memoKey);
            } else {
              const srcBlob = nextBlobs.get(m.sourceItem.id);
              if (srcBlob && historyThumbMemo.size < 500) {
                try {
                  const thumbEdge = historyThumbMemo.size < 160 ? 140 : 112;
                  const dataUrl = await makeThumbnailDataUrl(
                    srcBlob,
                    thumbEdge,
                    m.sourceItem.fileName
                  );
                  if (dataUrl) {
                    previewDataUrl = dataUrl;
                    historyThumbMemo.set(memoKey, dataUrl);
                  }
                } catch {
                  // skip thumbnail on tight memory
                }
              }
            }
            const ov = matchOverrides.get(m.id);
            savedMatches.push({
              matchId: m.id,
              faceIndex: m.faceIndex,
              sourceId: m.sourceItem.id,
              label: m.sourceItem.relPath || m.sourceItem.fileName,
              fileName: m.sourceItem.fileName,
              kind:
                m.sourceItem.sourceKind === 'pdf-page'
                  ? 'pdf'
                  : m.sourceItem.sourceKind === 'video-frame'
                    ? 'video'
                    : 'image',
              personId: m.personId,
              personName: peopleById.get(m.personId)?.name ?? m.personId,
              score: m.score,
              tier: m.autoStatus === 'possible' ? 'possible' : 'confident',
              previewDataUrl,
              thumbDataUrl: previewDataUrl,
              decision:
                ov ??
                (m.status === 'confirmed'
                  ? 'confirmed'
                  : m.status === 'rejected'
                    ? 'rejected'
                    : 'none'),
            });
          }

          const historyEntry: MediaHistoryRecord = {
            id: activeHistoryId,
            kind: 'find-people',
            title: `Find: ${titleNames}${extraCount}`,
            createdAt: Date.now(),
            sizeBytes: 0,
            durationSeconds: (performance.now() - startMs) / 1000,
            resolution:
              status === 'completed'
                ? `${collectedSources.length} items`
                : `${collectedSources.length}/${queuedFiles.length} items (${status})`,
            thumbnail: readyPeople.find((p) => p.references[0]?.cropDataUrl)?.references[0]?.cropDataUrl,
            findPayload: {
              people: readyPeople.map((p) => ({
                id: p.id,
                name: p.name,
                referenceCount: p.references.length,
                faceCount: p.references.length,
                previewDataUrl: p.references[0]?.cropDataUrl,
              })),
              totalSources: collectedSources.length,
              totalFiles: queuedFiles.length,
              matchedCount: counts.surePending + counts.confirmed,
              possibleCount: counts.maybePending,
              pendingCount: counts.pending,
              confirmedCount: counts.confirmed,
              rejectedCount: counts.rejected,
              totalMatchCount: counts.total,
              confidentThreshold,
              status,
              completedIds: [...completedSourceIds],
              matches: savedMatches,
            },
          };
          await saveMediaHistoryEntry(historyEntry);
          setLastHistoryEntry(historyEntry);
          if (force) onSavedToHistory?.();
        } catch {
          // non-fatal if storage quota is tight
        }
      };

      setScanProgress({
        label: 'Starting face scanner',
        message: 'Loading on-device recognition model...',
        done: 0,
        total: queuedFiles.length,
        elapsedSeconds: 0,
        workerCount: 1,
        totalThreads: 1,
        crossOriginIsolated: Boolean(self.crossOriginIsolated),
      });

      const pool = await ensureFindPeopleWorkerPool(speedProfile, 'mbf', forceFreshEngine);
      const { slots } = pool;

      // Expand PDFs & prepare work list (keeping videos streamed one-by-one for flat RAM)
      const imageFiles = queuedFiles.filter((q) => q.kind === 'image');
      const pdfFiles = queuedFiles.filter((q) => q.kind === 'pdf');
      const videoFiles = queuedFiles.filter((q) => q.kind === 'video');

      let totalUnits = imageFiles.length + pdfFiles.length + videoFiles.length;
      let doneUnits = 0;

      // Save to History immediately at the start of the scan so progress survives reload/stop.
      await persistHistorySnapshot('running', true);

      // 1. Scan images in parallel across the worker pool with optional overlapping crowd tiles
      let imgIdx = 0;
      const runImageWorker = async (slot: typeof slots[number]) => {
        while (imgIdx < imageFiles.length && !cancelScanRef.current) {
          await waitIfPaused();
          if (cancelScanRef.current) break;
          const item = imageFiles[imgIdx++];
          try {
            const res = await analyzeBlobWithSlot(slot, item.file, {
              name: item.file.name,
              inputSize: crowdTilesEnabled ? 640 : 640,
              maxDecodeSide: crowdTilesEnabled ? 2400 : 1280,
              crowdMode: crowdTilesEnabled,
              detScoreThreshold: crowdTilesEnabled ? 0.38 : 0.44,
              retryCloseup: true,
              speedProfile,
              useCache: true,
            });
            const detected = normalizeDetectedFaces(res.faces, res.width, res.height);
            const sourceItem: FindSearchSourceItem = {
              id: item.id,
              sourceKind: 'image',
              fileName: item.file.name,
              relPath: item.relPath,
            };
            const rec: ScannedSourceRecord = { sourceItem, faces: detected };
            collectedSources.push(rec);
            completedSourceIds.push(item.id);
            // Limit memory: only retain preview ObjectURL & Blob for photos that contain detected faces.
            if (detected.length > 0) {
              trackBlob(item.id, item.file, true);
            }
            const recMatches =
              detected.length > 0
                ? rematchAllSources([rec], readyPeople, {
                    confidentThreshold,
                    possibleThreshold: livePossibleThresh,
                  })
                : [];
            const hasMatch = recMatches.length > 0;
            pushLivePreview(
              item.file,
              {
                sourceKind: 'image',
                fileName: item.file.name,
                label: hasMatch
                  ? `Photo · ${recMatches.length} match${recMatches.length === 1 ? '' : 'es'} / ${detected.length} face${detected.length === 1 ? '' : 's'}`
                  : `Photo · ${detected.length} face${detected.length === 1 ? '' : 's'}`,
                faces: detected,
                sourceMatches: recMatches,
              },
              doneUnits === 0 || hasMatch
            );
            if (hasMatch) flushLiveResults(true);
          } catch (itemErr) {
            failedFiles.push({
              name: item.file.name,
              reason: itemErr instanceof Error ? itemErr.message : 'Unreadable image.',
            });
          } finally {
            doneUnits += 1;
            setMonotonicProgress({
              label: 'Scanning photos',
              message: `${item.file.name} (${doneUnits}/${totalUnits})`,
              done: doneUnits,
              total: totalUnits,
              elapsedSeconds: (performance.now() - startMs) / 1000,
              workerCount: slots.length,
              totalThreads: pool.totalThreads,
              crossOriginIsolated: pool.crossOriginIsolated,
            });
            flushLiveResults(false);
            void persistHistorySnapshot(pauseScanRef.current ? 'paused' : 'running', false);
          }
        }
      };

      await Promise.all(slots.map((s) => runImageWorker(s)));

      // 2. Render and scan EVERY page of each PDF
      for (const pdfItem of pdfFiles) {
        await waitIfPaused();
        if (cancelScanRef.current) break;
        setMonotonicProgress({
          label: 'Reading PDF',
          message: `Rendering pages from ${pdfItem.file.name}...`,
          done: doneUnits,
          total: totalUnits,
          elapsedSeconds: (performance.now() - startMs) / 1000,
          workerCount: slots.length,
          totalThreads: pool.totalThreads,
          crossOriginIsolated: pool.crossOriginIsolated,
        });
        try {
          const pages = await renderPdfToPages(pdfItem.file, {
            scale: 1.5,
            maxDim: crowdTilesEnabled ? 1800 : 1400,
            shouldCancel: () => cancelScanRef.current,
          });
          totalUnits += Math.max(0, pages.length - 1);
          let pIdx = 0;
          const runPdfWorker = async (slot: typeof slots[number]) => {
            while (pIdx < pages.length && !cancelScanRef.current) {
              await waitIfPaused();
              if (cancelScanRef.current) break;
              const page = pages[pIdx++];
              const pageId = `${pdfItem.id}_p${page.pageNumber}`;
              const res = await analyzeBlobWithSlot(slot, page.blob, {
                name: page.name,
                inputSize: 640,
                maxDecodeSide: crowdTilesEnabled ? 1800 : 1400,
                crowdMode: crowdTilesEnabled,
                detScoreThreshold: 0.4,
                retryCloseup: true,
                speedProfile,
                useCache: true,
              });
              const detected = normalizeDetectedFaces(
                res.faces,
                res.width || page.width,
                res.height || page.height
              );
              const rec: ScannedSourceRecord = {
                sourceItem: {
                  id: pageId,
                  sourceKind: 'pdf-page',
                  fileName: page.name,
                  relPath: pdfItem.relPath,
                  pageNumber: page.pageNumber,
                  totalPages: page.totalPages,
                },
                faces: detected,
              };
              collectedSources.push(rec);
              trackBlob(pageId, page.blob, true);
              const recMatches =
                detected.length > 0
                  ? rematchAllSources([rec], readyPeople, {
                      confidentThreshold,
                      possibleThreshold: livePossibleThresh,
                    })
                  : [];
              const hasMatch = recMatches.length > 0;
              pushLivePreview(
                page.blob,
                {
                  sourceKind: 'pdf-page',
                  fileName: pdfItem.file.name,
                  label: hasMatch
                    ? `PDF p.${page.pageNumber}/${page.totalPages} · ${recMatches.length} match${recMatches.length === 1 ? '' : 'es'}`
                    : `PDF p.${page.pageNumber}/${page.totalPages} · ${detected.length} face${detected.length === 1 ? '' : 's'}`,
                  faces: detected,
                  sourceMatches: recMatches,
                },
                page.pageNumber === 1 || hasMatch
              );
              doneUnits += 1;
              completedSourceIds.push(pageId);
              setMonotonicProgress({
                label: 'Scanning PDF pages',
                message: `${pdfItem.file.name} · Page ${page.pageNumber}/${page.totalPages}`,
                done: doneUnits,
                total: totalUnits,
                elapsedSeconds: (performance.now() - startMs) / 1000,
                workerCount: slots.length,
                totalThreads: pool.totalThreads,
                crossOriginIsolated: pool.crossOriginIsolated,
              });
              if (hasMatch) flushLiveResults(true);
              else flushLiveResults(false);
            }
          };
          await Promise.all(slots.map((s) => runPdfWorker(s)));
        } catch (pdfErr) {
          failedFiles.push({
            name: pdfItem.file.name,
            reason: pdfErr instanceof Error ? pdfErr.message : 'Could not read PDF.',
          });
          doneUnits += 1;
        }
      }

      // 3. Stream each video at the selected fps (2 fps default, 4 fps dense, 1 fps fast)
      for (const vidItem of videoFiles) {
        await waitIfPaused();
        if (cancelScanRef.current) break;
        nextVideoFiles.set(vidItem.id, vidItem.file);
        let frameRoundRobin = 0;
        let framesDone = 0;
        let expectedFramesCount = 0;
        let videoFacesFound = 0;
        let durationSec = 0;

        try {
          const maxInFlight = Math.max(2, slots.length * 2);
          const inFlight = new Set<Promise<void>>();
          const processFrame = async (
            frame: { blob: Blob; timestampSeconds: number },
            doneFrame: number,
            expectedFrames: number,
            slot: typeof slots[number]
          ) => {
            if (cancelScanRef.current) return;
            const frameId = `${vidItem.id}_t${Math.round(frame.timestampSeconds * 100)}`;
            const res = await analyzeBlobWithSlot(slot, frame.blob, {
              name: `${vidItem.file.name}_${formatTimecode(frame.timestampSeconds)}`,
              inputSize: 640,
              maxDecodeSide: 1280,
              crowdMode: crowdTilesEnabled,
              detScoreThreshold: crowdTilesEnabled ? 0.36 : 0.42,
              retryCloseup: true,
              speedProfile,
              useCache: false,
            });
            const detected = normalizeDetectedFaces(res.faces, res.width, res.height);
            videoFacesFound += detected.length;
            expectedFramesCount = Math.max(expectedFramesCount, expectedFrames);
            const rec: ScannedSourceRecord = {
              sourceItem: {
                id: frameId,
                sourceKind: 'video-frame',
                fileName: `${sanitizeFilename(vidItem.file.name.replace(/\.[^.]+$/, ''))}_${formatTimecode(frame.timestampSeconds).replace(/:/g, '-')}.jpg`,
                relPath: vidItem.relPath,
                videoId: vidItem.id,
                videoFileName: vidItem.file.name,
                timestampSeconds: frame.timestampSeconds,
              },
              faces: detected,
            };
            collectedSources.push(rec);
            // Only allocate preview URL / keep blob in memory for frames that actually contain faces
            let recMatches: FindMatchEntry[] = [];
            if (detected.length > 0) {
              trackBlob(frameId, frame.blob, true);
              recMatches = rematchAllSources([rec], readyPeople, {
                confidentThreshold,
                possibleThreshold: livePossibleThresh,
              });
            }
            const hasMatch = recMatches.length > 0;
            pushLivePreview(
              frame.blob,
              {
                sourceKind: 'video-frame',
                fileName: vidItem.file.name,
                label: hasMatch
                  ? `Video ${formatTimecode(frame.timestampSeconds)} · ${recMatches.length} match${recMatches.length === 1 ? '' : 'es'}`
                  : `Video ${formatTimecode(frame.timestampSeconds)} · ${detected.length} face${detected.length === 1 ? '' : 's'}`,
                faces: detected,
                sourceMatches: recMatches,
              },
              doneFrame === 1 || hasMatch
            );
            if (hasMatch) flushLiveResults(true);
            framesDone = Math.max(framesDone, doneFrame);
            completedSourceIds.push(frameId);
            if (framesDone === 1 || framesDone % 4 === 0 || doneFrame === expectedFrames) {
              setMonotonicProgress({
                label: 'Scanning video',
                message: `${vidItem.file.name} · ${formatTimecode(frame.timestampSeconds)} (${framesDone}/${expectedFrames} frames @ ${videoFps} fps)`,
                done: doneUnits,
                total: totalUnits,
                elapsedSeconds: (performance.now() - startMs) / 1000,
                workerCount: slots.length,
                totalThreads: pool.totalThreads,
                crossOriginIsolated: pool.crossOriginIsolated,
              });
            }
          };

          const streamRes = await streamBrowserVideoFrames(vidItem.file, {
            mode: 'fps',
            fps: videoFps,
            maxEdge: crowdTilesEnabled ? 1280 : 960,
            jpegQuality: 0.82,
            shouldCancel: () => cancelScanRef.current,
            onFrame: async (frame, doneFrame, expectedFrames) => {
              await waitIfPaused();
              if (cancelScanRef.current) return;
              const slot = slots[frameRoundRobin % slots.length];
              frameRoundRobin += 1;
              if (inFlight.size >= maxInFlight) {
                await Promise.race(inFlight);
              }
              const task = processFrame(frame, doneFrame, expectedFrames, slot).finally(() => {
                inFlight.delete(task);
              });
              inFlight.add(task);
            },
          });
          if (inFlight.size > 0) {
            await Promise.all(inFlight);
          }
          durationSec = streamRes.durationSeconds;
          for (const rec of collectedSources) {
            if (rec.sourceItem.videoId === vidItem.id) {
              rec.sourceItem.durationSeconds = durationSec;
            }
          }
          setVideoScanSummaries((prev) => [
            ...prev,
            {
              fileName: vidItem.file.name,
              fps: videoFps,
              durationSeconds: durationSec,
              expectedFrames: expectedFramesCount || framesDone,
              scannedFrames: framesDone,
              facesFound: videoFacesFound,
            },
          ]);
        } catch (vidErr) {
          failedFiles.push({
            name: vidItem.file.name,
            reason: vidErr instanceof Error ? vidErr.message : 'Could not decode video.',
          });
        } finally {
          doneUnits += 1;
        }
      }

      flushLiveResults(true, true);

      const elapsedSec = (performance.now() - startMs) / 1000;
      const totalFacesFound = collectedSources.reduce((s, r) => s + r.faces.length, 0);
      setMonotonicProgress({
        label: cancelScanRef.current ? 'Stopped' : 'Search complete',
        message: `Scanned ${collectedSources.length} image(s)/page(s)/frame(s) (${totalFacesFound} faces) in ${elapsedSec.toFixed(1)}s`,
        done: cancelScanRef.current ? doneUnits : totalUnits,
        total: totalUnits,
        elapsedSeconds: elapsedSec,
        workerCount: slots.length,
        totalThreads: pool.totalThreads,
        crossOriginIsolated: pool.crossOriginIsolated,
      });
      setLastEngineSummary({
        speedProfile,
        crowdMode: crowdTilesEnabled,
        retryCloseup: true,
        provider: pool.provider,
        fallbackReason: pool.fallbackReason,
        workers: slots.length,
        threads: pool.totalThreads,
        elapsedSeconds: elapsedSec,
        failedFiles: failedFiles.length,
      });
      if (failedFiles.length > 0) {
        const preview = failedFiles
          .slice(0, 4)
          .map((f) => `${f.name} (${f.reason})`)
          .join('; ');
        setError(
          `Could not scan ${failedFiles.length} file${failedFiles.length === 1 ? '' : 's'}: ${preview}${failedFiles.length > 4 ? '...' : ''}. Other files completed normally.`
        );
      }

      setNotice(
        cancelScanRef.current
          ? `Stopped after ${collectedSources.length} item(s). Saved to History so you can reopen or continue.`
          : `Finished searching ${collectedSources.length} item(s) across ${totalFacesFound} detected faces in ${elapsedSec.toFixed(1)}s on-device${
              failedFiles.length > 0 ? ` (${failedFiles.length} unreadable skipped)` : ''
            }.`
      );

      // Finalize the History record created at scan start (keeps saved previews on both stopped & finished runs).
      await persistHistorySnapshot(cancelScanRef.current ? 'stopped' : 'completed', true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Find People scan failed.');
    } finally {
      clearLivePreview();
      pauseScanRef.current = false;
      setIsPaused(false);
      setIsScanning(false);
    }
  };

  const buildHistoryRecordFromMatches = (
    target: MediaHistoryRecord | null,
    nextMatches: FindMatchEntry[],
    nextOverrides: Map<string, 'confirmed' | 'rejected'>,
    freezeThresh: number = strictnessAtFreeze
  ): MediaHistoryRecord | null => {
    if (!target?.findPayload) return null;
    const byMatchId = new Map<string, FindMatchEntry>(nextMatches.map((m) => [m.id, m]));
    const updatedRows = target.findPayload.matches.map((hm) => {
      const exactId = hm.matchId ?? (hm.faceIndex !== undefined ? `${hm.personId}::${hm.sourceId}::${hm.faceIndex}` : undefined);
      if (exactId) {
        const found = byMatchId.get(exactId);
        if (found) {
          return {
            ...hm,
            matchId: found.id,
            faceIndex: found.faceIndex,
            score: found.score,
            tier: found.autoStatus === 'possible' ? ('possible' as const) : ('confident' as const),
            decision:
              found.status === 'confirmed'
                ? ('confirmed' as const)
                : found.status === 'rejected'
                  ? ('rejected' as const)
                  : ('none' as const),
          };
        }
        const ov = nextOverrides.get(exactId);
        if (ov) return { ...hm, matchId: exactId, decision: ov };
        return { ...hm, matchId: exactId, decision: 'none' as const };
      }
      // Legacy fallback: match exact personId + sourceId pair (never substring includes)
      const legacyMatches = nextMatches.filter(
        (m) => m.personId === hm.personId && m.sourceItem.id === hm.sourceId
      );
      if (legacyMatches.length === 1) {
        const found = legacyMatches[0];
        return {
          ...hm,
          matchId: found.id,
          faceIndex: found.faceIndex,
          decision:
            found.status === 'confirmed'
              ? ('confirmed' as const)
              : found.status === 'rejected'
                ? ('rejected' as const)
                : ('none' as const),
        };
      }
      return hm;
    });
    const counts = computeFindMatchCounts(nextMatches);
    return {
      ...target,
      findPayload: {
        ...target.findPayload,
        matchedCount: counts.surePending + counts.confirmed,
        possibleCount: counts.maybePending,
        pendingCount: counts.pending,
        confirmedCount: counts.confirmed,
        rejectedCount: counts.rejected,
        totalMatchCount: counts.total,
        confidentThreshold: freezeThresh,
        matches: updatedRows,
      },
    };
  };

  const runWithActionLock = (fn: () => void) => {
    if (isApplyingActionRef.current) return;
    isApplyingActionRef.current = true;
    setIsApplyingAction(true);
    try {
      fn();
    } finally {
      window.setTimeout(() => {
        isApplyingActionRef.current = false;
        setIsApplyingAction(false);
      }, 60);
    }
  };

  const handleFeedback = (match: FindMatchEntry, decision: 'confirmed' | 'rejected') => {
    runWithActionLock(() => {
      const prevMatches = frozenMatches;
      const prevOverrides = new Map(matchOverrides);
      const prevPeople = people;
      const prevLearningState = snapshotLearningState();
      const prevLastHistoryEntry = lastHistoryEntry;
      const prevReopenedHistory = reopenedHistory;

      const { matches: nextMatches, changedCount } = applyDecisionToMatches(
        frozenMatches,
        [match.id],
        decision
      );
      if (changedCount === 0) return;

      const nextMap = new Map(matchOverrides);
      nextMap.set(match.id, decision);

      const nextPeople = people.map((p) =>
        p.id === match.personId
          ? applyPersonFeedback(p, match.embedding, decision)
          : p
      );

      setLastBulkFeedbackUndo({
        label: `${decision === 'confirmed' ? 'Confirmed' : 'Rejected'} 1 match`,
        prevMatches,
        prevOverrides,
        prevPeople,
        prevLearningState,
        prevLastHistoryEntry,
        prevReopenedHistory,
        prevStrictnessAtFreeze: strictnessAtFreeze,
      });

      setFrozenMatches(nextMatches);
      setMatchOverrides(nextMap);
      setPeople(nextPeople);
      setRecheckPlan(null);

      const nextHistory = buildHistoryRecordFromMatches(lastHistoryEntry, nextMatches, nextMap);
      if (nextHistory) {
        setLastHistoryEntry(nextHistory);
        void saveMediaHistoryEntry(nextHistory).catch(() => {});
      }
      void saveDraftRecord(buildFindDraftRecord(nextMatches, nextMap)).catch(() => {});

      const pName = people.find((p) => p.id === match.personId)?.name;
      recordUserLearningFeedback({
        action: decision === 'confirmed' ? 'confirm' : 'reject',
        label: decision === 'confirmed' ? 1 : 0,
        bulk: false,
        sourceRunId: lastHistoryEntry?.id,
        personId: match.personId,
        personName: pName,
        faceAKey: match.sourceItem.id,
        faceBKey: `${match.personId}:${match.faceIndex}`,
        similarity: match.score,
        embedding: match.embedding,
      });

      setPendingRejectReason(decision === 'rejected' ? match : null);
      setNotice(
        decision === 'confirmed'
          ? 'Confirmed 1 match. Other matches were not changed — feedback applies to future scans or when you click "Re-check matches".'
          : 'Rejected 1 match. Other matches were not changed — it will not return for this person on re-checks.'
      );
    });
  };

  const handleRejectReason = (reason: RejectReason) => {
    if (!pendingRejectReason) return;
    recordUserLearningFeedback({
      action: 'reject',
      label: 0,
      bulk: false,
      reason,
      sourceRunId: lastHistoryEntry?.id,
      personId: pendingRejectReason.personId,
      personName: people.find((p) => p.id === pendingRejectReason.personId)?.name,
      faceAKey: pendingRejectReason.sourceItem.id,
      faceBKey: `${pendingRejectReason.personId}:${pendingRejectReason.faceIndex}`,
      similarity: pendingRejectReason.score,
    });
    setPendingRejectReason(null);
    const label = reason === 'wrong_person' ? 'wrong person' : reason === 'too_blurry' ? 'too blurry' : 'not a face';
    setNotice(`Saved reason (${label}) on your device for future scans.`);
  };

  const handleBulkFeedback = (
    targetMatches: FindMatchEntry[],
    decision: 'confirmed' | 'rejected',
    scopeLabel: string
  ) => {
    if (targetMatches.length === 0) return;
    runWithActionLock(() => {
      const prevMatches = frozenMatches;
      const prevOverrides = new Map(matchOverrides);
      const prevPeople = people;
      const prevLearningState = snapshotLearningState();
      const prevLastHistoryEntry = lastHistoryEntry;
      const prevReopenedHistory = reopenedHistory;

      const targetIds = targetMatches.map((m) => m.id);
      const { matches: nextMatches, changedMatches } = applyDecisionToMatches(
        frozenMatches,
        targetIds,
        decision
      );
      if (changedMatches.length === 0) return;

      const verb = decision === 'confirmed' ? 'Confirmed' : 'Rejected';
      const label = `${verb} ${changedMatches.length} (${scopeLabel})`;

      setLastBulkFeedbackUndo({
        label,
        prevMatches,
        prevOverrides,
        prevPeople,
        prevLearningState,
        prevLastHistoryEntry,
        prevReopenedHistory,
        prevStrictnessAtFreeze: strictnessAtFreeze,
      });

      const nextMap = new Map(matchOverrides);
      for (const m of changedMatches) {
        nextMap.set(m.id, decision);
      }

      const grouped = new Map<string, FindMatchEntry[]>();
      for (const m of changedMatches) {
        const list = grouped.get(m.personId) ?? [];
        list.push(m);
        grouped.set(m.personId, list);
      }

      const nextPeople = people.map((p) => {
        const list = grouped.get(p.id);
        if (!list) return p;
        let updated = p;
        for (const m of list) {
          updated = applyPersonFeedback(updated, m.embedding, decision);
        }
        return updated;
      });

      setFrozenMatches(nextMatches);
      setMatchOverrides(nextMap);
      setPeople(nextPeople);
      setRecheckPlan(null);

      const nextHistory = buildHistoryRecordFromMatches(lastHistoryEntry, nextMatches, nextMap);
      if (nextHistory) {
        setLastHistoryEntry(nextHistory);
        void saveMediaHistoryEntry(nextHistory).catch(() => {});
      }
      void saveDraftRecord(buildFindDraftRecord(nextMatches, nextMap)).catch(() => {});

      const nameLookup = new Map(people.map((p) => [p.id, p.name]));
      recordBulkUserLearningFeedback(
        changedMatches.map((m) => ({
          action: decision === 'confirmed' ? 'confirm' : 'reject',
          label: decision === 'confirmed' ? 1 : 0,
          bulk: true,
          sourceRunId: lastHistoryEntry?.id,
          personId: m.personId,
          personName: nameLookup.get(m.personId),
          faceAKey: m.sourceItem.id,
          faceBKey: `${m.personId}:${m.faceIndex}`,
          similarity: m.score,
        }))
      );

      setPendingRejectReason(null);
      setNotice(
        `${verb} ${changedMatches.length} match${changedMatches.length === 1 ? '' : 'es'} for ${scopeLabel}. No other matches were changed. Click Undo to revert matches, counts, and learning data in one step.`
      );
    });
  };

  const handlePreviewRecheck = () => {
    if (scannedSources.length === 0 || people.length === 0) return;
    const possibleThresh = Math.max(
      0.28,
      Math.min(DEFAULT_FIND_POSSIBLE_THRESHOLD, confidentThreshold - 0.14)
    );
    const plan = computeRecheckPlan(frozenMatches, scannedSources, people, {
      confidentThreshold,
      possibleThreshold: possibleThresh,
      overrides: matchOverrides,
    });
    setRecheckPlan(plan);
    const totalChanges =
      plan.added.length + plan.removed.length + plan.tierChanged.length + plan.scoreChanged.length;
    setNotice(
      totalChanges === 0
        ? `Re-check preview: no pending matches would change (${plan.keptConfirmed} confirmed and ${plan.keptRejected} rejected kept).`
        : `Re-check preview ready — review ${totalChanges} change(s) below before applying. All ${plan.keptConfirmed} confirmed and ${plan.keptRejected} rejected decisions stay kept.`
    );
  };

  const handleApplyRecheck = () => {
    if (!recheckPlan) return;
    runWithActionLock(() => {
      const prevMatches = frozenMatches;
      const prevOverrides = new Map(matchOverrides);
      const prevPeople = people;
      const prevLearningState = snapshotLearningState();
      const prevLastHistoryEntry = lastHistoryEntry;
      const prevReopenedHistory = reopenedHistory;

      setLastBulkFeedbackUndo({
        label: 'Re-check matches',
        prevMatches,
        prevOverrides,
        prevPeople,
        prevLearningState,
        prevLastHistoryEntry,
        prevReopenedHistory,
        prevStrictnessAtFreeze: strictnessAtFreeze,
      });

      const nextMatches = recheckPlan.proposedMatches;
      setFrozenMatches(nextMatches);
      setStrictnessAtFreeze(confidentThreshold);
      setRecheckPlan(null);

      const nextHistory = buildHistoryRecordFromMatches(
        lastHistoryEntry,
        nextMatches,
        matchOverrides,
        confidentThreshold
      );
      if (nextHistory) {
        setLastHistoryEntry(nextHistory);
        void saveMediaHistoryEntry(nextHistory).catch(() => {});
      }
      void saveDraftRecord(
        buildFindDraftRecord(nextMatches, matchOverrides, confidentThreshold)
      ).catch(() => {});

      setNotice(
        `Applied re-check at strictness ${confidentThreshold.toFixed(2)} — kept ${recheckPlan.keptConfirmed} confirmed and ${recheckPlan.keptRejected} rejected decision(s). Click Undo to revert.`
      );
    });
  };

  const handleHistoryMatchDecision = (targetIndices: number[], decision: 'confirmed' | 'rejected', label: string) => {
    if (!reopenedHistory?.findPayload || targetIndices.length === 0) return;
    runWithActionLock(() => {
      const prevReopenedHistory = reopenedHistory;
      const prevMatches = frozenMatches;
      const prevOverrides = new Map(matchOverrides);
      const prevPeople = people;
      const prevLearningState = snapshotLearningState();
      const prevLastHistoryEntry = lastHistoryEntry;

      const idxSet = new Set(targetIndices);
      let changedCount = 0;
      const nextRows = reopenedHistory.findPayload!.matches.map((row, i) => {
        if (!idxSet.has(i) || row.decision === decision) return row;
        changedCount += 1;
        return { ...row, decision };
      });
      if (changedCount === 0) return;

      const pendingCount = nextRows.filter((r) => r.decision !== 'confirmed' && r.decision !== 'rejected').length;
      const confirmedCount = nextRows.filter((r) => r.decision === 'confirmed').length;
      const rejectedCount = nextRows.filter((r) => r.decision === 'rejected').length;

      const updated: MediaHistoryRecord = {
        ...reopenedHistory,
        findPayload: {
          ...reopenedHistory.findPayload!,
          pendingCount,
          confirmedCount,
          rejectedCount,
          totalMatchCount: nextRows.length,
          matches: nextRows,
        },
      };

      setLastBulkFeedbackUndo({
        label: `${decision === 'confirmed' ? 'Confirmed' : 'Rejected'} ${changedCount} (${label})`,
        prevMatches,
        prevOverrides,
        prevPeople,
        prevLearningState,
        prevLastHistoryEntry,
        prevReopenedHistory,
        prevStrictnessAtFreeze: strictnessAtFreeze,
      });

      setReopenedHistory(updated);
      void saveMediaHistoryEntry(updated).catch(() => {});

      const nextOverrides = new Map(matchOverrides);
      const updatedIds: string[] = [];
      const feedbackInputs: Parameters<typeof recordBulkUserLearningFeedback>[0] = [];
      for (const i of targetIndices) {
        const row = reopenedHistory.findPayload!.matches[i];
        if (!row || row.decision === decision) continue;
        const mId =
          row.matchId ??
          buildFindMatchId(
            row.personId,
            {
              id: row.sourceId,
              sourceKind: row.kind === 'pdf' ? 'pdf-page' : row.kind === 'video' ? 'video-frame' : 'image',
              fileName: row.fileName,
              relPath: row.label,
            },
            row.faceIndex ?? 0
          );
        nextOverrides.set(mId, decision);
        updatedIds.push(mId);
        feedbackInputs.push({
          action: decision === 'confirmed' ? 'confirm' : 'reject',
          label: decision === 'confirmed' ? 1 : 0,
          bulk: targetIndices.length > 1,
          sourceRunId: reopenedHistory.id,
          personId: row.personId,
          personName: row.personName,
          faceAKey: row.sourceId,
          faceBKey: `${row.personId}:${row.faceIndex ?? 0}`,
          similarity: row.score,
        });
      }
      setMatchOverrides(nextOverrides);
      if (frozenMatches.length > 0 && updatedIds.length > 0) {
        const { matches: syncedFrozen } = applyDecisionToMatches(frozenMatches, updatedIds, decision);
        setFrozenMatches(syncedFrozen);
      }
      if (feedbackInputs.length > 0) recordBulkUserLearningFeedback(feedbackInputs);
      setNotice(`${decision === 'confirmed' ? 'Confirmed' : 'Rejected'} ${changedCount} saved match(es). Other matches unchanged.`);
    });
  };

  const handleUndoBulkFeedback = () => {
    if (!lastBulkFeedbackUndo) return;
    runWithActionLock(() => {
      const snap = lastBulkFeedbackUndo;
      const restoredOverrides = new Map(snap.prevOverrides);
      setFrozenMatches(snap.prevMatches);
      setMatchOverrides(restoredOverrides);
      setPeople(snap.prevPeople);
      setStrictnessAtFreeze(snap.prevStrictnessAtFreeze);
      setRecheckPlan(null);
      restoreLearningState(snap.prevLearningState);
      if (snap.prevLastHistoryEntry) {
        setLastHistoryEntry(snap.prevLastHistoryEntry);
        void saveMediaHistoryEntry(snap.prevLastHistoryEntry).catch(() => {});
      }
      if (snap.prevReopenedHistory) {
        setReopenedHistory(snap.prevReopenedHistory);
        void saveMediaHistoryEntry(snap.prevReopenedHistory).catch(() => {});
      }
      void saveDraftRecord(
        buildFindDraftRecord(snap.prevMatches, restoredOverrides, snap.prevStrictnessAtFreeze)
      ).catch(() => {});
      setPendingRejectReason(null);
      setNotice(`Undid: ${snap.label} — restored matches, counts, and learning data.`);
      setLastBulkFeedbackUndo(null);
    });
  };

  const handleJumpToVideoRange = (videoId: string, videoFileName: string, startSeconds: number, personName: string) => {
    const file = videoFilesRef.current.get(videoId);
    if (!file) {
      setError('Original video file is no longer in memory — reselect it to jump playback.');
      return;
    }
    if (videoPlayerState?.url) {
      URL.revokeObjectURL(videoPlayerState.url);
    }
    const url = URL.createObjectURL(file);
    setVideoPlayerState({ url, fileName: videoFileName, startSeconds, personName });
  };

  const handleExportZip = async () => {
    if (matches.length === 0) return;
    setIsExporting(true);
    try {
      const entries: Array<{ name: string; data: Uint8Array }> = [];
      const usedPerFolder = new Map<string, Set<string>>();

      for (const person of people) {
        const conf = confidentByPerson.get(person.id) ?? [];
        const poss = includePossibleInExport ? possibleByPerson.get(person.id) ?? [] : [];
        const allForPerson = [...conf, ...poss];
        if (allForPerson.length === 0) continue;

        const baseFolder = sanitizeFolderName(person.name);
        for (const m of allForPerson) {
          const blob = sourceBlobsRef.current.get(m.sourceItem.id);
          if (!blob || blob.size === 0) continue;
          const folder = m.status === 'possible' ? `${baseFolder}/Possible` : baseFolder;
          const used = usedPerFolder.get(folder) ?? new Set<string>();
          usedPerFolder.set(folder, used);

          let nm = m.sourceItem.fileName;
          let counter = 1;
          while (used.has(nm.toLowerCase())) {
            const dot = m.sourceItem.fileName.lastIndexOf('.');
            nm =
              dot >= 0
                ? `${m.sourceItem.fileName.slice(0, dot)}_${counter}${m.sourceItem.fileName.slice(dot)}`
                : `${m.sourceItem.fileName}_${counter}`;
            counter += 1;
          }
          used.add(nm.toLowerCase());
          entries.push({
            name: `${folder}/${nm}`,
            data: new Uint8Array(await blob.arrayBuffer()),
          });
        }
      }

      const csvText = buildFindPeopleCsv(matches, people, includePossibleInExport);
      entries.push({
        name: 'matches.csv',
        data: new TextEncoder().encode(csvText),
      });

      const zipBlob = createZipBlob(entries);
      triggerBlobDownload(zipBlob, 'FaceNest_Find_People.zip');
      setNotice(`Exported ${entries.length - 1} matched file(s) plus matches.csv.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'ZIP export failed.');
    } finally {
      setIsExporting(false);
    }
  };

  const handleRenamePerson = (personId: string, nextNameRaw: string) => {
    const nextName = nextNameRaw.trim();
    if (!nextName) return;
    setPeople((prev) =>
      prev.map((p) => (p.id === personId ? { ...p, name: nextName } : p))
    );
    setNotice(`Renamed person to "${nextName}".`);
    setIsEditingSquareName(false);
  };

  const handleDownloadSingleSource = async (
    entry: FindMatchEntry,
    withSquares: boolean
  ) => {
    const blob = sourceBlobsRef.current.get(entry.sourceItem.id);
    if (!blob || blob.size === 0) {
      setError('Image data is no longer available in memory. Rescan to download.');
      return;
    }
    const baseName = entry.sourceItem.fileName.replace(/\.[^.]+$/, '');
    if (!withSquares) {
      triggerBlobDownload(blob, entry.sourceItem.fileName);
      setNotice(`Downloaded ${entry.sourceItem.fileName} without squares.`);
      return;
    }

    try {
      const sourceMatches = matchesBySourceId.get(entry.sourceItem.id) ?? [entry];
      const canvas = document.createElement('canvas');
      let drawnW = 0;
      let drawnH = 0;
      const drawWith = (src: CanvasImageSource, w: number, h: number) => {
        drawnW = w;
        drawnH = h;
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas unavailable.');
        ctx.drawImage(src, 0, 0, w, h);

        const strokeW = Math.max(2, Math.round(Math.max(w, h) * 0.004));
        const fontSize = Math.max(12, Math.round(Math.max(w, h) * 0.022));
        ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
        ctx.textBaseline = 'top';

        for (const m of sourceMatches) {
          const [nx1, ny1, nx2, ny2] = m.bboxNorm;
          const x = nx1 * w;
          const y = ny1 * h;
          const bw = Math.max(8, (nx2 - nx1) * w);
          const bh = Math.max(8, (ny2 - ny1) * h);
          const isPossible = m.status === 'possible';
          const color = isPossible ? '#F59E0B' : '#9A3B26';

          ctx.strokeStyle = color;
          ctx.lineWidth = strokeW;
          ctx.strokeRect(x, y, bw, bh);

          const pName = personNameMap.get(m.personId) ?? 'Match';
          const label = `${pName} ${(m.score * 100).toFixed(0)}%`;
          const padX = Math.max(4, Math.round(fontSize * 0.35));
          const padY = Math.max(2, Math.round(fontSize * 0.2));
          const textW = ctx.measureText(label).width;
          const labelW = textW + padX * 2;
          const labelH = fontSize + padY * 2;
          const ly = y - labelH >= 0 ? y - labelH : y;
          const lx = Math.max(0, Math.min(w - labelW, x));

          ctx.fillStyle = color;
          ctx.fillRect(lx, ly, labelW, labelH);
          ctx.fillStyle = isPossible ? '#111111' : '#FFFFFF';
          ctx.fillText(label, lx + padX, ly + padY);
        }
      };

      if (typeof createImageBitmap === 'function') {
        const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }).catch(() =>
          createImageBitmap(blob)
        );
        try {
          drawWith(bmp, bmp.width, bmp.height);
        } finally {
          bmp.close();
        }
      } else {
        const url = URL.createObjectURL(blob);
        try {
          const img = await new Promise<HTMLImageElement>((resolve, reject) => {
            const el = new Image();
            el.onload = () => resolve(el);
            el.onerror = () => reject(new Error('Could not load image for export.'));
            el.src = url;
          });
          drawWith(img, img.naturalWidth, img.naturalHeight);
        } finally {
          URL.revokeObjectURL(url);
        }
      }

      const outBlob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, 'image/jpeg', 0.92)
      );
      canvas.width = 0;
      canvas.height = 0;
      if (!outBlob || drawnW <= 0 || drawnH <= 0) {
        throw new Error('Could not create image with squares.');
      }
      triggerBlobDownload(outBlob, `${baseName}_with_squares.jpg`);
      setNotice(`Downloaded ${baseName}_with_squares.jpg.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not download image with squares.');
    }
  };

  return (
    <div className="space-y-8">
      <div className="space-y-2 max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
          On-device search
        </p>
        <h1 className="fn-serif text-3xl sm:text-4xl font-medium tracking-tight">
          Find People
        </h1>
        <p className="text-sm text-[var(--fn-muted)] leading-relaxed">
          Add reference photos for specific people, then search across photos, folders, PDFs, and videos together — completely privately on your device.
        </p>
      </div>

      {error && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[var(--fn-accent)] px-4 py-3 text-sm flex flex-wrap items-center justify-between gap-3">
          <span>{error}</span>
          {!isScanning && queuedFiles.length > 0 && people.length > 0 && (
            <button
              type="button"
              onClick={() => {
                setError(null);
                void handleStartSearch(true);
              }}
              className="px-3 py-1.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer shrink-0"
            >
              Retry
            </button>
          )}
        </div>
      )}
      {notice && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[#2E7D4F] px-4 py-3 text-sm">
          {notice}
        </div>
      )}

      {/* 1. Target People */}
      <section className="fn-card p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="fn-serif text-xl font-medium">1. People to find</h2>
            <p className="text-xs text-[var(--fn-muted)]">
              Add any number of people with 1 or more reference photos. If a photo has several faces, all are selected by default so you can name or untick each person.
            </p>
          </div>
          {people.length > 0 && (
            <button
              type="button"
              onClick={() => {
                clearSavedFindPeople();
                setPeople([]);
                setNotice('Cleared saved target people.');
              }}
              className="text-xs text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
            >
              Clear all people
            </button>
          )}
        </div>

        <div className="flex flex-col sm:flex-row gap-2.5">
          <input
            type="text"
            value={newPersonName}
            onChange={(e) => setNewPersonName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && newPersonName.trim()) {
                newRefInputRef.current?.click();
              }
            }}
            placeholder="Person's name (e.g. Priya, Grandpa, Arjun)"
            className="flex-1 px-3 py-2.5 bg-[var(--fn-bg)] border border-[var(--fn-border)] text-sm focus:outline-none focus:border-[var(--fn-accent)]"
          />
          <input
            ref={newRefInputRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            className="hidden"
            onChange={(e: ChangeEvent<HTMLInputElement>) => {
              const list = e.target.files ? Array.from(e.target.files) : [];
              e.target.value = '';
              if (list.length > 0) void handleAddPerson(list);
            }}
          />
          <input
            ref={addMoreRefInputRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            className="hidden"
            onChange={(e: ChangeEvent<HTMLInputElement>) => {
              const list = e.target.files ? Array.from(e.target.files) : [];
              e.target.value = '';
              const pid = addMoreTargetIdRef.current;
              const target = people.find((p) => p.id === pid);
              if (target && list.length > 0) {
                void attachReferenceFiles(target.id, target.name, list);
              }
            }}
          />
          <button
            type="button"
            disabled={!newPersonName.trim() || addingRefFor !== null}
            onClick={() => newRefInputRef.current?.click()}
            className="px-4 py-2.5 min-h-[44px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            {addingRefFor !== null ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <UserPlus className="w-3.5 h-3.5" />}
            Add with photo(s)
          </button>
          <button
            type="button"
            disabled={!newPersonName.trim() || addingRefFor !== null}
            onClick={async () => {
              const { files, notice: n } = await readFilesFromClipboardButton(['images'], 'ref');
              if (n) setNotice(n);
              if (files.length > 0) void handleAddPerson(files);
            }}
            className="px-3.5 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <ClipboardPaste className="w-3.5 h-3.5" /> Paste photo
          </button>
        </div>

        <div
          tabIndex={0}
          onPaste={(e) => {
            if (!newPersonName.trim()) return;
            const pasted = extractFilesFromClipboardEvent(e, 'ref');
            if (pasted.length > 0) {
              e.preventDefault();
              void handleAddPerson(pasted);
            }
          }}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const dropped = extractDroppedFiles(e);
            if (dropped.length === 0) return;
            if (!newPersonName.trim()) {
              setError('Enter the person\'s name above before dropping a reference photo.');
              return;
            }
            void handleAddPerson(dropped);
          }}
          className="border border-dashed border-[var(--fn-border)] px-3 py-2 text-[11px] text-[var(--fn-muted)] flex flex-wrap items-center justify-between gap-2"
        >
          <span>Drag &amp; drop or press Ctrl+V to add reference photos.</span>
          {knownPeopleList.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span>Remembered:</span>
              {knownPeopleList.slice(0, 6).map((kp) => {
                const alreadyAdded = people.some((p) => p.name.toLowerCase() === kp.name.toLowerCase());
                return (
                  <button
                    key={kp.id}
                    type="button"
                    disabled={alreadyAdded}
                    onClick={() => {
                      setPeople((prev) => [
                        ...prev,
                        {
                          id: `kp_fp_${kp.id}_${Date.now()}`,
                          name: kp.name,
                          references: [],
                          confirmedEmbeddings: [kp.embedding],
                          rejectedEmbeddings: [],
                          createdAt: Date.now(),
                        },
                      ]);
                      setNotice(`Added remembered person "${kp.name}".`);
                    }}
                    className="px-2 py-0.5 border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] text-[var(--fn-ink)] disabled:opacity-40 cursor-pointer"
                  >
                    + {kp.name}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {people.length > 0 && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {people.map((person) => {
              const hasWarning = person.references.some((r) => r.warnings.length > 0);
              const refConsistency = checkPersonReferenceConsistency(person);
              const learnedCount = person.confirmedEmbeddings.length + person.rejectedEmbeddings.length;
              return (
                <div
                  key={person.id}
                  className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3.5 space-y-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="fn-serif text-lg font-medium truncate">{person.name}</h3>
                      <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                        {person.references.length} reference{person.references.length === 1 ? '' : 's'}
                        {learnedCount > 0
                          ? ` · +${person.confirmedEmbeddings.length} / −${person.rejectedEmbeddings.length} learned`
                          : ''}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setPeople((prev) => prev.filter((p) => p.id !== person.id))}
                      aria-label={`Remove ${person.name}`}
                      className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {person.references.map((ref) => (
                      <div key={ref.id} className="relative group">
                        <div
                          className={`w-14 h-14 overflow-hidden border bg-[var(--fn-card)] ${
                            ref.warnings.length > 0 ? 'border-amber-500 border-2' : 'border-[var(--fn-border)]'
                          }`}
                          title={ref.warnings.length > 0 ? ref.warnings.join(' ') : ref.fileName}
                        >
                          {ref.cropDataUrl ? (
                            <img src={ref.cropDataUrl} alt={person.name} className="w-full h-full object-cover" />
                          ) : (
                            <div className="w-full h-full flex items-center justify-center text-[10px] text-[var(--fn-muted)]">
                              Ref
                            </div>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            setPeople((prev) =>
                              prev.map((p) =>
                                p.id === person.id
                                  ? { ...p, references: p.references.filter((r) => r.id !== ref.id) }
                                  : p
                              )
                            )
                          }
                          aria-label="Remove reference photo"
                          className="absolute -top-1.5 -right-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] rounded-full p-0.5 opacity-0 group-hover:opacity-100 fn-transition cursor-pointer"
                        >
                          <X className="w-2.5 h-2.5" />
                        </button>
                      </div>
                    ))}

                    <button
                      type="button"
                      disabled={addingRefFor === person.id}
                      onClick={() => {
                        addMoreTargetIdRef.current = person.id;
                        addMoreRefInputRef.current?.click();
                      }}
                      className="w-14 h-14 border border-dashed border-[var(--fn-border)] hover:border-[var(--fn-accent)] flex flex-col items-center justify-center gap-0.5 text-[10px] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                    >
                      {addingRefFor === person.id ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Plus className="w-3.5 h-3.5" />
                      )}
                      Add
                    </button>
                  </div>

                  {hasWarning && (
                    <p className="text-[11px] text-amber-700 dark:text-amber-400 flex items-start gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>
                        {person.references.find((r) => r.warnings.length > 0)?.warnings[0]}
                      </span>
                    </p>
                  )}

                  {refConsistency.hasMismatch && refConsistency.warning && (
                    <div
                      role="alert"
                      className="border border-amber-500/60 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-800 dark:text-amber-300 flex items-start gap-1.5"
                    >
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{refConsistency.warning}</span>
                    </div>
                  )}

                  {learnedCount > 0 && (
                    <button
                      type="button"
                      onClick={() =>
                        setPeople((prev) =>
                          prev.map((p) =>
                            p.id === person.id
                              ? { ...p, confirmedEmbeddings: [], rejectedEmbeddings: [] }
                              : p
                          )
                        )
                      }
                      className="text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                    >
                      Reset learned choices
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 2. Search In + Options */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 fn-card p-6 space-y-5">
          <div className="space-y-1">
            <h2 className="fn-serif text-xl font-medium">2. Search in</h2>
            <p className="text-xs text-[var(--fn-muted)]">
              Combine photos, entire folders, PDFs (every page), and videos (or video folders) in one search.
            </p>
          </div>

          <input
            ref={photosInputRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={folderInputRef}
            type="file"
            multiple
            webkitdirectory=""
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={pdfsInputRef}
            type="file"
            accept="application/pdf,.pdf"
            multiple
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={videosInputRef}
            type="file"
            accept="video/*,.mp4,.mov,.mkv,.avi,.webm,.m4v,.3gp"
            multiple
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />

          <input
            ref={zipInputRef}
            type="file"
            accept=".zip,application/zip"
            multiple
            className="hidden"
            onChange={(e) => {
              void appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
            <button
              type="button"
              onClick={() => photosInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-4 h-4 text-[var(--fn-accent)]" />
              Photos
            </button>
            <button
              type="button"
              onClick={() => folderInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <FolderOpen className="w-4 h-4 text-[var(--fn-accent)]" />
              Folder
            </button>
            <button
              type="button"
              onClick={() => pdfsInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <FileText className="w-4 h-4 text-[var(--fn-accent)]" />
              PDFs
            </button>
            <button
              type="button"
              onClick={() => videosInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <Film className="w-4 h-4 text-[var(--fn-accent)]" />
              Videos
            </button>
            <button
              type="button"
              onClick={() => zipInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer col-span-2 sm:col-span-1"
            >
              <Upload className="w-4 h-4 text-[var(--fn-accent)]" />
              ZIP
            </button>
          </div>

          <div
            tabIndex={0}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const files = extractDroppedFiles(e);
              if (files.length > 0) void appendSearchFiles(files);
            }}
            onPaste={(e) => {
              const files = extractFilesFromClipboardEvent(e, 'search');
              if (files.length > 0) {
                e.preventDefault();
                void appendSearchFiles(files);
              }
            }}
            className="border border-dashed border-[var(--fn-border)] bg-[var(--fn-bg)] px-3 py-2.5 text-[11px] text-[var(--fn-muted)] flex flex-wrap items-center justify-between gap-2"
          >
            <span>
              Drag &amp; drop files here or paste images (Ctrl+V). {buildUnsupportedPasteNote(['images', 'videos', 'pdfs', 'zips'])}
            </span>
            <button
              type="button"
              onClick={async () => {
                const { files, notice: n } = await readFilesFromClipboardButton(['images', 'videos', 'pdfs', 'zips'], 'search');
                if (n) setNotice(n);
                if (files.length > 0) void appendSearchFiles(files);
              }}
              className="px-2.5 py-1 border border-[var(--fn-border)] bg-[var(--fn-surface)] hover:border-[var(--fn-accent)] text-[var(--fn-ink)] font-medium inline-flex items-center gap-1 cursor-pointer"
            >
              <ClipboardPaste className="w-3 h-3" /> Paste
            </button>
          </div>

          {queueStats.total > 0 && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums">
              <div className="flex flex-wrap gap-x-3 gap-y-1">
                <span><strong>{queueStats.images}</strong> photo(s)</span>
                <span><strong>{queueStats.pdfs}</strong> PDF(s)</span>
                <span><strong>{queueStats.videos}</strong> video(s)</span>
                <span className="text-[var(--fn-muted)]">({formatBytes(queueStats.bytes)})</span>
              </div>
              <button
                type="button"
                disabled={isScanning}
                onClick={() => setQueuedFiles([])}
                className="text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer disabled:opacity-40"
              >
                Clear queue
              </button>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              disabled={isScanning || people.length === 0 || queuedFiles.length === 0}
              onClick={() => void handleStartSearch()}
              className="px-5 py-2.5 min-h-[44px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
            >
              {isScanning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
              {isScanning ? 'Searching...' : 'Find people'}
            </button>
            {isScanning && (
              <>
                <button
                  type="button"
                  onClick={() => {
                    const next = !pauseScanRef.current;
                    pauseScanRef.current = next;
                    setIsPaused(next);
                    // Reflect pause immediately (< 1s) in the progress panel.
                    setScanProgress((prev) =>
                      prev
                        ? {
                            ...prev,
                            label: next ? 'Paused' : 'Resuming...',
                            message: next ? 'Paused. Tap Resume to continue.' : prev.message,
                          }
                        : prev
                    );
                  }}
                  className="px-4 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  {isPaused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                  {isPaused ? 'Resume' : 'Pause'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    pauseScanRef.current = false;
                    setIsPaused(false);
                    cancelScanRef.current = true;
                  }}
                  className="px-4 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                >
                  Stop
                </button>
              </>
            )}
          </div>

          {scanProgress && (
            <div className="space-y-2">
              <ProgressPanel
                label={isPaused ? 'Paused' : scanProgress.label}
                message={scanProgress.message}
                done={scanProgress.done}
                total={scanProgress.total}
                elapsedSeconds={scanProgress.elapsedSeconds}
              />
              <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                Running with {scanProgress.workerCount} parallel helper{scanProgress.workerCount === 1 ? '' : 's'}{' '}
                {scanProgress.crossOriginIsolated ? '(fast multi-core mode)' : '(standard mode)'}
              </p>
            </div>
          )}

          {lastEngineSummary && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3 py-2 text-[11px] text-[var(--fn-muted)] flex flex-wrap items-center gap-x-3 gap-y-1 tabular-nums">
              <span><strong className="text-[var(--fn-ink)]">Speed:</strong> {lastEngineSummary.speedProfile === 'fast' ? 'Fast' : 'Balanced'}</span>
              <span><strong className="text-[var(--fn-ink)]">Retry close-up:</strong> {lastEngineSummary.retryCloseup ? 'On' : 'Off'}</span>
              <span><strong className="text-[var(--fn-ink)]">Crowd tiles:</strong> {lastEngineSummary.crowdMode ? 'On' : 'Off'}</span>
              <span><strong className="text-[var(--fn-ink)]">Graphics:</strong> {lastEngineSummary.provider}{lastEngineSummary.fallbackReason ? ` (fallback: ${lastEngineSummary.fallbackReason})` : ''}</span>
              <span>{lastEngineSummary.workers} worker(s) · {lastEngineSummary.threads} thread(s) · {lastEngineSummary.elapsedSeconds.toFixed(1)}s</span>
              {lastEngineSummary.failedFiles > 0 && (
                <span className="text-amber-700 dark:text-amber-400">{lastEngineSummary.failedFiles} unreadable skipped</span>
              )}
            </div>
          )}

          {videoScanSummaries.length > 0 && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-1.5 text-xs">
              <p className="text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)] flex items-center gap-1.5">
                <Film className="w-3.5 h-3.5" />
                Video scan summary
              </p>
              <div className="space-y-1">
                {videoScanSummaries.map((vs, idx) => (
                  <div
                    key={`${vs.fileName}_${idx}`}
                    className="flex flex-wrap items-center justify-between gap-2 text-[11px] tabular-nums border-t border-[var(--fn-border)]/60 pt-1 first:border-t-0 first:pt-0"
                  >
                    <span className="font-medium truncate max-w-[260px]" title={vs.fileName}>
                      {vs.fileName}
                    </span>
                    <span className="text-[var(--fn-muted)]">
                      {vs.fps} fps · {vs.scannedFrames}/{vs.expectedFrames} frames scanned ·{' '}
                      {vs.durationSeconds.toFixed(1)}s ·{' '}
                      <strong className="text-[var(--fn-ink)]">{vs.facesFound}</strong> face
                      {vs.facesFound === 1 ? '' : 's'} found
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {isScanning && liveScanPreview && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium truncate">
                  Live: {liveScanPreview.fileName}
                </span>
                <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                  {liveScanPreview.label}
                </span>
              </div>
              <div className="flex justify-center bg-black/10 p-1">
                <div className="relative inline-block max-w-full">
                  <img
                    src={liveScanPreview.url}
                    alt={liveScanPreview.fileName}
                    className="max-h-64 w-auto h-auto block"
                    decoding="async"
                    onError={handleLivePreviewError}
                  />
                  {showSquares && liveScanPreview.faceBoxes.map((box, i) => (
                    <FaceBoxOverlay
                      key={i}
                      bboxNorm={box.bboxNorm}
                      label={box.label}
                      variant={box.variant}
                    />
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Options Sidebar */}
        <aside className="lg:col-span-5 fn-card p-6 space-y-5">
          <div className="flex items-center gap-2 text-sm font-medium">
            <SlidersHorizontal className="w-4 h-4 text-[var(--fn-accent)]" />
            <span>Search options</span>
          </div>

          <label className="flex items-start gap-2.5 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={crowdTilesEnabled}
              onChange={(e) => setCrowdTilesEnabled(e.target.checked)}
              className="mt-0.5 accent-[var(--fn-accent)]"
            />
            <span>
              <span className="font-medium block">Scan big images in overlapping tiles</span>
              <span className="text-[var(--fn-muted)]">Detects small faces in large group photos and 100+ face crowds.</span>
            </span>
          </label>

          <div className="space-y-1.5">
            <label className="text-xs font-medium block">Video check rate</label>
            <div className="grid grid-cols-3 gap-1.5 text-[11px]">
              {[
                { fps: 1, label: '1 fps (fast)' },
                { fps: 2, label: '2 fps (default)' },
                { fps: 4, label: '4 fps (denser)' },
              ].map((opt) => (
                <button
                  key={opt.fps}
                  type="button"
                  onClick={() => setVideoFps(opt.fps)}
                  className={`py-2 border text-center cursor-pointer ${
                    videoFps === opt.fps
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)] font-medium'
                      : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-[var(--fn-muted)]">
              Use 4 fps to catch brief appearances; 2 fps balances speed and accuracy.
            </p>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-medium block">Speed mode</label>
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              {(['fast', 'responsive'] as SpeedProfile[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setSpeedProfile(mode)}
                  className={`py-2 border capitalize cursor-pointer ${
                    speedProfile === mode
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)] font-medium'
                      : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 pt-2 border-t border-[var(--fn-border)]">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium">How sure should FaceNest be?</span>
              <span className="fn-serif text-lg tabular-nums text-[var(--fn-accent)]">
                {confidentThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.35}
              max={0.75}
              step={0.01}
              value={confidentThreshold}
              onChange={(e) => setConfidentThreshold(Number(e.target.value))}
              className="w-full fn-range cursor-pointer"
            />
            <div className="flex items-center justify-between text-[11px] text-[var(--fn-muted)]">
              <span>Show more matches</span>
              <span>Only sure matches</span>
            </div>
            <p className="text-[11px] text-[var(--fn-muted)]">
              Results stay frozen after scanning. Adjust this slider, then tap &ldquo;Re-check matches&rdquo; to preview changes while keeping all your decisions.
            </p>
            {frozenMatches.length > 0 && (
              <button
                type="button"
                disabled={isApplyingAction || isScanning}
                onClick={handlePreviewRecheck}
                className={`mt-1.5 w-full min-h-[40px] px-3 py-1.5 text-xs font-medium border cursor-pointer disabled:opacity-40 ${
                  strictnessChangedSinceFreeze
                    ? 'border-[var(--fn-accent)] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                    : 'border-[var(--fn-border)] bg-[var(--fn-surface)] hover:border-[var(--fn-accent)]'
                }`}
              >
                Re-check matches{strictnessChangedSinceFreeze ? ` (${strictnessAtFreeze.toFixed(2)} → ${confidentThreshold.toFixed(2)})` : ''}
              </button>
            )}
          </div>
        </aside>
      </section>

      {/* Reopened History Entry with saved previews and decisions */}
      {reopenedHistory?.findPayload && (() => {
        const hRows = reopenedHistory.findPayload.matches;
        const hPendingIdx = hRows
          .map((r, i) => (r.decision !== 'confirmed' && r.decision !== 'rejected' ? i : -1))
          .filter((i) => i >= 0);
        const hConfirmedCount = hRows.filter((r) => r.decision === 'confirmed').length;
        const hRejectedCount = hRows.filter((r) => r.decision === 'rejected').length;
        const hTotal = hRows.length;
        return (
        <section className="fn-card p-5 space-y-4 border border-[var(--fn-accent)]/50">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
                Saved search from History
              </p>
              <h2 className="fn-serif text-2xl font-medium mt-0.5">{reopenedHistory.title}</h2>
              <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                Total: <strong className="text-[var(--fn-ink)]">{hTotal}</strong> · Pending: <strong className="text-[var(--fn-ink)]">{hPendingIdx.length}</strong> · Confirmed: <strong className="text-[#2E7D4F]">{hConfirmedCount}</strong> · Rejected: <strong className="text-rose-600">{hRejectedCount}</strong>
              </p>
              <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                {reopenedHistory.findPayload.totalSources} / {reopenedHistory.findPayload.totalFiles} item(s) checked
                {reopenedHistory.findPayload.status && reopenedHistory.findPayload.status !== 'completed'
                  ? ` · ${reopenedHistory.findPayload.status}`
                  : ''}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {hPendingIdx.length > 0 && (
                <>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleHistoryMatchDecision(hPendingIdx, 'confirmed', 'saved search pending')}
                    className="min-h-[40px] px-3 py-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer disabled:opacity-40 tabular-nums"
                  >
                    Confirm all pending ({hPendingIdx.length})
                  </button>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleHistoryMatchDecision(hPendingIdx, 'rejected', 'saved search pending')}
                    className="min-h-[40px] px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium cursor-pointer disabled:opacity-40 tabular-nums"
                  >
                    Reject all pending ({hPendingIdx.length})
                  </button>
                </>
              )}
              {lastBulkFeedbackUndo && (
                <button
                  type="button"
                  disabled={isApplyingAction}
                  onClick={handleUndoBulkFeedback}
                  className="min-h-[40px] px-3 py-1.5 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  <Undo2 className="w-3.5 h-3.5" /> Undo
                </button>
              )}
              {(reopenedHistory.findPayload.status !== 'completed' ||
                reopenedHistory.findPayload.totalSources < reopenedHistory.findPayload.totalFiles) && (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      if (queuedFiles.length === 0) {
                        setError(
                          'Your browser lost access to the selected files after closing or reloading. Tap "Reselect" to pick the files again and continue searching.'
                        );
                        return;
                      }
                      void handleStartSearch();
                    }}
                    className="min-h-[44px] px-3.5 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
                  >
                    Resume
                  </button>
                  <button
                    type="button"
                    onClick={() => photosInputRef.current?.click()}
                    className="min-h-[44px] px-3.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium cursor-pointer"
                  >
                    Reselect
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={() => setReopenedHistory(null)}
                className="min-h-[44px] px-3 py-1.5 border border-[var(--fn-border)] text-xs cursor-pointer"
              >
                Close saved view
              </button>
            </div>
          </div>
          {hRows.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">No matches were saved in this search yet.</p>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
              {hRows.map((hm, idx) => (
                <div
                  key={hm.matchId ?? `${hm.sourceId}_${hm.personId}_${hm.faceIndex ?? idx}`}
                  className={`border bg-[var(--fn-surface)] overflow-hidden flex flex-col ${
                    hm.decision === 'confirmed'
                      ? 'border-[#2E7D4F]/70'
                      : hm.decision === 'rejected'
                        ? 'border-rose-500/50 opacity-75'
                        : hm.tier === 'possible'
                          ? 'border-amber-500/60'
                          : 'border-[var(--fn-border)]'
                  }`}
                >
                  {(() => {
                    const rowKey = hm.matchId ?? `${hm.sourceId}_${hm.personId}_${hm.faceIndex ?? idx}`;
                    const histSrc = hm.previewDataUrl || hm.thumbDataUrl;
                    const histFailed = failedPreviewIds.has(`reopen:${rowKey}`);
                    return histSrc && !histFailed ? (
                      <img
                        src={histSrc}
                        alt={hm.fileName}
                        className="w-full aspect-[4/3] object-cover bg-black/5"
                        loading="lazy"
                        decoding="async"
                        onError={() =>
                          setFailedPreviewIds((prev) => {
                            if (prev.has(`reopen:${rowKey}`)) return prev;
                            const next = new Set(prev);
                            next.add(`reopen:${rowKey}`);
                            return next;
                          })
                        }
                      />
                    ) : (
                      <div className="w-full aspect-[4/3] flex items-center justify-center text-[11px] text-[var(--fn-muted)] bg-black/5 px-2 text-center">
                        Preview unavailable
                      </div>
                    );
                  })()}
                  <div className="p-2 text-[11px] space-y-1 flex-1 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-medium truncate">{hm.personName}</span>
                        <span className="tabular-nums text-[var(--fn-accent)]">{Math.round(hm.score * 100)}%</span>
                      </div>
                      <p className="text-[10px] text-[var(--fn-muted)] truncate">{hm.fileName}</p>
                      <p className="text-[10px]">
                        {hm.tier === 'possible' ? 'Maybe' : 'Sure'}
                        {hm.decision === 'confirmed' ? ' · Confirmed' : hm.decision === 'rejected' ? ' · Rejected' : ' · Pending'}
                      </p>
                    </div>
                    <div className="flex gap-1 pt-1">
                      <button
                        type="button"
                        disabled={isApplyingAction || hm.decision === 'confirmed'}
                        onClick={() => handleHistoryMatchDecision([idx], 'confirmed', hm.personName)}
                        className="flex-1 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium cursor-pointer disabled:opacity-40"
                      >
                        Confirm
                      </button>
                      <button
                        type="button"
                        disabled={isApplyingAction || hm.decision === 'rejected'}
                        onClick={() => handleHistoryMatchDecision([idx], 'rejected', hm.personName)}
                        className="flex-1 py-1 border border-[var(--fn-border)] text-[10px] font-medium cursor-pointer disabled:opacity-40"
                      >
                        Reject
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
        );
      })()}

      {/* 3. Results */}
      {scannedSources.length > 0 && (
        <section className="pt-6 border-t border-[var(--fn-border)] space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
            <div className="space-y-1.5">
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
                Results (Frozen — decisions never move other matches)
              </p>
              <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
                <h2 className="fn-serif text-2xl sm:text-3xl font-medium tabular-nums">
                  {matchCounts.total} total
                </h2>
                <span className="text-xs sm:text-sm tabular-nums text-[var(--fn-ink)]">
                  Pending: <strong>{matchCounts.pending}</strong>
                  <span className="text-[var(--fn-muted)]"> ({matchCounts.surePending} sure · {matchCounts.maybePending} maybe)</span>
                </span>
                <span className="text-xs sm:text-sm tabular-nums text-[#2E7D4F]">
                  Confirmed: <strong>{matchCounts.confirmed}</strong>
                </span>
                <span className="text-xs sm:text-sm tabular-nums text-rose-600">
                  Rejected: <strong>{matchCounts.rejected}</strong>
                </span>
                <span className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                  ({matchCounts.pending} + {matchCounts.confirmed} + {matchCounts.rejected} = {matchCounts.total})
                </span>
              </div>
              <p className="text-[11px] text-[var(--fn-muted)]">
                Global Confirm all / Reject all buttons ignore the active tab filter and include matches not yet loaded on screen.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => setShowSquares((v) => !v)}
                className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                {showSquares ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                {showSquares ? 'Hide squares' : 'Show squares'}
              </button>
              <button
                type="button"
                disabled={isApplyingAction || isScanning}
                onClick={handlePreviewRecheck}
                className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Re-check matches
              </button>
              {lastBulkFeedbackUndo && (
                <button
                  type="button"
                  disabled={isApplyingAction}
                  onClick={handleUndoBulkFeedback}
                  className="px-3 py-2 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                  Undo: {lastBulkFeedbackUndo.label}
                </button>
              )}
              {matchCounts.pending > 0 && (
                <>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleBulkFeedback(pendingMatchesAll, 'confirmed', 'all Pending (filters ignored)')}
                    className="px-3 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                  >
                    <Check className="w-3.5 h-3.5" />
                    Confirm all pending ({matchCounts.pending})
                  </button>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleBulkFeedback(pendingMatchesAll, 'rejected', 'all Pending (filters ignored)')}
                    className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                  >
                    <X className="w-3.5 h-3.5" />
                    Reject all pending ({matchCounts.pending})
                  </button>
                </>
              )}
              {matchCounts.surePending > 0 && matchCounts.maybePending > 0 && (
                <>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleBulkFeedback(surePendingAll, 'confirmed', 'all Sure pending (filters ignored)')}
                    className="px-3 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                  >
                    <Check className="w-3.5 h-3.5" />
                    Confirm all Sure ({matchCounts.surePending})
                  </button>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleBulkFeedback(surePendingAll, 'rejected', 'all Sure pending (filters ignored)')}
                    className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                  >
                    <X className="w-3.5 h-3.5" />
                    Reject all Sure ({matchCounts.surePending})
                  </button>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleBulkFeedback(maybePendingAll, 'confirmed', 'all Maybe pending (filters ignored)')}
                    className="px-3 py-2 border border-amber-500/70 bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                  >
                    <Check className="w-3.5 h-3.5" />
                    Confirm all Maybe ({matchCounts.maybePending})
                  </button>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => handleBulkFeedback(maybePendingAll, 'rejected', 'all Maybe pending (filters ignored)')}
                    className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                  >
                    <X className="w-3.5 h-3.5" />
                    Reject all Maybe ({matchCounts.maybePending})
                  </button>
                </>
              )}
              <label className="inline-flex items-center gap-1.5 text-xs cursor-pointer">
                <input
                  type="checkbox"
                  checked={includePossibleInExport}
                  onChange={(e) => setIncludePossibleInExport(e.target.checked)}
                  className="accent-[var(--fn-accent)]"
                />
                <span>Include Maybe in export</span>
              </label>
              <button
                type="button"
                disabled={isExporting || (totalConfidentCount === 0 && (!includePossibleInExport || totalPossibleCount === 0))}
                onClick={() => void handleExportZip()}
                className="px-4 py-2.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
              >
                {isExporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                Save ZIP + list
              </button>
            </div>
          </div>

          {/* Re-check preview panel */}
          {recheckPlan && (
            <div className="fn-card p-4 border border-[var(--fn-accent)] space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                    Re-check preview (nothing applied yet)
                  </p>
                  <p className="text-xs mt-1 tabular-nums">
                    Added: <strong>{recheckPlan.added.length}</strong> · Removed: <strong>{recheckPlan.removed.length}</strong> · Sure↔Maybe changed: <strong>{recheckPlan.tierChanged.length}</strong> · Scores updated: <strong>{recheckPlan.scoreChanged.length}</strong> · Unchanged: <strong>{recheckPlan.unchangedCount}</strong>
                  </p>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums mt-0.5">
                    Kept decisions: {recheckPlan.keptConfirmed} confirmed · {recheckPlan.keptRejected} rejected (rejected matches never return for that person).
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={handleApplyRecheck}
                    className="px-3.5 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer disabled:opacity-40"
                  >
                    Apply changes
                  </button>
                  <button
                    type="button"
                    disabled={isApplyingAction}
                    onClick={() => setRecheckPlan(null)}
                    className="px-3 py-2 border border-[var(--fn-border)] text-xs cursor-pointer disabled:opacity-40"
                  >
                    Cancel
                  </button>
                </div>
              </div>
              {(() => {
                const sample = [
                  ...recheckPlan.added,
                  ...recheckPlan.removed,
                  ...recheckPlan.tierChanged,
                  ...recheckPlan.scoreChanged,
                ].slice(0, 12);
                if (sample.length === 0) return null;
                return (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 text-[11px]">
                    {sample.map((d) => (
                      <div key={`${d.kind}_${d.matchId}`} className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-2.5 py-1.5 tabular-nums">
                        <span className="font-medium">{personNameMap.get(d.personId) ?? d.personId}</span> · <span className="truncate">{d.fileName}</span>
                        <div className="text-[10px] text-[var(--fn-muted)]">
                          {d.kind === 'added' && `New ${d.nextStatus === 'confident' ? 'Sure' : 'Maybe'} (${((d.nextScore ?? 0) * 100).toFixed(0)}%)`}
                          {d.kind === 'removed' && `Would drop from ${d.prevStatus} (${((d.prevScore ?? 0) * 100).toFixed(0)}%)`}
                          {d.kind === 'tier_changed' && `${d.prevStatus} → ${d.nextStatus} (${((d.prevScore ?? 0) * 100).toFixed(0)}% → ${((d.nextScore ?? 0) * 100).toFixed(0)}%)`}
                          {d.kind === 'score_changed' && `Score ${((d.prevScore ?? 0) * 100).toFixed(0)}% → ${((d.nextScore ?? 0) * 100).toFixed(0)}%`}
                        </div>
                      </div>
                    ))}
                  </div>
                );
              })()}
            </div>
          )}

          {allDetectedGroups.length > 0 && (
            <div className="fn-card p-4 space-y-3 border border-[var(--fn-accent)]/40 bg-[var(--fn-surface)]">
              <div>
                <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-accent)]">
                  Extra photos found by grouping all detected faces ({allDetectedGroups.length})
                </p>
                <p className="text-[11px] text-[var(--fn-muted)]">
                  Includes faces that scored below your match threshold. Nothing is added until you approve with Add all, Pick, or Reject.
                </p>
              </div>
              <div className="space-y-3">
                {allDetectedGroups.map((grp) => {
                  const isPicking = pickingAllGroupId === grp.id;
                  const addSuggestedToFrozen = (selectedRefs: typeof grp.newSuggestedFaces, decision: 'confirmed' | 'rejected') => {
                    if (selectedRefs.length === 0) return;
                    const newEntries: FindMatchEntry[] = selectedRefs.map((ref) => ({
                      id: buildFindMatchId(grp.personId, ref.sourceItem, ref.faceIndex),
                      personId: grp.personId,
                      sourceItem: ref.sourceItem,
                      faceIndex: ref.faceIndex,
                      faceCountInSource: ref.faceCountInSource,
                      bboxNorm: ref.bboxNorm,
                      score: ref.scoreToPerson,
                      rawScore: ref.scoreToPerson,
                      status: decision,
                      autoStatus: 'possible',
                      reasonTags: [],
                      blurScore: ref.blurScore,
                      faceSizePx: ref.faceSizePx,
                      embedding: ref.embedding,
                    }));
                    setFrozenMatches((prev) => {
                      const have = new Set(prev.map((m) => m.id));
                      return [...prev, ...newEntries.filter((e) => !have.has(e.id))];
                    });
                    setMatchOverrides((prev) => {
                      const next = new Map(prev);
                      for (const e of newEntries) next.set(e.id, decision);
                      return next;
                    });
                    setPeople((prev) =>
                      prev.map((p) => {
                        if (p.id !== grp.personId) return p;
                        let cur = p;
                        for (const e of newEntries) cur = applyPersonFeedback(cur, e.embedding, decision);
                        return cur;
                      })
                    );
                    setNotice(`${decision === 'confirmed' ? 'Approved' : 'Rejected'} ${newEntries.length} grouped suggestion(s) for ${grp.personName}.`);
                    setDismissedAllGroupIds((prev) => new Set(prev).add(grp.id));
                    if (isPicking) setPickingAllGroupId(null);
                  };
                  const pickedRefs = grp.newSuggestedFaces.filter((r) => pickedAllGroupKeys.has(r.key));
                  return (
                    <div key={grp.id} className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-3 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs">
                          <span className="font-medium text-sm">{grp.personName}</span>
                          <span className="text-[var(--fn-muted)] ml-2 tabular-nums">
                            {grp.newSuggestedCount} new below-threshold face(s) in group of {grp.totalFaceCount} · best {(grp.bestScore * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-1.5 text-[11px]">
                          <button
                            type="button"
                            onClick={() => addSuggestedToFrozen(grp.newSuggestedFaces, 'confirmed')}
                            className="px-2.5 py-1.5 bg-[#2E7D4F] text-white font-medium cursor-pointer"
                          >
                            Add all ({grp.newSuggestedCount})
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              if (isPicking) setPickingAllGroupId(null);
                              else {
                                setPickingAllGroupId(grp.id);
                                setPickedAllGroupKeys(new Set(grp.newSuggestedFaces.map((f) => f.key)));
                              }
                            }}
                            className="px-2.5 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] font-medium cursor-pointer"
                          >
                            {isPicking ? 'Close pick' : 'Pick'}
                          </button>
                          <button
                            type="button"
                            onClick={() => addSuggestedToFrozen(grp.newSuggestedFaces, 'rejected')}
                            className="px-2.5 py-1.5 border border-rose-500/50 text-rose-600 font-medium cursor-pointer"
                          >
                            Reject
                          </button>
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {(isPicking ? grp.newSuggestedFaces : grp.newSuggestedFaces.slice(0, 6)).map((f) => {
                          const url = resolveResultPreviewUrl(f.sourceItem.id);
                          const checked = pickedAllGroupKeys.has(f.key);
                          return (
                            <label
                              key={f.key}
                              className={`relative block w-16 h-16 overflow-hidden border bg-[var(--fn-surface)] ${isPicking ? 'cursor-pointer' : ''} ${isPicking && checked ? 'border-[var(--fn-accent)] ring-2 ring-[var(--fn-accent)]/40' : 'border-[var(--fn-border)]'}`}
                              title={`${f.sourceItem.fileName} (${(f.scoreToPerson * 100).toFixed(0)}%)`}
                            >
                              {url ? (
                                <img src={url} alt={f.sourceItem.fileName} className="w-full h-full object-cover" />
                              ) : (
                                <div className="w-full h-full flex items-center justify-center text-[9px] text-[var(--fn-muted)] p-1 text-center truncate">{f.sourceItem.fileName}</div>
                              )}
                              <span className="absolute bottom-0 right-0 bg-black/70 text-white text-[9px] px-1 tabular-nums">{(f.scoreToPerson * 100).toFixed(0)}%</span>
                              {isPicking && (
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={() =>
                                    setPickedAllGroupKeys((prev) => {
                                      const next = new Set(prev);
                                      if (next.has(f.key)) next.delete(f.key);
                                      else next.add(f.key);
                                      return next;
                                    })
                                  }
                                  className="absolute top-1 left-1 w-3.5 h-3.5 accent-[var(--fn-accent)]"
                                />
                              )}
                            </label>
                          );
                        })}
                      </div>
                      {isPicking && (
                        <button
                          type="button"
                          disabled={pickedRefs.length === 0}
                          onClick={() => addSuggestedToFrozen(pickedRefs, 'confirmed')}
                          className="px-3 py-1.5 bg-[#2E7D4F] text-white text-[11px] font-medium cursor-pointer disabled:opacity-40"
                        >
                          Confirm selected ({pickedRefs.length})
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {faceGroupSuggestions.length > 0 && (
            <div className="fn-card p-4 space-y-3 border border-[var(--fn-border)] bg-[var(--fn-surface)]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fn-muted)]">
                    Matched face groups ({faceGroupSuggestions.length})
                  </p>
                  <p className="text-[11px] text-[var(--fn-muted)]">
                    Pending faces that look like the same person are grouped together. Nothing is added until you choose Add all, Pick, or Reject.
                  </p>
                </div>
              </div>
              <div className="space-y-3">
                {faceGroupSuggestions.map((group) => {
                  const isPicking = pickingGroupId === group.id;
                  const selectedInGroup = group.matches.filter((m) =>
                    pickedGroupMatchIds.has(m.id)
                  );
                  return (
                    <div
                      key={group.id}
                      className="border border-[var(--fn-border)] bg-[var(--fn-card)] p-3 space-y-2.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0">
                          <span className="text-sm font-medium">{group.personName}</span>
                          <span className="text-[11px] text-[var(--fn-muted)] tabular-nums ml-2">
                            {group.faceCount} faces · avg {(group.avgScore * 100).toFixed(0)}% · best{' '}
                            {(group.bestScore * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 text-xs">
                          <button
                            type="button"
                            disabled={isApplyingAction}
                            onClick={() => {
                              handleBulkFeedback(
                                group.matches,
                                'confirmed',
                                `${group.personName} face group (${group.faceCount})`
                              );
                              setDismissedGroupIds((prev) => new Set(prev).add(group.id));
                              if (isPicking) setPickingGroupId(null);
                            }}
                            className="px-2.5 py-1.5 bg-[#2E7D4F] text-white text-[11px] font-medium cursor-pointer disabled:opacity-40"
                          >
                            Add all ({group.faceCount})
                          </button>
                          <button
                            type="button"
                            disabled={isApplyingAction}
                            onClick={() => {
                              if (isPicking) {
                                setPickingGroupId(null);
                              } else {
                                setPickingGroupId(group.id);
                                setPickedGroupMatchIds(new Set(group.matchIds));
                              }
                            }}
                            className="px-2.5 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[11px] font-medium cursor-pointer disabled:opacity-40"
                          >
                            {isPicking ? 'Close pick' : 'Pick'}
                          </button>
                          <button
                            type="button"
                            disabled={isApplyingAction}
                            onClick={() => {
                              handleBulkFeedback(
                                group.matches,
                                'rejected',
                                `${group.personName} face group (${group.faceCount})`
                              );
                              setDismissedGroupIds((prev) => new Set(prev).add(group.id));
                              if (isPicking) setPickingGroupId(null);
                            }}
                            className="px-2.5 py-1.5 border border-rose-500/50 text-rose-600 text-[11px] font-medium cursor-pointer disabled:opacity-40"
                          >
                            Reject
                          </button>
                        </div>
                      </div>

                      <div className="flex flex-wrap gap-2">
                        {(isPicking ? group.matches : group.matches.slice(0, 6)).map((m) => {
                          const url = resolveResultPreviewUrl(m.sourceItem.id, m.id);
                          const checked = pickedGroupMatchIds.has(m.id);
                          return (
                            <label
                              key={m.id}
                              className={`relative block w-16 h-16 overflow-hidden border bg-[var(--fn-surface)] ${
                                isPicking ? 'cursor-pointer' : ''
                              } ${
                                isPicking && checked
                                  ? 'border-[var(--fn-accent)] ring-2 ring-[var(--fn-accent)]/40'
                                  : 'border-[var(--fn-border)]'
                              }`}
                              title={`${m.sourceItem.fileName} (${(m.score * 100).toFixed(0)}%)`}
                            >
                              {url ? (
                                <img
                                  src={url}
                                  alt={m.sourceItem.fileName}
                                  className="w-full h-full object-cover"
                                />
                              ) : (
                                <div className="w-full h-full flex items-center justify-center text-[9px] text-[var(--fn-muted)] px-1 text-center truncate">
                                  {m.sourceItem.fileName}
                                </div>
                              )}
                              <span className="absolute bottom-0 right-0 bg-black/70 text-white text-[9px] px-1 tabular-nums">
                                {(m.score * 100).toFixed(0)}%
                              </span>
                              {isPicking && (
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={() => {
                                    setPickedGroupMatchIds((prev) => {
                                      const next = new Set(prev);
                                      if (next.has(m.id)) next.delete(m.id);
                                      else next.add(m.id);
                                      return next;
                                    });
                                  }}
                                  className="absolute top-1 left-1 w-3.5 h-3.5 accent-[var(--fn-accent)]"
                                />
                              )}
                            </label>
                          );
                        })}
                        {!isPicking && group.faceCount > 6 && (
                          <div className="w-16 h-16 border border-[var(--fn-border)] bg-[var(--fn-surface)] flex items-center justify-center text-[11px] text-[var(--fn-muted)] tabular-nums">
                            +{group.faceCount - 6}
                          </div>
                        )}
                      </div>

                      {isPicking && (
                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <button
                            type="button"
                            disabled={isApplyingAction || selectedInGroup.length === 0}
                            onClick={() => {
                              handleBulkFeedback(
                                selectedInGroup,
                                'confirmed',
                                `${group.personName} picked (${selectedInGroup.length})`
                              );
                              setPickingGroupId(null);
                            }}
                            className="px-3 py-1.5 bg-[#2E7D4F] text-white text-[11px] font-medium cursor-pointer disabled:opacity-40"
                          >
                            Confirm selected ({selectedInGroup.length})
                          </button>
                          <button
                            type="button"
                            onClick={() => setPickedGroupMatchIds(new Set(group.matchIds))}
                            className="text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                          >
                            Select all
                          </button>
                          <button
                            type="button"
                            onClick={() => setPickedGroupMatchIds(new Set())}
                            className="text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                          >
                            Clear
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap gap-2">
              {[
                { id: 'all' as const, label: `All (${matchCounts.total})` },
                { id: 'pending' as const, label: `Pending (${matchCounts.pending})` },
                { id: 'confident' as const, label: `Sure pending (${matchCounts.surePending})` },
                { id: 'possible' as const, label: `Maybe pending (${matchCounts.maybePending})` },
                { id: 'confirmed' as const, label: `Confirmed (${matchCounts.confirmed})` },
                { id: 'rejected' as const, label: `Rejected (${matchCounts.rejected})` },
                { id: 'not-found' as const, label: `Not found (${notFoundPeople.length})` },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveResultFilter(tab.id)}
                  className={`px-3 py-1.5 border cursor-pointer tabular-nums ${
                    activeResultFilter === tab.id
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)] font-medium'
                      : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1 border border-[var(--fn-border)] bg-[var(--fn-surface)] p-0.5">
              <button
                type="button"
                onClick={() => setResultLayout('ranked')}
                className={`px-2.5 py-1 text-[11px] font-medium cursor-pointer ${
                  resultLayout === 'ranked'
                    ? 'bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                    : 'text-[var(--fn-muted)] hover:text-[var(--fn-ink)]'
                }`}
              >
                Ranked list
              </button>
              <button
                type="button"
                onClick={() => setResultLayout('grouped')}
                className={`px-2.5 py-1 text-[11px] font-medium cursor-pointer ${
                  resultLayout === 'grouped'
                    ? 'bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                    : 'text-[var(--fn-muted)] hover:text-[var(--fn-ink)]'
                }`}
              >
                By status
              </button>
            </div>
          </div>

          {/* Not Found summary */}
          {(activeResultFilter === 'all' || activeResultFilter === 'not-found') && notFoundPeople.length > 0 && (
            <div className="fn-card p-4 space-y-2 border border-[var(--fn-border)]">
              <p className="text-xs font-medium text-[var(--fn-muted)] uppercase tracking-[0.12em]">
                Not found ({notFoundPeople.length})
              </p>
              <div className="flex flex-wrap gap-2">
                {notFoundPeople.map((p) => (
                  <span key={p.id} className="px-2.5 py-1 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-xs">
                    {p.name}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Person Albums */}
          {activeResultFilter !== 'not-found' && (
            <div className="space-y-6">
              {people.map((person) => {
                const buckets = bucketsByPerson.get(person.id) ?? {
                  surePending: [],
                  maybePending: [],
                  confirmed: [],
                  rejected: [],
                };
                const showSure = activeResultFilter === 'all' || activeResultFilter === 'pending' || activeResultFilter === 'confident';
                const showMaybe = activeResultFilter === 'all' || activeResultFilter === 'pending' || activeResultFilter === 'possible';
                const showConfirmed = activeResultFilter === 'all' || activeResultFilter === 'confirmed';
                const showRejected = activeResultFilter === 'all' || activeResultFilter === 'rejected';

                const visibleSure = showSure ? buckets.surePending : [];
                const visibleMaybe = showMaybe ? buckets.maybePending : [];
                const visibleConfirmed = showConfirmed ? buckets.confirmed : [];
                const visibleRejected = showRejected ? buckets.rejected : [];
                if (
                  visibleSure.length === 0 &&
                  visibleMaybe.length === 0 &&
                  visibleConfirmed.length === 0 &&
                  visibleRejected.length === 0
                ) {
                  return null;
                }

                const ranges = computeVideoTimeRanges(
                  matches,
                  person.id,
                  Math.max(1.6, 2.5 / videoFps)
                );

                const renderMatchCard = (m: FindMatchEntry) => {
                  const historyFallbackUrl =
                    historyPreviewByMatchId.get(m.id) ||
                    historyPreviewBySourceId.get(m.sourceItem.id);
                  const url = resolveResultPreviewUrl(m.sourceItem.id, m.id);
                  const sourceLabel =
                    m.sourceItem.sourceKind === 'pdf-page'
                      ? `PDF p.${m.sourceItem.pageNumber}`
                      : m.sourceItem.sourceKind === 'video-frame'
                        ? `Video ${formatTimecode(m.sourceItem.timestampSeconds ?? 0)}`
                        : 'Photo';
                  return (
                    <div
                      key={m.id}
                      className={`border bg-[var(--fn-surface)] overflow-hidden flex flex-col ${
                        m.status === 'confirmed'
                          ? 'border-[#2E7D4F]/70'
                          : m.status === 'rejected'
                            ? 'border-rose-500/50 opacity-75'
                            : m.status === 'possible'
                              ? 'border-amber-500/70'
                              : 'border-[var(--fn-border)]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setLightboxMatch(m);
                          setSelectedSquareId(m.id);
                          setZoomedFaceId(null);
                          setIsEditingSquareName(false);
                          setRenameDraft(personNameMap.get(m.personId) ?? '');
                        }}
                        className="relative w-full bg-black/5 overflow-hidden cursor-pointer block text-left"
                      >
                        {url ? (
                          <div className="relative w-full">
                            <img
                              src={url}
                              alt={m.sourceItem.fileName}
                              className="w-full h-auto block"
                              loading="lazy"
                              decoding="async"
                              onError={() =>
                                handlePreviewDecodeError(
                                  m.sourceItem.id,
                                  m.sourceItem.fileName,
                                  url,
                                  historyFallbackUrl
                                )
                              }
                            />
                            {showSquares &&
                              (matchesBySourceId.get(m.sourceItem.id) ?? [m]).map((sm) => {
                                const pName = personNameMap.get(sm.personId) ?? 'Match';
                                return (
                                  <FaceBoxOverlay
                                    key={sm.id}
                                    bboxNorm={sm.bboxNorm}
                                    label={`${pName} ${(sm.score * 100).toFixed(0)}%`}
                                    variant={sm.status === 'possible' ? 'possible' : 'confident'}
                                    selected={sm.id === m.id}
                                    compact
                                  />
                                );
                              })}
                          </div>
                        ) : (
                          <div className="aspect-[4/3] flex items-center justify-center text-xs text-[var(--fn-muted)] px-2 text-center">
                            {sourceBlobsRef.current.has(m.sourceItem.id)
                              ? 'Preview unavailable'
                              : 'No saved preview'}
                          </div>
                        )}
                      </button>
                      <div className="p-2.5 space-y-1.5 text-[11px] flex-1 flex flex-col justify-between">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium truncate">{m.sourceItem.videoFileName ?? m.sourceItem.fileName}</span>
                            <span className="tabular-nums font-medium text-[var(--fn-accent)] shrink-0">
                              {(m.score * 100).toFixed(0)}%
                            </span>
                          </div>
                          <div className="flex flex-wrap gap-1 text-[10px] text-[var(--fn-muted)]">
                            <span>{sourceLabel}</span>
                            {m.status === 'confirmed' && <span className="text-[#2E7D4F] font-medium">· Confirmed</span>}
                            {m.status === 'rejected' && <span className="text-rose-600 font-medium">· Rejected</span>}
                            {m.status === 'confident' && <span>· Sure</span>}
                            {m.status === 'possible' && <span className="text-amber-700 dark:text-amber-400">· Maybe</span>}
                          </div>
                          {(m.reasonTags.length > 0 || m.rawScore - m.score >= 0.02) && (
                            <div className="flex flex-wrap gap-1 text-[10px] text-amber-700 dark:text-amber-400">
                              {m.reasonTags.map((tag) => (
                                <span key={tag} className="px-1 py-0.5 bg-amber-500/10 border border-amber-500/30">
                                  {tag}
                                </span>
                              ))}
                              {m.rawScore - m.score >= 0.02 && (
                                <span
                                  className="px-1 py-0.5 bg-rose-500/10 border border-rose-500/30 text-rose-700 dark:text-rose-400 tabular-nums"
                                  title="Score reduced because this face closely resembled a rejected match"
                                >
                                  Raw {(m.rawScore * 100).toFixed(0)}% (penalized)
                                </span>
                              )}
                            </div>
                          )}
                        </div>
                        <div className="flex gap-1.5 pt-1">
                          <button
                            type="button"
                            disabled={isApplyingAction || m.status === 'confirmed'}
                            onClick={() => handleFeedback(m, 'confirmed')}
                            className="flex-1 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer disabled:opacity-40"
                          >
                            <Check className="w-3 h-3" /> Confirm
                          </button>
                          <button
                            type="button"
                            disabled={isApplyingAction || m.status === 'rejected'}
                            onClick={() => handleFeedback(m, 'rejected')}
                            className="flex-1 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] text-[10px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer disabled:opacity-40"
                          >
                            <X className="w-3 h-3" /> Reject
                          </button>
                        </div>
                        {m.sourceItem.sourceKind === 'video-frame' && m.sourceItem.videoId && (
                          <button
                            type="button"
                            onClick={() =>
                              handleJumpToVideoRange(
                                m.sourceItem.videoId!,
                                m.sourceItem.videoFileName ?? m.sourceItem.fileName,
                                m.sourceItem.timestampSeconds ?? 0,
                                person.name
                              )
                            }
                            className="w-full py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[10px] inline-flex items-center justify-center gap-1 cursor-pointer"
                          >
                            <Play className="w-2.5 h-2.5" /> Jump to {formatTimecode(m.sourceItem.timestampSeconds ?? 0)}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                };

                const renderBucket = (
                  bucketKey: string,
                  heading: string,
                  headingClass: string,
                  list: FindMatchEntry[],
                  scopeLabel: string,
                  allowBulk: boolean
                ) => {
                  if (list.length === 0) return null;
                  const limit = visibleLimitByBucket[bucketKey] ?? 24;
                  const shown = list.slice(0, limit);
                  const hiddenCount = list.length - shown.length;
                  return (
                    <div className="space-y-2 pt-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <p className={`text-[11px] uppercase tracking-[0.12em] font-medium ${headingClass}`}>
                            {heading} ({list.length})
                          </p>
                          {hiddenCount > 0 && allowBulk && (
                            <p className="text-[10px] text-[var(--fn-muted)]">
                              Showing {shown.length} of {list.length} — buttons apply to all {list.length} (including {hiddenCount} not yet shown).
                            </p>
                          )}
                        </div>
                        {allowBulk && (
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={isApplyingAction}
                              onClick={() => handleBulkFeedback(list, 'confirmed', scopeLabel)}
                              className="px-2.5 py-1 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                            >
                              <Check className="w-3 h-3" />
                              Confirm all ({list.length})
                            </button>
                            <button
                              type="button"
                              disabled={isApplyingAction}
                              onClick={() => handleBulkFeedback(list, 'rejected', scopeLabel)}
                              className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer tabular-nums disabled:opacity-40"
                            >
                              <X className="w-3 h-3" />
                              Reject all ({list.length})
                            </button>
                          </div>
                        )}
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                        {shown.map(renderMatchCard)}
                      </div>
                      {hiddenCount > 0 && (
                        <div className="flex justify-center pt-1">
                          <button
                            type="button"
                            onClick={() =>
                              setVisibleLimitByBucket((prev) => ({
                                ...prev,
                                [bucketKey]: limit + 48,
                              }))
                            }
                            className="px-4 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium cursor-pointer tabular-nums"
                          >
                            Show more ({hiddenCount} remaining)
                          </button>
                        </div>
                      )}
                    </div>
                  );
                };

                return (
                  <div key={person.id} className="fn-card p-5 space-y-4">
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[var(--fn-border)] pb-3">
                      <h3 className="fn-serif text-2xl font-medium">{person.name}</h3>
                      <span className="text-xs text-[var(--fn-muted)] tabular-nums">
                        Pending: {buckets.surePending.length + buckets.maybePending.length} ({buckets.surePending.length} sure · {buckets.maybePending.length} maybe) · Confirmed: {buckets.confirmed.length} · Rejected: {buckets.rejected.length}
                      </span>
                    </div>

                    {ranges.length > 0 && (
                      <div className="space-y-1.5">
                        <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                          Video appearances (tap to jump)
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {ranges.map((r, i) => (
                            <button
                              key={`${r.videoId}-${i}`}
                              type="button"
                              onClick={() =>
                                handleJumpToVideoRange(r.videoId, r.videoFileName, r.startSeconds, person.name)
                              }
                              className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs inline-flex items-center gap-1.5 tabular-nums cursor-pointer"
                            >
                              <Play className="w-3 h-3 text-[var(--fn-accent)]" />
                              <span className="truncate max-w-[140px]">{r.videoFileName}</span>
                              <span>
                                {formatTimecode(r.startSeconds)}
                                {r.endSeconds > r.startSeconds + 0.4 ? `–${formatTimecode(r.endSeconds)}` : ''}
                              </span>
                              <span className="text-[var(--fn-muted)]">{(r.peakScore * 100).toFixed(0)}%</span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {resultLayout === 'ranked' ? (
                      renderBucket(
                        `${person.id}_ranked`,
                        'All candidates (ranked high → low)',
                        'text-[var(--fn-muted)]',
                        sortMatchesRanked([...visibleSure, ...visibleMaybe, ...visibleConfirmed, ...visibleRejected]),
                        `${person.name} Ranked`,
                        activeResultFilter === 'pending' || activeResultFilter === 'confident' || activeResultFilter === 'possible'
                      )
                    ) : (
                      <>
                        {renderBucket(`${person.id}_sure`, 'Sure pending', 'text-[var(--fn-muted)]', visibleSure, `${person.name} Sure pending`, true)}
                        {renderBucket(`${person.id}_maybe`, 'Maybe pending', 'text-amber-700 dark:text-amber-400', visibleMaybe, `${person.name} Maybe pending`, true)}
                        {renderBucket(`${person.id}_confirmed`, 'Confirmed', 'text-[#2E7D4F]', visibleConfirmed, `${person.name} Confirmed`, false)}
                        {renderBucket(`${person.id}_rejected`, 'Rejected', 'text-rose-600', visibleRejected, `${person.name} Rejected`, false)}
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Group Reference Picker Modal */}
      {currentRefPicker && (() => {
        const selectedCount = currentRefPicker.faces.filter((c) => c.selected).length;
        return (
          <div
            className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4"
            role="dialog"
            aria-modal="true"
            aria-label="Select and name faces from group reference photo"
          >
            <div className="fn-card w-full max-w-3xl max-h-[90vh] overflow-y-auto p-5 space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                    Group reference photo · {currentRefPicker.faces.length} faces detected
                  </p>
                  <h3 className="fn-serif text-xl font-medium">
                    Name or untick faces to find in one scan
                  </h3>
                  <p className="text-xs text-[var(--fn-muted)]">
                    {currentRefPicker.file.name} · All faces are selected by default. Tap any box or checkbox to untick.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleSkipPicker(currentRefPicker)}
                  className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                  aria-label="Skip photo"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="flex justify-center bg-black/10 p-1">
                <div className="relative inline-block max-w-full">
                  <img
                    src={currentRefPicker.previewUrl}
                    alt="Group reference faces"
                    className="max-h-72 w-auto h-auto block"
                    decoding="async"
                    onError={() => handleRefPickerPreviewError(currentRefPicker)}
                  />
                  {currentRefPicker.faces.map((choice, i) => {
                    const [x1, y1, x2, y2] = choice.face.bboxNorm;
                    const hasWarn = choice.warnings.length > 0;
                    return (
                      <button
                        key={choice.face.faceIndex}
                        type="button"
                        onClick={() =>
                          updateCurrentPickerFace(choice.face.faceIndex, {
                            selected: !choice.selected,
                          })
                        }
                        title={
                          hasWarn
                            ? `${choice.name}: ${choice.warnings.join(' ')}`
                            : `${choice.selected ? 'Untick' : 'Select'} ${choice.name}`
                        }
                        style={{
                          left: `${x1 * 100}%`,
                          top: `${y1 * 100}%`,
                          width: `${Math.max(4, (x2 - x1) * 100)}%`,
                          height: `${Math.max(4, (y2 - y1) * 100)}%`,
                        }}
                        className={`absolute border-2 cursor-pointer fn-transition ${
                          choice.selected
                            ? hasWarn
                              ? 'border-amber-400 bg-amber-400/10'
                              : 'border-[var(--fn-accent)] bg-[var(--fn-accent)]/10'
                            : 'border-white/60 border-dashed bg-black/35 opacity-75'
                        }`}
                      >
                        <span
                          className={`absolute -top-5 left-0 text-[10px] font-medium px-1.5 py-0.5 leading-none whitespace-nowrap ${
                            choice.selected
                              ? 'bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                              : 'bg-black/75 text-white'
                          }`}
                        >
                          {choice.selected ? '✓ ' : ''}#{i + 1}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium tabular-nums">
                  {selectedCount} of {currentRefPicker.faces.length} selected
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setAllCurrentPickerFaces(true)}
                    className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] cursor-pointer"
                  >
                    Select all
                  </button>
                  <button
                    type="button"
                    onClick={() => setAllCurrentPickerFaces(false)}
                    className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] cursor-pointer"
                  >
                    Untick all
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 max-h-60 overflow-y-auto pr-1">
                {currentRefPicker.faces.map((choice, i) => (
                  <div
                    key={choice.face.faceIndex}
                    className={`border p-2 flex items-center gap-2.5 ${
                      choice.selected
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)]'
                        : 'border-[var(--fn-border)] bg-[var(--fn-bg)] opacity-70'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={choice.selected}
                      onChange={(e) =>
                        updateCurrentPickerFace(choice.face.faceIndex, {
                          selected: e.target.checked,
                        })
                      }
                      aria-label={`Include face ${i + 1}`}
                      className="accent-[var(--fn-accent)] shrink-0"
                    />
                    <div className="w-11 h-11 overflow-hidden border border-[var(--fn-border)] bg-[var(--fn-card)] shrink-0">
                      {choice.cropDataUrl ? (
                        <img
                          src={choice.cropDataUrl}
                          alt={`Face ${i + 1}`}
                          className="w-full h-full object-cover"
                        />
                      ) : (
                        <div className="w-full h-full flex items-center justify-center text-[10px] text-[var(--fn-muted)]">
                          #{i + 1}
                        </div>
                      )}
                    </div>
                    <div className="flex-1 min-w-0 space-y-1">
                      <input
                        type="text"
                        value={choice.name}
                        onChange={(e) =>
                          updateCurrentPickerFace(choice.face.faceIndex, {
                            name: e.target.value,
                          })
                        }
                        placeholder={`Person ${i + 1}`}
                        className="w-full px-2 py-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] text-xs focus:outline-none focus:border-[var(--fn-accent)]"
                      />
                      {choice.warnings.length > 0 && (
                        <p className="text-[10px] text-amber-700 dark:text-amber-400 truncate" title={choice.warnings.join(' ')}>
                          {choice.warnings[0]}
                        </p>
                      )}
                    </div>
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => handleSkipPicker(currentRefPicker)}
                  className="px-3.5 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
                >
                  Skip this photo
                </button>
                <button
                  type="button"
                  disabled={selectedCount === 0}
                  onClick={() => void handleConfirmPicker(currentRefPicker)}
                  className="px-4 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer tabular-nums"
                >
                  <Check className="w-3.5 h-3.5" />
                  Add {selectedCount} selected {selectedCount === 1 ? 'person' : 'people'}
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {/* Match Lightbox Modal */}
      {lightboxMatch && (() => {
        const sourceMatches = matchesBySourceId.get(lightboxMatch.sourceItem.id) ?? [lightboxMatch];
        const activeSquare =
          sourceMatches.find((m) => m.id === selectedSquareId) ??
          sourceMatches.find((m) => m.id === lightboxMatch.id) ??
          sourceMatches[0];
        const activePersonName = activeSquare ? (personNameMap.get(activeSquare.personId) ?? 'Match') : 'Match';
        const zoomTarget = zoomedFaceId ? sourceMatches.find((m) => m.id === zoomedFaceId) ?? activeSquare : null;
        const zoomStyle = zoomTarget
          ? (() => {
              const cx = ((zoomTarget.bboxNorm[0] + zoomTarget.bboxNorm[2]) / 2) * 100;
              const cy = ((zoomTarget.bboxNorm[1] + zoomTarget.bboxNorm[3]) / 2) * 100;
              return {
                transformOrigin: `${cx}% ${cy}%`,
                transform: 'scale(2.6)',
              };
            })()
          : undefined;

        return (
          <div
            className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
            role="dialog"
            aria-modal="true"
            onClick={() => {
              setZoomedFaceId(null);
              setIsEditingSquareName(false);
              setLightboxMatch(null);
            }}
          >
            <div
              className="fn-card w-full max-w-3xl max-h-[92vh] overflow-y-auto p-5 space-y-4"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                    {activePersonName} · {activeSquare ? `${(activeSquare.score * 100).toFixed(1)}% match` : ''}
                    {sourceMatches.length > 1 ? ` · ${sourceMatches.length} matched faces` : ''}
                  </p>
                  <p className="text-sm font-medium mt-0.5">
                    {lightboxMatch.sourceItem.videoFileName ?? lightboxMatch.sourceItem.fileName}
                    {lightboxMatch.sourceItem.sourceKind === 'pdf-page' ? ` — Page ${lightboxMatch.sourceItem.pageNumber}` : ''}
                    {lightboxMatch.sourceItem.sourceKind === 'video-frame'
                      ? ` — ${formatTimecode(lightboxMatch.sourceItem.timestampSeconds ?? 0)}`
                      : ''}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setShowSquares((v) => !v)}
                    className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
                  >
                    {showSquares ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                    {showSquares ? 'Hide' : 'Show'}
                  </button>
                  {activeSquare && (
                    <button
                      type="button"
                      onClick={() =>
                        setZoomedFaceId((curr) => (curr === activeSquare.id ? null : activeSquare.id))
                      }
                      className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs inline-flex items-center gap-1 cursor-pointer"
                    >
                      {zoomedFaceId ? <ZoomOut className="w-3.5 h-3.5" /> : <ZoomIn className="w-3.5 h-3.5" />}
                      {zoomedFaceId ? 'Reset zoom' : 'Zoom face'}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setZoomedFaceId(null);
                      setIsEditingSquareName(false);
                      setLightboxMatch(null);
                    }}
                    className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                    aria-label="Close viewer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {(() => {
                const lightboxHistoryFallbackUrl =
                  historyPreviewByMatchId.get(lightboxMatch.id) ||
                  historyPreviewBySourceId.get(lightboxMatch.sourceItem.id);
                const lightboxSrc = resolveResultPreviewUrl(
                  lightboxMatch.sourceItem.id,
                  lightboxMatch.id
                );
                return lightboxSrc ? (
                <div className="overflow-hidden bg-black/10 flex justify-center">
                  <div
                    className="relative inline-block max-w-full transition-transform duration-200"
                    style={zoomStyle}
                  >
                    <img
                      src={lightboxSrc}
                      alt={lightboxMatch.sourceItem.fileName}
                      className="max-h-[60vh] w-auto h-auto block"
                      decoding="async"
                      onError={() =>
                        handlePreviewDecodeError(
                          lightboxMatch.sourceItem.id,
                          lightboxMatch.sourceItem.fileName,
                          lightboxSrc,
                          lightboxHistoryFallbackUrl
                        )
                      }
                    />
                    {showSquares &&
                      sourceMatches.map((sm) => {
                        const nm = personNameMap.get(sm.personId) ?? 'Match';
                        return (
                          <FaceBoxOverlay
                            key={sm.id}
                            bboxNorm={sm.bboxNorm}
                            label={`${nm} ${(sm.score * 100).toFixed(0)}%`}
                            variant={sm.status === 'possible' ? 'possible' : 'confident'}
                            selected={activeSquare?.id === sm.id}
                            onClick={() => {
                              setSelectedSquareId(sm.id);
                              setIsEditingSquareName(false);
                              setRenameDraft(nm);
                            }}
                          />
                        );
                      })}
                  </div>
                </div>
                ) : (
                <div className="bg-black/10 flex items-center justify-center py-12 px-4 text-center text-xs text-[var(--fn-muted)]">
                  {sourceBlobsRef.current.has(lightboxMatch.sourceItem.id)
                    ? 'Preview could not be decoded on this browser. Try converting this file to JPG.'
                    : 'No saved preview is available for this restored item. Run a new search with the original files to view full-size photos.'}
                </div>
                );
              })()}

              {/* Selected face square actions: confirm, reject, rename */}
              {activeSquare && (
                <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 flex flex-wrap items-center justify-between gap-2.5 text-xs">
                  <div className="flex flex-wrap items-center gap-2 min-w-0">
                    {isEditingSquareName ? (
                      <form
                        className="flex items-center gap-1.5"
                        onSubmit={(e) => {
                          e.preventDefault();
                          handleRenamePerson(activeSquare.personId, renameDraft);
                        }}
                      >
                        <input
                          type="text"
                          value={renameDraft}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          autoFocus
                          className="px-2 py-1 bg-[var(--fn-bg)] border border-[var(--fn-accent)] text-xs w-40 focus:outline-none"
                        />
                        <button
                          type="submit"
                          className="px-2.5 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          onClick={() => setIsEditingSquareName(false)}
                          className="px-2 py-1 border border-[var(--fn-border)] text-xs cursor-pointer"
                        >
                          Cancel
                        </button>
                      </form>
                    ) : (
                      <>
                        <span className="font-medium truncate">
                          {activePersonName} ({(activeSquare.score * 100).toFixed(1)}%)
                        </span>
                        <span className="text-[var(--fn-muted)] capitalize">· {activeSquare.status}</span>
                        <button
                          type="button"
                          onClick={() => {
                            setRenameDraft(activePersonName);
                            setIsEditingSquareName(true);
                          }}
                          className="px-2 py-0.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[11px] cursor-pointer"
                        >
                          Rename
                        </button>
                      </>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {activeSquare.status !== 'confirmed' && (
                      <button
                        type="button"
                        disabled={isApplyingAction}
                        onClick={() => handleFeedback(activeSquare, 'confirmed')}
                        className="px-3 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                      >
                        <Check className="w-3.5 h-3.5" /> Confirm
                      </button>
                    )}
                    {activeSquare.status !== 'rejected' && (
                      <button
                        type="button"
                        disabled={isApplyingAction}
                        onClick={() => {
                          handleFeedback(activeSquare, 'rejected');
                          if (sourceMatches.length <= 1) setLightboxMatch(null);
                        }}
                        className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                      >
                        <X className="w-3.5 h-3.5" /> Reject
                      </button>
                    )}
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleDownloadSingleSource(lightboxMatch, false)}
                    className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> Download original
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleDownloadSingleSource(lightboxMatch, true)}
                    className="px-3 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> Download with squares
                  </button>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setZoomedFaceId(null);
                    setIsEditingSquareName(false);
                    setLightboxMatch(null);
                  }}
                  className="px-3.5 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {/* Video Jump Player Modal */}
      {videoPlayerState && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          onClick={() => {
            URL.revokeObjectURL(videoPlayerState.url);
            setVideoPlayerState(null);
          }}
        >
          <div
            className="fn-card w-full max-w-3xl p-5 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                  {videoPlayerState.personName} · {formatTimecode(videoPlayerState.startSeconds)}
                </p>
                <p className="text-sm font-medium">{videoPlayerState.fileName}</p>
              </div>
              <button
                type="button"
                onClick={() => {
                  URL.revokeObjectURL(videoPlayerState.url);
                  setVideoPlayerState(null);
                }}
                className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                aria-label="Close video player"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <video
              ref={videoElRef}
              src={videoPlayerState.url}
              controls
              autoPlay
              playsInline
              className="w-full max-h-[65vh] bg-black"
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                v.currentTime = Math.min(videoPlayerState.startSeconds, Math.max(0, (v.duration || 0) - 0.1));
              }}
            />
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => {
                  if (videoElRef.current) {
                    videoElRef.current.currentTime = videoPlayerState.startSeconds;
                    void videoElRef.current.play();
                  }
                }}
                className="px-3 py-1.5 border border-[var(--fn-border)] text-xs inline-flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Replay from {formatTimecode(videoPlayerState.startSeconds)}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
