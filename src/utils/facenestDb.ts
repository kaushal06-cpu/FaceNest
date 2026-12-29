/**
 * Local browser storage (IndexedDB v2) for FaceNest:
 * - runs: full sorted photo/PDF/video runs (reopen after restart)
 * - face_cache: content-hash cache so rescans stay fast
 * - video_frames: individual video frame Blobs for memory-safe long videos
 * - drafts: saved work-in-progress sessions (files, settings, partial progress) for resume after reload
 * - history_entries: unified log of video extractions and Studio exports so History keeps everything
 */
import type { EngineFaceObservation, EngineImportResult } from '../types/facenest';
import {
  convertHeicBlobToJpeg,
  getUnpreviewableReason,
  isHeicFileOrName,
} from './previewUtils';

const DB_NAME = 'facenest_browser_db';
const DB_VERSION = 4;

const STORE_RUNS = 'runs';
const STORE_CACHE = 'face_cache';
const STORE_VIDEO_FRAMES = 'video_frames';
const STORE_DRAFTS = 'drafts';
const STORE_MEDIA_HISTORY = 'media_history';
const STORE_CUSTOM_AUDIO = 'custom_audio';

export interface StoredRunItem {
  id: string;
  name: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page' | 'video-frame';
  timestampSeconds?: number;
  sizeBytes: number;
  sha256: string;
  mimeType: string;
  blob: Blob;
  /** True when only a small preview thumbnail is stored (never an original copy). */
  isThumbnailOnly?: boolean;
  /** False when the browser could not decode/convert this format for preview. */
  isPreviewable?: boolean;
  /** Human-readable reason when isPreviewable is false. */
  previewError?: string;
}

export interface StoredBrowserRun {
  id: string;
  name: string;
  runType: 'photos' | 'video';
  sourceLabel: string;
  createdAt: number;
  matchThreshold: number;
  provider: string;
  elapsedSeconds: number;
  imagesPerSec: number;
  cacheHits: number;
  videoFps?: number;
  result: EngineImportResult;
  undoStack: Array<{
    action: string;
    result: EngineImportResult;
    timestamp?: number;
    constraintsSnapshot?: { mustLink: Array<[string, string]>; cannotLink: Array<[string, string]> };
  }>;
  items: StoredRunItem[];
  thumbnails: string[];
  /** Compact cropped face JPEG data URLs keyed by cluster_id for instant person cards on reload. */
  personThumbs?: Record<string, string>;
  /** Status of the sort run; absent on legacy records (treated as 'completed'). */
  runStatus?: 'completed' | 'cancelled' | 'interrupted';
  /** App version/build identifier that created this run. */
  appVersion?: string;
}

export interface StoredBrowserRunSummary {
  id: string;
  name: string;
  runType: 'photos' | 'video';
  sourceLabel: string;
  createdAt: number;
  matchThreshold: number;
  provider: string;
  elapsedSeconds: number;
  imagesPerSec: number;
  cacheHits: number;
  totalItems: number;
  peopleCount: number;
  reviewCount: number;
  noFaceCount: number;
  unreadableCount: number;
  storageBytes: number;
  thumbnails: string[];
  runStatus?: 'completed' | 'cancelled' | 'interrupted';
  appVersion?: string;
}

export interface CachedFaceRecord {
  key: string;
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
  width?: number;
  height?: number;
  cachedAt: number;
  /** True only when padded close-up, 90°/270° rotation, and crowd tile retries all returned 0 faces without error. */
  zeroFaceVerified?: boolean;
}

export interface StoredVideoFrameRecord {
  key: string;
  videoRunId: string;
  index: number;
  timestampSeconds: number;
  name: string;
  blob: Blob;
}

export interface DraftSortItem {
  id: string;
  name: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page';
  sourcePdfName?: string;
  blob: Blob;
}

export interface SortDraftRecord {
  id: 'sort_draft';
  updatedAt: number;
  sourceLabel: string | null;
  matchThreshold: number;
  fastMode: boolean;
  highAccuracy?: boolean;
  crowdMode?: boolean;
  speedProfile?: 'responsive' | 'fast';
  preferWebGpu?: boolean;
  retryCloseup: boolean;
  includeGroupInPersonZip: boolean;
  keepLocalCopy?: boolean;
  checkedIds: string[];
  items: DraftSortItem[];
  pendingJob?: SortJobCheckpointPayload | null;
}

export interface FindPeopleDraftRecord {
  id: 'find_draft';
  updatedAt: number;
  crowdTilesEnabled: boolean;
  videoFps: number;
  speedProfile: 'responsive' | 'fast';
  confidentThreshold: number;
  includePossibleInExport: boolean;
  people: Array<{
    id: string;
    name: string;
    referenceCount: number;
    faceCount: number;
    previewDataUrl?: string;
    embeddings: number[][];
  }>;
  queuedFileMetas: Array<{
    id: string;
    name: string;
    kind: 'image' | 'pdf' | 'video';
    sizeBytes: number;
  }>;
  scannedSources: Array<{
    id: string;
    fileKey: string;
    fileName: string;
    kind: 'image' | 'pdf' | 'video';
    pageNumber?: number;
    timestampSeconds?: number;
    label: string;
    width: number;
    height: number;
    thumbDataUrl?: string;
    faces: Array<{
      faceId: string;
      bboxNorm: [number, number, number, number];
      detScore: number;
      blurScore: number;
      faceSizePx: number;
      embedding: number[];
    }>;
  }>;
  matchOverrides: Array<[string, { status: 'confirmed' | 'rejected' | 'manual'; personId: string; autoMatched: boolean }]>;
  frozenMatches?: Array<{
    id: string;
    personId: string;
    sourceId: string;
    faceIndex: number;
    faceCountInSource: number;
    bboxNorm: [number, number, number, number];
    score: number;
    rawScore: number;
    status: 'confident' | 'possible' | 'confirmed' | 'rejected';
    autoStatus: 'confident' | 'possible';
    reasonTags: string[];
    blurScore: number;
    faceSizePx: number;
  }>;
  strictnessAtFreeze?: number;
  completedIds: string[];
  isComplete: boolean;
  totalFiles: number;
}

export interface SortJobCheckpointPayload {
  runId: string;
  total: number;
  completedIds: string[];
  allFaces: EngineFaceObservation[];
  noFacePaths: string[];
  unreadableFiles: Array<{ path: string; reason: string }>;
  storedItems: StoredRunItem[];
  thumbnails: string[];
  elapsedBeforeMs: number;
  cacheHits: number;
  faceSeq: number;
}

export interface SortJobCheckpointRecord {
  id: 'sort_job_checkpoint';
  updatedAt: number;
  pendingJob: SortJobCheckpointPayload;
}

export interface VideoDraftRecord {
  id: 'video_draft';
  updatedAt: number;
  videoRunId: string;
  videoName: string;
  videoSizeBytes: number;
  videoMime: string;
  width: number;
  height: number;
  durationSeconds: number;
  mode: 'fps' | 'every';
  fps: number;
  maxEdge: number;
  completedCount: number;
  expectedTotal: number;
  lastTimestampSeconds: number;
  frameMetas: Array<{
    index: number;
    timestampSeconds: number;
    name: string;
    sizeBytes: number;
  }>;
  sourceBlob?: Blob | null;
  opfsFileKey?: string | null;
  keepLocalCopy?: boolean;
}

export interface ExtrasDraftRecord {
  id: 'extras_draft';
  updatedAt: number;
  selfieThreshold: number;
  blurThreshold: number;
  pdfTitle: string;
  timelineFps: number;
  selectedPersonId: string;
  mergeTarget: string;
  mergeSource: string;
  selfieName?: string | null;
  selfieMime?: string | null;
  selfieBlob?: Blob | null;
  pdfFiles?: Array<{ name: string; mime: string; blob: Blob }>;
}

export interface StudioDraftRecord {
  id: 'studio_draft';
  updatedAt: number;
  title: string;
  secondsPerImage: number;
  fadeSeconds: number;
  resolution: string;
  selectedTrackId: string | null;
  audioSourceLabel: string | null;
  audioDuration: number;
  musicStartSec: number;
  musicEndSec: number;
  musicVolume: number;
  musicName?: string | null;
  musicMime?: string | null;
  musicBlob?: Blob | null;
  selectedIds: string[];
  photos: Array<{ id: string; name: string; mime: string; blob: Blob }>;
}

export interface FindPeopleHistoryPayload {
  people: Array<{
    id: string;
    name: string;
    referenceCount: number;
    faceCount: number;
    previewDataUrl?: string;
  }>;
  totalSources: number;
  totalFiles: number;
  matchedCount: number;
  possibleCount: number;
  pendingCount?: number;
  confirmedCount?: number;
  rejectedCount?: number;
  totalMatchCount?: number;
  confidentThreshold: number;
  status?: 'running' | 'paused' | 'stopped' | 'completed';
  completedIds?: string[];
  matches: Array<{
    matchId?: string;
    faceIndex?: number;
    sourceId: string;
    label: string;
    fileName: string;
    kind: 'image' | 'pdf' | 'video';
    personId: string;
    personName: string;
    score: number;
    tier: 'confident' | 'possible';
    thumbDataUrl?: string;
    previewDataUrl?: string;
    decision?: 'confirmed' | 'rejected' | 'none';
  }>;
}

export interface MediaHistoryRecord {
  id: string;
  kind: 'video-extract' | 'studio-export' | 'find-people';
  title: string;
  createdAt: number;
  sizeBytes: number;
  durationSeconds: number;
  resolution: string;
  frameCount?: number;
  videoRunId?: string;
  mode?: 'fps' | 'every';
  fps?: number;
  mimeType?: string;
  blob?: Blob; // for Studio WebM exports (reopen & replay/download)
  thumbnail?: string; // small JPEG data URL
  opfsFileKey?: string | null;
  videoFramesMeta?: Array<{
    index: number;
    timestampSeconds: number;
    name: string;
    sizeBytes: number;
  }>;
  findPayload?: FindPeopleHistoryPayload;
}

export interface StorageEstimateInfo {
  usedBytes: number;
  quotaBytes: number;
  runsCount: number;
  cacheCount: number;
  videoFramesCount: number;
  mediaHistoryCount: number;
  persistedBytesEstimate: number;
}

let cachedDbPromise: Promise<IDBDatabase> | null = null;

function ensureStores(db: IDBDatabase): void {
  if (!db.objectStoreNames.contains(STORE_RUNS)) {
    db.createObjectStore(STORE_RUNS, { keyPath: 'id' });
  }
  if (!db.objectStoreNames.contains(STORE_CACHE)) {
    db.createObjectStore(STORE_CACHE, { keyPath: 'key' });
  }
  if (!db.objectStoreNames.contains(STORE_VIDEO_FRAMES)) {
    const s = db.createObjectStore(STORE_VIDEO_FRAMES, { keyPath: 'key' });
    s.createIndex('by_run', 'videoRunId', { unique: false });
  }
  if (!db.objectStoreNames.contains(STORE_DRAFTS)) {
    db.createObjectStore(STORE_DRAFTS, { keyPath: 'id' });
  }
  if (!db.objectStoreNames.contains(STORE_MEDIA_HISTORY)) {
    db.createObjectStore(STORE_MEDIA_HISTORY, { keyPath: 'id' });
  }
  if (!db.objectStoreNames.contains(STORE_CUSTOM_AUDIO)) {
    db.createObjectStore(STORE_CUSTOM_AUDIO, { keyPath: 'id' });
  }
}

function openDb(): Promise<IDBDatabase> {
  if (cachedDbPromise) return cachedDbPromise;
  const p = new Promise<IDBDatabase>((resolve, reject) => {
    const attachHandlers = (db: IDBDatabase) => {
      db.onversionchange = () => {
        db.close();
        if (cachedDbPromise === p) cachedDbPromise = null;
      };
      db.onclose = () => {
        if (cachedDbPromise === p) cachedDbPromise = null;
      };
      resolve(db);
    };

    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      ensureStores(req.result);
    };
    req.onsuccess = () => {
      attachHandlers(req.result);
    };
    req.onerror = () => {
      const err = req.error;
      if (err?.name === 'VersionError') {
        const fallbackReq = indexedDB.open(DB_NAME);
        fallbackReq.onsuccess = () => {
          attachHandlers(fallbackReq.result);
        };
        fallbackReq.onerror = () => {
          if (cachedDbPromise === p) cachedDbPromise = null;
          reject(fallbackReq.error ?? new Error('Could not open local browser storage.'));
        };
        return;
      }
      if (cachedDbPromise === p) cachedDbPromise = null;
      reject(err ?? new Error('Could not open local browser storage.'));
    };
  });
  cachedDbPromise = p;
  return p;
}

function reqToPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Local storage request failed.'));
  });
}

export async function saveBrowserRun(run: StoredBrowserRun): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_RUNS, 'readwrite');
  tx.objectStore(STORE_RUNS).put(run);
  await new Promise<void>((resolve, reject) => {
    const formatErr = (raw: unknown): Error => {
      const err = raw as { name?: string; message?: string; code?: number } | null;
      if (
        err?.name === 'QuotaExceededError' ||
        err?.name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
        err?.code === 22 ||
        (typeof err?.message === 'string' && /quota|storage.*full/i.test(err.message))
      ) {
        return new Error(
          'Could not save this run to History because device storage is full. Remove older runs in History to free space.'
        );
      }
      return raw instanceof Error
        ? raw
        : new Error(err?.message || 'Failed to save run in browser storage.');
    };
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(formatErr(tx.error));
    tx.onabort = () => reject(formatErr(tx.error));
  });
}

export async function getBrowserRun(id: string): Promise<StoredBrowserRun | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_RUNS, 'readonly');
  const val = await reqToPromise(tx.objectStore(STORE_RUNS).get(id));
  return (val as StoredBrowserRun | undefined) ?? null;
}

export async function listBrowserRunSummaries(): Promise<StoredBrowserRunSummary[]> {
  const db = await openDb();
  const tx = db.transaction(STORE_RUNS, 'readonly');
  const all = (await reqToPromise(tx.objectStore(STORE_RUNS).getAll())) as StoredBrowserRun[];
  return all
    .map((r) => ({
      id: r.id,
      name: r.name,
      runType: r.runType,
      sourceLabel: r.sourceLabel,
      createdAt: r.createdAt,
      matchThreshold: r.matchThreshold,
      provider: r.provider,
      elapsedSeconds: r.elapsedSeconds,
      imagesPerSec: r.imagesPerSec,
      cacheHits: r.cacheHits,
      totalItems: r.result.total_images_scanned,
      peopleCount: r.result.clusters.length,
      reviewCount: r.result.review_paths?.length ?? r.result.review_faces.length,
      noFaceCount: r.result.no_face_paths.length,
      unreadableCount: r.result.unreadable_files.length,
      storageBytes: r.items.reduce((acc, it) => acc + (it.blob?.size ?? it.sizeBytes ?? 0), 0),
      thumbnails: r.thumbnails ?? [],
      runStatus: r.runStatus ?? 'completed',
      appVersion: r.appVersion,
    }))
    .sort((a, b) => b.createdAt - a.createdAt);
}

export async function renameBrowserRun(id: string, newName: string): Promise<void> {
  const existing = await getBrowserRun(id);
  if (!existing) return;
  existing.name = newName.trim() || existing.name;
  await saveBrowserRun(existing);
}

export async function deleteBrowserRun(id: string): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_RUNS, 'readwrite');
  tx.objectStore(STORE_RUNS).delete(id);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete run.'));
  });
}

export async function getCachedFaces(key: string): Promise<CachedFaceRecord | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_CACHE, 'readonly');
  const val = await reqToPromise(tx.objectStore(STORE_CACHE).get(key));
  return (val as CachedFaceRecord | undefined) ?? null;
}

export async function setCachedFaces(record: CachedFaceRecord): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_CACHE, 'readwrite');
  tx.objectStore(STORE_CACHE).put(record);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to cache photo data.'));
  });
}

export async function clearFaceCache(): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_CACHE, 'readwrite');
  tx.objectStore(STORE_CACHE).clear();
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to clear cache.'));
  });
}

export async function saveVideoFrameBlob(record: StoredVideoFrameRecord): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_VIDEO_FRAMES, 'readwrite');
  tx.objectStore(STORE_VIDEO_FRAMES).put(record);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save video frame.'));
  });
}

export async function getVideoFrameBlob(
  videoRunId: string,
  index: number
): Promise<StoredVideoFrameRecord | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_VIDEO_FRAMES, 'readonly');
  const val = await reqToPromise(tx.objectStore(STORE_VIDEO_FRAMES).get(`${videoRunId}:${index}`));
  return (val as StoredVideoFrameRecord | undefined) ?? null;
}

export async function clearVideoRunFrames(videoRunId: string): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_VIDEO_FRAMES, 'readwrite');
  const idx = tx.objectStore(STORE_VIDEO_FRAMES).index('by_run');
  const keys = await reqToPromise(idx.getAllKeys(videoRunId));
  for (const k of keys) tx.objectStore(STORE_VIDEO_FRAMES).delete(k);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to clear video frames.'));
  });
}

export type AnyDraftRecord =
  | SortDraftRecord
  | VideoDraftRecord
  | SortJobCheckpointRecord
  | ExtrasDraftRecord
  | StudioDraftRecord
  | FindPeopleDraftRecord;

export async function saveDraftRecord(record: AnyDraftRecord): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_DRAFTS, 'readwrite');
  tx.objectStore(STORE_DRAFTS).put(record);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save session draft.'));
  });
}

export async function getDraftRecord<T extends AnyDraftRecord>(
  id: T['id']
): Promise<T | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_DRAFTS, 'readonly');
  const val = await reqToPromise(tx.objectStore(STORE_DRAFTS).get(id));
  return (val as T | undefined) ?? null;
}

export async function deleteDraftRecord(id: AnyDraftRecord['id']): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_DRAFTS, 'readwrite');
  tx.objectStore(STORE_DRAFTS).delete(id);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to clear draft.'));
  });
}

export async function saveMediaHistoryEntry(entry: MediaHistoryRecord): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_MEDIA_HISTORY, 'readwrite');
  tx.objectStore(STORE_MEDIA_HISTORY).put(entry);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save item to history.'));
  });
}

export async function listMediaHistoryEntries(): Promise<MediaHistoryRecord[]> {
  const db = await openDb();
  const tx = db.transaction(STORE_MEDIA_HISTORY, 'readonly');
  const all = (await reqToPromise(tx.objectStore(STORE_MEDIA_HISTORY).getAll())) as MediaHistoryRecord[];
  return all.sort((a, b) => b.createdAt - a.createdAt);
}

export async function getMediaHistoryEntry(id: string): Promise<MediaHistoryRecord | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_MEDIA_HISTORY, 'readonly');
  const val = await reqToPromise(tx.objectStore(STORE_MEDIA_HISTORY).get(id));
  return (val as MediaHistoryRecord | undefined) ?? null;
}

export async function renameMediaHistoryEntry(id: string, title: string): Promise<void> {
  const entry = await getMediaHistoryEntry(id);
  if (!entry) return;
  entry.title = title.trim() || existingTitle(entry.title);
  await saveMediaHistoryEntry(entry);
}

function existingTitle(t: string): string {
  return t;
}

export async function deleteMediaHistoryEntry(id: string): Promise<void> {
  const entry = await getMediaHistoryEntry(id);
  if (entry?.videoRunId) {
    await clearVideoRunFrames(entry.videoRunId).catch(() => {});
  }
  const db = await openDb();
  const tx = db.transaction(STORE_MEDIA_HISTORY, 'readwrite');
  tx.objectStore(STORE_MEDIA_HISTORY).delete(id);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to delete history entry.'));
  });
}

export async function getStorageEstimateInfo(): Promise<StorageEstimateInfo> {
  let usedBytes = 0;
  let quotaBytes = 0;
  if (navigator.storage?.estimate) {
    try {
      const est = await navigator.storage.estimate();
      usedBytes = est.usage ?? 0;
      quotaBytes = est.quota ?? 0;
    } catch {
      // ignore
    }
  }
  const db = await openDb();
  const tx = db.transaction(
    [STORE_RUNS, STORE_CACHE, STORE_VIDEO_FRAMES, STORE_MEDIA_HISTORY],
    'readonly'
  );
  const [runsCount, cacheCount, videoFramesCount, mediaHistoryCount] = await Promise.all([
    reqToPromise(tx.objectStore(STORE_RUNS).count()),
    reqToPromise(tx.objectStore(STORE_CACHE).count()),
    reqToPromise(tx.objectStore(STORE_VIDEO_FRAMES).count()),
    reqToPromise(tx.objectStore(STORE_MEDIA_HISTORY).count()),
  ]);
  return {
    usedBytes,
    quotaBytes,
    runsCount,
    cacheCount,
    videoFramesCount,
    mediaHistoryCount,
    persistedBytesEstimate: usedBytes,
  };
}

export async function clearAllBrowserData(): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(
    [STORE_RUNS, STORE_CACHE, STORE_VIDEO_FRAMES, STORE_DRAFTS, STORE_MEDIA_HISTORY],
    'readwrite'
  );
  tx.objectStore(STORE_RUNS).clear();
  tx.objectStore(STORE_CACHE).clear();
  tx.objectStore(STORE_VIDEO_FRAMES).clear();
  tx.objectStore(STORE_DRAFTS).clear();
  tx.objectStore(STORE_MEDIA_HISTORY).clear();
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to clear saved browser data.'));
  });
}

/**
 * Counts how many saved run items store a full local copy (not thumbnail-only) and total bytes used.
 */
export async function getLocalCopiesStorageStats(): Promise<{
  itemCount: number;
  totalBytes: number;
}> {
  const db = await openDb();
  const tx = db.transaction(STORE_RUNS, 'readonly');
  const runs = (await reqToPromise(tx.objectStore(STORE_RUNS).getAll())) as StoredBrowserRun[];
  let itemCount = 0;
  let totalBytes = 0;
  for (const r of runs) {
    for (const it of r.items ?? []) {
      if (!it.isThumbnailOnly && it.blob && it.blob.size > 0) {
        itemCount += 1;
        totalBytes += it.blob.size;
      }
    }
  }
  return { itemCount, totalBytes };
}

/**
 * Shrinks every saved full-size local copy inside IndexedDB runs back down to a compact
 * 360px preview thumbnail so results, names, and previews remain usable after deleting local copies.
 */
export async function shrinkStoredLocalCopiesToThumbnails(): Promise<{ freedBytes: number; shrunkCount: number }> {
  const db = await openDb();
  const txRead = db.transaction(STORE_RUNS, 'readonly');
  const runs = (await reqToPromise(txRead.objectStore(STORE_RUNS).getAll())) as StoredBrowserRun[];
  let freedBytes = 0;
  let shrunkCount = 0;

  for (const r of runs) {
    let changed = false;
    const nextItems: StoredRunItem[] = [];
    for (const it of r.items ?? []) {
      if (!it.isThumbnailOnly && it.blob && it.blob.size > 0) {
        const before = it.blob.size;
        const thumbRes = await makePreviewThumbnailBlob(it.blob, it.name, 360, 0.76);
        const after = thumbRes.blob.size;
        freedBytes += Math.max(0, before - after);
        shrunkCount += 1;
        changed = true;
        nextItems.push({
          ...it,
          blob: thumbRes.blob,
          mimeType: thumbRes.isPreviewable ? thumbRes.blob.type || 'image/jpeg' : it.mimeType,
          isThumbnailOnly: true,
          isPreviewable: thumbRes.isPreviewable,
          previewError: thumbRes.previewError,
        });
      } else {
        nextItems.push(it);
      }
    }
    if (changed) {
      await saveBrowserRun({ ...r, items: nextItems });
    }
  }
  return { freedBytes, shrunkCount };
}

export interface PreviewThumbnailResult {
  blob: Blob;
  isPreviewable: boolean;
  previewError?: string;
}

export async function makePreviewThumbnailBlob(
  blob: Blob,
  name: string,
  maxEdge = 360,
  quality = 0.76
): Promise<PreviewThumbnailResult> {
  const tryEncode = async (srcBlob: Blob): Promise<Blob | null> => {
    const c = document.createElement('canvas');
    try {
      if (typeof createImageBitmap === 'function') {
        const bmp = await createImageBitmap(srcBlob, { imageOrientation: 'from-image' }).catch(() =>
          createImageBitmap(srcBlob)
        );
        try {
          const scale = Math.min(1, maxEdge / Math.max(bmp.width || 1, bmp.height || 1));
          const w = Math.max(1, Math.round((bmp.width || 1) * scale));
          const h = Math.max(1, Math.round((bmp.height || 1) * scale));
          c.width = w;
          c.height = h;
          const ctx = c.getContext('2d');
          if (!ctx) return null;
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, w, h);
          ctx.drawImage(bmp, 0, 0, w, h);
        } finally {
          bmp.close();
        }
        return await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', quality));
      }
      const url = URL.createObjectURL(srcBlob);
      try {
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('Could not decode image for thumbnail.'));
          el.src = url;
        });
        const scale = Math.min(1, maxEdge / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
        const w = Math.max(1, Math.round((img.naturalWidth || 1) * scale));
        const h = Math.max(1, Math.round((img.naturalHeight || 1) * scale));
        c.width = w;
        c.height = h;
        const ctx = c.getContext('2d');
        if (!ctx) return null;
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        return await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', quality));
      } finally {
        URL.revokeObjectURL(url);
      }
    } catch {
      return null;
    } finally {
      c.width = 0;
      c.height = 0;
    }
  };

  const first = await tryEncode(blob);
  if (first) return { blob: first, isPreviewable: true };

  if (isHeicFileOrName({ name, mimeType: blob.type })) {
    const converted = await convertHeicBlobToJpeg(blob, 0.8);
    if (converted) {
      const encoded = await tryEncode(converted);
      if (encoded) return { blob: encoded, isPreviewable: true };
      return { blob: converted, isPreviewable: true };
    }
    return {
      blob: new Blob([], { type: 'application/octet-stream' }),
      isPreviewable: false,
      previewError: getUnpreviewableReason(name, blob.type, true),
    };
  }

  return {
    blob: new Blob([], { type: 'application/octet-stream' }),
    isPreviewable: false,
    previewError: getUnpreviewableReason(name, blob.type, false),
  };
}

export async function makeThumbnailDataUrl(
  blob: Blob,
  maxEdge = 128,
  name = 'thumb.jpg'
): Promise<string> {
  if (!blob || blob.size === 0) return '';
  if (typeof createImageBitmap === 'function') {
    const c = document.createElement('canvas');
    try {
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }).catch(() =>
        createImageBitmap(blob)
      );
      try {
        const scale = Math.min(1, maxEdge / Math.max(bmp.width || 1, bmp.height || 1));
        const w = Math.max(1, Math.round((bmp.width || 1) * scale));
        const h = Math.max(1, Math.round((bmp.height || 1) * scale));
        c.width = w;
        c.height = h;
        const ctx = c.getContext('2d');
        if (!ctx) return '';
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(bmp, 0, 0, w, h);
        return c.toDataURL('image/jpeg', 0.72);
      } finally {
        bmp.close();
      }
    } catch {
      // Fall through to makePreviewThumbnailBlob (handles HEIC and HTMLImageElement fallback).
    } finally {
      c.width = 0;
      c.height = 0;
    }
  }
  const fallback = await makePreviewThumbnailBlob(blob, name, maxEdge, 0.72);
  if (!fallback.isPreviewable || fallback.blob.size === 0) return '';
  return await new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
    reader.onerror = () => resolve('');
    reader.readAsDataURL(fallback.blob);
  });
}

export async function sha256Blob(blob: Blob): Promise<string> {
  const buf = await blob.arrayBuffer();
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

export interface CustomAudioTrackRecord {
  id: string;
  name: string;
  mimeType: string;
  sizeBytes: number;
  durationSeconds: number;
  order: number;
  addedAt: number;
  blob: Blob;
}

export async function listCustomAudioTracks(): Promise<CustomAudioTrackRecord[]> {
  const db = await openDb();
  if (!db.objectStoreNames.contains(STORE_CUSTOM_AUDIO)) return [];
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_CUSTOM_AUDIO, 'readonly');
    const req = tx.objectStore(STORE_CUSTOM_AUDIO).getAll();
    req.onsuccess = () => {
      const rows = (req.result as CustomAudioTrackRecord[]) ?? [];
      rows.sort((a, b) => (a.order !== b.order ? a.order - b.order : a.addedAt - b.addedAt));
      resolve(rows);
    };
    req.onerror = () => reject(req.error ?? new Error('Could not read saved audio tracks.'));
  });
}

export async function saveCustomAudioTrack(track: CustomAudioTrackRecord): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_CUSTOM_AUDIO, 'readwrite');
    tx.objectStore(STORE_CUSTOM_AUDIO).put(track);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Could not save audio file to device storage.'));
    tx.onabort = () => reject(tx.error ?? new Error('Could not save audio file (storage limit may be reached).'));
  });
}

export async function saveCustomAudioOrder(orderedIds: string[]): Promise<void> {
  const db = await openDb();
  if (!db.objectStoreNames.contains(STORE_CUSTOM_AUDIO)) return;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_CUSTOM_AUDIO, 'readwrite');
    const store = tx.objectStore(STORE_CUSTOM_AUDIO);
    orderedIds.forEach((id, idx) => {
      const getReq = store.get(id);
      getReq.onsuccess = () => {
        const rec = getReq.result as CustomAudioTrackRecord | undefined;
        if (rec && rec.order !== idx) {
          store.put({ ...rec, order: idx });
        }
      };
    });
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Could not update audio track order.'));
  });
}

export async function deleteCustomAudioTrack(id: string): Promise<void> {
  const db = await openDb();
  if (!db.objectStoreNames.contains(STORE_CUSTOM_AUDIO)) return;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_CUSTOM_AUDIO, 'readwrite');
    tx.objectStore(STORE_CUSTOM_AUDIO).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Could not remove audio track.'));
  });
}

