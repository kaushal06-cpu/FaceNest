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
const DB_VERSION = 3;

const STORE_RUNS = 'runs';
const STORE_CACHE = 'face_cache';
const STORE_VIDEO_FRAMES = 'video_frames';
const STORE_DRAFTS = 'drafts';
const STORE_MEDIA_HISTORY = 'media_history';
const STORE_FIND_SOURCES = 'find_sources';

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
}

export interface CachedFaceRecord {
  key: string;
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
  width?: number;
  height?: number;
  cachedAt: number;
}

export interface StoredVideoFrameRecord {
  key: string;
  videoRunId: string;
  index: number;
  timestampSeconds: number;
  name: string;
  blob: Blob;
}

export interface StoredFindSourceRecord {
  key: string; // `${historyId}::${sourceId}`
  historyId: string;
  sourceId: string;
  fileName: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page' | 'video-frame';
  pageNumber?: number;
  totalPages?: number;
  timestampSeconds?: number;
  durationSeconds?: number;
  videoFileName?: string;
  containerFileName?: string;
  sizeBytes: number;
  mimeType: string;
  isOriginal: boolean;
  sha256?: string;
  lastModified?: number;
  blob: Blob;
  savedAt: number;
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
  activeHistoryId?: string;
  keepLocalCopy?: boolean;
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
    totalPages?: number;
    timestampSeconds?: number;
    durationSeconds?: number;
    videoId?: string;
    videoFileName?: string;
    sourceSizeBytes?: number;
    sourceSha256?: string;
    sourceLastModified?: number;
    containerFileName?: string;
    containerSizeBytes?: number;
    containerSha256?: string;
    containerLastModified?: number;
    mimeType?: string;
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
  keepLocalCopy?: boolean;
  originalsSaved?: boolean;
  originalsSavedCount?: number;
  originalsTotalCount?: number;
  originalsBytes?: number;
  matches: Array<{
    matchId?: string;
    faceIndex?: number;
    sourceId: string;
    label: string;
    fileName: string;
    relPath?: string;
    kind: 'image' | 'pdf' | 'video';
    pageNumber?: number;
    totalPages?: number;
    timestampSeconds?: number;
    durationSeconds?: number;
    videoId?: string;
    videoFileName?: string;
    sourceSizeBytes?: number;
    sourceSha256?: string;
    sourceLastModified?: number;
    containerFileName?: string;
    containerSizeBytes?: number;
    containerSha256?: string;
    containerLastModified?: number;
    mimeType?: string;
    hasSavedOriginal?: boolean;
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

function openDb(): Promise<IDBDatabase> {
  if (cachedDbPromise) return cachedDbPromise;
  const p = new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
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
      if (!db.objectStoreNames.contains(STORE_FIND_SOURCES)) {
        const fs = db.createObjectStore(STORE_FIND_SOURCES, { keyPath: 'key' });
        fs.createIndex('by_history', 'historyId', { unique: false });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => {
        db.close();
        if (cachedDbPromise === p) cachedDbPromise = null;
      };
      db.onclose = () => {
        if (cachedDbPromise === p) cachedDbPromise = null;
      };
      resolve(db);
    };
    req.onerror = () => {
      if (cachedDbPromise === p) cachedDbPromise = null;
      reject(req.error ?? new Error('Could not open local browser storage.'));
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
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save run in browser storage.'));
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

export async function saveFindSourceBlob(record: StoredFindSourceRecord): Promise<void> {
  const db = await openDb();
  const tx = db.transaction(STORE_FIND_SOURCES, 'readwrite');
  tx.objectStore(STORE_FIND_SOURCES).put(record);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to save matched file in browser storage.'));
  });
}

export async function getFindSourceBlob(
  historyId: string,
  sourceId: string
): Promise<StoredFindSourceRecord | null> {
  if (!historyId || !sourceId) return null;
  const db = await openDb();
  const tx = db.transaction(STORE_FIND_SOURCES, 'readonly');
  const val = await reqToPromise(tx.objectStore(STORE_FIND_SOURCES).get(`${historyId}::${sourceId}`));
  return (val as StoredFindSourceRecord | undefined) ?? null;
}

export async function getFindSourceMetasForHistory(
  historyId: string
): Promise<Map<string, Omit<StoredFindSourceRecord, 'blob'> & { blobSize: number }>> {
  const out = new Map<string, Omit<StoredFindSourceRecord, 'blob'> & { blobSize: number }>();
  if (!historyId) return out;
  const db = await openDb();
  const tx = db.transaction(STORE_FIND_SOURCES, 'readonly');
  const idx = tx.objectStore(STORE_FIND_SOURCES).index('by_history');
  await new Promise<void>((resolve, reject) => {
    const req = idx.openCursor(IDBKeyRange.only(historyId));
    req.onsuccess = () => {
      const cursor = req.result;
      if (!cursor) {
        resolve();
        return;
      }
      const val = cursor.value as StoredFindSourceRecord;
      const { blob, ...rest } = val;
      out.set(val.sourceId, { ...rest, blobSize: blob?.size ?? val.sizeBytes ?? 0 });
      cursor.continue();
    };
    req.onerror = () => reject(req.error ?? new Error('Failed to read saved Find People files.'));
  });
  return out;
}

export async function getFindSourceStatsForHistory(
  historyId: string
): Promise<{ count: number; totalBytes: number }> {
  if (!historyId) return { count: 0, totalBytes: 0 };
  const metas = await getFindSourceMetasForHistory(historyId);
  let count = 0;
  let totalBytes = 0;
  for (const m of metas.values()) {
    if (m.isOriginal && m.blobSize > 0) {
      count += 1;
      totalBytes += m.blobSize;
    }
  }
  return { count, totalBytes };
}

export async function deleteFindSourcesForHistory(historyId: string): Promise<void> {
  if (!historyId) return;
  const db = await openDb();
  const tx = db.transaction(STORE_FIND_SOURCES, 'readwrite');
  const idx = tx.objectStore(STORE_FIND_SOURCES).index('by_history');
  const keys = await reqToPromise(idx.getAllKeys(historyId));
  for (const k of keys) tx.objectStore(STORE_FIND_SOURCES).delete(k);
  await new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('Failed to clear saved Find People files.'));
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
  if (entry?.kind === 'find-people') {
    await deleteFindSourcesForHistory(id).catch(() => {});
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
    [STORE_RUNS, STORE_CACHE, STORE_VIDEO_FRAMES, STORE_DRAFTS, STORE_MEDIA_HISTORY, STORE_FIND_SOURCES],
    'readwrite'
  );
  tx.objectStore(STORE_RUNS).clear();
  tx.objectStore(STORE_CACHE).clear();
  tx.objectStore(STORE_VIDEO_FRAMES).clear();
  tx.objectStore(STORE_DRAFTS).clear();
  tx.objectStore(STORE_MEDIA_HISTORY).clear();
  tx.objectStore(STORE_FIND_SOURCES).clear();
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

export async function makeThumbnailBlob(
  blob: Blob,
  maxEdge = 360,
  quality = 0.76
): Promise<Blob> {
  const res = await makePreviewThumbnailBlob(blob, 'photo.jpg', maxEdge, quality);
  return res.isPreviewable ? res.blob : blob;
}

export async function makeThumbnailDataUrl(blob: Blob, maxEdge = 128): Promise<string> {
  if (typeof createImageBitmap === 'function') {
    const c = document.createElement('canvas');
    try {
      const bmp = await createImageBitmap(blob);
      try {
        const scale = Math.min(1, maxEdge / Math.max(bmp.width || 1, bmp.height || 1));
        const w = Math.max(1, Math.round((bmp.width || 1) * scale));
        const h = Math.max(1, Math.round((bmp.height || 1) * scale));
        c.width = w;
        c.height = h;
        const ctx = c.getContext('2d');
        if (!ctx) return '';
        ctx.drawImage(bmp, 0, 0, w, h);
        return c.toDataURL('image/jpeg', 0.72);
      } finally {
        bmp.close();
      }
    } finally {
      c.width = 0;
      c.height = 0;
    }
  }
  return '';
}

export async function sha256Blob(blob: Blob): Promise<string> {
  const buf = await blob.arrayBuffer();
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}
