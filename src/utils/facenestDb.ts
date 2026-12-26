/**
 * Local browser storage (IndexedDB v2) for FaceNest:
 * - runs: full sorted photo/PDF/video runs (reopen after restart)
 * - face_cache: content-hash cache so rescans stay fast
 * - video_frames: individual video frame Blobs for memory-safe long videos
 * - drafts: saved work-in-progress sessions (files, settings, partial progress) for resume after reload
 * - history_entries: unified log of video extractions and Studio exports so History keeps everything
 */
import type { EngineFaceObservation, EngineImportResult } from '../types/facenest';

const DB_NAME = 'facenest_browser_db';
const DB_VERSION = 2;

const STORE_RUNS = 'runs';
const STORE_CACHE = 'face_cache';
const STORE_VIDEO_FRAMES = 'video_frames';
const STORE_DRAFTS = 'drafts';
const STORE_MEDIA_HISTORY = 'media_history';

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
  undoStack: Array<{ action: string; result: EngineImportResult }>;
  items: StoredRunItem[];
  thumbnails: string[];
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
  retryCloseup: boolean;
  includeGroupInPersonZip: boolean;
  checkedIds: string[];
  items: DraftSortItem[];
  // Partial job checkpoint for resume after reload
  pendingJob?: {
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
  } | null;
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
}

export interface MediaHistoryRecord {
  id: string;
  kind: 'video-extract' | 'studio-export';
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
  videoFramesMeta?: Array<{
    index: number;
    timestampSeconds: number;
    name: string;
    sizeBytes: number;
  }>;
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

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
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
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Could not open local browser storage.'));
  });
}

function reqToPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Local storage request failed.'));
  });
}

export async function saveBrowserRun(run: StoredBrowserRun): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_RUNS, 'readwrite');
    tx.objectStore(STORE_RUNS).put(run);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to save run in browser storage.'));
    });
  } finally {
    db.close();
  }
}

export async function getBrowserRun(id: string): Promise<StoredBrowserRun | null> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_RUNS, 'readonly');
    const val = await reqToPromise(tx.objectStore(STORE_RUNS).get(id));
    return (val as StoredBrowserRun | undefined) ?? null;
  } finally {
    db.close();
  }
}

export async function listBrowserRunSummaries(): Promise<StoredBrowserRunSummary[]> {
  const db = await openDb();
  try {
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
  } finally {
    db.close();
  }
}

export async function renameBrowserRun(id: string, newName: string): Promise<void> {
  const existing = await getBrowserRun(id);
  if (!existing) return;
  existing.name = newName.trim() || existing.name;
  await saveBrowserRun(existing);
}

export async function deleteBrowserRun(id: string): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_RUNS, 'readwrite');
    tx.objectStore(STORE_RUNS).delete(id);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to delete run.'));
    });
  } finally {
    db.close();
  }
}

export async function getCachedFaces(key: string): Promise<CachedFaceRecord | null> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_CACHE, 'readonly');
    const val = await reqToPromise(tx.objectStore(STORE_CACHE).get(key));
    return (val as CachedFaceRecord | undefined) ?? null;
  } finally {
    db.close();
  }
}

export async function setCachedFaces(record: CachedFaceRecord): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_CACHE, 'readwrite');
    tx.objectStore(STORE_CACHE).put(record);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to cache photo data.'));
    });
  } finally {
    db.close();
  }
}

export async function clearFaceCache(): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_CACHE, 'readwrite');
    tx.objectStore(STORE_CACHE).clear();
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to clear cache.'));
    });
  } finally {
    db.close();
  }
}

export async function saveVideoFrameBlob(record: StoredVideoFrameRecord): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_VIDEO_FRAMES, 'readwrite');
    tx.objectStore(STORE_VIDEO_FRAMES).put(record);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to save video frame.'));
    });
  } finally {
    db.close();
  }
}

export async function getVideoFrameBlob(
  videoRunId: string,
  index: number
): Promise<StoredVideoFrameRecord | null> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_VIDEO_FRAMES, 'readonly');
    const val = await reqToPromise(tx.objectStore(STORE_VIDEO_FRAMES).get(`${videoRunId}:${index}`));
    return (val as StoredVideoFrameRecord | undefined) ?? null;
  } finally {
    db.close();
  }
}

export async function clearVideoRunFrames(videoRunId: string): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_VIDEO_FRAMES, 'readwrite');
    const idx = tx.objectStore(STORE_VIDEO_FRAMES).index('by_run');
    const keys = await reqToPromise(idx.getAllKeys(videoRunId));
    for (const k of keys) tx.objectStore(STORE_VIDEO_FRAMES).delete(k);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to clear video frames.'));
    });
  } finally {
    db.close();
  }
}

export async function saveDraftRecord(record: SortDraftRecord | VideoDraftRecord): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_DRAFTS, 'readwrite');
    tx.objectStore(STORE_DRAFTS).put(record);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to save session draft.'));
    });
  } finally {
    db.close();
  }
}

export async function getDraftRecord<T extends SortDraftRecord | VideoDraftRecord>(
  id: T['id']
): Promise<T | null> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_DRAFTS, 'readonly');
    const val = await reqToPromise(tx.objectStore(STORE_DRAFTS).get(id));
    return (val as T | undefined) ?? null;
  } finally {
    db.close();
  }
}

export async function deleteDraftRecord(id: 'sort_draft' | 'video_draft'): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_DRAFTS, 'readwrite');
    tx.objectStore(STORE_DRAFTS).delete(id);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to clear draft.'));
    });
  } finally {
    db.close();
  }
}

export async function saveMediaHistoryEntry(entry: MediaHistoryRecord): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_MEDIA_HISTORY, 'readwrite');
    tx.objectStore(STORE_MEDIA_HISTORY).put(entry);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to save item to history.'));
    });
  } finally {
    db.close();
  }
}

export async function listMediaHistoryEntries(): Promise<MediaHistoryRecord[]> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_MEDIA_HISTORY, 'readonly');
    const all = (await reqToPromise(tx.objectStore(STORE_MEDIA_HISTORY).getAll())) as MediaHistoryRecord[];
    return all.sort((a, b) => b.createdAt - a.createdAt);
  } finally {
    db.close();
  }
}

export async function getMediaHistoryEntry(id: string): Promise<MediaHistoryRecord | null> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_MEDIA_HISTORY, 'readonly');
    const val = await reqToPromise(tx.objectStore(STORE_MEDIA_HISTORY).get(id));
    return (val as MediaHistoryRecord | undefined) ?? null;
  } finally {
    db.close();
  }
}

export async function renameMediaHistoryEntry(id: string, title: string): Promise<void> {
  const entry = await getMediaHistoryEntry(id);
  if (!entry) return;
  entry.title = title.trim() || entry.title;
  await saveMediaHistoryEntry(entry);
}

export async function deleteMediaHistoryEntry(id: string): Promise<void> {
  const entry = await getMediaHistoryEntry(id);
  if (entry?.videoRunId) {
    await clearVideoRunFrames(entry.videoRunId).catch(() => {});
  }
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_MEDIA_HISTORY, 'readwrite');
    tx.objectStore(STORE_MEDIA_HISTORY).delete(id);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to delete history entry.'));
    });
  } finally {
    db.close();
  }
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
  try {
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
  } finally {
    db.close();
  }
}

export async function clearAllBrowserData(): Promise<void> {
  const db = await openDb();
  try {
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
  } finally {
    db.close();
  }
}

export async function makeThumbnailDataUrl(blob: Blob, maxEdge = 128): Promise<string> {
  if (typeof createImageBitmap === 'function') {
    const bmp = await createImageBitmap(blob);
    const scale = Math.min(1, maxEdge / Math.max(bmp.width || 1, bmp.height || 1));
    const w = Math.max(1, Math.round((bmp.width || 1) * scale));
    const h = Math.max(1, Math.round((bmp.height || 1) * scale));
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) {
      bmp.close();
      return '';
    }
    ctx.drawImage(bmp, 0, 0, w, h);
    bmp.close();
    return c.toDataURL('image/jpeg', 0.72);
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
