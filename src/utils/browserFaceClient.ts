/**
 * Main-thread coordinator for the local onnxruntime-web face sorting Web Worker.
 * Runs det_500m.onnx + w600k_mbf.onnx entirely in the browser with WebGPU/WASM,
 * SHA-256 IndexedDB caching, pause/resume/cancel, speed, and ETA.
 */
import {
  autoMergeConfidentSplits,
  clusterByAverageLink,
  resolveUniqueFilename,
  sanitizeFolderName,
  separateOthersFromClusters,
  type ClusteringConstraints,
} from '../engine/facenestEngine';
import type { EngineCopyAction, EngineFaceObservation, EngineImportResult } from '../types/facenest';
import { loadClusteringConstraints } from './clusteringConstraints';
import { applyKnownPeopleNames, loadKnownPeople } from './knownPeople';
import {
  getCachedFaces,
  makePreviewThumbnailBlob,
  makeThumbnailDataUrl,
  saveBrowserRun,
  setCachedFaces,
  sha256Blob,
  type StoredBrowserRun,
  type StoredRunItem,
} from './facenestDb';
import {
  convertHeicBlobToJpeg,
  isHeicFileOrName,
  makeFaceCropDataUrl,
  normalizeBbox,
} from './previewUtils';
import { hydrateClusterPhotoPaths, isValidFaceCacheEntry, scoreFaceShotFactors } from './scrfdMath';
import { publicAssetUrl } from './assetUrl';
import {
  deleteCachedEngineUrls,
  ENGINE_MODEL_CACHE_NAME,
  formatFriendlyEngineError,
  isValidAssetBuffer,
  isValidAssetResponse,
  preflightVerifyEngineAssets,
} from './engineAssets';
import { decodeRgbaInWorker } from './thumbWorkerClient';
import { recordSafeUploadSignals } from './learnerWorkerClient';
import { APP_VERSION } from './appVersion';

/**
 * Pure guard for silent total failures (P2): triggers when a large decoded batch
 * returns zero faces, or when inference/model errors produce zero usable faces.
 */
export function detectSilentTotalFailure(params: {
  decodedCount: number;
  faceCount: number;
  errorCount: number;
  largeBatchThreshold?: number;
}): string | null {
  const threshold = params.largeBatchThreshold ?? 10;
  if (params.faceCount > 0) return null;
  if (params.errorCount > 0 && (params.decodedCount > 0 || params.errorCount >= 3)) {
    return `Face detection failed across ${params.errorCount} item(s) with 0 faces found (v${APP_VERSION}). Nothing was cached or saved as a completed run — please retry.`;
  }
  if (params.decodedCount >= threshold) {
    return `Zero faces were detected across all ${params.decodedCount} decoded photo(s) (v${APP_VERSION}). To avoid saving a broken run or poisoning the cache, this batch was NOT cached or saved. Click Retry to rescan fresh.`;
  }
  return null;
}

/** Standard (non-crowd, non-fast) scan settings used by both Sort and Find People. */
export const STANDARD_DECODE_MAX_SIDE = 1280;
export const STANDARD_DET_THRESHOLD = 0.44;

/**
 * Shared cache key used by BOTH Sort and Find People so nothing is ever scanned twice.
 */
export const FACE_CACHE_VERSION = 'v8';

export function sharedFaceCacheKey(
  sha256: string,
  inputSize: number,
  recModel: RecModelKind,
  crowdMode: boolean
): string {
  return `${sha256}:${inputSize}:${recModel}:${crowdMode ? 'crowd' : 'std'}:${FACE_CACHE_VERSION}`;
}

/**
 * Ordered candidate cache keys for reading reusable embeddings across Sort and Find People
 * (exact match first, then higher/other detector sizes and legacy keys from the same model).
 */
export function getCandidateCacheKeys(
  sha256: string,
  inputSize: number,
  recModel: RecModelKind,
  crowdMode: boolean
): string[] {
  const mode = crowdMode ? 'crowd' : 'std';
  // Only the same or a higher detector size may be reused: a lower-resolution scan
  // (e.g. Fast mode) must never stand in for a full one.
  const sizes = Array.from(new Set([inputSize, 640, 480, 320])).filter((s) => s >= inputSize);
  const keys: string[] = [];
  for (const s of sizes) {
    keys.push(`${sha256}:${s}:${recModel}:${mode}:${FACE_CACHE_VERSION}`);
  }
  // A crowd scan has strictly higher recall so non-crowd callers can safely reuse it.
  if (!crowdMode) {
    keys.push(`${sha256}:${inputSize}:${recModel}:crowd:${FACE_CACHE_VERSION}`);
  }
  // Legacy keys for non-empty valid face entries only (zero-face legacy entries are ALWAYS rejected).
  for (const s of sizes) {
    keys.push(`${sha256}:${s}:${recModel}:${mode}:v5`);
  }
  for (const s of sizes) {
    keys.push(`${sha256}:${s}:${recModel}:${mode}:v4`);
  }
  keys.push(`${sha256}:${inputSize}:${recModel}:${mode}:cpu3`);
  keys.push(`${sha256}:${inputSize}:${recModel}:${mode}:fp1`);
  return keys;
}

/**
 * Decides whether a cached face entry is safe to reuse.
 * - Non-empty valid entries can be reused from exact, higher-res, crowd, or legacy keys.
 * - Empty ([]) entries are ONLY trusted when they came from the current version with zeroFaceVerified === true
 *   (padded close-up, 90°/270° retries, and crowd tile pass all ran without error and found 0 faces).
 */
export function shouldTrustCachedFaceEntry(
  requestedKey: string,
  candidateKey: string,
  faces: Array<{ det_score: number; embedding?: number[] }>,
  zeroFaceVerified = false
): boolean {
  if (!isValidFaceCacheEntry(faces)) return false;
  if (faces.length > 0) return true;
  if (!zeroFaceVerified) return false;
  const reqParts = requestedKey.split(':');
  const candParts = candidateKey.split(':');
  const reqSize = Number(reqParts[1] ?? 0);
  const candSize = Number(candParts[1] ?? 0);
  const reqCrowd = reqParts[3] === 'crowd';
  const candCrowd = candParts[3] === 'crowd';
  const candVer = candParts[4] ?? '';
  if (candVer !== FACE_CACHE_VERSION) return false;
  return candSize >= reqSize && (!reqCrowd || candCrowd);
}

async function lookupSharedFaceCache(
  sha256: string,
  inputSize: number,
  recModel: RecModelKind,
  crowdMode: boolean
) {
  const candidates = getCandidateCacheKeys(sha256, inputSize, recModel, crowdMode);
  const requestedKey = candidates[0];
  for (const key of candidates) {
    const cached = await getCachedFaces(key);
    if (
      cached &&
      shouldTrustCachedFaceEntry(requestedKey, key, cached.faces, cached.zeroFaceVerified === true) &&
      hasValidNormalizedBoxes(cached.faces, cached.width, cached.height)
    ) {
      return cached;
    }
  }
  return null;
}

export type RecModelKind = 'mbf' | 'r50';

/**
 * Picks a safe worker count based on GPU availability, CPU cores, device RAM,
 * and model size (w600k_r50 uses ~167 MB per worker, so we stay conservative).
 */
export type SpeedProfile = 'fast' | 'responsive';

export interface WorkerThreadPlan {
  workers: number;
  threadsPerWorker: number;
  totalThreads: number;
}

/**
 * Computes a non-oversubscribed worker + WASM thread allocation based on device
 * cores, reported memory, WebGPU availability, cross-origin isolation, and speed profile.
 * - `fast`: uses parallel workers while ensuring `workers * threadsPerWorker <= cores`.
 * - `responsive`: leaves CPU cores free so the UI and other apps stay smooth.
 */
export function computeWorkerAndThreadPlan(options: {
  hardwareConcurrency?: number;
  deviceMemoryGb?: number;
  hasWebGpu: boolean;
  highAccuracy: boolean;
  speedProfile?: SpeedProfile;
  crossOriginIsolated?: boolean;
}): WorkerThreadPlan {
  const cores = Math.max(1, Math.floor(options.hardwareConcurrency ?? 2));
  const ramGb = options.deviceMemoryGb ?? 4;
  const isolated = Boolean(options.crossOriginIsolated);
  const profile: SpeedProfile = options.speedProfile ?? 'responsive';

  if (options.hasWebGpu) {
    const t = isolated ? Math.min(2, Math.max(1, cores - 1)) : 1;
    return { workers: 1, threadsPerWorker: t, totalThreads: t };
  }

  const maxAllowedTotal = cores >= 2 ? cores - 1 : 1;
  let maxWorkers = 1;
  if (options.highAccuracy) {
    maxWorkers = ramGb < 6 || cores < 4 ? 1 : 2;
  } else if (profile === 'fast') {
    if (ramGb < 4) maxWorkers = 1;
    else if (cores >= 8 && ramGb >= 8) maxWorkers = 4;
    else if (cores >= 4) maxWorkers = 4;
    else maxWorkers = 1;
  } else {
    // Responsive mode leaves CPU headroom so the device stays smooth while sorting.
    maxWorkers = ramGb < 6 || cores <= 4 ? 1 : 2;
  }
  maxWorkers = Math.max(1, Math.min(maxWorkers, maxAllowedTotal));

  if (!isolated) {
    // Keep non-isolated worker count conservative (up to 4 on 8c/8GB fast, 2 on 4c fast).
    const baseWorkers = options.highAccuracy
      ? maxWorkers
      : profile === 'fast'
        ? ramGb < 4
          ? 1
          : cores >= 8 && ramGb >= 8
            ? 4
            : cores >= 4
              ? 2
              : 1
        : maxWorkers;
    const workers = Math.max(1, Math.min(baseWorkers, maxAllowedTotal));
    return { workers, threadsPerWorker: 1, totalThreads: workers };
  }

  // Always keep workers * threadsPerWorker strictly below hardwareConcurrency when cores >= 2,
  // while maximizing utilization of the available thread budget (preferring independent workers
  // on ties to avoid WASM pthread barrier overhead).
  const threadBudget =
    profile === 'fast'
      ? maxAllowedTotal
      : Math.max(1, Math.min(maxAllowedTotal, Math.floor(cores * 0.6)));
  let bestW = 1;
  let bestT = 1;
  let bestTotal = 1;
  for (let w = 1; w <= maxWorkers; w++) {
    const t = Math.min(4, Math.floor(threadBudget / w));
    if (t < 1) continue;
    const total = w * t;
    const betterBalance = total === bestTotal && t === 2 && bestT !== 2 && w <= 3;
    if (total > bestTotal || betterBalance) {
      bestW = w;
      bestT = t;
      bestTotal = total;
    }
  }
  return {
    workers: bestW,
    threadsPerWorker: bestT,
    totalThreads: bestTotal,
  };
}

export interface ResolvedScanSettings {
  speedProfile: SpeedProfile;
  inputSize: number;
  decodeMaxSide: number;
  detScoreThreshold: number;
  crowdMode: boolean;
  retryCloseup: boolean;
  fastMode: boolean;
}

/**
 * Resolves consistent detector/decode settings across all 16 combinations of
 * (fastMode, retryCloseup, crowdMode, speedProfile).
 */
export function resolveScanSettings(options: {
  fastMode: boolean;
  retryCloseup: boolean;
  crowdMode?: boolean;
  speedProfile?: SpeedProfile;
  isLowRamDevice?: boolean;
}): ResolvedScanSettings {
  const fastMode = Boolean(options.fastMode);
  const crowdMode = Boolean(options.crowdMode);
  const retryCloseup = Boolean(options.retryCloseup);
  const speedProfile: SpeedProfile = options.speedProfile ?? (fastMode ? 'fast' : 'responsive');
  const isLowRamDevice = Boolean(options.isLowRamDevice);

  // Keep detection input size, decode resolution, and score thresholds identical
  // between phone and PC so both devices produce the same matches. Device memory
  // only controls worker/thread parallelism in computeWorkerAndThreadPlan.
  void isLowRamDevice;
  const inputSize = crowdMode
    ? fastMode
      ? 480
      : 640
    : fastMode
      ? 320
      : speedProfile === 'fast'
        ? 480
        : 640;

  const decodeMaxSide = crowdMode
    ? fastMode
      ? 1800
      : 2200
    : fastMode
      ? 640
      : speedProfile === 'fast'
        ? 768
        : STANDARD_DECODE_MAX_SIDE;

  // Sort and Find People share one face cache, so they must scan with the same values.
  const detScoreThreshold = crowdMode ? 0.36 : STANDARD_DET_THRESHOLD;

  return {
    speedProfile,
    inputSize,
    decodeMaxSide,
    detScoreThreshold,
    crowdMode,
    retryCloseup,
    fastMode,
  };
}

export function computeRecommendedWorkers(options: {
  hardwareConcurrency?: number;
  deviceMemoryGb?: number;
  hasWebGpu: boolean;
  highAccuracy: boolean;
  speedProfile?: SpeedProfile;
}): number {
  return computeWorkerAndThreadPlan({ ...options, crossOriginIsolated: false }).workers;
}

export type GpuStatus = 'active' | 'off' | 'unavailable' | 'fallback';

export interface BrowserSortProgress {
  status: 'loading-model' | 'running' | 'paused' | 'completed' | 'cancelled' | 'error';
  provider: 'WebGPU' | 'WASM' | 'initializing';
  done: number;
  total: number;
  percent: number;
  imagesPerSec: number;
  elapsedSeconds: number;
  etaSeconds: number | null;
  cacheHits: number;
  currentName: string;
  message: string;
  numThreads: number;
  workerCount: number;
  totalThreads?: number;
  crossOriginIsolated: boolean;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  gpuRecoveredCount: number;
}

export interface BrowserSortInputItem {
  id: string;
  name: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page' | 'video-frame';
  timestampSeconds?: number;
  blob: Blob;
}

type WorkerMeta = {
  provider: 'WebGPU' | 'WASM';
  recModel: RecModelKind;
  fallbackReason: string | null;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  numThreads: number;
  crossOriginIsolated: boolean;
};

type WorkerPending = {
  resolve: (value: {
    provider: 'WebGPU' | 'WASM';
    faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
    elapsedMs: number;
    gpuStatus: GpuStatus;
    gpuReason: string | null;
    gpuRecovered: boolean;
    numThreads: number;
    crossOriginIsolated: boolean;
    zeroFaceVerified?: boolean;
  }) => void;
  reject: (err: Error) => void;
};

type WorkerSlot = {
  worker: Worker;
  provider: 'WebGPU' | 'WASM' | null;
  recModel: RecModelKind | null;
  speedProfile: SpeedProfile | null;
  preferWebGpu: boolean | null;
  threadsPerWorker: number;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  numThreads: number;
  crossOriginIsolated: boolean;
  pending: Map<string, WorkerPending>;
};

let sharedSlots: WorkerSlot[] = [];
let sharedProvider: 'WebGPU' | 'WASM' | null = null;
let sharedRecModel: RecModelKind | null = null;
let sharedFallbackReason: string | null = null;
let sharedGpuStatus: GpuStatus = 'off';
let sharedGpuReason: string | null = 'Off (using CPU mode).';
let sharedNumThreads = 1;
let sharedCrossOriginIsolated =
  typeof self !== 'undefined' && Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);
let reqSeq = 0;

function createWorkerSlot(): WorkerSlot {
  const worker = new Worker(new URL('../workers/faceWorker.ts', import.meta.url), {
    type: 'module',
  });
  const slot: WorkerSlot = {
    worker,
    provider: null,
    recModel: null,
    speedProfile: null,
    preferWebGpu: null,
    threadsPerWorker: 1,
    gpuStatus: 'off',
    gpuReason: 'Off (using CPU mode).',
    numThreads: 1,
    crossOriginIsolated: sharedCrossOriginIsolated,
    pending: new Map(),
  };
  worker.onmessage = (ev: MessageEvent) => {
    const msg = ev.data as {
      type: 'ready' | 'result' | 'error';
      id?: string;
      provider?: 'WebGPU' | 'WASM';
      recModel?: RecModelKind;
      fallbackReason?: string | null;
      gpuStatus?: GpuStatus;
      gpuReason?: string | null;
      gpuRecovered?: boolean;
      numThreads?: number;
      crossOriginIsolated?: boolean;
      faces?: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
      zeroFaceVerified?: boolean;
      elapsedMs?: number;
      message?: string;
    };
    if (msg.type === 'ready' && msg.provider) {
      slot.provider = msg.provider;
      slot.recModel = msg.recModel ?? slot.recModel;
      slot.gpuStatus = msg.gpuStatus ?? (msg.provider === 'WebGPU' ? 'active' : 'off');
      slot.gpuReason = msg.gpuReason ?? null;
      slot.numThreads = msg.numThreads ?? slot.numThreads;
      slot.crossOriginIsolated = Boolean(msg.crossOriginIsolated ?? slot.crossOriginIsolated);
      sharedProvider = msg.provider;
      sharedRecModel = slot.recModel;
      sharedGpuStatus = slot.gpuStatus;
      sharedGpuReason = slot.gpuReason;
      sharedNumThreads = slot.numThreads;
      sharedCrossOriginIsolated = slot.crossOriginIsolated;
      if (msg.fallbackReason) sharedFallbackReason = msg.fallbackReason;
      return;
    }
    if (msg.type === 'result' && msg.id) {
      const p = slot.pending.get(msg.id);
      if (p) {
        slot.pending.delete(msg.id);
        slot.provider = msg.provider ?? slot.provider ?? 'WASM';
        slot.gpuStatus = msg.gpuStatus ?? slot.gpuStatus;
        slot.gpuReason = msg.gpuReason ?? slot.gpuReason;
        slot.numThreads = msg.numThreads ?? slot.numThreads;
        slot.crossOriginIsolated = Boolean(msg.crossOriginIsolated ?? slot.crossOriginIsolated);
        sharedProvider = slot.provider;
        sharedGpuStatus = slot.gpuStatus;
        sharedGpuReason = slot.gpuReason;
        sharedNumThreads = slot.numThreads;
        sharedCrossOriginIsolated = slot.crossOriginIsolated;
        p.resolve({
          provider: slot.provider,
          faces: msg.faces ?? [],
          elapsedMs: msg.elapsedMs ?? 0,
          gpuStatus: slot.gpuStatus,
          gpuReason: slot.gpuReason,
          gpuRecovered: Boolean(msg.gpuRecovered),
          numThreads: slot.numThreads,
          crossOriginIsolated: slot.crossOriginIsolated,
          zeroFaceVerified: Boolean(msg.zeroFaceVerified),
        });
      }
      return;
    }
    if (msg.type === 'error') {
      if (msg.id) {
        const p = slot.pending.get(msg.id);
        if (p) {
          slot.pending.delete(msg.id);
          p.reject(new Error(msg.message || 'Face worker error.'));
        }
      } else {
        for (const [k, p] of slot.pending.entries()) {
          slot.pending.delete(k);
          p.reject(new Error(msg.message || 'Face worker error.'));
        }
      }
    }
  };
  worker.onerror = (ev) => {
    const err = new Error(ev.message || 'Face worker crashed.');
    for (const [k, p] of slot.pending.entries()) {
      slot.pending.delete(k);
      p.reject(err);
    }
  };
  return slot;
}

function terminatePoolSlots(): void {
  for (const s of sharedSlots) {
    try {
      s.worker.terminate();
    } catch {
      // ignore
    }
  }
  sharedSlots = [];
  sharedProvider = null;
  sharedRecModel = null;
  sharedFallbackReason = null;
  sharedGpuStatus = 'off';
  sharedGpuReason = 'Off (using CPU mode).';
  sharedNumThreads = 1;
}

function hasValidNormalizedBoxes(
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>,
  width?: number,
  height?: number
): boolean {
  if (faces.length === 0) return true;
  if (typeof width === 'number' && width > 0 && typeof height === 'number' && height > 0) {
    return true;
  }
  return faces.every(
    (f) =>
      Array.isArray(f.bbox_norm) &&
      f.bbox_norm.length === 4 &&
      f.bbox_norm.every((n) => Number.isFinite(n)) &&
      f.bbox_norm[2] > f.bbox_norm[0] &&
      f.bbox_norm[3] > f.bbox_norm[1]
  );
}

function hydrateNormalizedBoxes(
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>,
  width?: number,
  height?: number
): Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>> {
  if (faces.length === 0) return faces;
  const w = width && width > 0 ? width : 0;
  const h = height && height > 0 ? height : 0;
  return faces.map((f) => {
    if (
      Array.isArray(f.bbox_norm) &&
      f.bbox_norm.length === 4 &&
      f.bbox_norm.every((n) => Number.isFinite(n)) &&
      f.bbox_norm[2] > f.bbox_norm[0] &&
      f.bbox_norm[3] > f.bbox_norm[1]
    ) {
      return f;
    }
    if (w > 0 && h > 0 && f.bbox) {
      const bn = normalizeBbox(f.bbox, w, h);
      if (bn) return { ...f, bbox_norm: bn };
    }
    return f;
  });
}

async function loadModelBytesOnce(url: string, bypassCache = false): Promise<ArrayBuffer | undefined> {
  if (typeof caches !== 'undefined' && !bypassCache) {
    try {
      const cache = await caches.open(ENGINE_MODEL_CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        const check = isValidAssetBuffer(url, buf);
        if (check.ok) return buf;
        console.warn('[FaceNest model cache invalid, deleting]', url, check.reason);
        await cache.delete(url);
      }
      const resp = await fetch(url);
      const respCheck = await isValidAssetResponse(url, resp);
      if (!respCheck.ok) {
        console.error('[FaceNest model fetch invalid]', url, respCheck.reason);
        return undefined;
      }
      const buf = await resp.arrayBuffer();
      const bufCheck = isValidAssetBuffer(url, buf);
      if (!bufCheck.ok) {
        console.error('[FaceNest model buffer invalid]', url, bufCheck.reason);
        return undefined;
      }
      await cache.put(
        url,
        new Response(buf, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } })
      );
      return buf;
    } catch (err) {
      console.warn('[FaceNest model cache read failed, falling back to direct fetch]', url, err);
    }
  }
  try {
    const fetchUrl = bypassCache ? `${url}${url.includes('?') ? '&' : '?'}fnretry=${Date.now()}` : url;
    const resp = await fetch(fetchUrl, bypassCache ? { cache: 'reload' } : undefined);
    const respCheck = await isValidAssetResponse(url, resp);
    if (!respCheck.ok) {
      console.error('[FaceNest model direct fetch invalid]', fetchUrl, respCheck.reason);
      return undefined;
    }
    const buf = await resp.arrayBuffer();
    const bufCheck = isValidAssetBuffer(url, buf);
    if (!bufCheck.ok) {
      console.error('[FaceNest model direct buffer invalid]', fetchUrl, bufCheck.reason);
      return undefined;
    }
    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(ENGINE_MODEL_CACHE_NAME);
        await cache.put(
          url,
          new Response(buf, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } })
        );
      } catch {
        // ignore quota/private mode errors
      }
    }
    return buf;
  } catch (err) {
    console.error('[FaceNest model fetch error]', url, err);
    return undefined;
  }
}

async function initSlot(
  slot: WorkerSlot,
  preferWebGpu: boolean,
  recModel: RecModelKind,
  speedProfile: SpeedProfile = 'responsive',
  threadsPerWorker = 1,
  detModelBytes?: ArrayBuffer,
  recModelBytes?: ArrayBuffer,
  forceSingleThread = false
): Promise<WorkerMeta> {
  if (
    slot.provider &&
    slot.recModel === recModel &&
    slot.speedProfile === speedProfile &&
    slot.preferWebGpu === preferWebGpu &&
    slot.threadsPerWorker === threadsPerWorker
  ) {
    return {
      provider: slot.provider,
      recModel: slot.recModel,
      fallbackReason: null,
      gpuStatus: slot.gpuStatus,
      gpuReason: slot.gpuReason,
      numThreads: slot.numThreads,
      crossOriginIsolated: slot.crossOriginIsolated,
    };
  }
  return new Promise((resolve, reject) => {
    const onMsg = (ev: MessageEvent) => {
      const msg = ev.data as {
        type?: string;
        provider?: 'WebGPU' | 'WASM';
        recModel?: RecModelKind;
        fallbackReason?: string | null;
        gpuStatus?: GpuStatus;
        gpuReason?: string | null;
        numThreads?: number;
        crossOriginIsolated?: boolean;
        message?: string;
      };
      if (msg.type === 'ready' && msg.provider) {
        slot.worker.removeEventListener('message', onMsg);
        slot.provider = msg.provider;
        slot.recModel = msg.recModel ?? recModel;
        slot.speedProfile = speedProfile;
        slot.preferWebGpu = preferWebGpu;
        slot.threadsPerWorker = msg.numThreads ?? threadsPerWorker;
        slot.gpuStatus = msg.gpuStatus ?? (msg.provider === 'WebGPU' ? 'active' : 'off');
        slot.gpuReason = msg.gpuReason ?? null;
        slot.numThreads = msg.numThreads ?? threadsPerWorker;
        slot.crossOriginIsolated = Boolean(msg.crossOriginIsolated ?? sharedCrossOriginIsolated);
        sharedProvider = msg.provider;
        sharedRecModel = slot.recModel;
        sharedGpuStatus = slot.gpuStatus;
        sharedGpuReason = slot.gpuReason;
        sharedNumThreads = slot.numThreads;
        sharedCrossOriginIsolated = slot.crossOriginIsolated;
        sharedFallbackReason = msg.fallbackReason ?? null;
        resolve({
          provider: msg.provider,
          recModel: slot.recModel,
          fallbackReason: msg.fallbackReason ?? null,
          gpuStatus: slot.gpuStatus,
          gpuReason: slot.gpuReason,
          numThreads: slot.numThreads,
          crossOriginIsolated: slot.crossOriginIsolated,
        });
      } else if (msg.type === 'error') {
        slot.worker.removeEventListener('message', onMsg);
        slot.provider = null;
        reject(new Error(msg.message || 'Could not start face detection engine.'));
      }
    };
    slot.worker.addEventListener('message', onMsg);
    const detClone = detModelBytes ? detModelBytes.slice(0) : undefined;
    const recClone = recModelBytes ? recModelBytes.slice(0) : undefined;
    const transfers: Transferable[] = [];
    if (detClone) transfers.push(detClone);
    if (recClone) transfers.push(recClone);
    slot.worker.postMessage(
      {
        type: 'init',
        preferWebGpu,
        recModel,
        speedProfile,
        threadsPerWorker: forceSingleThread ? 1 : threadsPerWorker,
        forceSingleThread,
        detModelBytes: detClone,
        recModelBytes: recClone,
      },
      transfers
    );
  });
}

export async function ensureBrowserFaceEngine(
  preferWebGpu = false,
  recModel: RecModelKind = 'mbf',
  forceFreshEngine = false
): Promise<'WebGPU' | 'WASM'> {
  if (!forceFreshEngine && sharedSlots.length > 0 && sharedProvider && sharedRecModel === recModel) {
    return sharedProvider;
  }
  if (forceFreshEngine) {
    terminatePoolSlots();
    await deleteCachedEngineUrls([
      publicAssetUrl('models/det_500m.onnx'),
      publicAssetUrl('models/w600k_mbf.onnx'),
      publicAssetUrl('ort/ort-wasm-simd-threaded.wasm'),
      publicAssetUrl('ort/ort-wasm-simd-threaded.mjs'),
    ]);
  }
  if (sharedSlots.length === 0) {
    sharedSlots.push(createWorkerSlot());
  }
  try {
    const preDet = recModel === 'mbf' ? await loadModelBytesOnce(publicAssetUrl('models/det_500m.onnx'), forceFreshEngine) : undefined;
    const preRec = recModel === 'mbf' ? await loadModelBytesOnce(publicAssetUrl('models/w600k_mbf.onnx'), forceFreshEngine) : undefined;
    const info = await initSlot(sharedSlots[0], preferWebGpu, recModel, 'responsive', 1, preDet, preRec);
    return info.provider;
  } catch (err) {
    terminatePoolSlots();
    throw err;
  }
}

async function ensureWorkerPool(
  recModel: RecModelKind,
  preferWebGpu = false,
  speedProfile: SpeedProfile = 'responsive',
  forceFreshEngine = false
): Promise<{
  slots: WorkerSlot[];
  provider: 'WebGPU' | 'WASM';
  recModelUsed: RecModelKind;
  fallbackReason: string | null;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  numThreads: number;
  totalThreads: number;
  crossOriginIsolated: boolean;
}> {
  const nav = navigator as Navigator & { deviceMemory?: number };
  let forceSingleThread = false;

  const requiredUrls = [
    publicAssetUrl('models/det_500m.onnx'),
    publicAssetUrl('models/w600k_mbf.onnx'),
    publicAssetUrl('ort/ort-wasm-simd-threaded.wasm'),
    publicAssetUrl('ort/ort-wasm-simd-threaded.mjs'),
  ];

  if (forceFreshEngine) {
    terminatePoolSlots();
    await deleteCachedEngineUrls(requiredUrls);
  }

  const primaryAlreadyReady =
    !forceFreshEngine &&
    sharedSlots.length > 0 &&
    Boolean(sharedSlots[0].provider) &&
    sharedSlots[0].recModel === recModel &&
    sharedSlots[0].speedProfile === speedProfile &&
    sharedSlots[0].preferWebGpu === preferWebGpu;

  let bypassCacheForLoad = forceFreshEngine;
  if (!primaryAlreadyReady) {
    // 1. Pre-flight check before starting workers so bad cached text/404 replies are cleared early.
    const preflight = await preflightVerifyEngineAssets(requiredUrls, { bypassCache: forceFreshEngine });
    if (!preflight.ok) {
      if (forceFreshEngine) {
        throw new Error(formatFriendlyEngineError('Missing or invalid engine asset', preflight.failed));
      }
      await deleteCachedEngineUrls(preflight.failed.map((f) => f.url));
      const retryPreflight = await preflightVerifyEngineAssets(
        preflight.failed.map((f) => f.url),
        { bypassCache: true }
      );
      bypassCacheForLoad = true;
      if (!retryPreflight.ok) {
        throw new Error(formatFriendlyEngineError('Missing or invalid engine asset', retryPreflight.failed));
      }
    }
  }

  const initialPlan = computeWorkerAndThreadPlan({
    hardwareConcurrency: navigator.hardwareConcurrency,
    deviceMemoryGb: nav.deviceMemory,
    hasWebGpu: false,
    highAccuracy: recModel === 'r50',
    speedProfile,
    crossOriginIsolated: sharedCrossOriginIsolated,
  });

  if (sharedSlots.length === 0) {
    sharedSlots.push(createWorkerSlot());
  }

  const primaryNeedsInit = !(
    sharedSlots[0].provider &&
    sharedSlots[0].recModel === recModel &&
    sharedSlots[0].speedProfile === speedProfile &&
    sharedSlots[0].preferWebGpu === preferWebGpu &&
    sharedSlots[0].threadsPerWorker === initialPlan.threadsPerWorker
  );
  const poolNeedsModels = primaryNeedsInit || sharedSlots.length < initialPlan.workers;

  let [preDet, preRec] = poolNeedsModels && recModel === 'mbf'
    ? await Promise.all([
        loadModelBytesOnce(publicAssetUrl('models/det_500m.onnx'), bypassCacheForLoad),
        loadModelBytesOnce(publicAssetUrl('models/w600k_mbf.onnx'), bypassCacheForLoad),
      ])
    : [undefined, undefined];

  let primary: WorkerMeta;
  let recoveryNotice: string | null = null;
  try {
    primary = await initSlot(
      sharedSlots[0],
      preferWebGpu,
      recModel,
      speedProfile,
      initialPlan.threadsPerWorker,
      preDet,
      preRec,
      false
    );
  } catch (firstErr) {
    // Recovery Step A: clear ONLY bad cached engine files and retry once bypassing cache.
    terminatePoolSlots();
    await deleteCachedEngineUrls(requiredUrls);
    sharedSlots.push(createWorkerSlot());
    [preDet, preRec] = recModel === 'mbf'
      ? await Promise.all([
          loadModelBytesOnce(publicAssetUrl('models/det_500m.onnx'), true),
          loadModelBytesOnce(publicAssetUrl('models/w600k_mbf.onnx'), true),
        ])
      : [undefined, undefined];
    try {
      primary = await initSlot(
        sharedSlots[0],
        false,
        recModel,
        speedProfile,
        initialPlan.threadsPerWorker,
        preDet,
        preRec,
        false
      );
      recoveryNotice = 'Recovered face engine after refreshing cached engine files.';
    } catch {
      // Recovery Step B: fall back to single-thread engine (1 worker, 1 thread).
      terminatePoolSlots();
      sharedSlots.push(createWorkerSlot());
      forceSingleThread = true;
      try {
        primary = await initSlot(
          sharedSlots[0],
          false,
          recModel,
          'responsive',
          1,
          preDet,
          preRec,
          true
        );
        recoveryNotice = 'Switched to single-thread compatibility engine for this device.';
      } catch (finalErr) {
        terminatePoolSlots();
        const raw = finalErr instanceof Error ? finalErr.message : firstErr instanceof Error ? firstErr.message : String(finalErr);
        throw new Error(formatFriendlyEngineError(raw));
      }
    }
  }

  const effectiveModel = primary.recModel;
  const plan = forceSingleThread
    ? { workers: 1, threadsPerWorker: 1, totalThreads: 1 }
    : computeWorkerAndThreadPlan({
        hardwareConcurrency: navigator.hardwareConcurrency,
        deviceMemoryGb: nav.deviceMemory,
        hasWebGpu: primary.provider === 'WebGPU',
        highAccuracy: effectiveModel === 'r50',
        speedProfile,
        crossOriginIsolated: primary.crossOriginIsolated,
      });

  // Shrink extra workers if switching to WebGPU, single-thread fallback, or high-accuracy on low-RAM device
  while (sharedSlots.length > plan.workers) {
    const extra = sharedSlots.pop();
    try {
      extra?.worker.terminate();
    } catch {
      // ignore
    }
  }

  // Re-init any retained extra slots and create missing slots IN PARALLEL so startup takes ~1x time.
  const extraTasks: Array<Promise<void>> = [];
  for (let i = 1; i < sharedSlots.length; i++) {
    const slot = sharedSlots[i];
    extraTasks.push(
      initSlot(slot, false, effectiveModel, speedProfile, plan.threadsPerWorker, preDet, preRec, forceSingleThread)
        .then(() => {})
        .catch(() => {})
    );
  }
  const missingCount = Math.max(0, plan.workers - sharedSlots.length);
  for (let i = 0; i < missingCount; i++) {
    const slot = createWorkerSlot();
    extraTasks.push(
      initSlot(slot, false, effectiveModel, speedProfile, plan.threadsPerWorker, preDet, preRec, forceSingleThread)
        .then(() => {
          sharedSlots.push(slot);
        })
        .catch(() => {
          try {
            slot.worker.terminate();
          } catch {
            // ignore
          }
        })
    );
  }
  if (extraTasks.length > 0) {
    await Promise.all(extraTasks);
  }

  const effectiveThreadsPerWorker = primary.numThreads;
  const combinedFallback = [recoveryNotice, primary.fallbackReason ?? sharedFallbackReason]
    .filter(Boolean)
    .join(' ') || null;
  return {
    slots: sharedSlots,
    provider: primary.provider,
    recModelUsed: effectiveModel,
    fallbackReason: combinedFallback,
    gpuStatus: primary.gpuStatus,
    gpuReason: primary.gpuReason,
    numThreads: effectiveThreadsPerWorker,
    totalThreads: sharedSlots.reduce((sum, s) => sum + (s.numThreads || 1), 0),
    crossOriginIsolated: primary.crossOriginIsolated,
  };
}

async function decodeBlobToRgba(
  blob: Blob,
  maxSide = 1280,
  fileName = '',
  options?: { makeThumb?: boolean; thumbMaxEdge?: number; thumbQuality?: number }
): Promise<{
  rgba: ArrayBuffer;
  width: number;
  height: number;
  previewBlob: Blob;
  thumbBlob?: Blob;
}> {
  // Fast path: decode + downscale + optional 360px JPEG thumb off the main thread in thumbWorker.
  if (!isHeicFileOrName({ name: fileName, mimeType: blob.type })) {
    const workerDecoded = await decodeRgbaInWorker(blob, maxSide, options);
    if (workerDecoded) {
      return {
        rgba: workerDecoded.rgba,
        width: workerDecoded.width,
        height: workerDecoded.height,
        previewBlob: blob,
        thumbBlob: workerDecoded.thumbBlob,
      };
    }
  }

  const canvas = document.createElement('canvas');
  let srcW = 0;
  let srcH = 0;
  let drawn = false;
  let sourceBlob = blob;

  const tryDecode = async (input: Blob): Promise<boolean> => {
    if (typeof createImageBitmap === 'function') {
      let bmp: ImageBitmap | null = null;
      try {
        bmp = await createImageBitmap(input, { imageOrientation: 'from-image' });
      } catch {
        try {
          bmp = await createImageBitmap(input);
        } catch {
          bmp = null;
        }
      }
      if (bmp) {
        try {
          srcW = bmp.width;
          srcH = bmp.height;
          const scale = Math.min(1, maxSide / Math.max(1, srcW, srcH));
          canvas.width = Math.max(1, Math.round(srcW * scale));
          canvas.height = Math.max(1, Math.round(srcH * scale));
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) throw new Error('Canvas 2D unavailable.');
          ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
          return true;
        } finally {
          bmp.close();
        }
      }
    }

    const url = URL.createObjectURL(input);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Image format could not be decoded by this browser.'));
        el.src = url;
      });
      srcW = img.naturalWidth;
      srcH = img.naturalHeight;
      const scale = Math.min(1, maxSide / Math.max(1, srcW, srcH));
      canvas.width = Math.max(1, Math.round(srcW * scale));
      canvas.height = Math.max(1, Math.round(srcH * scale));
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('Canvas 2D unavailable.');
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      return true;
    } catch {
      return false;
    } finally {
      URL.revokeObjectURL(url);
    }
  };

  drawn = await tryDecode(sourceBlob);
  if (!drawn && isHeicFileOrName({ name: fileName, mimeType: blob.type })) {
    const converted = await convertHeicBlobToJpeg(blob, 0.88);
    if (converted) {
      sourceBlob = converted;
      drawn = await tryDecode(sourceBlob);
    }
  }
  if (!drawn) {
    canvas.width = 0;
    canvas.height = 0;
    throw new Error(
      isHeicFileOrName({ name: fileName, mimeType: blob.type })
        ? 'HEIC photo could not be decoded on this browser. Convert to JPG or open on iPhone/Safari.'
        : 'Image format could not be decoded by this browser.'
    );
  }

  const canvasW = canvas.width;
  const canvasH = canvas.height;
  let rgbaBuffer: ArrayBuffer;
  let previewBlob: Blob = sourceBlob;
  let thumbBlob: Blob | undefined;
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D unavailable.');
    const imageData = ctx.getImageData(0, 0, canvasW, canvasH);
    // Transfer the backing buffer directly when it fills the entire ArrayBuffer (halves peak RAM on phones).
    rgbaBuffer =
      imageData.data.byteOffset === 0 && imageData.data.byteLength === imageData.data.buffer.byteLength
        ? imageData.data.buffer
        : imageData.data.buffer.slice(imageData.data.byteOffset, imageData.data.byteOffset + imageData.data.byteLength);

    if (options?.makeThumb) {
      // Encode the 360px preview thumbnail directly from the already-decoded canvas (no second decode/encode!).
      const tMax = options.thumbMaxEdge ?? 360;
      const tScale = Math.min(1, tMax / Math.max(1, canvasW, canvasH));
      const tw = Math.max(1, Math.round(canvasW * tScale));
      const th = Math.max(1, Math.round(canvasH * tScale));
      const tc = document.createElement('canvas');
      try {
        tc.width = tw;
        tc.height = th;
        const tctx = tc.getContext('2d');
        if (tctx) {
          tctx.fillStyle = '#ffffff';
          tctx.fillRect(0, 0, tw, th);
          tctx.drawImage(canvas, 0, 0, tw, th);
          const encoded = await new Promise<Blob | null>((r) =>
            tc.toBlob(r, 'image/jpeg', options.thumbQuality ?? 0.76)
          );
          if (encoded) thumbBlob = encoded;
        }
      } finally {
        tc.width = 0;
        tc.height = 0;
      }
    } else if (blob.size > 380 * 1024 || canvasW < srcW) {
      // Save a moderately sized JPEG copy only when keepLocalCopy is enabled.
      const jpeg = await new Promise<Blob | null>((r) => canvas.toBlob(r, 'image/jpeg', 0.85));
      if (jpeg) previewBlob = jpeg;
    }
  } finally {
    // Release iOS Safari / Android Chrome canvas backing-store memory immediately.
    canvas.width = 0;
    canvas.height = 0;
  }

  return {
    rgba: rgbaBuffer,
    width: canvasW,
    height: canvasH,
    previewBlob,
    thumbBlob,
  };
}

// Fast in-session hash memo for unchanged File objects so re-sorts skip re-reading multi-MB bytes.
const sessionFileHashMemo = new Map<string, string>();

async function fastSha256Blob(blob: Blob): Promise<string> {
  if (typeof File !== 'undefined' && blob instanceof File && blob.lastModified > 0) {
    const memoKey = `${blob.name}|${blob.size}|${blob.lastModified}`;
    const hit = sessionFileHashMemo.get(memoKey);
    if (hit) return hit;
    const hash = await sha256Blob(blob);
    if (sessionFileHashMemo.size > 5000) sessionFileHashMemo.clear();
    sessionFileHashMemo.set(memoKey, hash);
    return hash;
  }
  return sha256Blob(blob);
}

export async function analyzeSingleImageInBrowser(
  blob: Blob,
  inputSize = 640,
  recModel: RecModelKind = 'mbf',
  forceFreshEngine = false
): Promise<{
  provider: 'WebGPU' | 'WASM';
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
}> {
  const provider = await ensureBrowserFaceEngine(false, recModel, forceFreshEngine);
  const slot = sharedSlots[0];
  const decoded = await decodeBlobToRgba(blob, Math.max(640, inputSize));
  const id = `single_${++reqSeq}`;
  const res = await new Promise<{
    provider: 'WebGPU' | 'WASM';
    faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
    elapsedMs: number;
  }>((resolve, reject) => {
    slot.pending.set(id, { resolve, reject });
    slot.worker.postMessage(
      {
        type: 'analyze',
        id,
        rgba: decoded.rgba,
        width: decoded.width,
        height: decoded.height,
        inputSize,
        retryCloseup: true,
        detScoreThreshold: 0.4,
        recModel,
      },
      [decoded.rgba]
    );
  });
  return { provider: res.provider || provider, faces: res.faces };
}

export interface FindPeopleAnalyzeResult {
  provider: 'WebGPU' | 'WASM';
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
  width: number;
  height: number;
  workerCount: number;
  numThreads: number;
  totalThreads: number;
  crossOriginIsolated: boolean;
  cacheHit: boolean;
}

/**
 * Acquires the shared multi-worker pool for Find People so large image folders,
 * PDF pages, and video frames scan in parallel on-device without duplicating ONNX sessions.
 */
export async function ensureFindPeopleWorkerPool(
  speedProfile: SpeedProfile = 'responsive',
  recModel: RecModelKind = 'mbf',
  forceFreshEngine = false
) {
  return ensureWorkerPool(recModel, false, speedProfile, forceFreshEngine);
}

/**
 * Requests a Screen Wake Lock during long on-device scans so phones don't
 * kill/throttle the tab mid-batch. Safe no-op when unsupported.
 */
export function requestScreenWakeLock(): () => void {
  let released = false;
  let sentinel: { release: () => Promise<void> } | null = null;
  const nav = typeof navigator !== 'undefined' ? (navigator as Navigator & {
    wakeLock?: { request: (type: 'screen') => Promise<{ release: () => Promise<void> }> };
  }) : undefined;
  if (nav?.wakeLock?.request) {
    nav.wakeLock
      .request('screen')
      .then((s) => {
        if (released) {
          void s.release().catch(() => {});
        } else {
          sentinel = s;
        }
      })
      .catch(() => {
        // Wake lock denied or unsupported (e.g. battery saver mode).
      });
  }
  return () => {
    released = true;
    if (sentinel) {
      const s = sentinel;
      sentinel = null;
      void s.release().catch(() => {});
    }
  };
}

function sendAnalyzeWithTimeout(
  slot: WorkerSlot,
  payload: Record<string, unknown>,
  transfer: Transferable[],
  timeoutMs: number
): Promise<{
  provider: 'WebGPU' | 'WASM';
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
  elapsedMs: number;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  gpuRecovered: boolean;
  numThreads: number;
  crossOriginIsolated: boolean;
  zeroFaceVerified?: boolean;
}> {
  const id = String(payload.id);
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      const pending = slot.pending.get(id);
      if (!pending) return;
      slot.pending.delete(id);
      // Respawn the stuck worker so subsequent photos can keep progressing instead of freezing the whole batch.
      try {
        slot.worker.terminate();
      } catch {
        // ignore
      }
      const replacement = createWorkerSlot();
      slot.worker = replacement.worker;
      slot.provider = null;
      slot.recModel = null;
      slot.speedProfile = null;
      slot.preferWebGpu = null;
      const err = new Error(`Timed out analyzing photo after ${Math.round(timeoutMs / 1000)}s.`);
      for (const [k, other] of slot.pending.entries()) {
        slot.pending.delete(k);
        other.reject(err);
      }
      reject(err);
    }, timeoutMs);

    slot.pending.set(id, {
      resolve: (val) => {
        window.clearTimeout(timer);
        resolve(val);
      },
      reject: (err) => {
        window.clearTimeout(timer);
        reject(err);
      },
    });
    slot.worker.postMessage(payload, transfer);
  });
}

/**
 * Analyzes a single image/page/frame blob using an assigned worker slot.
 * When `crowdMode` is true, scans big images in overlapping tiles to detect
 * small faces in large crowds (100+ faces). Never alters normal sorting.
 */
export async function analyzeBlobWithSlot(
  slot: WorkerSlot,
  blob: Blob,
  options: {
    name?: string;
    inputSize?: number;
    maxDecodeSide?: number;
    crowdMode?: boolean;
    detScoreThreshold?: number;
    retryCloseup?: boolean;
    recModel?: RecModelKind;
    speedProfile?: SpeedProfile;
    useCache?: boolean;
    threadsPerWorker?: number;
  } = {}
): Promise<{
  provider: 'WebGPU' | 'WASM';
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
  width: number;
  height: number;
  cacheHit: boolean;
  numThreads: number;
  crossOriginIsolated: boolean;
}> {
  const inputSize = options.inputSize ?? 640;
  const maxDecodeSide = options.maxDecodeSide ?? (options.crowdMode ? 2400 : 1280);
  const recModel = options.recModel ?? 'mbf';
  const detScoreThreshold = options.detScoreThreshold ?? (options.crowdMode ? 0.38 : 0.42);
  const useCache = options.useCache !== false;

  let cacheKey: string | null = null;
  if (useCache) {
    try {
      const hash = await fastSha256Blob(blob);
      cacheKey = sharedFaceCacheKey(hash, inputSize, recModel, Boolean(options.crowdMode));
      const cached = await lookupSharedFaceCache(hash, inputSize, recModel, Boolean(options.crowdMode));
      if (cached) {
        return {
          provider: slot.provider || 'WASM',
          faces: hydrateNormalizedBoxes(cached.faces, cached.width, cached.height),
          width: cached.width || 0,
          height: cached.height || 0,
          cacheHit: true,
          numThreads: slot.numThreads || 1,
          crossOriginIsolated: slot.crossOriginIsolated,
        };
      }
    } catch {
      cacheKey = null;
    }
  }

  const decoded = await decodeBlobToRgba(blob, maxDecodeSide, options.name);
  const id = `fp_${++reqSeq}`;
  const timeoutMs = options.crowdMode ? 90_000 : 45_000;
  const res = await sendAnalyzeWithTimeout(
    slot,
    {
      type: 'analyze',
      id,
      rgba: decoded.rgba,
      width: decoded.width,
      height: decoded.height,
      inputSize,
      retryCloseup: options.retryCloseup !== false,
      crowdMode: Boolean(options.crowdMode),
      detScoreThreshold,
      recModel,
      preferWebGpu: false,
      speedProfile: options.speedProfile ?? 'responsive',
      threadsPerWorker: options.threadsPerWorker ?? slot.threadsPerWorker,
    },
    [decoded.rgba],
    timeoutMs
  );

  const normalizedFaces = hydrateNormalizedBoxes(res.faces, decoded.width, decoded.height);
  const safeToCache =
    normalizedFaces.length > 0 || res.zeroFaceVerified === true;
  if (useCache && cacheKey && isValidFaceCacheEntry(normalizedFaces) && safeToCache) {
    void setCachedFaces({
      key: cacheKey,
      faces: normalizedFaces,
      width: decoded.width,
      height: decoded.height,
      cachedAt: Date.now(),
      zeroFaceVerified: res.zeroFaceVerified === true,
    }).catch(() => {
      // ignore quota failure
    });
  }

  return {
    provider: res.provider || slot.provider || 'WASM',
    faces: normalizedFaces,
    width: decoded.width,
    height: decoded.height,
    cacheHit: false,
    numThreads: res.numThreads || slot.numThreads || 1,
    crossOriginIsolated: res.crossOriginIsolated,
  };
}

export interface BrowserSortController {
  pause: () => void;
  resume: () => void;
  cancel: () => void;
}

export function buildResultFromObservations(
  runId: string,
  sourceLabel: string,
  allFaces: EngineFaceObservation[],
  noFacePaths: string[],
  unreadableFiles: Array<{ path: string; reason: string }>,
  totalItems: number,
  matchThreshold: number,
  provider: string,
  cacheHits: number,
  elapsedSeconds: number,
  constraints?: ClusteringConstraints,
  applyKnownNames = true,
  options?: { exactThreshold?: boolean }
): EngineImportResult {
  const effectiveConstraints = constraints ?? loadClusteringConstraints();
  const { clusters: baseClusters, review } = clusterByAverageLink(
    allFaces,
    matchThreshold,
    0.52,
    15.0,
    36.0,
    effectiveConstraints
  );
  const rawClusters = options?.exactThreshold
    ? baseClusters
    : autoMergeConfidentSplits(
        baseClusters,
        allFaces,
        matchThreshold,
        effectiveConstraints
      ).clusters;
  const known = applyKnownNames ? loadKnownPeople() : [];
  const { clusters: namedClusters } =
    known.length > 0 ? applyKnownPeopleNames(rawClusters, known) : { clusters: rawClusters };
  const { clusters: separatedClusters, others } = options?.exactThreshold
    ? { clusters: namedClusters, others: [] as EngineFaceObservation[] }
    : separateOthersFromClusters(namedClusters, allFaces);
  const clusters = hydrateClusterPhotoPaths(separatedClusters, allFaces);
  const othersPaths = Array.from(new Set(others.map((f) => f.photo_path)));
  const reviewPaths = Array.from(new Set(review.map((f) => f.photo_path)));

  const copy_actions: EngineCopyAction[] = [];
  const usedPerFolder = new Map<string, Set<string>>();
  const faceToPhoto = new Map<string, string>();
  for (const f of allFaces) faceToPhoto.set(f.face_id, f.photo_path);

  const pushCopy = (sourcePath: string, folder: string, reason: EngineCopyAction['reason']) => {
    const cleanFolder = sanitizeFolderName(folder);
    const used = usedPerFolder.get(cleanFolder) ?? new Set<string>();
    usedPerFolder.set(cleanFolder, used);
    const filePart = sourcePath.split(/[/\\]/).pop() ?? 'photo.jpg';
    const { name } = resolveUniqueFilename(filePart, used);
    copy_actions.push({
      source_path: sourcePath,
      destination_folder: cleanFolder,
      destination_path: `${cleanFolder}/${name}`,
      reason,
    });
  };

  const photoClusterCount = new Map<string, number>();
  for (const c of clusters) {
    for (const p of c.photo_paths ?? []) {
      photoClusterCount.set(p, (photoClusterCount.get(p) ?? 0) + 1);
    }
  }
  for (const c of clusters) {
    for (const p of c.photo_paths ?? []) {
      pushCopy(p, c.name, (photoClusterCount.get(p) ?? 1) > 1 ? 'group' : 'person');
    }
  }
  for (const op of othersPaths) pushCopy(op, 'Others', 'others');
  for (const rp of reviewPaths) pushCopy(rp, 'Review', 'review');
  for (const nf of noFacePaths) pushCopy(nf, 'No Face', 'no_face');

  return {
    run_id: runId,
    input_dir: sourceLabel,
    output_dir: `FaceNest_${runId}`,
    similarity_threshold: matchThreshold,
    match_threshold: matchThreshold,
    total_images_scanned: totalItems,
    model_name: 'On-device face sorting',
    provider,
    cache_hits: cacheHits,
    images_per_sec: elapsedSeconds > 0 ? Number((totalItems / elapsedSeconds).toFixed(2)) : 0,
    elapsed_seconds: Number(elapsedSeconds.toFixed(2)),
    clusters,
    others_faces: others,
    others_paths: othersPaths,
    review_faces: review,
    review_paths: reviewPaths,
    no_face_paths: noFacePaths,
    unreadable_files: unreadableFiles,
    copy_actions,
    all_faces: allFaces,
  };
}

export interface SortCheckpointState {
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

/**
 * Matches newly reselected items against a saved checkpoint's completed IDs/paths/names
 * so resuming after a page reload skips finished photos reliably.
 */
export function matchResumedItems<T extends { id: string; relPath?: string; name?: string }>(
  items: T[],
  completedIds: string[],
  completedStoredItems: Array<{ id: string; relPath?: string; name?: string }> = []
): { pendingItems: T[]; matchedCompletedIds: Set<string> } {
  const idSet = new Set(completedIds);
  const relSet = new Set<string>();
  const nameSet = new Set<string>();
  for (const s of completedStoredItems) {
    if (s.id) idSet.add(s.id);
    if (s.relPath) relSet.add(s.relPath);
    if (s.name) nameSet.add(s.name);
  }
  const matchedCompletedIds = new Set<string>();
  const pendingItems: T[] = [];
  for (const it of items) {
    if (
      idSet.has(it.id) ||
      (it.relPath && relSet.has(it.relPath)) ||
      (it.name && nameSet.has(it.name) && idSet.size > 0 && completedStoredItems.length > 0)
    ) {
      matchedCompletedIds.add(it.id);
    } else {
      pendingItems.push(it);
    }
  }
  return { pendingItems, matchedCompletedIds };
}

export async function runBrowserFaceSort(
  items: BrowserSortInputItem[],
  options: {
    runType?: 'photos' | 'video';
    sourceLabel: string;
    runName?: string;
    matchThreshold: number;
    fastMode: boolean;
    speedProfile?: SpeedProfile;
    preferWebGpu?: boolean;
    highAccuracy?: boolean;
    crowdMode?: boolean;
    retryCloseup: boolean;
    keepLocalCopy?: boolean;
    videoFps?: number;
    resumeCheckpoint?: SortCheckpointState | null;
    onCheckpoint?: (state: SortCheckpointState) => Promise<void> | void;
    onPartialResult?: (partial: StoredBrowserRun) => void;
    onLivePhoto?: (info: {
      itemId: string;
      name: string;
      blob: Blob;
      faceBoxes: Array<{ bboxNorm: [number, number, number, number]; detScore: number }>;
      facesCount: number;
    }) => void;
    onFallbackNotice?: (reason: string) => void;
    onProgress: (p: BrowserSortProgress) => void;
    controllerRef?: { current: BrowserSortController | null };
    forceFreshEngine?: boolean;
    ignoreCache?: boolean;
  }
): Promise<StoredBrowserRun> {
  let paused = false;
  let cancelled = false;
  let resumeResolver: (() => void) | null = null;
  let activeProvider: 'WebGPU' | 'WASM' | 'initializing' = 'initializing';
  let activeGpuStatus: GpuStatus = options.preferWebGpu ? 'unavailable' : 'off';
  let activeGpuReason: string | null = options.preferWebGpu ? 'Checking graphics acceleration...' : 'Off (using CPU mode).';
  let activeNumThreads = 1;
  let activeWorkerCount = 1;
  let activeTotalThreads = 1;
  let activeCrossOriginIsolated = sharedCrossOriginIsolated;
  let gpuRecoveredCount = 0;

  const runtimeMeta = () => ({
    numThreads: activeNumThreads,
    workerCount: activeWorkerCount,
    totalThreads: activeTotalThreads,
    crossOriginIsolated: activeCrossOriginIsolated,
    gpuStatus: activeGpuStatus,
    gpuReason: activeGpuReason,
    gpuRecoveredCount,
  });

  const controller: BrowserSortController = {
    pause: () => {
      paused = true;
      // Emit paused status immediately (< 1s) instead of waiting for an in-flight worker call.
      if (!cancelled) {
        options.onProgress({
          status: 'paused',
          provider: activeProvider === 'initializing' ? (sharedProvider ?? 'WASM') : activeProvider,
          done: doneCount,
          total: items.length,
          percent: items.length ? (doneCount / items.length) * 100 : 0,
          imagesPerSec: currentIps(),
          elapsedSeconds: (baseElapsedMs + (performance.now() - startMs)) / 1000,
          etaSeconds: null,
          cacheHits,
          currentName: '',
          message: 'Paused. Tap Resume to continue sorting.',
          ...runtimeMeta(),
        });
      }
    },
    resume: () => {
      paused = false;
      resumeResolver?.();
      resumeResolver = null;
    },
    cancel: () => {
      cancelled = true;
      paused = false;
      resumeResolver?.();
      resumeResolver = null;
    },
  };
  if (options.controllerRef) options.controllerRef.current = controller;

  const waitIfPaused = async () => {
    while (paused && !cancelled) {
      options.onProgress({
        status: 'paused',
        provider: activeProvider === 'initializing' ? (sharedProvider ?? 'WASM') : activeProvider,
        done: doneCount,
        total: items.length,
        percent: items.length ? (doneCount / items.length) * 100 : 0,
        imagesPerSec: currentIps(),
        elapsedSeconds: (performance.now() - startMs) / 1000,
        etaSeconds: null,
        cacheHits,
        currentName: '',
        message: 'Paused. Tap Resume to continue sorting.',
        ...runtimeMeta(),
      });
      await new Promise<void>((r) => {
        resumeResolver = r;
      });
    }
  };

  const navMem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 4;
  const isLowRamDevice = navMem <= 4 || (navigator.hardwareConcurrency ?? 2) <= 4;
  const resolved = resolveScanSettings({
    fastMode: options.fastMode,
    retryCloseup: options.retryCloseup,
    crowdMode: options.crowdMode,
    speedProfile: options.speedProfile,
    isLowRamDevice,
  });
  const speedProfile: SpeedProfile = resolved.speedProfile;
  const cp = options.resumeCheckpoint ?? null;
  const completedSet = new Set<string>(cp?.completedIds ?? []);
  const requestedModel: RecModelKind = 'mbf';
  const inputSize = resolved.inputSize;
  const decodeMaxSide = resolved.decodeMaxSide;
  const detScoreThreshold = resolved.detScoreThreshold;
  const startMs = performance.now();
  const baseElapsedMs = cp?.elapsedBeforeMs ?? 0;
  let doneCount = completedSet.size;
  let cacheHits = cp?.cacheHits ?? 0;
  let lastCheckpointMs = performance.now();
  let lastCheckpointCount = doneCount;
  let lastProgressUiMs = 0;
  let lastPartialMs = performance.now();
  let lastPartialCount = doneCount;
  let partialBusy = false;
  let maxPercentEmitted = 0;
  const monotonicPercent = (done: number, total: number): number => {
    const raw = total > 0 ? Math.max(0, Math.min(100, (done / total) * 100)) : 0;
    maxPercentEmitted = Math.max(maxPercentEmitted, raw);
    return maxPercentEmitted;
  };
  const currentIps = () => {
    const s = (baseElapsedMs + (performance.now() - startMs)) / 1000;
    return s > 0.05 ? doneCount / s : 0;
  };

  options.onProgress({
    status: 'loading-model',
    provider: 'initializing',
    done: doneCount,
    total: items.length,
    percent: monotonicPercent(doneCount, items.length),
    imagesPerSec: 0,
    elapsedSeconds: baseElapsedMs / 1000,
    etaSeconds: null,
    cacheHits,
    currentName: '',
    message: 'Preparing on-device face sorting...',
    ...runtimeMeta(),
  });

  const preferWebGpu = Boolean(options.preferWebGpu);
  const poolInfo = await ensureWorkerPool(
    requestedModel,
    preferWebGpu,
    speedProfile,
    Boolean(options.forceFreshEngine)
  );
  const { slots, recModelUsed: recModel, fallbackReason } = poolInfo;
  activeProvider = poolInfo.provider;
  activeGpuStatus = poolInfo.gpuStatus;
  activeGpuReason = poolInfo.gpuReason;
  activeNumThreads = poolInfo.numThreads;
  activeWorkerCount = slots.length;
  activeTotalThreads = poolInfo.totalThreads;
  activeCrossOriginIsolated = poolInfo.crossOriginIsolated;

  if (fallbackReason) {
    options.onFallbackNotice?.(fallbackReason);
  }
  const friendlyProvider = (p: 'WebGPU' | 'WASM' | 'initializing') =>
    p === 'WebGPU'
      ? 'Fast graphics mode'
      : p === 'WASM'
        ? 'On-device mode'
        : 'Starting...';

  const runId = cp?.runId ?? `br_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const allFaces: EngineFaceObservation[] = cp ? [...cp.allFaces] : [];
  const noFacePaths: string[] = cp ? [...cp.noFacePaths] : [];
  const unreadableFiles: Array<{ path: string; reason: string }> = cp ? [...cp.unreadableFiles] : [];
  const storedItems: StoredRunItem[] = cp ? [...cp.storedItems] : [];
  const thumbnails: string[] = cp ? [...cp.thumbnails] : [];
  const pendingCacheWrites: Array<{
    key: string;
    faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
    width: number;
    height: number;
    cachedAt: number;
    zeroFaceVerified: boolean;
  }> = [];
  const keepLocalCopy = Boolean(options.keepLocalCopy);
  let faceSeq = cp?.faceSeq ?? 0;

  const { pendingItems } = cp
    ? matchResumedItems(items, cp.completedIds, cp.storedItems)
    : { pendingItems: items.filter((it) => !completedSet.has(it.id)) };
  let lastLivePhotoMs = 0;
  let cursor = 0;

  const partialThumbCache = new Map<string, string>();
  const maybeEmitPartialResult = async () => {
    if (!options.onPartialResult || partialBusy || cancelled || allFaces.length === 0) return;
    if (doneCount >= items.length) return;
    const now = performance.now();
    if (now - lastPartialMs < 3500 || doneCount - lastPartialCount < 12) return;
    lastPartialMs = now;
    lastPartialCount = doneCount;
    partialBusy = true;
    try {
      const elapsedSec = Math.max(0.05, (baseElapsedMs + (now - startMs)) / 1000);
      const rawPartial = buildResultFromObservations(
        runId,
        options.sourceLabel,
        allFaces,
        noFacePaths,
        unreadableFiles,
        doneCount,
        options.matchThreshold,
        `${activeProvider === 'WebGPU' ? 'Fast graphics mode' : 'On-device'} (live)`,
        cacheHits,
        elapsedSec
      );
      const partialRes = {
        ...rawPartial,
        clusters: hydrateClusterPhotoPaths(rawPartial.clusters, rawPartial.all_faces ?? allFaces),
      };
      const partialThumbs: Record<string, string> = {};
      const faceById = new Map<string, EngineFaceObservation>();
      for (const f of allFaces) faceById.set(f.face_id, f);
      const itemById = new Map<string, StoredRunItem>();
      for (const it of storedItems) itemById.set(it.id, it);
      let newCropsBuilt = 0;
      for (const cluster of partialRes.clusters.slice(0, 48)) {
        const bestFace = cluster.face_ids
          .map((fid) => faceById.get(fid))
          .filter((f): f is EngineFaceObservation => Boolean(f))
          .sort((a, b) => (b.det_score * Math.min(200, b.face_size_px)) - (a.det_score * Math.min(200, a.face_size_px)))[0];
        if (!bestFace) continue;
        const cachedCrop = partialThumbCache.get(bestFace.face_id);
        if (cachedCrop) {
          partialThumbs[cluster.cluster_id] = cachedCrop;
          continue;
        }
        if (newCropsBuilt >= 4) continue;
        const rec = itemById.get(bestFace.photo_path);
        if (!rec || rec.isPreviewable === false || !rec.blob || rec.blob.size === 0) continue;
        const crop = await makeFaceCropDataUrl(rec.blob, bestFace.bbox_norm, 128, 0.72);
        if (crop) {
          partialThumbCache.set(bestFace.face_id, crop);
          partialThumbs[cluster.cluster_id] = crop;
          newCropsBuilt += 1;
        }
      }
      if (!cancelled) {
        options.onPartialResult({
          id: runId,
          name: options.runName || options.sourceLabel,
          runType: options.runType ?? 'photos',
          sourceLabel: options.sourceLabel,
          createdAt: Date.now(),
          matchThreshold: options.matchThreshold,
          provider: `${activeProvider === 'WebGPU' ? 'Fast graphics mode' : 'On-device'} (live)`,
          elapsedSeconds: Number(elapsedSec.toFixed(2)),
          imagesPerSec: Number((doneCount / elapsedSec).toFixed(2)),
          cacheHits,
          videoFps: options.videoFps,
          result: partialRes,
          undoStack: [],
          items: [...storedItems],
          thumbnails: Object.values(partialThumbs).slice(0, 4),
          personThumbs: partialThumbs,
        });
      }
    } catch {
      // Partial UI updates must never interrupt sorting.
    } finally {
      partialBusy = false;
    }
  };

  const checkpointEvery = Math.max(4, Math.min(20, Math.floor(items.length / 25)));
  const checkpointIntervalMs = items.length >= 120 ? 4500 : 2000;
  const flushCheckpoint = async (force = false) => {
    if (!options.onCheckpoint) return;
    const now = performance.now();
    const shouldWrite =
      force ||
      doneCount >= items.length ||
      doneCount - lastCheckpointCount >= checkpointEvery ||
      now - lastCheckpointMs >= checkpointIntervalMs;
    if (!shouldWrite) return;
    lastCheckpointMs = now;
    lastCheckpointCount = doneCount;
    await options.onCheckpoint({
      runId,
      total: items.length,
      completedIds: Array.from(completedSet),
      allFaces,
      noFacePaths,
      unreadableFiles,
      storedItems,
      thumbnails,
      elapsedBeforeMs: baseElapsedMs + (now - startMs),
      cacheHits,
      faceSeq,
    });
  };

  const processOne = async (slot: WorkerSlot, item: BrowserSortInputItem) => {
    try {
      const hash = await fastSha256Blob(item.blob);
      const cacheKey = sharedFaceCacheKey(hash, inputSize, recModel, Boolean(options.crowdMode));
      const validCached = options.ignoreCache
        ? null
        : await lookupSharedFaceCache(
            hash,
            inputSize,
            recModel,
            Boolean(options.crowdMode)
          );
      let rawFaces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
      let previewBlob = item.blob;
      let directThumbBlob: Blob | undefined;
      let decodedW = validCached?.width ?? 0;
      let decodedH = validCached?.height ?? 0;

      if (validCached) {
        cacheHits += 1;
        rawFaces = hydrateNormalizedBoxes(validCached.faces, validCached.width, validCached.height);
        if (keepLocalCopy && (previewBlob.size > 480 * 1024 || isHeicFileOrName({ name: item.name, mimeType: previewBlob.type }))) {
          try {
            const dec = await decodeBlobToRgba(item.blob, Math.min(960, decodeMaxSide), item.name);
            previewBlob = dec.previewBlob;
            if (!decodedW) decodedW = dec.width;
            if (!decodedH) decodedH = dec.height;
          } catch {
            // keep original blob; preview thumbnail helper will record readable reason
          }
        }
      } else {
        const decoded = await decodeBlobToRgba(item.blob, decodeMaxSide, item.name, {
          makeThumb: !keepLocalCopy,
          thumbMaxEdge: 360,
          thumbQuality: 0.76,
        });
        await waitIfPaused();
        if (cancelled) return;
        previewBlob = decoded.previewBlob;
        directThumbBlob = decoded.thumbBlob;
        decodedW = decoded.width;
        decodedH = decoded.height;
        const reqId = `job_${++reqSeq}`;
        const workerRes = await sendAnalyzeWithTimeout(
          slot,
          {
            type: 'analyze',
            id: reqId,
            rgba: decoded.rgba,
            width: decoded.width,
            height: decoded.height,
            inputSize,
            retryCloseup: options.retryCloseup,
            crowdMode: options.crowdMode,
            detScoreThreshold,
            recModel,
            preferWebGpu,
            speedProfile,
            threadsPerWorker: slot.threadsPerWorker,
          },
          [decoded.rgba],
          options.crowdMode ? 90_000 : 45_000
        );
        activeProvider = workerRes.provider;
        activeGpuStatus = workerRes.gpuStatus;
        activeGpuReason = workerRes.gpuReason;
        activeNumThreads = workerRes.numThreads;
        activeTotalThreads = slots.reduce((sum, s) => sum + (s.numThreads || 1), 0);
        activeCrossOriginIsolated = workerRes.crossOriginIsolated;
        if (workerRes.gpuRecovered) {
          gpuRecoveredCount += 1;
        }
        if (!isValidFaceCacheEntry(workerRes.faces)) {
          throw new Error('Scan returned invalid face data; result was not cached.');
        }
        rawFaces = hydrateNormalizedBoxes(workerRes.faces, decoded.width, decoded.height);
        // Never cache zero-face entries unless all retries & crowd pass verified 0 faces without error.
        if (
          !options.ignoreCache &&
          (rawFaces.length > 0 || workerRes.zeroFaceVerified === true)
        ) {
          pendingCacheWrites.push({
            key: cacheKey,
            faces: rawFaces,
            width: decoded.width,
            height: decoded.height,
            cachedAt: Date.now(),
            zeroFaceVerified: workerRes.zeroFaceVerified === true,
          });
        }
      }

      if (keepLocalCopy) {
        // Optional private local copy: keep the original file blob (or HEIC-converted preview for display).
        const isHeic = isHeicFileOrName({ name: item.name, mimeType: item.blob.type });
        storedItems.push({
          id: item.id,
          name: item.name,
          relPath: item.relPath,
          sourceKind: item.sourceKind,
          timestampSeconds: item.timestampSeconds,
          sizeBytes: item.blob.size,
          sha256: hash,
          mimeType: isHeic ? previewBlob.type || 'image/jpeg' : item.blob.type || 'image/jpeg',
          blob: isHeic ? previewBlob : item.blob,
          isThumbnailOnly: false,
          isPreviewable: true,
        });
      } else if (directThumbBlob) {
        // Fast path: reuse the 360px JPEG encoded straight from the decoded canvas (no second decode!).
        storedItems.push({
          id: item.id,
          name: item.name,
          relPath: item.relPath,
          sourceKind: item.sourceKind,
          timestampSeconds: item.timestampSeconds,
          sizeBytes: item.blob.size,
          sha256: hash,
          mimeType: directThumbBlob.type || 'image/jpeg',
          blob: directThumbBlob,
          isThumbnailOnly: true,
          isPreviewable: true,
        });
      } else {
        // Cache-hit path: generate only the compact 360px preview thumbnail directly.
        const thumbRes = await makePreviewThumbnailBlob(previewBlob, item.name, 360, 0.76);
        storedItems.push({
          id: item.id,
          name: item.name,
          relPath: item.relPath,
          sourceKind: item.sourceKind,
          timestampSeconds: item.timestampSeconds,
          sizeBytes: item.blob.size,
          sha256: hash,
          mimeType: thumbRes.isPreviewable ? thumbRes.blob.type || 'image/jpeg' : item.blob.type || 'application/octet-stream',
          blob: thumbRes.blob,
          isThumbnailOnly: true,
          isPreviewable: thumbRes.isPreviewable,
          previewError: thumbRes.previewError,
        });
      }

      const lastStored = storedItems[storedItems.length - 1];
      if (thumbnails.length < 4 && lastStored && lastStored.isPreviewable !== false) {
        try {
          const thumb = await makeThumbnailDataUrl(lastStored.blob, 148);
          if (thumb) thumbnails.push(thumb);
        } catch {
          // ignore thumbnail errors
        }
      }

      const photoBoxes: Array<{ bboxNorm: [number, number, number, number]; detScore: number }> = [];
      if (rawFaces.length === 0) {
        noFacePaths.push(item.id);
      } else {
        for (const f of rawFaces) {
          const bbox = f.bbox;
          const cx = bbox ? Math.round(((bbox[0] + bbox[2]) / 2) / 20) : 0;
          const cy = bbox ? Math.round(((bbox[1] + bbox[3]) / 2) / 20) : 0;
          const bbox_norm = f.bbox_norm ?? (decodedW > 0 && decodedH > 0 ? normalizeBbox(bbox, decodedW, decodedH) : undefined);
          if (bbox_norm) {
            photoBoxes.push({ bboxNorm: bbox_norm, detScore: f.det_score });
          }
          allFaces.push({
            ...f,
            bbox_norm,
            face_id: `f-${++faceSeq}`,
            photo_path: item.id,
            constraint_key: `${hash.slice(0, 16)}:${cx}_${cy}`,
          });
        }
        // Safe upload signal: two distinct faces in the same photo are different people.
        if (rawFaces.length >= 2) {
          const keys = rawFaces.slice(0, 8).map((f) => {
            const b = f.bbox;
            const cx = b ? Math.round(((b[0] + b[2]) / 2) / 20) : 0;
            const cy = b ? Math.round(((b[1] + b[3]) / 2) / 20) : 0;
            return `${hash.slice(0, 16)}:${cx}_${cy}`;
          });
          recordSafeUploadSignals({ samePhotoFaceKeys: keys, sourceRunId: runId });
        }
      }
      if (options.onLivePhoto && lastStored && lastStored.isPreviewable !== false && lastStored.blob?.size > 0) {
        const nowLive = performance.now();
        if (nowLive - lastLivePhotoMs >= 320 || doneCount === 0 || doneCount + 1 >= items.length) {
          lastLivePhotoMs = nowLive;
          options.onLivePhoto({
            itemId: item.id,
            name: item.name,
            blob: lastStored.blob,
            faceBoxes: photoBoxes,
            facesCount: rawFaces.length,
          });
        }
      }
    } catch (err) {
      unreadableFiles.push({
        path: item.name,
        reason: err instanceof Error ? err.message : 'Unreadable image.',
      });
    }

    completedSet.add(item.id);
    doneCount += 1;
    const nowUi = performance.now();
    if (nowUi - lastProgressUiMs >= 250 || doneCount === 1 || doneCount >= items.length) {
      lastProgressUiMs = nowUi;
      const ips = currentIps();
      const eta = ips > 0 ? Math.max(0, (items.length - doneCount) / ips) : null;
      options.onProgress({
        status: 'running',
        provider: activeProvider,
        done: doneCount,
        total: items.length,
        percent: monotonicPercent(doneCount, items.length),
        imagesPerSec: ips,
        elapsedSeconds: (baseElapsedMs + (nowUi - startMs)) / 1000,
        etaSeconds: eta,
        cacheHits,
        currentName: item.name,
        message: `Scanning ${item.name} (${friendlyProvider(activeProvider)} · ${activeWorkerCount}w × ${activeNumThreads}t = ${activeTotalThreads}t)...`,
        ...runtimeMeta(),
      });
    }

    void maybeEmitPartialResult();
    await flushCheckpoint(false);
  };

  await Promise.all(
    slots.map(async (slot) => {
      while (!cancelled) {
        await waitIfPaused();
        if (cancelled) break;
        const idx = cursor++;
        if (idx >= pendingItems.length) break;
        await processOne(slot, pendingItems[idx]);
      }
    })
  );

  const elapsedSeconds = (baseElapsedMs + (performance.now() - startMs)) / 1000;
  if (cancelled) {
    await flushCheckpoint(true);
    if (doneCount > 0) {
      try {
        const partialProviderLabel = `${activeProvider === 'WebGPU' ? 'Fast graphics mode' : 'On-device'} · cancelled`;
        const partialResult = buildResultFromObservations(
          runId,
          options.sourceLabel,
          allFaces,
          noFacePaths,
          unreadableFiles,
          doneCount,
          options.matchThreshold,
          partialProviderLabel,
          cacheHits,
          elapsedSeconds
        );
        await saveBrowserRun({
          id: runId,
          name: `${options.runName || options.sourceLabel} (Cancelled)`,
          runType: options.runType ?? 'photos',
          sourceLabel: options.sourceLabel,
          createdAt: Date.now(),
          matchThreshold: options.matchThreshold,
          provider: partialProviderLabel,
          elapsedSeconds: Number(elapsedSeconds.toFixed(2)),
          imagesPerSec: doneCount && elapsedSeconds > 0 ? Number((doneCount / elapsedSeconds).toFixed(2)) : 0,
          cacheHits,
          videoFps: options.videoFps,
          result: partialResult,
          undoStack: [],
          items: [...storedItems],
          thumbnails: [...thumbnails],
          runStatus: 'cancelled',
          appVersion: APP_VERSION,
        });
        if (typeof window !== 'undefined') {
          window.dispatchEvent(new Event('facenest:history-changed'));
        }
      } catch (saveErr) {
        console.error('[FaceNest] Could not save cancelled run to History:', saveErr);
      }
    }
    options.onProgress({
      status: 'cancelled',
      provider: activeProvider,
      done: doneCount,
      total: items.length,
      percent: items.length ? (doneCount / items.length) * 100 : 0,
      imagesPerSec: currentIps(),
      elapsedSeconds,
      etaSeconds: null,
      cacheHits,
      currentName: '',
      message: `Stopped after ${doneCount} of ${items.length} items.`,
      ...runtimeMeta(),
    });
    throw new Error('Sorting cancelled.');
  }

  const baseProviderLabel = activeProvider === 'WebGPU' ? 'Fast graphics mode' : 'On-device';
  const providerLabel = `${baseProviderLabel}${recModel === 'r50' ? ' · ResNet-50' : ''} · ${activeWorkerCount}w×${activeNumThreads}t (${activeTotalThreads}t)${
    gpuRecoveredCount > 0 ? ` · ${gpuRecoveredCount} redone on CPU` : ''
  }`;
  const decodedCount = Math.max(0, items.length - unreadableFiles.length);
  const silentFailureMsg = detectSilentTotalFailure({
    decodedCount,
    faceCount: allFaces.length,
    errorCount: unreadableFiles.length,
  });
  if (silentFailureMsg) {
    options.onProgress({
      status: 'error',
      provider: activeProvider,
      done: doneCount,
      total: items.length,
      percent: items.length ? (doneCount / items.length) * 100 : 0,
      imagesPerSec: currentIps(),
      elapsedSeconds,
      etaSeconds: null,
      cacheHits,
      currentName: '',
      message: silentFailureMsg,
      ...runtimeMeta(),
    });
    throw new Error(silentFailureMsg);
  }
  // Commit face cache writes only when the run actually found faces on a decoded batch
  // (prevents a broken/zero-face run from poisoning the reusable cache).
  if (!options.ignoreCache && (allFaces.length > 0 || decodedCount === 0)) {
    for (const rec of pendingCacheWrites) {
      void setCachedFaces(rec).catch(() => {});
    }
  }

  const result = buildResultFromObservations(
    runId,
    options.sourceLabel,
    allFaces,
    noFacePaths,
    unreadableFiles,
    items.length,
    options.matchThreshold,
    providerLabel,
    cacheHits,
    elapsedSeconds
  );

  // Build crisp cropped face thumbnails for every person card so they remain instant after reload & in History.
  const personThumbs: Record<string, string> = {};
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of allFaces) faceById.set(f.face_id, f);
  const storedItemById = new Map<string, StoredRunItem>();
  for (const it of storedItems) storedItemById.set(it.id, it);

  for (const cluster of result.clusters.slice(0, 80)) {
    const candidateFaces = cluster.face_ids
      .map((fid) => faceById.get(fid))
      .filter((f): f is EngineFaceObservation => Boolean(f))
      .sort((a, b) => scoreFaceShotFactors(b).total - scoreFaceShotFactors(a).total);

    for (const best of candidateFaces.slice(0, 3)) {
      const rec = storedItemById.get(best.photo_path);
      if (!rec || rec.isPreviewable === false || !rec.blob || rec.blob.size === 0) continue;
      const crop = await makeFaceCropDataUrl(rec.blob, best.bbox_norm, 160, 0.78);
      if (crop) {
        personThumbs[cluster.cluster_id] = crop;
        break;
      }
    }
  }

  // Prefer real face crops in History preview strips when available.
  const faceStripThumbs = Object.values(personThumbs).slice(0, 4);
  const finalThumbnails = faceStripThumbs.length > 0 ? faceStripThumbs : thumbnails;

  const runRecord: StoredBrowserRun = {
    id: runId,
    name: options.runName || options.sourceLabel,
    runType: options.runType ?? 'photos',
    sourceLabel: options.sourceLabel,
    createdAt: Date.now(),
    matchThreshold: options.matchThreshold,
    provider: providerLabel,
    elapsedSeconds: Number(elapsedSeconds.toFixed(2)),
    imagesPerSec: items.length && elapsedSeconds > 0 ? Number((items.length / elapsedSeconds).toFixed(2)) : 0,
    cacheHits,
    videoFps: options.videoFps,
    result,
    undoStack: [],
    items: storedItems,
    thumbnails: finalThumbnails,
    personThumbs,
    runStatus: 'completed',
    appVersion: APP_VERSION,
  };

  await saveBrowserRun(runRecord);

  options.onProgress({
    status: 'completed',
    provider: activeProvider,
    done: doneCount,
    total: items.length,
    percent: 100,
    imagesPerSec: runRecord.imagesPerSec,
    elapsedSeconds,
    etaSeconds: 0,
    cacheHits,
    currentName: '',
    message: `Done! Found ${result.clusters.length} people across ${items.length} items${
      gpuRecoveredCount > 0 ? ` (${gpuRecoveredCount} redone on CPU after GPU issue)` : ''
    }.`,
    ...runtimeMeta(),
  });

  return runRecord;
}
