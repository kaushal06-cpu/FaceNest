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
import { hydrateClusterPhotoPaths, isValidFaceCacheEntry } from './scrfdMath';

export type RecModelKind = 'mbf' | 'r50';

/**
 * Picks a safe worker count based on GPU availability, CPU cores, device RAM,
 * and model size (w600k_r50 uses ~167 MB per worker, so we stay conservative).
 */
export type SpeedProfile = 'fast' | 'responsive';

export function computeRecommendedWorkers(options: {
  hardwareConcurrency?: number;
  deviceMemoryGb?: number;
  hasWebGpu: boolean;
  highAccuracy: boolean;
  speedProfile?: SpeedProfile;
}): number {
  if (options.hasWebGpu) return 1; // GPU already parallelizes and avoids duplicating VRAM
  const cores = Math.max(1, Math.floor(options.hardwareConcurrency ?? 2));
  const ramGb = options.deviceMemoryGb ?? 4;
  if (options.highAccuracy) {
    if (ramGb < 6 || cores < 4) return 1;
    return 2;
  }
  if (options.speedProfile === 'fast') {
    if (ramGb < 4) return 1;
    if (cores >= 8 && ramGb >= 8) return 4;
    if (cores >= 4) return 2;
    return 1;
  }
  // Responsive mode leaves most cores free so the device stays smooth while sorting.
  if (ramGb < 6 || cores <= 4) return 1;
  return 2;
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
  }) => void;
  reject: (err: Error) => void;
};

type WorkerSlot = {
  worker: Worker;
  provider: 'WebGPU' | 'WASM' | null;
  recModel: RecModelKind | null;
  speedProfile: SpeedProfile | null;
  preferWebGpu: boolean | null;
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

async function initSlot(
  slot: WorkerSlot,
  preferWebGpu: boolean,
  recModel: RecModelKind,
  speedProfile: SpeedProfile = 'responsive'
): Promise<WorkerMeta> {
  if (
    slot.provider &&
    slot.recModel === recModel &&
    slot.speedProfile === speedProfile &&
    slot.preferWebGpu === preferWebGpu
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
        slot.gpuStatus = msg.gpuStatus ?? (msg.provider === 'WebGPU' ? 'active' : 'off');
        slot.gpuReason = msg.gpuReason ?? null;
        slot.numThreads = msg.numThreads ?? 1;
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
    slot.worker.postMessage({ type: 'init', preferWebGpu, recModel, speedProfile });
  });
}

export async function ensureBrowserFaceEngine(
  preferWebGpu = false,
  recModel: RecModelKind = 'mbf'
): Promise<'WebGPU' | 'WASM'> {
  if (sharedSlots.length > 0 && sharedProvider && sharedRecModel === recModel) {
    return sharedProvider;
  }
  if (sharedSlots.length === 0) {
    sharedSlots.push(createWorkerSlot());
  }
  try {
    const info = await initSlot(sharedSlots[0], preferWebGpu, recModel, 'responsive');
    return info.provider;
  } catch (err) {
    terminatePoolSlots();
    throw err;
  }
}

async function ensureWorkerPool(
  recModel: RecModelKind,
  preferWebGpu = false,
  speedProfile: SpeedProfile = 'responsive'
): Promise<{
  slots: WorkerSlot[];
  provider: 'WebGPU' | 'WASM';
  recModelUsed: RecModelKind;
  fallbackReason: string | null;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  numThreads: number;
  crossOriginIsolated: boolean;
}> {
  if (sharedSlots.length === 0) {
    sharedSlots.push(createWorkerSlot());
  }
  const primary = await initSlot(sharedSlots[0], preferWebGpu, recModel, speedProfile).catch((err) => {
    terminatePoolSlots();
    throw err;
  });
  const effectiveModel = primary.recModel;
  const nav = navigator as Navigator & { deviceMemory?: number };
  const targetCount = computeRecommendedWorkers({
    hardwareConcurrency: navigator.hardwareConcurrency,
    deviceMemoryGb: nav.deviceMemory,
    hasWebGpu: primary.provider === 'WebGPU',
    highAccuracy: effectiveModel === 'r50',
    speedProfile,
  });

  // Shrink extra workers if switching to WebGPU or high-accuracy on low-RAM device
  while (sharedSlots.length > targetCount) {
    const extra = sharedSlots.pop();
    try {
      extra?.worker.terminate();
    } catch {
      // ignore
    }
  }
  // Ensure existing retained slots match the requested speedProfile & GPU preference
  for (let i = 1; i < sharedSlots.length; i++) {
    await initSlot(sharedSlots[i], false, effectiveModel, speedProfile).catch(() => {});
  }
  // Grow pool safely when CPU WASM + enough memory & cores
  while (sharedSlots.length < targetCount) {
    const slot = createWorkerSlot();
    try {
      await initSlot(slot, false, effectiveModel, speedProfile);
      sharedSlots.push(slot);
    } catch {
      try {
        slot.worker.terminate();
      } catch {
        // ignore
      }
      break;
    }
  }
  return {
    slots: sharedSlots,
    provider: primary.provider,
    recModelUsed: effectiveModel,
    fallbackReason: primary.fallbackReason ?? sharedFallbackReason,
    gpuStatus: primary.gpuStatus,
    gpuReason: primary.gpuReason,
    numThreads: primary.numThreads,
    crossOriginIsolated: primary.crossOriginIsolated,
  };
}

async function decodeBlobToRgba(
  blob: Blob,
  maxSide = 1280,
  fileName = ''
): Promise<{ rgba: ArrayBuffer; width: number; height: number; previewBlob: Blob }> {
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
  try {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D unavailable.');
    const imageData = ctx.getImageData(0, 0, canvasW, canvasH);
    // Transfer the backing buffer directly when it fills the entire ArrayBuffer (halves peak RAM on phones).
    rgbaBuffer =
      imageData.data.byteOffset === 0 && imageData.data.byteLength === imageData.data.buffer.byteLength
        ? imageData.data.buffer
        : imageData.data.buffer.slice(imageData.data.byteOffset, imageData.data.byteOffset + imageData.data.byteLength);

    // Save a moderately sized JPEG copy in IndexedDB for instant reopening, ZIPs, Studio & Extras
    if (blob.size > 380 * 1024 || canvasW < srcW) {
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
  };
}

export async function analyzeSingleImageInBrowser(
  blob: Blob,
  inputSize = 640,
  recModel: RecModelKind = 'mbf'
): Promise<{
  provider: 'WebGPU' | 'WASM';
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
}> {
  const provider = await ensureBrowserFaceEngine(false, recModel);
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
  applyKnownNames = true
): EngineImportResult {
  const effectiveConstraints = constraints ?? loadClusteringConstraints();
  const { clusters: baseClusters, review } = clusterByAverageLink(
    allFaces,
    matchThreshold,
    0.58,
    45.0,
    40.0,
    effectiveConstraints
  );
  const { clusters: rawClusters } = autoMergeConfidentSplits(
    baseClusters,
    allFaces,
    matchThreshold,
    effectiveConstraints
  );
  const known = applyKnownNames ? loadKnownPeople() : [];
  const { clusters: namedClusters } =
    known.length > 0 ? applyKnownPeopleNames(rawClusters, known) : { clusters: rawClusters };
  const clusters = hydrateClusterPhotoPaths(namedClusters, allFaces);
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
    onFallbackNotice?: (reason: string) => void;
    onProgress: (p: BrowserSortProgress) => void;
    controllerRef?: { current: BrowserSortController | null };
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
  let activeCrossOriginIsolated = sharedCrossOriginIsolated;
  let gpuRecoveredCount = 0;

  const runtimeMeta = () => ({
    numThreads: activeNumThreads,
    workerCount: activeWorkerCount,
    crossOriginIsolated: activeCrossOriginIsolated,
    gpuStatus: activeGpuStatus,
    gpuReason: activeGpuReason,
    gpuRecoveredCount,
  });

  const controller: BrowserSortController = {
    pause: () => {
      paused = true;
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

  const cp = options.resumeCheckpoint ?? null;
  const completedSet = new Set<string>(cp?.completedIds ?? []);
  const requestedModel: RecModelKind = 'mbf';
  const inputSize = options.fastMode ? 320 : 640;
  const navMem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 4;
  const isLowRamDevice = navMem <= 4 || (navigator.hardwareConcurrency ?? 2) <= 4;
  // Shrink oversized phone photos before worker transfer while preserving detail for crowd shots
  const decodeMaxSide = options.crowdMode
    ? (isLowRamDevice ? 1600 : 2200)
    : options.fastMode
      ? 640
      : 960;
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
  const currentIps = () => {
    const s = (baseElapsedMs + (performance.now() - startMs)) / 1000;
    return s > 0.05 ? doneCount / s : 0;
  };

  options.onProgress({
    status: 'loading-model',
    provider: 'initializing',
    done: doneCount,
    total: items.length,
    percent: items.length ? (doneCount / items.length) * 100 : 0,
    imagesPerSec: 0,
    elapsedSeconds: baseElapsedMs / 1000,
    etaSeconds: null,
    cacheHits,
    currentName: '',
    message: 'Preparing on-device face sorting...',
    ...runtimeMeta(),
  });

  const speedProfile: SpeedProfile = options.speedProfile ?? (options.fastMode ? 'fast' : 'responsive');
  const preferWebGpu = Boolean(options.preferWebGpu);
  const poolInfo = await ensureWorkerPool(requestedModel, preferWebGpu, speedProfile);
  const { slots, recModelUsed: recModel, fallbackReason } = poolInfo;
  activeProvider = poolInfo.provider;
  activeGpuStatus = poolInfo.gpuStatus;
  activeGpuReason = poolInfo.gpuReason;
  activeNumThreads = poolInfo.numThreads;
  activeWorkerCount = slots.length;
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
  const keepLocalCopy = Boolean(options.keepLocalCopy);
  let faceSeq = cp?.faceSeq ?? 0;

  const pendingItems = items.filter((it) => !completedSet.has(it.id));
  let cursor = 0;

  const maybeEmitPartialResult = async () => {
    if (!options.onPartialResult || partialBusy || cancelled || allFaces.length === 0) return;
    if (doneCount >= items.length) return;
    const now = performance.now();
    if (doneCount - lastPartialCount < 10 && now - lastPartialMs < 1500) return;
    lastPartialMs = now;
    lastPartialCount = doneCount;
    partialBusy = true;
    try {
      const elapsedSec = Math.max(0.05, (baseElapsedMs + (now - startMs)) / 1000);
      const partialRes = buildResultFromObservations(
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
      const partialThumbs: Record<string, string> = {};
      const faceById = new Map<string, EngineFaceObservation>();
      for (const f of allFaces) faceById.set(f.face_id, f);
      const itemById = new Map<string, StoredRunItem>();
      for (const it of storedItems) itemById.set(it.id, it);
      for (const cluster of partialRes.clusters.slice(0, 24)) {
        const bestFace = cluster.face_ids
          .map((fid) => faceById.get(fid))
          .filter((f): f is EngineFaceObservation => Boolean(f))
          .sort((a, b) => (b.det_score * Math.min(200, b.face_size_px)) - (a.det_score * Math.min(200, a.face_size_px)))[0];
        if (!bestFace) continue;
        const rec = itemById.get(bestFace.photo_path);
        if (!rec || rec.isPreviewable === false || !rec.blob || rec.blob.size === 0) continue;
        const crop = await makeFaceCropDataUrl(rec.blob, bestFace.bbox_norm, 128, 0.72);
        if (crop) partialThumbs[cluster.cluster_id] = crop;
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

  const flushCheckpoint = async (force = false) => {
    if (!options.onCheckpoint) return;
    const now = performance.now();
    const shouldWrite =
      force ||
      doneCount >= items.length ||
      doneCount - lastCheckpointCount >= 10 ||
      now - lastCheckpointMs >= 2000;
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
      const hash = await sha256Blob(item.blob);
      const cacheKey = `${hash}:${inputSize}:${recModel}:${options.crowdMode ? 'crowd' : 'std'}:cpu3`;
      const cached = await getCachedFaces(cacheKey);
      const validCached = cached && isValidFaceCacheEntry(cached.faces) ? cached : null;
      let rawFaces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
      let previewBlob = item.blob;
      let decodedW = 0;
      let decodedH = 0;

      if (validCached) {
        cacheHits += 1;
        rawFaces = validCached.faces;
        if (previewBlob.size > 480 * 1024 || isHeicFileOrName({ name: item.name, mimeType: previewBlob.type })) {
          try {
            const dec = await decodeBlobToRgba(item.blob, Math.min(960, decodeMaxSide), item.name);
            previewBlob = dec.previewBlob;
            decodedW = dec.width;
            decodedH = dec.height;
          } catch {
            // keep original blob; preview thumbnail helper will record readable reason
          }
        }
      } else {
        const decoded = await decodeBlobToRgba(item.blob, decodeMaxSide, item.name);
        previewBlob = decoded.previewBlob;
        decodedW = decoded.width;
        decodedH = decoded.height;
        const reqId = `job_${++reqSeq}`;
        const workerRes = await new Promise<{
          provider: 'WebGPU' | 'WASM';
          faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
          elapsedMs: number;
          gpuStatus: GpuStatus;
          gpuReason: string | null;
          gpuRecovered: boolean;
          numThreads: number;
          crossOriginIsolated: boolean;
        }>((resolve, reject) => {
          slot.pending.set(reqId, { resolve, reject });
          slot.worker.postMessage(
            {
              type: 'analyze',
              id: reqId,
              rgba: decoded.rgba,
              width: decoded.width,
              height: decoded.height,
              inputSize,
              retryCloseup: options.retryCloseup,
              crowdMode: options.crowdMode,
              detScoreThreshold: 0.5,
              recModel,
              preferWebGpu,
              speedProfile,
            },
            [decoded.rgba]
          );
        });
        activeProvider = workerRes.provider;
        activeGpuStatus = workerRes.gpuStatus;
        activeGpuReason = workerRes.gpuReason;
        activeNumThreads = workerRes.numThreads;
        activeCrossOriginIsolated = workerRes.crossOriginIsolated;
        if (workerRes.gpuRecovered) {
          gpuRecoveredCount += 1;
        }
        if (!isValidFaceCacheEntry(workerRes.faces)) {
          throw new Error('Scan returned invalid face data; result was not cached.');
        }
        rawFaces = workerRes.faces;
        await setCachedFaces({ key: cacheKey, faces: rawFaces, cachedAt: Date.now() });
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
      } else {
        // Default: never store copies of original photos — persist only a compact preview thumbnail (360px JPEG).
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

      if (rawFaces.length === 0) {
        noFacePaths.push(item.id);
      } else {
        for (const f of rawFaces) {
          const bbox = f.bbox;
          const cx = bbox ? Math.round(((bbox[0] + bbox[2]) / 2) / 20) : 0;
          const cy = bbox ? Math.round(((bbox[1] + bbox[3]) / 2) / 20) : 0;
          const bbox_norm = f.bbox_norm ?? (decodedW > 0 && decodedH > 0 ? normalizeBbox(bbox, decodedW, decodedH) : undefined);
          allFaces.push({
            ...f,
            bbox_norm,
            face_id: `f-${++faceSeq}`,
            photo_path: item.id,
            constraint_key: `${hash.slice(0, 16)}:${cx}_${cy}`,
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
    if (nowUi - lastProgressUiMs >= 80 || doneCount <= 2 || doneCount >= items.length) {
      lastProgressUiMs = nowUi;
      const ips = currentIps();
      const eta = ips > 0 ? Math.max(0, (items.length - doneCount) / ips) : null;
      options.onProgress({
        status: 'running',
        provider: activeProvider,
        done: doneCount,
        total: items.length,
        percent: items.length ? (doneCount / items.length) * 100 : 0,
        imagesPerSec: ips,
        elapsedSeconds: (baseElapsedMs + (nowUi - startMs)) / 1000,
        etaSeconds: eta,
        cacheHits,
        currentName: item.name,
        message: `Scanning ${item.name} (${friendlyProvider(activeProvider)} · ${activeWorkerCount}w / ${activeNumThreads}t)...`,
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
  const providerLabel = `${baseProviderLabel}${recModel === 'r50' ? ' · ResNet-50' : ''} · ${activeWorkerCount}w/${activeNumThreads}t${
    gpuRecoveredCount > 0 ? ` · ${gpuRecoveredCount} redone on CPU` : ''
  }`;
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
      .sort((a, b) => (b.det_score * Math.min(200, b.face_size_px)) - (a.det_score * Math.min(200, a.face_size_px)));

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
