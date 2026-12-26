/**
 * Main-thread coordinator for the local onnxruntime-web face sorting Web Worker.
 * Runs det_500m.onnx + w600k_mbf.onnx entirely in the browser with WebGPU/WASM,
 * SHA-256 IndexedDB caching, pause/resume/cancel, speed, and ETA.
 */
import {
  clusterByCosine,
  resolveUniqueFilename,
  sanitizeFolderName,
} from '../engine/facenestEngine';
import type { EngineCopyAction, EngineFaceObservation, EngineImportResult } from '../types/facenest';
import {
  getCachedFaces,
  makeThumbnailDataUrl,
  saveBrowserRun,
  setCachedFaces,
  sha256Blob,
  type StoredBrowserRun,
  type StoredRunItem,
} from './facenestDb';
import { hydrateClusterPhotoPaths } from './scrfdMath';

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
}

export interface BrowserSortInputItem {
  id: string;
  name: string;
  relPath: string;
  sourceKind: 'image' | 'pdf-page' | 'video-frame';
  timestampSeconds?: number;
  blob: Blob;
}

type WorkerPending = {
  resolve: (value: {
    provider: 'WebGPU' | 'WASM';
    faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
    elapsedMs: number;
  }) => void;
  reject: (err: Error) => void;
};

let sharedWorker: Worker | null = null;
let sharedProvider: 'WebGPU' | 'WASM' | null = null;
let initPromise: Promise<'WebGPU' | 'WASM'> | null = null;
const pendingMap = new Map<string, WorkerPending>();
let reqSeq = 0;

function getOrCreateWorker(): Worker {
  if (sharedWorker) return sharedWorker;
  const worker = new Worker(new URL('../workers/faceWorker.ts', import.meta.url), {
    type: 'module',
  });
  worker.onmessage = (ev: MessageEvent) => {
    const msg = ev.data as {
      type: 'ready' | 'result' | 'error';
      id?: string;
      provider?: 'WebGPU' | 'WASM';
      faces?: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
      elapsedMs?: number;
      message?: string;
    };
    if (msg.type === 'ready' && msg.provider) {
      sharedProvider = msg.provider;
      return;
    }
    if (msg.type === 'result' && msg.id) {
      const p = pendingMap.get(msg.id);
      if (p) {
        pendingMap.delete(msg.id);
        sharedProvider = msg.provider ?? sharedProvider ?? 'WASM';
        p.resolve({
          provider: msg.provider ?? 'WASM',
          faces: msg.faces ?? [],
          elapsedMs: msg.elapsedMs ?? 0,
        });
      }
      return;
    }
    if (msg.type === 'error') {
      if (msg.id) {
        const p = pendingMap.get(msg.id);
        if (p) {
          pendingMap.delete(msg.id);
          p.reject(new Error(msg.message || 'Face worker error.'));
        }
      } else {
        for (const [k, p] of pendingMap.entries()) {
          pendingMap.delete(k);
          p.reject(new Error(msg.message || 'Face worker error.'));
        }
      }
    }
  };
  worker.onerror = (ev) => {
    const err = new Error(ev.message || 'Face worker crashed.');
    for (const [k, p] of pendingMap.entries()) {
      pendingMap.delete(k);
      p.reject(err);
    }
  };
  sharedWorker = worker;
  return worker;
}

export async function ensureBrowserFaceEngine(preferWebGpu = true): Promise<'WebGPU' | 'WASM'> {
  if (sharedProvider) return sharedProvider;
  if (initPromise) return initPromise;
  initPromise = new Promise<'WebGPU' | 'WASM'>((resolve, reject) => {
    const worker = getOrCreateWorker();
    const onMsg = (ev: MessageEvent) => {
      const msg = ev.data as { type?: string; provider?: 'WebGPU' | 'WASM'; message?: string };
      if (msg.type === 'ready' && msg.provider) {
        worker.removeEventListener('message', onMsg);
        sharedProvider = msg.provider;
        resolve(msg.provider);
      } else if (msg.type === 'error') {
        worker.removeEventListener('message', onMsg);
        initPromise = null;
        sharedProvider = null;
        if (sharedWorker === worker) {
          worker.terminate();
          sharedWorker = null;
        }
        reject(new Error(msg.message || 'Could not start face detection engine.'));
      }
    };
    worker.addEventListener('message', onMsg);
    worker.postMessage({ type: 'init', preferWebGpu });
  });
  return initPromise;
}

async function decodeBlobToRgba(
  blob: Blob,
  maxSide = 1280
): Promise<{ rgba: ArrayBuffer; width: number; height: number; previewBlob: Blob }> {
  const canvas = document.createElement('canvas');
  let srcW = 0;
  let srcH = 0;
  let drawn = false;

  if (typeof createImageBitmap === 'function') {
    let bmp: ImageBitmap | null = null;
    try {
      bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
    } catch {
      try {
        bmp = await createImageBitmap(blob);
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
        drawn = true;
      } finally {
        bmp.close();
      }
    }
  }

  if (!drawn) {
    const url = URL.createObjectURL(blob);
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
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D unavailable.');
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const rgbaBuffer = imageData.data.buffer.slice(0);

  // Save a moderately sized JPEG copy in IndexedDB for instant reopening, ZIPs, Studio & Extras
  let previewBlob: Blob = blob;
  if (blob.size > 380 * 1024 || canvas.width < srcW) {
    const jpeg = await new Promise<Blob | null>((r) => canvas.toBlob(r, 'image/jpeg', 0.85));
    if (jpeg) previewBlob = jpeg;
  }

  return {
    rgba: rgbaBuffer,
    width: canvas.width,
    height: canvas.height,
    previewBlob,
  };
}

export async function analyzeSingleImageInBrowser(
  blob: Blob,
  inputSize = 640
): Promise<{
  provider: 'WebGPU' | 'WASM';
  faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
}> {
  const provider = await ensureBrowserFaceEngine(true);
  const worker = getOrCreateWorker();
  const decoded = await decodeBlobToRgba(blob, Math.max(960, inputSize));
  const id = `single_${++reqSeq}`;
  const res = await new Promise<{
    provider: 'WebGPU' | 'WASM';
    faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
    elapsedMs: number;
  }>((resolve, reject) => {
    pendingMap.set(id, { resolve, reject });
    worker.postMessage(
      {
        type: 'analyze',
        id,
        rgba: decoded.rgba,
        width: decoded.width,
        height: decoded.height,
        inputSize,
        retryCloseup: true,
        detScoreThreshold: 0.4,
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
  elapsedSeconds: number
): EngineImportResult {
  const { clusters: rawClusters, review } = clusterByCosine(
    allFaces,
    matchThreshold,
    0.55,
    45.0,
    40.0
  );
  const clusters = hydrateClusterPhotoPaths(rawClusters, allFaces);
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
    retryCloseup: boolean;
    videoFps?: number;
    resumeCheckpoint?: SortCheckpointState | null;
    onCheckpoint?: (state: SortCheckpointState) => Promise<void> | void;
    onProgress: (p: BrowserSortProgress) => void;
    controllerRef?: { current: BrowserSortController | null };
  }
): Promise<StoredBrowserRun> {
  let paused = false;
  let cancelled = false;
  let resumeResolver: (() => void) | null = null;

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
        provider: sharedProvider ?? 'WASM',
        done: doneCount,
        total: items.length,
        percent: items.length ? (doneCount / items.length) * 100 : 0,
        imagesPerSec: currentIps(),
        elapsedSeconds: (performance.now() - startMs) / 1000,
        etaSeconds: null,
        cacheHits,
        currentName: '',
        message: 'Paused. Tap Resume to continue sorting.',
      });
      await new Promise<void>((r) => {
        resumeResolver = r;
      });
    }
  };

  const cp = options.resumeCheckpoint ?? null;
  const completedSet = new Set<string>(cp?.completedIds ?? []);
  const inputSize = options.fastMode ? 320 : 640;
  const startMs = performance.now();
  const baseElapsedMs = cp?.elapsedBeforeMs ?? 0;
  let doneCount = completedSet.size;
  let cacheHits = cp?.cacheHits ?? 0;
  const currentIps = () => {
    const s = (baseElapsedMs + (performance.now() - startMs)) / 1000;
    return s > 0.05 ? doneCount / s : 0;
  };
  const friendlyProvider = (p: 'WebGPU' | 'WASM' | 'initializing') =>
    p === 'WebGPU' ? 'Fast graphics mode' : p === 'WASM' ? 'On-device mode' : 'Starting...';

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
  });

  const provider = await ensureBrowserFaceEngine(true);
  const worker = getOrCreateWorker();

  const runId = cp?.runId ?? `br_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const allFaces: EngineFaceObservation[] = cp ? [...cp.allFaces] : [];
  const noFacePaths: string[] = cp ? [...cp.noFacePaths] : [];
  const unreadableFiles: Array<{ path: string; reason: string }> = cp ? [...cp.unreadableFiles] : [];
  const storedItems: StoredRunItem[] = cp ? [...cp.storedItems] : [];
  const thumbnails: string[] = cp ? [...cp.thumbnails] : [];
  let faceSeq = cp?.faceSeq ?? 0;

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (completedSet.has(item.id)) continue;
    if (cancelled) break;
    await waitIfPaused();
    if (cancelled) break;

    const ips = currentIps();
    const eta = ips > 0 ? Math.max(0, (items.length - doneCount) / ips) : null;
    options.onProgress({
      status: 'running',
      provider,
      done: doneCount,
      total: items.length,
      percent: items.length ? (doneCount / items.length) * 100 : 0,
      imagesPerSec: ips,
      elapsedSeconds: (baseElapsedMs + (performance.now() - startMs)) / 1000,
      etaSeconds: eta,
      cacheHits,
      currentName: item.name,
      message: `Scanning ${item.name} (${friendlyProvider(provider)})...`,
    });

    try {
      const hash = await sha256Blob(item.blob);
      const cacheKey = `${hash}:${inputSize}`;
      const cached = await getCachedFaces(cacheKey);
      let rawFaces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
      let previewBlob = item.blob;

      if (cached) {
        cacheHits += 1;
        rawFaces = cached.faces;
        if (previewBlob.size > 480 * 1024) {
          const dec = await decodeBlobToRgba(item.blob, 1280);
          previewBlob = dec.previewBlob;
        }
      } else {
        const decoded = await decodeBlobToRgba(item.blob, 1280);
        previewBlob = decoded.previewBlob;
        const reqId = `job_${++reqSeq}`;
        const workerRes = await new Promise<{
          provider: 'WebGPU' | 'WASM';
          faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
          elapsedMs: number;
        }>((resolve, reject) => {
          pendingMap.set(reqId, { resolve, reject });
          worker.postMessage(
            {
              type: 'analyze',
              id: reqId,
              rgba: decoded.rgba,
              width: decoded.width,
              height: decoded.height,
              inputSize,
              retryCloseup: options.retryCloseup,
              detScoreThreshold: 0.45,
            },
            [decoded.rgba]
          );
        });
        rawFaces = workerRes.faces;
        await setCachedFaces({ key: cacheKey, faces: rawFaces, cachedAt: Date.now() });
      }

      storedItems.push({
        id: item.id,
        name: item.name,
        relPath: item.relPath,
        sourceKind: item.sourceKind,
        timestampSeconds: item.timestampSeconds,
        sizeBytes: item.blob.size,
        sha256: hash,
        mimeType: previewBlob.type || 'image/jpeg',
        blob: previewBlob,
      });

      if (thumbnails.length < 3) {
        try {
          const thumb = await makeThumbnailDataUrl(previewBlob, 140);
          if (thumb) thumbnails.push(thumb);
        } catch {
          // ignore thumbnail errors
        }
      }

      if (rawFaces.length === 0) {
        noFacePaths.push(item.id);
      } else {
        for (const f of rawFaces) {
          allFaces.push({
            ...f,
            face_id: `f-${++faceSeq}`,
            photo_path: item.id,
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

    if (options.onCheckpoint) {
      await options.onCheckpoint({
        runId,
        total: items.length,
        completedIds: Array.from(completedSet),
        allFaces,
        noFacePaths,
        unreadableFiles,
        storedItems,
        thumbnails,
        elapsedBeforeMs: baseElapsedMs + (performance.now() - startMs),
        cacheHits,
        faceSeq,
      });
    }
  }

  const elapsedSeconds = (baseElapsedMs + (performance.now() - startMs)) / 1000;
  if (cancelled) {
    options.onProgress({
      status: 'cancelled',
      provider,
      done: doneCount,
      total: items.length,
      percent: items.length ? (doneCount / items.length) * 100 : 0,
      imagesPerSec: currentIps(),
      elapsedSeconds,
      etaSeconds: null,
      cacheHits,
      currentName: '',
      message: `Stopped after ${doneCount} of ${items.length} items.`,
    });
    throw new Error('Sorting cancelled.');
  }

  const providerLabel = provider === 'WebGPU' ? 'Fast graphics mode' : 'On-device';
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
    thumbnails,
  };

  await saveBrowserRun(runRecord);

  options.onProgress({
    status: 'completed',
    provider,
    done: doneCount,
    total: items.length,
    percent: 100,
    imagesPerSec: runRecord.imagesPerSec,
    elapsedSeconds,
    etaSeconds: 0,
    cacheHits,
    currentName: '',
    message: `Done! Found ${result.clusters.length} people across ${items.length} items.`,
  });

  return runRecord;
}
