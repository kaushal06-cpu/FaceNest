/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web';
import { computeLaplacianVariance } from '../engine/facenestEngine';
import type { EngineFaceObservation } from '../types/facenest';
import {
  compareDetectorOutputTensors,
  compareProviderOutputs,
  computeVectorL2Norm,
  decodeScrfdStrides,
  generateCrowdTiles,
  isPlausibleHumanFaceDetection,
  isPlausibleHumanFaceEmbedding,
  isValidFaceCacheEntry,
  l2NormalizeFloat32,
  mergeTiledDetections,
  remapDetectionToImage,
  remapRotatedDetectionToOriginal,
  rotateRgbaQuarterTurn,
  shouldAutoCrowdTile,
  shouldRunDetailedPass,
  warpAlignedFace112,
  type QuarterTurnDegrees,
  type ScrfdDetection,
  type ScrfdStrideOutput,
} from '../utils/scrfdMath';

import { publicAssetUrl } from '../utils/assetUrl';
import {
  ENGINE_MODEL_CACHE_NAME,
  isValidAssetBuffer,
  isValidAssetResponse,
  scrubPoisonedEngineCaches,
} from '../utils/engineAssets';

type RecModelKind = 'mbf' | 'r50';

const DET_MODEL_URL = publicAssetUrl('models/det_500m.onnx');
const REC_MBF_MODEL_URL = publicAssetUrl('models/w600k_mbf.onnx');
const REC_R50_MANIFEST_URL = publicAssetUrl('models/w600k_r50/manifest.json');
const REC_R50_CACHE_KEY = publicAssetUrl('models/w600k_r50/w600k_r50.onnx');

ort.env.wasm.wasmPaths = new URL(publicAssetUrl('ort/'), self.location.origin).href;
const isCrossOrigin = typeof self !== 'undefined' && Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);
const hwThreads = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 2 : 2;
ort.env.wasm.numThreads = isCrossOrigin ? Math.min(4, Math.max(1, hwThreads - 1)) : 1;
ort.env.wasm.proxy = false;

const INV_128 = 1 / 128.0;
const INV_1275 = 1 / 127.5;
const DET_PAD_VAL = -127.5 * INV_128;

let detScratchBuf: Float32Array | null = null;
let detScratchSize = 0;
let recScratchBuf: Float32Array | null = null;
let recBatchScratchBuf: Float32Array | null = null;
let recBatchScratchCap = 0;
const bilinearXLutCache = new Map<
  string,
  { x0: Int32Array; x1: Int32Array; fx: Float32Array; invFx: Float32Array }
>();
const MAX_REC_BATCH = 8;
let recSupportsBatch = false;

function getDetScratch(inputSize: number): Float32Array {
  const needed = 3 * inputSize * inputSize;
  if (!detScratchBuf || detScratchSize !== needed) {
    detScratchBuf = new Float32Array(needed);
    detScratchSize = needed;
  }
  return detScratchBuf;
}

function getRecScratch(): Float32Array {
  if (!recScratchBuf) recScratchBuf = new Float32Array(3 * 112 * 112);
  return recScratchBuf;
}

function getRecBatchScratch(batchSize: number): Float32Array {
  const needed = batchSize * 3 * 112 * 112;
  if (!recBatchScratchBuf || recBatchScratchCap < needed) {
    recBatchScratchBuf = new Float32Array(needed);
    recBatchScratchCap = needed;
  }
  return recBatchScratchBuf.subarray(0, needed);
}

function detectDynamicBatchSupport(sess: ort.InferenceSession): boolean {
  try {
    const meta = (sess as unknown as { inputMetadata?: Array<{ shape?: Array<number | string> }> }).inputMetadata;
    const batchDim = meta?.[0]?.shape?.[0];
    if (batchDim === undefined || batchDim === null) return false;
    if (typeof batchDim === 'number') return batchDim < 0; // -1 means dynamic; fixed 1 means no batching
    // Symbolic string dim (e.g. 'batch', 'N', '?') indicates dynamic batch support.
    return batchDim !== '1';
  } catch {
    return false;
  }
}

function getBilinearXLut(srcW: number, newW: number, scale: number) {
  const key = `${srcW}:${newW}:${scale.toFixed(6)}`;
  const hit = bilinearXLutCache.get(key);
  if (hit) return hit;
  if (bilinearXLutCache.size > 32) bilinearXLutCache.clear();
  const x0 = new Int32Array(newW);
  const x1 = new Int32Array(newW);
  const fx = new Float32Array(newW);
  const invFx = new Float32Array(newW);
  const maxX = Math.max(0, srcW - 1);
  for (let dx = 0; dx < newW; dx++) {
    const sx = (dx + 0.5) / scale - 0.5;
    const clamped = sx < 0 ? 0 : sx > maxX ? maxX : sx;
    const ix0 = Math.floor(clamped);
    const ix1 = ix0 < maxX ? ix0 + 1 : maxX;
    const f = clamped - ix0;
    x0[dx] = ix0;
    x1[dx] = ix1;
    fx[dx] = f;
    invFx[dx] = 1 - f;
  }
  const entry = { x0, x1, fx, invFx };
  bilinearXLutCache.set(key, entry);
  return entry;
}

type GpuStatus = 'active' | 'off' | 'unavailable' | 'fallback';

let detSession: ort.InferenceSession | null = null;
let recSession: ort.InferenceSession | null = null;
let detCpuFallbackSession: ort.InferenceSession | null = null;
let recCpuFallbackSession: ort.InferenceSession | null = null;
let activeRecModel: RecModelKind | null = null;
let activeProvider: 'WebGPU' | 'WASM' = 'WASM';
let detOnGpu = false;
let detGpuSupports320 = true;
let activeNumThreads = ort.env.wasm.numThreads || 1;
let activeGpuStatus: GpuStatus = 'off';
let activeGpuReason: string | null = 'Turned off (using CPU mode).';
let lastFallbackReason: string | null = null;
let initPromise: Promise<{
  provider: 'WebGPU' | 'WASM';
  recModelUsed: RecModelKind;
  fallbackReason: string | null;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  numThreads: number;
  crossOriginIsolated: boolean;
}> | null = null;

let cachesCleaned = false;

async function purgeStaleV1Caches(): Promise<void> {
  if (cachesCleaned || typeof caches === 'undefined') return;
  cachesCleaned = true;
  await scrubPoisonedEngineCaches();
}

async function fetchValidModelBytes(url: string, bypassCache = false): Promise<ArrayBuffer> {
  const fetchUrl = bypassCache ? `${url}${url.includes('?') ? '&' : '?'}v=3` : url;
  const resp = await fetch(fetchUrl, bypassCache ? { cache: 'reload' } : undefined);
  const respCheck = await isValidAssetResponse(url, resp);
  if (!respCheck.ok) {
    throw new Error(`Could not load bundled model (${resp.status}): ${url} (${respCheck.reason || 'invalid reply'})`);
  }
  const buf = await resp.arrayBuffer();
  const bufCheck = isValidAssetBuffer(url, buf);
  if (!bufCheck.ok) {
    throw new Error(`Bundled model file invalid (${url}): ${bufCheck.reason || 'corrupt file'}`);
  }
  return buf;
}

async function fetchModelBytes(url: string): Promise<ArrayBuffer> {
  await purgeStaleV1Caches();
  // Prefer browser Cache API when available so models load instantaneously offline on repeat visits.
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(ENGINE_MODEL_CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const hitBuf = await hit.arrayBuffer();
        if (isValidAssetBuffer(url, hitBuf).ok) return hitBuf;
        await cache.delete(url);
      }
      let buf: ArrayBuffer;
      try {
        buf = await fetchValidModelBytes(url, false);
      } catch {
        // Retry once bypassing any stale service-worker/HTTP cache entry
        buf = await fetchValidModelBytes(url, true);
      }
      if (isValidAssetBuffer(url, buf).ok) {
        await cache.put(
          url,
          new Response(buf, {
            status: 200,
            headers: { 'Content-Type': 'application/octet-stream' },
          })
        );
      }
      return buf;
    } catch {
      // Fallback to direct fetch if Cache API is blocked in private browsing.
    }
  }
  try {
    return await fetchValidModelBytes(url, false);
  } catch {
    return await fetchValidModelBytes(url, true);
  }
}

async function fetchSplitR50ModelBytes(): Promise<ArrayBuffer> {
  await purgeStaleV1Caches();
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(ENGINE_MODEL_CACHE_NAME);
      const hit = await cache.match(REC_R50_CACHE_KEY);
      if (hit) {
        const hitBuf = await hit.arrayBuffer();
        if (isValidAssetBuffer(REC_R50_CACHE_KEY, hitBuf).ok && hitBuf.byteLength > 100 * 1024 * 1024) {
          return hitBuf;
        }
        await cache.delete(REC_R50_CACHE_KEY);
      }
    } catch {
      // ignore Cache API errors
    }
  }

  const mResp = await fetch(REC_R50_MANIFEST_URL);
  if (!mResp.ok) {
    throw new Error(`Could not load high-accuracy model manifest (${mResp.status}): ${REC_R50_MANIFEST_URL}`);
  }
  const manifest = (await mResp.json()) as {
    totalBytes: number;
    parts: string[];
  };
  if (!Array.isArray(manifest.parts) || manifest.parts.length === 0) {
    throw new Error('High-accuracy model manifest is invalid.');
  }

  const partBuffers = await Promise.all(
    manifest.parts.map((part) => fetchValidModelBytes(publicAssetUrl(`models/w600k_r50/${part}`)))
  );
  const totalBytes = partBuffers.reduce((acc, b) => acc + b.byteLength, 0);
  if (manifest.totalBytes && totalBytes !== manifest.totalBytes) {
    throw new Error(
      `High-accuracy model download is incomplete (${totalBytes} of ${manifest.totalBytes} bytes).`
    );
  }
  const assembled = new Uint8Array(totalBytes);
  let off = 0;
  for (const b of partBuffers) {
    assembled.set(new Uint8Array(b), off);
    off += b.byteLength;
  }

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(ENGINE_MODEL_CACHE_NAME);
      await cache.put(
        REC_R50_CACHE_KEY,
        new Response(assembled.buffer, {
          status: 200,
          headers: { 'Content-Type': 'application/octet-stream' },
        })
      );
    } catch {
      // ignore storage errors
    }
  }
  return assembled.buffer;
}

async function inspectWebGpuSupport(): Promise<{ ok: boolean; reason: string | null }> {
  try {
    const nav = self.navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown | null> } };
    if (!nav?.gpu) {
      return { ok: false, reason: 'This browser does not support graphics speedup, so FaceNest is using regular device mode.' };
    }
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      return { ok: false, reason: 'No supported graphics chip was found on this device, so FaceNest is using regular device mode.' };
    }
    return { ok: true, reason: null };
  } catch (err) {
    return {
      ok: false,
      reason: `Graphics speedup could not start (${err instanceof Error ? err.message : String(err)}), so FaceNest is using regular device mode.`,
    };
  }
}

function makeProbeTensor(side: number): ort.Tensor {
  const plane = side * side;
  const chw = new Float32Array(3 * plane);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const idx = y * side + x;
      const v = ((x * 3 + y * 5) % 255 - 127.5) / 128.0;
      chw[idx] = v;
      chw[plane + idx] = ((x * 2 + y * 7) % 255 - 127.5) / 128.0;
      chw[2 * plane + idx] = ((x * 5 + y * 3) % 255 - 127.5) / 128.0;
    }
  }
  return new ort.Tensor('float32', chw, [1, 3, side, side]);
}

async function releaseSessionSafe(sess: ort.InferenceSession | null): Promise<void> {
  if (!sess) return;
  try {
    const releasable = sess as ort.InferenceSession & { release?: () => Promise<void> };
    if (typeof releasable.release === 'function') await releasable.release();
  } catch {
    // ignore cleanup errors
  }
}

async function compareDetectorAtSize(
  detGpu: ort.InferenceSession,
  detCpu: ort.InferenceSession,
  side: number
): Promise<{ ok: boolean; reason: string | null }> {
  const detProbe = makeProbeTensor(side);
  const detGpuOut = await detGpu.run({ [detGpu.inputNames[0]]: detProbe });
  const detCpuOut = await detCpu.run({ [detCpu.inputNames[0]]: detProbe });
  for (let i = 0; i < detCpu.outputNames.length; i++) {
    const name = detCpu.outputNames[i];
    const g = detGpuOut[name]?.data as Float32Array | undefined;
    const c = detCpuOut[name]?.data as Float32Array | undefined;
    if (!g || !c) return { ok: false, reason: `detector output "${name}" missing on WebGPU` };
    // det_500m outputs are ordered [score8, score16, score32, bbox8, bbox16, bbox32, kps8, kps16, kps32].
    const kind = i < 3 ? 'score' : 'box';
    const cmp = compareDetectorOutputTensors(g, c, kind);
    if (!cmp.ok) return { ok: false, reason: `detector "${name}" (${side}px): ${cmp.reason}` };
  }
  return { ok: true, reason: null };
}

async function runDetGpuVsCpuParity(
  detGpu: ort.InferenceSession,
  detCpu: ort.InferenceSession
): Promise<{ ok: boolean; reason: string | null; supports320: boolean }> {
  // Always probe det_500m at its native static-metadata shape (640x640) first so dynamic-shape
  // mismatches on 320x320 do not falsely reject a healthy WebGPU detector.
  const det640 = await compareDetectorAtSize(detGpu, detCpu, 640);
  if (!det640.ok) return { ok: false, reason: det640.reason, supports320: false };

  // Check whether 320x320 quick-pass also matches CPU on WebGPU; if not, run WebGPU strictly at 640x640.
  let supports320 = false;
  try {
    const det320 = await compareDetectorAtSize(detGpu, detCpu, 320);
    supports320 = det320.ok;
  } catch {
    supports320 = false;
  }

  return { ok: true, reason: null, supports320 };
}

async function runRecGpuVsCpuParity(
  recGpu: ort.InferenceSession,
  recCpu: ort.InferenceSession
): Promise<{ ok: boolean; reason: string | null }> {
  const recProbe = makeProbeTensor(112);
  const recGpuOut = await recGpu.run({ [recGpu.inputNames[0]]: recProbe });
  const recCpuOut = await recCpu.run({ [recCpu.inputNames[0]]: recProbe });
  const recName = recCpu.outputNames[0];
  const gRec = recGpuOut[recName]?.data as Float32Array | undefined;
  const cRec = recCpuOut[recName]?.data as Float32Array | undefined;
  if (!gRec || !cRec) return { ok: false, reason: 'recognizer output missing on WebGPU' };
  const recCmp = compareProviderOutputs(l2NormalizeFloat32(gRec), l2NormalizeFloat32(cRec), 0.05, 0.995);
  if (!recCmp.ok) return { ok: false, reason: `recognizer: ${recCmp.reason}` };
  return { ok: true, reason: null };
}

type WebGpuAttempt = {
  label: string;
  options: ort.InferenceSession.SessionOptions;
};

const DET_WEBGPU_ATTEMPTS: WebGpuAttempt[] = [
  { label: 'default/all', options: { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' } },
  {
    label: 'nhwc/all',
    options: { executionProviders: [{ name: 'webgpu', preferredLayout: 'NHWC' }], graphOptimizationLevel: 'all' },
  },
  { label: 'default/basic', options: { executionProviders: ['webgpu'], graphOptimizationLevel: 'basic' } },
  {
    label: 'nchw/disabled',
    options: { executionProviders: [{ name: 'webgpu', preferredLayout: 'NCHW' }], graphOptimizationLevel: 'disabled' },
  },
  {
    label: 'nhwc/disabled',
    options: { executionProviders: [{ name: 'webgpu', preferredLayout: 'NHWC' }], graphOptimizationLevel: 'disabled' },
  },
];

const REC_WEBGPU_ATTEMPTS: WebGpuAttempt[] = [
  { label: 'default/all', options: { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' } },
  {
    label: 'nhwc/all',
    options: { executionProviders: [{ name: 'webgpu', preferredLayout: 'NHWC' }], graphOptimizationLevel: 'all' },
  },
  { label: 'default/basic', options: { executionProviders: ['webgpu'], graphOptimizationLevel: 'basic' } },
];

async function tryCreateVerifiedDetGpu(
  detBytes: ArrayBuffer,
  detCpu: ort.InferenceSession
): Promise<{ session: ort.InferenceSession | null; supports320: boolean; lastReason: string | null }> {
  let lastReason: string | null = null;
  for (const attempt of DET_WEBGPU_ATTEMPTS) {
    let cand: ort.InferenceSession | null = null;
    try {
      cand = await ort.InferenceSession.create(detBytes, attempt.options);
      const parity = await runDetGpuVsCpuParity(cand, detCpu);
      if (parity.ok) {
        return { session: cand, supports320: parity.supports320, lastReason: null };
      }
      lastReason = parity.reason;
      await releaseSessionSafe(cand);
    } catch (err) {
      await releaseSessionSafe(cand);
      lastReason = err instanceof Error ? err.message : String(err);
    }
  }
  return { session: null, supports320: false, lastReason };
}

async function tryCreateVerifiedRecGpu(
  recBytes: ArrayBuffer,
  recCpu: ort.InferenceSession
): Promise<{ session: ort.InferenceSession | null; lastReason: string | null }> {
  let lastReason: string | null = null;
  for (const attempt of REC_WEBGPU_ATTEMPTS) {
    let cand: ort.InferenceSession | null = null;
    try {
      cand = await ort.InferenceSession.create(recBytes, attempt.options);
      const parity = await runRecGpuVsCpuParity(cand, recCpu);
      if (parity.ok) {
        return { session: cand, lastReason: null };
      }
      lastReason = parity.reason;
      await releaseSessionSafe(cand);
    } catch (err) {
      await releaseSessionSafe(cand);
      lastReason = err instanceof Error ? err.message : String(err);
    }
  }
  return { session: null, lastReason };
}

async function runCpuModelSelfTest(
  detCpu: ort.InferenceSession,
  recCpu: ort.InferenceSession
): Promise<{ ok: boolean; reason: string | null }> {
  try {
    const detProbe = makeProbeTensor(320);
    const detOut = await detCpu.run({ [detCpu.inputNames[0]]: detProbe });
    if (!detCpu.outputNames || detCpu.outputNames.length < 9) {
      return { ok: false, reason: `detector returned ${detCpu.outputNames?.length ?? 0} outputs (expected 9)` };
    }
    for (const name of detCpu.outputNames) {
      const data = detOut[name]?.data as Float32Array | undefined;
      if (!data || data.length === 0) {
        return { ok: false, reason: `detector output "${name}" was empty` };
      }
      for (let i = 0; i < data.length; i++) {
        if (!Number.isFinite(data[i])) {
          return { ok: false, reason: `detector output "${name}" contained non-finite values` };
        }
      }
    }

    const recProbe = makeProbeTensor(112);
    const recOut = await recCpu.run({ [recCpu.inputNames[0]]: recProbe });
    const recName = recCpu.outputNames[0];
    const recData = recOut[recName]?.data as Float32Array | undefined;
    if (!recData || recData.length === 0) {
      return { ok: false, reason: 'recognizer returned an empty embedding' };
    }
    let normSq = 0;
    for (let i = 0; i < recData.length; i++) {
      const v = recData[i];
      if (!Number.isFinite(v)) {
        return { ok: false, reason: 'recognizer embedding contained non-finite values' };
      }
      normSq += v * v;
    }
    if (normSq < 1e-6) {
      return { ok: false, reason: 'recognizer embedding collapsed to zero' };
    }
    return { ok: true, reason: null };
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : String(err) };
  }
}

function targetWasmThreads(speedProfile: 'fast' | 'responsive', explicitThreads?: number): number {
  if (!isCrossOrigin) return 1;
  if (typeof explicitThreads === 'number' && Number.isFinite(explicitThreads) && explicitThreads >= 1) {
    return Math.max(1, Math.min(8, Math.floor(explicitThreads)));
  }
  return speedProfile === 'fast' ? Math.min(4, Math.max(1, hwThreads - 1)) : 1;
}

async function ensureInitialized(
  preferWebGpu = false,
  recModel: RecModelKind = 'mbf',
  speedProfile: 'fast' | 'responsive' = 'responsive',
  explicitThreads?: number,
  preloadedDetBytes?: ArrayBuffer,
  preloadedRecBytes?: ArrayBuffer
): Promise<{
  provider: 'WebGPU' | 'WASM';
  recModelUsed: RecModelKind;
  fallbackReason: string | null;
  gpuStatus: GpuStatus;
  gpuReason: string | null;
  numThreads: number;
  crossOriginIsolated: boolean;
}> {
  const desiredThreads = targetWasmThreads(speedProfile, explicitThreads);
  const currentMatches =
    Boolean(detSession && recSession) &&
    activeRecModel === recModel &&
    activeNumThreads === desiredThreads &&
    ((preferWebGpu && activeProvider === 'WebGPU') ||
      (!preferWebGpu && activeProvider === 'WASM') ||
      (preferWebGpu && activeProvider === 'WASM' && (activeGpuStatus === 'unavailable' || activeGpuStatus === 'fallback')));

  if (currentMatches) {
    return {
      provider: activeProvider,
      recModelUsed: activeRecModel!,
      fallbackReason: null,
      gpuStatus: activeGpuStatus,
      gpuReason: activeGpuReason,
      numThreads: activeNumThreads,
      crossOriginIsolated: isCrossOrigin,
    };
  }
  if (initPromise) {
    await initPromise.catch(() => {});
    if (detSession && recSession && activeRecModel === recModel && activeNumThreads === desiredThreads) {
      return {
        provider: activeProvider,
        recModelUsed: activeRecModel,
        fallbackReason: null,
        gpuStatus: activeGpuStatus,
        gpuReason: activeGpuReason,
        numThreads: activeNumThreads,
        crossOriginIsolated: isCrossOrigin,
      };
    }
  }

  initPromise = (async () => {
    const oldDet = detSession;
    const oldRec = recSession;
    const oldDetCpu = detCpuFallbackSession;
    const oldRecCpu = recCpuFallbackSession;
    detSession = null;
    recSession = null;
    detCpuFallbackSession = null;
    recCpuFallbackSession = null;
    detOnGpu = false;
    detGpuSupports320 = true;
    await Promise.all([
      releaseSessionSafe(oldDet),
      releaseSessionSafe(oldRec),
      oldDetCpu !== oldDet ? releaseSessionSafe(oldDetCpu) : Promise.resolve(),
      oldRecCpu !== oldRec ? releaseSessionSafe(oldRecCpu) : Promise.resolve(),
    ]);

    ort.env.wasm.numThreads = desiredThreads;
    activeNumThreads = desiredThreads;

    const effectivePreferWebGpu = Boolean(preferWebGpu);
    const detBytes = preloadedDetBytes && preloadedDetBytes.byteLength > 0
      ? preloadedDetBytes
      : await fetchModelBytes(DET_MODEL_URL);

    let actualModel: RecModelKind = recModel;
    let modelFallbackReason: string | null = null;
    let recBytes: ArrayBuffer;

    if (preloadedRecBytes && preloadedRecBytes.byteLength > 0) {
      recBytes = preloadedRecBytes;
    } else if (recModel === 'r50') {
      try {
        recBytes = await fetchSplitR50ModelBytes();
      } catch (err) {
        const reason = err instanceof Error ? err.message : String(err);
        modelFallbackReason = `High-accuracy model (w600k_r50) could not be loaded (${reason}). Switched to the standard model.`;
        actualModel = 'mbf';
        recBytes = await fetchModelBytes(REC_MBF_MODEL_URL);
      }
    } else {
      recBytes = await fetchModelBytes(REC_MBF_MODEL_URL);
    }

    let fallbackReason: string | null = modelFallbackReason;
    let detCpu: ort.InferenceSession | null = null;
    let recCpu: ort.InferenceSession | null = null;

    // Always create the reference CPU WASM sessions first so we can verify WebGPU parity
    // and redo any photo on CPU if WebGPU errors or returns empty results.
    detCpu = await ort.InferenceSession.create(detBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      logSeverityLevel: 3,
    });
    try {
      recCpu = await ort.InferenceSession.create(recBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        logSeverityLevel: 3,
      });
    } catch (recErr) {
      if (actualModel === 'r50') {
        const reason = recErr instanceof Error ? recErr.message : String(recErr);
        fallbackReason = `High-accuracy model (w600k_r50) failed to start (${reason}). Switched to the standard model.`;
        actualModel = 'mbf';
        recBytes = await fetchModelBytes(REC_MBF_MODEL_URL);
        recCpu = await ort.InferenceSession.create(recBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
          logSeverityLevel: 3,
        });
      } else {
        throw recErr;
      }
    }

    const selfTest = await runCpuModelSelfTest(detCpu, recCpu);
    if (!selfTest.ok) {
      await releaseSessionSafe(detCpu);
      await releaseSessionSafe(recCpu);
      throw new Error(`Model startup self-test failed: ${selfTest.reason || 'invalid model output'}`);
    }

    let gpuStatus: GpuStatus = effectivePreferWebGpu ? 'unavailable' : 'off';
    let gpuReason: string | null = effectivePreferWebGpu ? null : 'Off (using CPU mode).';

    // Strict WebGPU probe: pass ONLY ['webgpu'] so ONNX Runtime cannot silently hide a failed GPU behind WASM.
    if (effectivePreferWebGpu) {
      const support = await inspectWebGpuSupport();
      if (!support.ok) {
        gpuStatus = 'unavailable';
        gpuReason = support.reason;
        fallbackReason = fallbackReason ? `${fallbackReason} ${support.reason}` : support.reason;
      } else {
        let detGpu: ort.InferenceSession | null = null;
        let recGpu: ort.InferenceSession | null = null;
        try {
          const recRes = await tryCreateVerifiedRecGpu(recBytes, recCpu);
          recGpu = recRes.session;
          const detRes = await tryCreateVerifiedDetGpu(detBytes, detCpu);
          detGpu = detRes.session;

          if (detGpu || recGpu) {
            detCpuFallbackSession = detCpu;
            recCpuFallbackSession = recCpu;
            detSession = detGpu ?? detCpu;
            recSession = recGpu ?? recCpu;
            detOnGpu = Boolean(detGpu);
            detGpuSupports320 = detGpu ? detRes.supports320 : true;
            recSupportsBatch = detectDynamicBatchSupport(recSession);
            activeRecModel = actualModel;
            activeProvider = 'WebGPU';
            activeGpuStatus = 'active';
            if (detGpu && recGpu) {
              activeGpuReason = detRes.supports320
                ? 'Active (matched CPU self-test).'
                : 'Active at 640px (matched CPU self-test).';
            } else if (recGpu) {
              activeGpuReason =
                'Active for face recognition (detector kept on CPU for accuracy).';
            } else {
              activeGpuReason = detRes.supports320
                ? 'Active for face detection (recognition kept on CPU for accuracy).'
                : 'Active for 640px detection (recognition kept on CPU for accuracy).';
            }
            lastFallbackReason = fallbackReason;
            return {
              provider: activeProvider,
              recModelUsed: actualModel,
              fallbackReason,
              gpuStatus: activeGpuStatus,
              gpuReason: activeGpuReason,
              numThreads: activeNumThreads,
              crossOriginIsolated: isCrossOrigin,
            };
          }

          detOnGpu = false;
          detGpuSupports320 = true;
          const failParts = [detRes.lastReason, recRes.lastReason].filter(Boolean);
          const failDetail = failParts.length > 0 ? failParts.join('; ') : 'output mismatch';
          gpuStatus = 'fallback';
          gpuReason = `Graphics speedup did not match regular mode (${failDetail}). Using regular mode instead.`;
          const gpuNote = `Graphics speedup did not match regular device mode (${failDetail}), so FaceNest switched to regular mode for accurate results.`;
          fallbackReason = fallbackReason ? `${fallbackReason} ${gpuNote}` : gpuNote;
        } catch (gpuErr) {
          await releaseSessionSafe(detGpu);
          await releaseSessionSafe(recGpu);
          detOnGpu = false;
          detGpuSupports320 = true;
          const msg = gpuErr instanceof Error ? gpuErr.message : String(gpuErr);
          gpuStatus = 'fallback';
          gpuReason = `Graphics speedup could not start (${msg}). Using regular mode instead.`;
          const gpuNote = `Graphics speedup is unavailable right now (${msg}), so FaceNest switched to regular mode.`;
          fallbackReason = fallbackReason ? `${fallbackReason} ${gpuNote}` : gpuNote;
        }
      }
    }

    detSession = detCpu;
    recSession = recCpu;
    detOnGpu = false;
    recSupportsBatch = detectDynamicBatchSupport(recCpu);
    activeRecModel = actualModel;
    activeProvider = 'WASM';
    activeGpuStatus = gpuStatus;
    activeGpuReason = gpuReason;
    lastFallbackReason = fallbackReason;
    return {
      provider: activeProvider,
      recModelUsed: actualModel,
      fallbackReason,
      gpuStatus: activeGpuStatus,
      gpuReason: activeGpuReason,
      numThreads: activeNumThreads,
      crossOriginIsolated: isCrossOrigin,
    };
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    throw err;
  } finally {
    initPromise = null;
  }
}

/**
 * Letterboxes an RGBA image into a square [1, 3, inputSize, inputSize] float32 CHW tensor
 * with SCRFD normalization: (pixel - 127.5) / 128.0 (RGB order matching InsightFace buffalo_sc).
 */
function buildDetTensor(
  rgba: Uint8ClampedArray<ArrayBufferLike>,
  srcW: number,
  srcH: number,
  inputSize: number
): { tensor: ort.Tensor; scale: number; padX: number; padY: number } {
  const scale = Math.min(inputSize / Math.max(1, srcW), inputSize / Math.max(1, srcH));
  const newW = Math.max(1, Math.round(srcW * scale));
  const newH = Math.max(1, Math.round(srcH * scale));
  const padX = Math.floor((inputSize - newW) / 2);
  const padY = Math.floor((inputSize - newH) / 2);

  const plane = inputSize * inputSize;
  const chw = getDetScratch(inputSize);
  chw.fill(DET_PAD_VAL);
  if (newW === srcW && newH === srcH) {
    for (let dy = 0; dy < newH; dy++) {
      const srcRowOff = dy * srcW;
      const outRowBase = (dy + padY) * inputSize + padX;
      for (let dx = 0; dx < newW; dx++) {
        const sIdx = (srcRowOff + dx) << 2;
        const pIdx = outRowBase + dx;
        chw[pIdx] = (rgba[sIdx] - 127.5) * INV_128;
        chw[plane + pIdx] = (rgba[sIdx + 1] - 127.5) * INV_128;
        chw[2 * plane + pIdx] = (rgba[sIdx + 2] - 127.5) * INV_128;
      }
    }
  } else {
    const { x0: x0Lut, x1: x1Lut, fx: fxLut, invFx: invFxLut } = getBilinearXLut(srcW, newW, scale);
    const maxY = Math.max(0, srcH - 1);
    for (let dy = 0; dy < newH; dy++) {
      const syRaw = (dy + 0.5) / scale - 0.5;
      const sy = syRaw < 0 ? 0 : syRaw > maxY ? maxY : syRaw;
      const y0 = Math.floor(sy);
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fy = sy - y0;
      const invFy = 1 - fy;
      const row0Off = y0 * srcW;
      const row1Off = y1 * srcW;
      const outRowBase = (dy + padY) * inputSize + padX;
      for (let dx = 0; dx < newW; dx++) {
        const ix0 = x0Lut[dx];
        const ix1 = x1Lut[dx];
        const fx = fxLut[dx];
        const invFx = invFxLut[dx];
        const w00 = invFx * invFy;
        const w10 = fx * invFy;
        const w01 = invFx * fy;
        const w11 = fx * fy;
        const i00 = (row0Off + ix0) << 2;
        const i10 = (row0Off + ix1) << 2;
        const i01 = (row1Off + ix0) << 2;
        const i11 = (row1Off + ix1) << 2;
        const pIdx = outRowBase + dx;
        chw[pIdx] = (rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11 - 127.5) * INV_128;
        chw[plane + pIdx] = (rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11 - 127.5) * INV_128;
        chw[2 * plane + pIdx] = (rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11 - 127.5) * INV_128;
      }
    }
  }

  return {
    tensor: new ort.Tensor('float32', chw, [1, 3, inputSize, inputSize]),
    scale,
    padX,
    padY,
  };
}

function buildRecTensor(alignedRgba112: Uint8ClampedArray): ort.Tensor {
  const plane = 112 * 112;
  const chw = getRecScratch();
  for (let i = 0; i < plane; i++) {
    const s = i << 2;
    chw[i] = (alignedRgba112[s] - 127.5) * INV_1275;
    chw[plane + i] = (alignedRgba112[s + 1] - 127.5) * INV_1275;
    chw[2 * plane + i] = (alignedRgba112[s + 2] - 127.5) * INV_1275;
  }
  return new ort.Tensor('float32', chw, [1, 3, 112, 112]);
}

function padRgbaImage(
  rgba: Uint8ClampedArray<ArrayBufferLike>,
  srcW: number,
  srcH: number,
  padRatio = 0.25
): { padded: Uint8ClampedArray<ArrayBufferLike>; width: number; height: number; offX: number; offY: number } {
  const offX = Math.round(srcW * padRatio);
  const offY = Math.round(srcH * padRatio);
  const width = srcW + offX * 2;
  const height = srcH + offY * 2;
  const padded = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < padded.length; i += 4) {
    padded[i] = 127;
    padded[i + 1] = 127;
    padded[i + 2] = 127;
    padded[i + 3] = 255;
  }
  for (let y = 0; y < srcH; y++) {
    const srcStart = y * srcW * 4;
    const dstStart = ((y + offY) * width + offX) * 4;
    padded.set(rgba.subarray(srcStart, srcStart + srcW * 4), dstStart);
  }
  return { padded, width, height, offX, offY };
}

async function detectOnRgba(
  rgba: Uint8ClampedArray<ArrayBufferLike>,
  srcW: number,
  srcH: number,
  inputSize: number,
  detScoreThreshold: number
) {
  if (!detSession) throw new Error('Detection session not initialized.');
  const { tensor, scale, padX, padY } = buildDetTensor(rgba, srcW, srcH, inputSize);
  const inputName = detSession.inputNames[0];
  const outputs = await detSession.run({ [inputName]: tensor });
  const names = detSession.outputNames;

  // det_500m outputs are ordered [score8, score16, score32, bbox8, bbox16, bbox32, kps8, kps16, kps32]
  const strides = [8, 16, 32];
  const strideOutputs: ScrfdStrideOutput[] = strides.map((stride, i) => ({
    stride,
    scores: outputs[names[i]].data as Float32Array,
    bboxes: outputs[names[i + 3]].data as Float32Array,
    kps: outputs[names[i + 6]].data as Float32Array,
  }));

  return decodeScrfdStrides(strideOutputs, inputSize, scale, detScoreThreshold, 0.4, padX, padY, 2);
}

function cropRgbaTile(
  src: Uint8ClampedArray<ArrayBufferLike>,
  srcW: number,
  tileX: number,
  tileY: number,
  tileW: number,
  tileH: number
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(tileW * tileH * 4);
  const rowBytes = tileW * 4;
  for (let y = 0; y < tileH; y++) {
    const sOff = ((tileY + y) * srcW + tileX) * 4;
    out.set(src.subarray(sOff, sOff + rowBytes), y * rowBytes);
  }
  return out;
}

async function detectCrowdTiled(
  rgba: Uint8ClampedArray<ArrayBufferLike>,
  srcW: number,
  srcH: number,
  inputSize: number,
  scoreThresh: number,
  initialFullDets?: ScrfdDetection[]
): Promise<ScrfdDetection[]> {
  const maxGrid = Math.max(srcW, srcH) >= 1900 ? 4 : 3;
  const tiles = generateCrowdTiles(srcW, srcH, {
    maxGrid,
    overlapRatio: 0.25,
    includeFullFrame: !initialFullDets,
  });
  const collected: ScrfdDetection[] = initialFullDets ? [...initialFullDets] : [];
  for (const tile of tiles) {
    if (tile.scale === 'full') {
      const fullDets = await detectOnRgba(rgba, srcW, srcH, inputSize, scoreThresh);
      collected.push(...fullDets);
    } else {
      const crop = cropRgbaTile(rgba, srcW, tile.x, tile.y, tile.width, tile.height);
      // A 400px tile gains nothing from being upscaled to 640, and detection cost grows with
      // input area, so use the smallest supported size that never shrinks the tile.
      const longest = Math.max(tile.width, tile.height);
      const tileInput = detOnGpu ? inputSize : Math.min(inputSize, longest <= 320 ? 320 : longest <= 480 ? 480 : 640);
      const tileDets = await detectOnRgba(crop, tile.width, tile.height, tileInput, Math.max(0.32, scoreThresh - 0.08));
      for (const d of tileDets) {
        collected.push(remapDetectionToImage(d, tile.x, tile.y, srcW, srcH));
      }
    }
  }
  return mergeTiledDetections(collected, 0.4, 2000);
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data as
    | {
        type: 'init';
        preferWebGpu?: boolean;
        recModel?: RecModelKind;
        speedProfile?: 'fast' | 'responsive';
        threadsPerWorker?: number;
        forceSingleThread?: boolean;
        detModelBytes?: ArrayBuffer;
        recModelBytes?: ArrayBuffer;
      }
    | {
        type: 'analyze';
        id: string;
        rgba: ArrayBuffer;
        width: number;
        height: number;
        inputSize: number;
        retryCloseup?: boolean;
        crowdMode?: boolean;
        detScoreThreshold?: number;
        recModel?: RecModelKind;
        preferWebGpu?: boolean;
        speedProfile?: 'fast' | 'responsive';
        threadsPerWorker?: number;
      };

  const switchToCpuFallback = async (reason: string) => {
    const oldDet = detSession;
    const oldRec = recSession;
    if (detCpuFallbackSession && recCpuFallbackSession) {
      detSession = detCpuFallbackSession;
      recSession = recCpuFallbackSession;
      detCpuFallbackSession = null;
      recCpuFallbackSession = null;
      activeProvider = 'WASM';
      detOnGpu = false;
      detGpuSupports320 = true;
      activeGpuStatus = 'fallback';
      activeGpuReason = reason;
      lastFallbackReason = reason;
      if (oldDet !== detSession) await releaseSessionSafe(oldDet);
      if (oldRec !== recSession) await releaseSessionSafe(oldRec);
      return true;
    }
    return false;
  };

  try {
    if (msg.type === 'init') {
      const info = await ensureInitialized(
        Boolean(msg.preferWebGpu),
        msg.recModel ?? 'mbf',
        msg.speedProfile ?? 'responsive',
        msg.forceSingleThread ? 1 : msg.threadsPerWorker,
        msg.detModelBytes,
        msg.recModelBytes
      );
      self.postMessage({
        type: 'ready',
        provider: info.provider,
        recModel: info.recModelUsed,
        fallbackReason: info.fallbackReason,
        gpuStatus: info.gpuStatus,
        gpuReason: info.gpuReason,
        numThreads: info.numThreads,
        crossOriginIsolated: info.crossOriginIsolated,
      });
      return;
    }

    if (msg.type === 'analyze') {
      const t0 = performance.now();
      let info = await ensureInitialized(
        Boolean(msg.preferWebGpu),
        msg.recModel ?? 'mbf',
        msg.speedProfile ?? 'responsive',
        msg.threadsPerWorker
      );
      const rgba = new Uint8ClampedArray(msg.rgba);
      const inputSize = msg.inputSize || 640;
      const scoreThresh = msg.detScoreThreshold ?? 0.45;
      let gpuRecovered = false;

      const runFullPhotoAnalysis = async () => {
        let workRgba: Uint8ClampedArray<ArrayBufferLike> = rgba;
        let workW = msg.width;
        let workH = msg.height;
        let dets: ScrfdDetection[];

        // Adaptive two-pass detection: on default 640px non-crowd photos, run a fast
        // 320px pass first and only escalate to 640px when faces are missing, small,
        // borderline-confidence, or numerous (group photos).
        const canUseQuickPass =
          inputSize >= 640 &&
          !msg.crowdMode &&
          (!detOnGpu || detGpuSupports320);
        if (canUseQuickPass) {
          const quickThresh = Math.max(0.35, scoreThresh - 0.12);
          const quickDets = await detectOnRgba(workRgba, workW, workH, 320, quickThresh);
          if (shouldRunDetailedPass(quickDets, workW, workH)) {
            dets = await detectOnRgba(workRgba, workW, workH, inputSize, scoreThresh);
          } else {
            dets = quickDets.filter((d) => d.score >= scoreThresh);
          }
        } else {
          dets = await detectOnRgba(workRgba, workW, workH, inputSize, scoreThresh);
        }

        // If WebGPU detector returned 0 faces, verify once on CPU WASM and switch permanently if CPU finds faces.
        if (dets.length === 0 && detOnGpu && detCpuFallbackSession) {
          const savedDet = detSession;
          detSession = detCpuFallbackSession;
          try {
            const cpuDets = await detectOnRgba(workRgba, workW, workH, inputSize, scoreThresh);
            if (cpuDets.length > 0) {
              await switchToCpuFallback('WebGPU returned no faces where CPU found faces — switched to CPU.');
              recSupportsBatch = detectDynamicBatchSupport(recSession!);
              info = {
                ...info,
                provider: 'WASM',
                fallbackReason: lastFallbackReason,
                gpuStatus: activeGpuStatus,
                gpuReason: activeGpuReason,
              };
              gpuRecovered = true;
              dets = cpuDets;
            } else {
              detSession = savedDet;
            }
          } catch {
            detSession = savedDet;
          }
        }

        const shouldTile = shouldAutoCrowdTile(dets, msg.width, msg.height, Boolean(msg.crowdMode));
        if (shouldTile) {
          dets = await detectCrowdTiled(rgba, msg.width, msg.height, inputSize, scoreThresh, dets);
        }

        let padOffX = 0;
        let padOffY = 0;
        let appliedRotation: QuarterTurnDegrees | 0 = 0;
        let ranPaddedRetry = false;
        let ranRot270Retry = false;
        let ranRot90Retry = false;
        let ranCrowdTilePass = shouldTile;

        const minHumanScore = msg.crowdMode
          ? Math.max(0.30, Math.min(scoreThresh, 0.36))
          : Math.max(0.42, Math.min(scoreThresh, 0.48));
        const minFacePx = msg.crowdMode ? 12 : 18;

        // Treat raw detections that fail plausibility as absent so retries still run.
        let plausibleDets = dets.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));

        if (plausibleDets.length === 0 && msg.retryCloseup) {
          ranPaddedRetry = true;
          const p = padRgbaImage(rgba, msg.width, msg.height, 0.5);
          const retryDets = (await detectOnRgba(p.padded, p.width, p.height, inputSize, scoreThresh)).filter(
            (d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx)
          );
          if (retryDets.length > 0) {
            workRgba = p.padded;
            workW = p.width;
            workH = p.height;
            padOffX = p.offX;
            padOffY = p.offY;
            plausibleDets = retryDets;
          } else {
            // Sideways fallback (e.g. phone videos rotated 90° mid-clip):
            ranRot270Retry = true;
            const rot270 = rotateRgbaQuarterTurn(rgba, msg.width, msg.height, 270);
            const dets270 = (await detectOnRgba(rot270.rgba, rot270.width, rot270.height, inputSize, scoreThresh)).filter(
              (d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx)
            );
            // Skip the second 90° pass when 270° already found clear human faces.
            const rot270Clear = dets270.length > 0 && dets270.every((d) => d.score >= 0.72);
            ranRot90Retry = !rot270Clear;
            const rot90 = rot270Clear ? null : rotateRgbaQuarterTurn(rgba, msg.width, msg.height, 90);
            const dets90 = rot90
              ? (await detectOnRgba(rot90.rgba, rot90.width, rot90.height, inputSize, scoreThresh)).filter(
                  (d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx)
                )
              : [];
            if (dets270.length >= dets90.length && dets270.length > 0) {
              workRgba = rot270.rgba;
              workW = rot270.width;
              workH = rot270.height;
              appliedRotation = 270;
              plausibleDets = dets270;
            } else if (rot90 && dets90.length > 0) {
              workRgba = rot90.rgba;
              workW = rot90.width;
              workH = rot90.height;
              appliedRotation = 90;
              plausibleDets = dets90;
            }
          }
        }

        // Before accepting a zero-face result for caching, also run a crowd tile pass on larger images.
        if (plausibleDets.length === 0 && !ranCrowdTilePass && Math.max(msg.width, msg.height) >= 700 && msg.retryCloseup) {
          ranCrowdTilePass = true;
          const tiled = await detectCrowdTiled(rgba, msg.width, msg.height, inputSize, scoreThresh, dets);
          const tiledPlausible = tiled.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));
          if (tiledPlausible.length > 0) {
            workRgba = rgba;
            workW = msg.width;
            workH = msg.height;
            padOffX = 0;
            padOffY = 0;
            appliedRotation = 0;
            plausibleDets = tiledPlausible;
          }
        }

        dets = plausibleDets;

        if (!recSession) throw new Error('Recognition session not initialized.');
        const recInputName = recSession.inputNames[0];
        const recOutputName = recSession.outputNames[0];

        const alignedList: Array<{ det: ScrfdDetection; aligned: Uint8ClampedArray; blurScore: number }> =
          dets.map((det) => {
            const aligned = warpAlignedFace112(workRgba, workW, workH, det.landmarks5);
            const blurScore = computeLaplacianVariance(aligned, 112, 112);
            return { det, aligned, blurScore };
          });

        const zeroFaceVerified =
          alignedList.length === 0 &&
          ranPaddedRetry &&
          ranRot270Retry &&
          ranRot90Retry &&
          (ranCrowdTilePass || Math.max(msg.width, msg.height) < 700);

        const embeddings: number[][] = new Array(alignedList.length);
        const rawEmbNorms: number[] = new Array(alignedList.length).fill(0);
        // The mirrored second pass doubles recognition time. Only faces clear enough to be
        // grouped benefit from it; tiny, faint or blurred ones are filed for review anyway.
        const useFlipTTA = msg.retryCloseup !== false || msg.speedProfile === 'responsive';
        const needsFlip = alignedList.map(
          ({ det, blurScore }) =>
            useFlipTTA &&
            det.score >= 0.52 &&
            blurScore >= 15 &&
            Math.max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]) >= 36
        );
        let usedBatch = false;
        if (recSupportsBatch && alignedList.length > 1) {
          try {
            const plane = 112 * 112;
            const stride = 3 * plane;
            for (let start = 0; start < alignedList.length; start += MAX_REC_BATCH) {
              const end = Math.min(alignedList.length, start + MAX_REC_BATCH);
              const count = end - start;
              const batchBuf = getRecBatchScratch(count);
              for (let b = 0; b < count; b++) {
                const aligned = alignedList[start + b].aligned;
                const off = b * stride;
                for (let i = 0; i < plane; i++) {
                  const s = i << 2;
                  batchBuf[off + i] = (aligned[s] - 127.5) * INV_1275;
                  batchBuf[off + plane + i] = (aligned[s + 1] - 127.5) * INV_1275;
                  batchBuf[off + 2 * plane + i] = (aligned[s + 2] - 127.5) * INV_1275;
                }
              }
              const batchTensor = new ort.Tensor('float32', batchBuf, [count, 3, 112, 112]);
              const batchOut = await recSession.run({ [recInputName]: batchTensor });
              const data = batchOut[recOutputName].data as Float32Array;
              const embDim = Math.floor(data.length / count);
              if (!embDim || embDim * count !== data.length) {
                throw new Error('Unexpected batched recognition output shape.');
              }
              const flipIdx: number[] = [];
              for (let b = 0; b < count; b++) if (needsFlip[start + b]) flipIdx.push(b);
              if (flipIdx.length > 0) {
                // Keep a copy of unflipped embeddings before reusing the batch scratch buffer.
                const origCopy = new Float32Array(data.length);
                origCopy.set(data);
                for (let b = 0; b < count; b++) {
                  const base = b * embDim;
                  const orig = origCopy.subarray(base, base + embDim);
                  rawEmbNorms[start + b] = computeVectorL2Norm(orig);
                  embeddings[start + b] = l2NormalizeFloat32(orig);
                }
                const flipBuf = getRecBatchScratch(flipIdx.length);
                for (let j = 0; j < flipIdx.length; j++) {
                  const aligned = alignedList[start + flipIdx[j]].aligned;
                  const off = j * stride;
                  for (let y = 0; y < 112; y++) {
                    const rowBase = y * 112;
                    for (let x = 0; x < 112; x++) {
                      const s = (rowBase + (111 - x)) << 2;
                      const d = off + rowBase + x;
                      flipBuf[d] = (aligned[s] - 127.5) * INV_1275;
                      flipBuf[d + plane] = (aligned[s + 1] - 127.5) * INV_1275;
                      flipBuf[d + 2 * plane] = (aligned[s + 2] - 127.5) * INV_1275;
                    }
                  }
                }
                const flipTensor = new ort.Tensor('float32', flipBuf, [flipIdx.length, 3, 112, 112]);
                const flipOut = await recSession.run({ [recInputName]: flipTensor });
                const flipData = flipOut[recOutputName].data as Float32Array;
                const sum = new Float32Array(embDim);
                for (let j = 0; j < flipIdx.length; j++) {
                  const base = flipIdx[j] * embDim;
                  for (let k = 0; k < embDim; k++) sum[k] = origCopy[base + k] + flipData[j * embDim + k];
                  embeddings[start + flipIdx[j]] = l2NormalizeFloat32(sum);
                }
              } else {
                for (let b = 0; b < count; b++) {
                  const slice = data.subarray(b * embDim, (b + 1) * embDim);
                  rawEmbNorms[start + b] = computeVectorL2Norm(slice);
                  embeddings[start + b] = l2NormalizeFloat32(slice);
                }
              }
            }
            usedBatch = true;
          } catch {
            // Model does not actually support dynamic batching at runtime — fall back cleanly.
            recSupportsBatch = false;
          }
        }

        if (!usedBatch) {
          for (let i = 0; i < alignedList.length; i++) {
            const aligned = alignedList[i].aligned;
            const recTensor = buildRecTensor(aligned);
            const recOut = await recSession.run({ [recInputName]: recTensor });
            const embRaw = recOut[recOutputName].data as Float32Array;
            rawEmbNorms[i] = computeVectorL2Norm(embRaw);
            // Lightweight horizontal-flip test-time augmentation improves beard, glasses, age, and printed-photo matching
            if (needsFlip[i]) {
              const flipped = new Uint8ClampedArray(aligned.length);
              for (let y = 0; y < 112; y++) {
                for (let x = 0; x < 112; x++) {
                  const srcOff = (y * 112 + (111 - x)) << 2;
                  const dstOff = (y * 112 + x) << 2;
                  flipped[dstOff] = aligned[srcOff];
                  flipped[dstOff + 1] = aligned[srcOff + 1];
                  flipped[dstOff + 2] = aligned[srcOff + 2];
                  flipped[dstOff + 3] = 255;
                }
              }
              const flipOut = await recSession.run({ [recInputName]: buildRecTensor(flipped) });
              const flipRaw = flipOut[recOutputName].data as Float32Array;
              const sum = new Float32Array(embRaw.length);
              for (let k = 0; k < embRaw.length; k++) sum[k] = embRaw[k] + flipRaw[k];
              embeddings[i] = l2NormalizeFloat32(sum);
            } else {
              embeddings[i] = l2NormalizeFloat32(embRaw);
            }
          }
        }

        const origW = Math.max(1, msg.width);
        const origH = Math.max(1, msg.height);
        const faces = alignedList
          .map(({ det, blurScore }, i) => {
            const mappedDet = appliedRotation
              ? remapRotatedDetectionToOriginal(det, origW, origH, appliedRotation)
              : det;
            const x1 = Math.max(0, Math.min(origW, mappedDet.bbox[0] - padOffX));
            const y1 = Math.max(0, Math.min(origH, mappedDet.bbox[1] - padOffY));
            const x2 = Math.max(0, Math.min(origW, mappedDet.bbox[2] - padOffX));
            const y2 = Math.max(0, Math.min(origH, mappedDet.bbox[3] - padOffY));
            const faceW = Math.max(0, x2 - x1);
            const faceH = Math.max(0, y2 - y1);
            const minSidePx = Math.min(faceW, faceH);
            if (
              !isPlausibleHumanFaceEmbedding({
                detScore: det.score,
                rawEmbNorm: rawEmbNorms[i],
                faceSizePx: minSidePx,
                blurScore,
              })
            ) {
              return null;
            }
            const bboxNorm: [number, number, number, number] = [
              Number((x1 / origW).toFixed(4)),
              Number((y1 / origH).toFixed(4)),
              Number((Math.max(x1 + 1e-3, x2) / origW).toFixed(4)),
              Number((Math.max(y1 + 1e-3, y2) / origH).toFixed(4)),
            ];
            return {
              bbox: [x1, y1, x2, y2].map((v) => Number(v.toFixed(1))),
              bbox_norm: bboxNorm,
              landmarks_5: mappedDet.landmarks5.map(([x, y]) => [
                Number(Math.max(0, Math.min(origW, x - padOffX)).toFixed(1)),
                Number(Math.max(0, Math.min(origH, y - padOffY)).toFixed(1)),
              ]),
              det_score: Number(det.score.toFixed(4)),
              blur_score: Number(blurScore.toFixed(1)),
              face_size_px: Number(Math.max(faceW, faceH).toFixed(1)),
              embedding: embeddings[i],
            };
          })
          .filter((f): f is NonNullable<typeof f> => f !== null);

        if (!isValidFaceCacheEntry(faces)) {
          throw new Error('Face recognition produced invalid embedding values.');
        }
        return { faces, zeroFaceVerified };
      };

      let analysis: {
        faces: Array<Omit<EngineFaceObservation, 'face_id' | 'photo_path'>>;
        zeroFaceVerified: boolean;
      };
      try {
        analysis = await runFullPhotoAnalysis();
      } catch (err) {
        if (
          activeProvider === 'WebGPU' &&
          (await switchToCpuFallback(
            `WebGPU error (${err instanceof Error ? err.message : String(err)}) — redone on CPU.`
          ))
        ) {
          info = {
            ...info,
            provider: 'WASM',
            fallbackReason: lastFallbackReason,
            gpuStatus: activeGpuStatus,
            gpuReason: activeGpuReason,
          };
          gpuRecovered = true;
          analysis = await runFullPhotoAnalysis();
        } else {
          throw err;
        }
      }

      self.postMessage({
        type: 'result',
        id: msg.id,
        provider: info.provider,
        recModel: info.recModelUsed,
        fallbackReason: info.fallbackReason,
        gpuStatus: info.gpuStatus,
        gpuReason: info.gpuReason,
        gpuRecovered,
        numThreads: info.numThreads,
        crossOriginIsolated: info.crossOriginIsolated,
        faces: analysis.faces,
        zeroFaceVerified: analysis.zeroFaceVerified,
        elapsedMs: Math.round(performance.now() - t0),
      });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      id: 'id' in msg ? msg.id : undefined,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
