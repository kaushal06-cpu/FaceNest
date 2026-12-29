/**
 * Autonomous public-dataset benchmark harness for FaceNest's browser face engine.
 *
 * Executes the actual bundled ONNX models (det_500m.onnx + w600k_mbf.onnx) via
 * onnxruntime-web and reuses src/utils/scrfdMath.ts + src/engine/facenestEngine.ts
 * directly (mirroring src/workers/faceWorker.ts with app default parameters).
 *
 * All datasets and outputs live strictly inside .facenest-test-data/ (gitignored
 * and blocked by scripts/check-private-paths.mjs).
 *
 * Usage:
 *   npx tsx scripts/eval_public_benchmarks.ts --suite wikimedia
 *   npx tsx scripts/eval_public_benchmarks.ts --suite fairface
 *   npx tsx scripts/eval_public_benchmarks.ts --suite lfw
 *   npx tsx scripts/eval_public_benchmarks.ts --suite wider
 *   npx tsx scripts/eval_public_benchmarks.ts --suite perf
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import * as ort from 'onnxruntime-web';

import {
  autoMergeConfidentSplits,
  clusterByAverageLink,
  computeLaplacianVariance,
  cosineSimilarity,
  hasSamePhotoViolation,
  separateOthersFromClusters,
} from '../src/engine/facenestEngine';
import type { EngineFaceObservation } from '../src/types/facenest';
import {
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
  shouldRunDetailedPass,
  warpAlignedFace112,
  type QuarterTurnDegrees,
  type ScrfdDetection,
  type ScrfdStrideOutput,
} from '../src/utils/scrfdMath';

const DATA_ROOT = path.resolve('.facenest-test-data');
const RESULTS_PATH = path.join(DATA_ROOT, 'benchmark_results.json');
const DET_MODEL_PATH = path.resolve('public/models/det_500m.onnx');
const REC_MODEL_PATH = path.resolve('public/models/w600k_mbf.onnx');

// App defaults mirrored from src/workers/faceWorker.ts + src/utils/browserFaceClient.ts
const APP_DEFAULTS = {
  inputSize: 640,
  detScoreThreshold: 0.48,
  decodeMaxSide: 960,
  retryCloseup: true,
  crowdMode: false,
  useFlipTTA: true,
  matchThreshold: 0.34,
  minDetScore: 0.52,
  minBlurScore: 15.0,
  minFaceSizePx: 36.0,
};

const INV_128 = 1 / 128.0;
const INV_1275 = 1 / 127.5;
const DET_PAD_VAL = -127.5 * INV_128;

// ---------------------------------------------------------------------------
// Fast image decode via ffmpeg (handles JPEG/PNG/WebP reliably with zero deps)
// ---------------------------------------------------------------------------

function readImageDimsFast(filePath: string): { width: number; height: number } | null {
  try {
    const fd = fs.openSync(filePath, 'r');
    const buf = Buffer.alloc(65536);
    const bytesRead = fs.readSync(fd, buf, 0, buf.length, 0);
    fs.closeSync(fd);
    if (bytesRead >= 24 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
      return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
    }
    if (bytesRead >= 4 && buf[0] === 0xff && buf[1] === 0xd8) {
      let off = 2;
      while (off + 9 < bytesRead) {
        if (buf[off] !== 0xff) {
          off++;
          continue;
        }
        const marker = buf[off + 1];
        if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
          return { height: buf.readUInt16BE(off + 5), width: buf.readUInt16BE(off + 7) };
        }
        if (marker === 0xd8 || marker === 0xd9) {
          off += 2;
          continue;
        }
        const segLen = buf.readUInt16BE(off + 2);
        if (segLen < 2) break;
        off += 2 + segLen;
      }
    }
  } catch {
    // fallback to ffprobe below
  }
  try {
    const out = execFileSync(
      'ffprobe',
      ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', filePath],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }
    ).trim();
    const [w, h] = out.split('x').map((n) => parseInt(n, 10));
    if (w > 0 && h > 0) return { width: w, height: h };
  } catch {
    // ignore
  }
  return null;
}

interface DecodedImage {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  origWidth: number;
  origHeight: number;
}

function decodeImageRgba(filePath: string, maxSide = APP_DEFAULTS.decodeMaxSide): DecodedImage | null {
  const dims = readImageDimsFast(filePath);
  if (!dims || dims.width <= 0 || dims.height <= 0) return null;
  let w = dims.width;
  let h = dims.height;
  const longest = Math.max(w, h);
  if (longest > maxSide) {
    const scale = maxSide / longest;
    w = Math.max(1, Math.round(w * scale));
    h = Math.max(1, Math.round(h * scale));
  }
  const args = ['-v', 'error', '-i', filePath];
  if (w !== dims.width || h !== dims.height) {
    args.push('-vf', `scale=${w}:${h}`);
  }
  args.push('-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgba', 'pipe:1');
  try {
    const raw = execFileSync('ffmpeg', args, { maxBuffer: 32 * 1024 * 1024, stdio: ['ignore', 'pipe', 'ignore'] });
    const expected = w * h * 4;
    if (raw.length < expected) return null;
    return {
      rgba: new Uint8ClampedArray(raw.buffer, raw.byteOffset, expected),
      width: w,
      height: h,
      origWidth: dims.width,
      origHeight: dims.height,
    };
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// FaceNest Worker Mirror (identical math to src/workers/faceWorker.ts)
// ---------------------------------------------------------------------------

let detSession: ort.InferenceSession;
let recSession: ort.InferenceSession;

async function initSessions(): Promise<{ loadMs: number }> {
  const t0 = performance.now();
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const detBytes = fs.readFileSync(DET_MODEL_PATH);
  const recBytes = fs.readFileSync(REC_MODEL_PATH);
  detSession = await ort.InferenceSession.create(detBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3,
  });
  recSession = await ort.InferenceSession.create(recBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3,
  });
  return { loadMs: Math.round(performance.now() - t0) };
}

function buildDetTensor(rgba: Uint8ClampedArray, srcW: number, srcH: number, inputSize: number) {
  const scale = Math.min(inputSize / Math.max(1, srcW), inputSize / Math.max(1, srcH));
  const newW = Math.max(1, Math.round(srcW * scale));
  const newH = Math.max(1, Math.round(srcH * scale));
  const padX = Math.floor((inputSize - newW) / 2);
  const padY = Math.floor((inputSize - newH) / 2);
  const plane = inputSize * inputSize;
  const chw = new Float32Array(3 * plane);
  chw.fill(DET_PAD_VAL);
  if (newW === srcW && newH === srcH) {
    for (let dy = 0; dy < newH; dy++) {
      const sRow = dy * srcW;
      const oRow = (dy + padY) * inputSize + padX;
      for (let dx = 0; dx < newW; dx++) {
        const s = (sRow + dx) << 2;
        const p = oRow + dx;
        chw[p] = (rgba[s] - 127.5) * INV_128;
        chw[plane + p] = (rgba[s + 1] - 127.5) * INV_128;
        chw[2 * plane + p] = (rgba[s + 2] - 127.5) * INV_128;
      }
    }
  } else {
    const maxX = Math.max(0, srcW - 1);
    const maxY = Math.max(0, srcH - 1);
    for (let dy = 0; dy < newH; dy++) {
      const sy = Math.max(0, Math.min(maxY, (dy + 0.5) / scale - 0.5));
      const y0 = Math.floor(sy);
      const y1 = Math.min(maxY, y0 + 1);
      const fy = sy - y0;
      const oRow = (dy + padY) * inputSize + padX;
      for (let dx = 0; dx < newW; dx++) {
        const sx = Math.max(0, Math.min(maxX, (dx + 0.5) / scale - 0.5));
        const x0 = Math.floor(sx);
        const x1 = Math.min(maxX, x0 + 1);
        const fx = sx - x0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;
        const i00 = (y0 * srcW + x0) << 2;
        const i10 = (y0 * srcW + x1) << 2;
        const i01 = (y1 * srcW + x0) << 2;
        const i11 = (y1 * srcW + x1) << 2;
        const p = oRow + dx;
        chw[p] = (rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11 - 127.5) * INV_128;
        chw[plane + p] = (rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11 - 127.5) * INV_128;
        chw[2 * plane + p] = (rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11 - 127.5) * INV_128;
      }
    }
  }
  return { tensor: new ort.Tensor('float32', chw, [1, 3, inputSize, inputSize]), scale, padX, padY };
}

function buildRecTensor(alignedRgba112: Uint8ClampedArray): ort.Tensor {
  const plane = 112 * 112;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const s = i << 2;
    chw[i] = (alignedRgba112[s] - 127.5) * INV_1275;
    chw[plane + i] = (alignedRgba112[s + 1] - 127.5) * INV_1275;
    chw[2 * plane + i] = (alignedRgba112[s + 2] - 127.5) * INV_1275;
  }
  return new ort.Tensor('float32', chw, [1, 3, 112, 112]);
}

function padRgbaImage(rgba: Uint8ClampedArray, srcW: number, srcH: number, padRatio = 0.5) {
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
    padded.set(rgba.subarray(y * srcW * 4, (y + 1) * srcW * 4), ((y + offY) * width + offX) * 4);
  }
  return { padded, width, height, offX, offY };
}

function cropRgbaTile(src: Uint8ClampedArray, srcW: number, tx: number, ty: number, tw: number, th: number) {
  const out = new Uint8ClampedArray(tw * th * 4);
  const rb = tw * 4;
  for (let y = 0; y < th; y++) {
    const sOff = ((ty + y) * srcW + tx) * 4;
    out.set(src.subarray(sOff, sOff + rb), y * rb);
  }
  return out;
}

async function detectOnRgba(rgba: Uint8ClampedArray, w: number, h: number, inputSize: number, thresh: number) {
  const { tensor, scale, padX, padY } = buildDetTensor(rgba, w, h, inputSize);
  const out = await detSession.run({ [detSession.inputNames[0]]: tensor });
  const names = detSession.outputNames;
  const strideOutputs: ScrfdStrideOutput[] = [8, 16, 32].map((stride, i) => ({
    stride,
    scores: out[names[i]].data as Float32Array,
    bboxes: out[names[i + 3]].data as Float32Array,
    kps: out[names[i + 6]].data as Float32Array,
  }));
  return decodeScrfdStrides(strideOutputs, inputSize, scale, thresh, 0.4, padX, padY, 2);
}

async function detectCrowdTiled(rgba: Uint8ClampedArray, w: number, h: number, inputSize: number, scoreThresh: number, initial: ScrfdDetection[]) {
  const maxGrid = Math.max(w, h) >= 1900 ? 4 : 3;
  const tiles = generateCrowdTiles(w, h, { maxGrid, overlapRatio: 0.25, includeFullFrame: false });
  const collected = [...initial];
  for (const tile of tiles) {
    if (tile.scale === 'tile') {
      const crop = cropRgbaTile(rgba, w, tile.x, tile.y, tile.width, tile.height);
      const td = await detectOnRgba(crop, tile.width, tile.height, inputSize, Math.max(0.32, scoreThresh - 0.08));
      for (const d of td) collected.push(remapDetectionToImage(d, tile.x, tile.y, w, h));
    }
  }
  return mergeTiledDetections(collected, 0.4, 2000);
}

interface AnalyzedStageResult {
  rawDets: ScrfdDetection[];
  plausibleDets: ScrfdDetection[];
  tintRejectedCount: number;
  faces: Array<{
    bbox: [number, number, number, number];
    landmarks5: Array<[number, number]>;
    det_score: number;
    blur_score: number;
    face_size_px: number;
    embedding: number[];
  }>;
  zeroFaceVerified: boolean;
  detectMs: number;
  embedMs: number;
}

async function analyzeImageMirrored(
  img: DecodedImage,
  opts: { embed?: boolean; crowdMode?: boolean; retryCloseup?: boolean; inputSize?: number; scoreThresh?: number } = {}
): Promise<AnalyzedStageResult> {
  const inputSize = opts.inputSize ?? APP_DEFAULTS.inputSize;
  const scoreThresh = opts.scoreThresh ?? APP_DEFAULTS.detScoreThreshold;
  const retryCloseup = opts.retryCloseup ?? APP_DEFAULTS.retryCloseup;
  const crowdMode = opts.crowdMode ?? APP_DEFAULTS.crowdMode;
  const doEmbed = opts.embed !== false;

  const tDet0 = performance.now();
  let workRgba = img.rgba;
  let workW = img.width;
  let workH = img.height;
  let dets: ScrfdDetection[];

  if (inputSize >= 640 && !crowdMode) {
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

  let ranCrowdTilePass = false;
  if (Math.max(img.width, img.height) >= 700 && (crowdMode || (Math.max(img.width, img.height) >= 900 && dets.length >= 4))) {
    dets = await detectCrowdTiled(img.rgba, img.width, img.height, inputSize, scoreThresh, dets);
    ranCrowdTilePass = true;
  }

  let rawDets = dets;
  const minHumanScore = crowdMode ? Math.max(0.3, Math.min(scoreThresh, 0.36)) : Math.max(0.42, Math.min(scoreThresh, 0.48));
  const minFacePx = crowdMode ? 12 : 18;
  let plausibleDets = dets.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));

  let padOffX = 0;
  let padOffY = 0;
  let appliedRotation: QuarterTurnDegrees | 0 = 0;
  let ranPaddedRetry = false;
  let ranRot270Retry = false;
  let ranRot90Retry = false;

  if (plausibleDets.length === 0 && retryCloseup) {
    ranPaddedRetry = true;
    const p = padRgbaImage(img.rgba, img.width, img.height, 0.5);
    const rdRaw = await detectOnRgba(p.padded, p.width, p.height, inputSize, scoreThresh);
    if (rdRaw.length > rawDets.length) rawDets = rdRaw;
    const rd = rdRaw.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));
    if (rd.length > 0) {
      workRgba = p.padded;
      workW = p.width;
      workH = p.height;
      padOffX = p.offX;
      padOffY = p.offY;
      plausibleDets = rd;
    } else {
      ranRot270Retry = true;
      const r270 = rotateRgbaQuarterTurn(img.rgba, img.width, img.height, 270);
      const d270Raw = await detectOnRgba(r270.rgba, r270.width, r270.height, inputSize, scoreThresh);
      if (d270Raw.length > rawDets.length) rawDets = d270Raw;
      const d270 = d270Raw.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));
      const rot270Clear = d270.length > 0 && d270.every((d) => d.score >= 0.72);
      ranRot90Retry = !rot270Clear;
      const r90 = rot270Clear ? null : rotateRgbaQuarterTurn(img.rgba, img.width, img.height, 90);
      const d90Raw = r90 ? await detectOnRgba(r90.rgba, r90.width, r90.height, inputSize, scoreThresh) : [];
      if (d90Raw.length > rawDets.length) rawDets = d90Raw;
      const d90 = d90Raw.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));
      if (d270.length >= d90.length && d270.length > 0) {
        workRgba = r270.rgba;
        workW = r270.width;
        workH = r270.height;
        appliedRotation = 270;
        plausibleDets = d270;
      } else if (r90 && d90.length > 0) {
        workRgba = r90.rgba;
        workW = r90.width;
        workH = r90.height;
        appliedRotation = 90;
        plausibleDets = d90;
      }
    }
  }

  if (plausibleDets.length === 0 && !ranCrowdTilePass && Math.max(img.width, img.height) >= 700 && retryCloseup) {
    ranCrowdTilePass = true;
    const tiled = await detectCrowdTiled(img.rgba, img.width, img.height, inputSize, scoreThresh, dets);
    if (tiled.length > rawDets.length) rawDets = tiled;
    const tp = tiled.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore, minFacePx));
    if (tp.length > 0) {
      workRgba = img.rgba;
      workW = img.width;
      workH = img.height;
      padOffX = 0;
      padOffY = 0;
      appliedRotation = 0;
      plausibleDets = tp;
    }
  }
  const detectMs = performance.now() - tDet0;

  const tEmb0 = performance.now();
  const alignedAll = plausibleDets.map((det) => {
    const aligned = warpAlignedFace112(workRgba, workW, workH, det.landmarks5);
    const blurScore = computeLaplacianVariance(aligned, 112, 112);
    return { det, aligned, blurScore };
  });
  const kept = alignedAll;
  let tintRejectedCount = 0;
  const zeroFaceVerified =
    kept.length === 0 && ranPaddedRetry && ranRot270Retry && ranRot90Retry && (ranCrowdTilePass || Math.max(img.width, img.height) < 700);

  const faces: AnalyzedStageResult['faces'] = [];
  const recIn = recSession.inputNames[0];
  const recOut = recSession.outputNames[0];
  for (const e of kept) {
    let embedding: number[] = [];
    if (doEmbed) {
      const r1 = await recSession.run({ [recIn]: buildRecTensor(e.aligned) });
      const raw1 = r1[recOut].data as Float32Array;
      const rawNorm = computeVectorL2Norm(raw1);
      const minSidePx = Math.min(e.det.bbox[2] - e.det.bbox[0], e.det.bbox[3] - e.det.bbox[1]);
      if (
        !isPlausibleHumanFaceEmbedding({
          detScore: e.det.score,
          rawEmbNorm: rawNorm,
          faceSizePx: minSidePx,
          blurScore: e.blurScore,
        })
      ) {
        tintRejectedCount += 1;
        continue;
      }
      if (APP_DEFAULTS.useFlipTTA) {
        const flipped = new Uint8ClampedArray(e.aligned.length);
        for (let y = 0; y < 112; y++) {
          for (let x = 0; x < 112; x++) {
            const s = (y * 112 + (111 - x)) << 2;
            const d = (y * 112 + x) << 2;
            flipped[d] = e.aligned[s];
            flipped[d + 1] = e.aligned[s + 1];
            flipped[d + 2] = e.aligned[s + 2];
            flipped[d + 3] = 255;
          }
        }
        const r2 = await recSession.run({ [recIn]: buildRecTensor(flipped) });
        const raw2 = r2[recOut].data as Float32Array;
        const sum = new Float32Array(raw1.length);
        for (let k = 0; k < raw1.length; k++) sum[k] = raw1[k] + raw2[k];
        embedding = l2NormalizeFloat32(sum);
      } else {
        embedding = l2NormalizeFloat32(raw1);
      }
    }
    const mapped = appliedRotation ? remapRotatedDetectionToOriginal(e.det, img.width, img.height, appliedRotation) : e.det;
    const x1 = Math.max(0, Math.min(img.width, mapped.bbox[0] - padOffX));
    const y1 = Math.max(0, Math.min(img.height, mapped.bbox[1] - padOffY));
    const x2 = Math.max(0, Math.min(img.width, mapped.bbox[2] - padOffX));
    const y2 = Math.max(0, Math.min(img.height, mapped.bbox[3] - padOffY));
    faces.push({
      bbox: [x1, y1, x2, y2],
      landmarks5: mapped.landmarks5.map(([lx, ly]) => [
        Math.max(0, Math.min(img.width, lx - padOffX)),
        Math.max(0, Math.min(img.height, ly - padOffY)),
      ]),
      det_score: Number(e.det.score.toFixed(4)),
      blur_score: Number(e.blurScore.toFixed(1)),
      face_size_px: Number(Math.max(0, x2 - x1, y2 - y1).toFixed(1)),
      embedding,
    });
  }
  const embedMs = performance.now() - tEmb0;

  return { rawDets, plausibleDets, tintRejectedCount, faces, zeroFaceVerified, detectMs, embedMs };
}

// ---------------------------------------------------------------------------
// Metrics Helpers
// ---------------------------------------------------------------------------

function iouBox(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

function round4(n: number): number {
  return Number.isFinite(n) ? Number(n.toFixed(4)) : 0;
}

function computeVerificationMetrics(posScores: number[], negScores: number[], threshold: number) {
  let tp = 0;
  let fn = 0;
  let fp = 0;
  let tn = 0;
  for (const s of posScores) s >= threshold ? tp++ : fn++;
  for (const s of negScores) s >= threshold ? fp++ : tn++;
  const total = tp + fn + fp + tn;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const accuracy = total > 0 ? (tp + tn) / total : 0;
  return {
    threshold: round4(threshold),
    tp,
    fp,
    tn,
    fn,
    accuracy: round4(accuracy),
    precision: round4(precision),
    recall: round4(recall),
    f1: round4(f1),
    far: round4(fp / Math.max(1, fp + tn)),
    frr: round4(fn / Math.max(1, tp + fn)),
  };
}

function computeRocStats(posScores: number[], negScores: number[]) {
  const labeled = [
    ...posScores.map((s) => ({ s, y: 1 })),
    ...negScores.map((s) => ({ s, y: 0 })),
  ].sort((a, b) => b.s - a.s);
  const P = Math.max(1, posScores.length);
  const N = Math.max(1, negScores.length);
  let tp = 0;
  let fp = 0;
  let prevFpr = 0;
  let prevTpr = 0;
  let auc = 0;
  let eer = 1;
  let eerThresh = 0;
  let bestEerGap = Infinity;
  let tarAtFar1 = 0;
  let tarAtFar01 = 0;
  let threshAtFar1 = 0;

  for (const item of labeled) {
    if (item.y === 1) tp++;
    else fp++;
    const tpr = tp / P;
    const fpr = fp / N;
    const fnr = 1 - tpr;
    auc += (fpr - prevFpr) * (tpr + prevTpr) * 0.5;
    prevFpr = fpr;
    prevTpr = tpr;
    const gap = Math.abs(fpr - fnr);
    if (gap < bestEerGap) {
      bestEerGap = gap;
      eer = (fpr + fnr) * 0.5;
      eerThresh = item.s;
    }
    if (fpr <= 0.01 && tpr >= tarAtFar1) {
      tarAtFar1 = tpr;
      threshAtFar1 = item.s;
    }
    if (fpr <= 0.001 && tpr >= tarAtFar01) tarAtFar01 = tpr;
  }
  return {
    roc_auc: round4(auc),
    eer: round4(eer),
    eer_threshold: round4(eerThresh),
    tar_at_far_1pct: round4(tarAtFar1),
    thresh_at_far_1pct: round4(threshAtFar1),
    tar_at_far_01pct: round4(tarAtFar01),
  };
}

function computeClusteringMetrics(gtLabels: string[], predLabels: string[]) {
  const n = gtLabels.length;
  if (n < 2) return { ari: 0, nmi: 0, pairwise_precision: 0, pairwise_recall: 0, pairwise_f1: 0, false_merge_pairs: 0, false_split_pairs: 0 };

  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sameGt = gtLabels[i] === gtLabels[j];
      const samePred = predLabels[i] === predLabels[j];
      if (sameGt && samePred) tp++;
      else if (!sameGt && samePred) fp++;
      else if (sameGt && !samePred) fn++;
      else tn++;
    }
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // Adjusted Rand Index
  const pairsTotal = (n * (n - 1)) / 2;
  const sumComb = (m: Map<string, number>) => {
    let s = 0;
    for (const c of m.values()) s += (c * (c - 1)) / 2;
    return s;
  };
  const gtCounts = new Map<string, number>();
  const prCounts = new Map<string, number>();
  const joint = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    gtCounts.set(gtLabels[i], (gtCounts.get(gtLabels[i]) ?? 0) + 1);
    prCounts.set(predLabels[i], (prCounts.get(predLabels[i]) ?? 0) + 1);
    const k = `${gtLabels[i]}\0${predLabels[i]}`;
    joint.set(k, (joint.get(k) ?? 0) + 1);
  }
  const sumJoint = sumComb(joint);
  const sumGt = sumComb(gtCounts);
  const sumPr = sumComb(prCounts);
  const expected = (sumGt * sumPr) / Math.max(1, pairsTotal);
  const maxIdx = 0.5 * (sumGt + sumPr);
  const ari = maxIdx - expected > 1e-12 ? (sumJoint - expected) / (maxIdx - expected) : 0;

  // Normalized Mutual Information
  let mi = 0;
  for (const [k, nij] of joint.entries()) {
    const [g, p] = k.split('\0');
    const ng = gtCounts.get(g)!;
    const np = prCounts.get(p)!;
    mi += (nij / n) * Math.log((n * nij) / (ng * np));
  }
  const entropy = (m: Map<string, number>) => {
    let h = 0;
    for (const c of m.values()) {
      const p = c / n;
      if (p > 0) h -= p * Math.log(p);
    }
    return h;
  };
  const hg = entropy(gtCounts);
  const hp = entropy(prCounts);
  const nmi = hg + hp > 1e-12 ? (2 * mi) / (hg + hp) : 0;

  return {
    ari: round4(ari),
    nmi: round4(nmi),
    pairwise_precision: round4(precision),
    pairwise_recall: round4(recall),
    pairwise_f1: round4(f1),
    false_merge_pairs: fp,
    false_split_pairs: fn,
    same_pair_tp: tp,
    diff_pair_tn: tn,
  };
}

// ---------------------------------------------------------------------------
// Suite A: Wikimedia Open-License Negatives (statues, idols, parrots, lions, dogs, cats)
// ---------------------------------------------------------------------------

async function runWikimediaSuite() {
  console.log('\n=== Suite A: Wikimedia Commons Open-License Negatives ===');
  const root = path.join(DATA_ROOT, 'wikimedia_negatives');
  const cats = fs.readdirSync(root).filter((n) => fs.statSync(path.join(root, n)).isDirectory()).sort();
  const byCategory: Record<string, any> = {};
  let totalImgs = 0;
  let totalRawFp = 0;
  let totalPlausibleFp = 0;
  let totalFinalFp = 0;
  let totalTintFiltered = 0;

  for (const cat of cats) {
    const dir = path.join(root, cat);
    const files = fs.readdirSync(dir).filter((f) => /\.(jpe?g|png|webp)$/i.test(f)).sort();
    let imgs = 0;
    let rawFpImgs = 0;
    let plausibleFpImgs = 0;
    let finalFpImgs = 0;
    let tintRejectedFaces = 0;
    const sampleFpFiles: Array<{ file: string; score: number; bbox: number[] }> = [];

    for (const f of files) {
      const full = path.join(dir, f);
      const dec = decodeImageRgba(full, APP_DEFAULTS.decodeMaxSide);
      if (!dec) continue;
      imgs++;
      const res = await analyzeImageMirrored(dec, { embed: false });
      if (res.rawDets.length > 0) rawFpImgs++;
      if (res.plausibleDets.length > 0) plausibleFpImgs++;
      if (res.faces.length > 0) {
        finalFpImgs++;
        sampleFpFiles.push({
          file: f,
          score: res.faces[0].det_score,
          bbox: res.faces[0].bbox.map((v) => Math.round(v)),
        });
      }
      tintRejectedFaces += res.tintRejectedCount;
    }

    byCategory[cat] = {
      images: imgs,
      raw_scrfd_fp_images: rawFpImgs,
      raw_scrfd_fp_rate: round4(rawFpImgs / Math.max(1, imgs)),
      post_plausibility_fp_images: plausibleFpImgs,
      post_plausibility_fp_rate: round4(plausibleFpImgs / Math.max(1, imgs)),
      tint_rejected_faces: tintRejectedFaces,
      final_fp_images: finalFpImgs,
      final_fp_rate: round4(finalFpImgs / Math.max(1, imgs)),
      false_positive_samples: sampleFpFiles,
    };
    totalImgs += imgs;
    totalRawFp += rawFpImgs;
    totalPlausibleFp += plausibleFpImgs;
    totalFinalFp += finalFpImgs;
    totalTintFiltered += tintRejectedFaces;
    console.log(
      `  ${cat.padEnd(10)} n=${String(imgs).padStart(2)} | raw=${rawFpImgs} (${((rawFpImgs / Math.max(1, imgs)) * 100).toFixed(1)}%) | plausible=${plausibleFpImgs} | tint_drop=${tintRejectedFaces} | final_FP=${finalFpImgs} (${((finalFpImgs / Math.max(1, imgs)) * 100).toFixed(1)}%)`
    );
  }

  return {
    dataset: 'Wikimedia Commons Open-License Negatives (CC0/PD/CC-BY/CC-BY-SA)',
    commercial_validation_permitted: true,
    total_images: totalImgs,
    raw_scrfd_fp_rate: round4(totalRawFp / Math.max(1, totalImgs)),
    post_plausibility_fp_rate: round4(totalPlausibleFp / Math.max(1, totalImgs)),
    tint_rejected_faces: totalTintFiltered,
    final_fp_images: totalFinalFp,
    final_fp_rate: round4(totalFinalFp / Math.max(1, totalImgs)),
    by_category: byCategory,
  };
}

// ---------------------------------------------------------------------------
// Suite B: FairFace Validation (CC BY 4.0) — detection recall & tint false-reject rate
// ---------------------------------------------------------------------------

async function runFairFaceSuite(maxPerRace = 60) {
  console.log(`\n=== Suite B: FairFace Validation (CC BY 4.0, stratified ${maxPerRace}/race) ===`);
  const ffRoot = path.join(DATA_ROOT, 'fairface');
  const csvPath = path.join(ffRoot, 'fairface_labeled_val.csv');
  const lines = fs.readFileSync(csvPath, 'utf8').trim().split('\n').slice(1);

  interface Row {
    file: string;
    age: string;
    gender: string;
    race: string;
  }
  const byRace = new Map<string, Row[]>();
  for (const line of lines) {
    const parts = line.split(',');
    if (parts.length < 4) continue;
    const row: Row = { file: parts[0], age: parts[1], gender: parts[2], race: parts[3] };
    const list = byRace.get(row.race) ?? [];
    list.push(row);
    byRace.set(row.race, list);
  }

  // Deterministic evenly spaced sample per race group
  const sample: Row[] = [];
  for (const [, rows] of Array.from(byRace.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
    const step = Math.max(1, Math.floor(rows.length / maxPerRace));
    for (let i = 0; i < rows.length && sample.filter((s) => s.race === rows[0].race).length < maxPerRace; i += step) {
      sample.push(rows[i]);
    }
  }

  const agg = (key: keyof Row) => new Map<string, { n: number; rawDet: number; plausible: number; tintDrop: number; finalDet: number }>();
  const raceStats = agg('race');
  const ageStats = agg('age');
  const genderStats = agg('gender');

  const bump = (m: Map<string, any>, k: string, raw: boolean, pl: boolean, td: boolean, fn: boolean) => {
    const s = m.get(k) ?? { n: 0, rawDet: 0, plausible: 0, tintDrop: 0, finalDet: 0 };
    s.n++;
    if (raw) s.rawDet++;
    if (pl) s.plausible++;
    if (td) s.tintDrop++;
    if (fn) s.finalDet++;
    m.set(k, s);
  };

  let total = 0;
  let totalRaw = 0;
  let totalPl = 0;
  let totalTint = 0;
  let totalFinal = 0;
  const t0 = performance.now();

  for (const row of sample) {
    const baseName = path.basename(row.file);
    const full = path.join(ffRoot, 'extracted', 'fairface_val_images', baseName);
    const dec = decodeImageRgba(full, APP_DEFAULTS.decodeMaxSide);
    if (!dec) continue;
    const res = await analyzeImageMirrored(dec, { embed: false });
    const rawOk = res.rawDets.length > 0;
    const plOk = res.plausibleDets.length > 0;
    const fnOk = res.faces.length > 0;
    const tdBad = plOk && !fnOk;
    total++;
    if (rawOk) totalRaw++;
    if (plOk) totalPl++;
    if (tdBad) totalTint++;
    if (fnOk) totalFinal++;
    bump(raceStats, row.race, rawOk, plOk, tdBad, fnOk);
    bump(ageStats, row.age, rawOk, plOk, tdBad, fnOk);
    bump(genderStats, row.gender, rawOk, plOk, tdBad, fnOk);
  }
  const elapsedMs = Math.round(performance.now() - t0);

  const fmtMap = (m: Map<string, any>) => {
    const out: Record<string, any> = {};
    for (const [k, s] of Array.from(m.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
      out[k] = {
        images: s.n,
        raw_detect_rate: round4(s.rawDet / Math.max(1, s.n)),
        plausible_rate: round4(s.plausible / Math.max(1, s.n)),
        tint_false_reject_count: s.tintDrop,
        tint_false_reject_rate: round4(s.tintDrop / Math.max(1, s.plausible)),
        final_detect_rate: round4(s.finalDet / Math.max(1, s.n)),
      };
    }
    return out;
  };

  console.log(
    `  Total n=${total} | raw=${((totalRaw / Math.max(1, total)) * 100).toFixed(2)}% | plausible=${((totalPl / Math.max(1, total)) * 100).toFixed(2)}% | tint_reject=${totalTint} | final=${((totalFinal / Math.max(1, total)) * 100).toFixed(2)}% | ${elapsedMs}ms (${(total / (elapsedMs / 1000)).toFixed(1)} img/s)`
  );
  for (const [race, s] of Object.entries(fmtMap(raceStats))) {
    console.log(`    race=${race.padEnd(18)} n=${String(s.images).padStart(2)} | final=${(s.final_detect_rate * 100).toFixed(1)}% | tint_reject=${s.tint_false_reject_count}`);
  }

  return {
    dataset: 'FairFace Validation (padding=0.25, CC BY 4.0)',
    commercial_validation_permitted: true,
    note: 'Demographic attributes ONLY — NOT used as identity labels.',
    total_images: total,
    elapsed_ms: elapsedMs,
    images_per_sec: round4(total / Math.max(0.001, elapsedMs / 1000)),
    raw_detect_rate: round4(totalRaw / Math.max(1, total)),
    plausible_rate: round4(totalPl / Math.max(1, total)),
    tint_false_reject_count: totalTint,
    final_detect_rate: round4(totalFinal / Math.max(1, total)),
    by_race: fmtMap(raceStats),
    by_age: fmtMap(ageStats),
    by_gender: fmtMap(genderStats),
  };
}

// ---------------------------------------------------------------------------
// Suite C: LFW Verification (pairsDevTrain -> held-out pairs.txt) & Clustering
// ---------------------------------------------------------------------------

interface LfwPair {
  a: string;
  b: string;
  same: boolean;
}

function lfwPath(root: string, name: string, idx: string): string {
  const padded = String(parseInt(idx, 10)).padStart(4, '0');
  return path.join(root, name, `${name}_${padded}.jpg`);
}

function parseLfwPairs(filePath: string, lfwImgRoot: string): LfwPair[] {
  const lines = fs.readFileSync(filePath, 'utf8').trim().split('\n').slice(1);
  const out: LfwPair[] = [];
  for (const raw of lines) {
    const parts = raw.trim().split(/\s+/);
    if (parts.length === 3) {
      out.push({ a: lfwPath(lfwImgRoot, parts[0], parts[1]), b: lfwPath(lfwImgRoot, parts[0], parts[2]), same: true });
    } else if (parts.length === 4) {
      out.push({ a: lfwPath(lfwImgRoot, parts[0], parts[1]), b: lfwPath(lfwImgRoot, parts[2], parts[3]), same: false });
    }
  }
  return out;
}

function selectPrimaryFace(res: AnalyzedStageResult, imgW: number, imgH: number) {
  if (res.faces.length === 0) return null;
  if (res.faces.length === 1) return res.faces[0];
  // LFW centers the target subject; select closest-to-center face weighted by size.
  const cx = imgW * 0.5;
  const cy = imgH * 0.5;
  return [...res.faces].sort((a, b) => {
    const da = Math.hypot((a.bbox[0] + a.bbox[2]) * 0.5 - cx, (a.bbox[1] + a.bbox[3]) * 0.5 - cy) - a.face_size_px * 0.4;
    const db = Math.hypot((b.bbox[0] + b.bbox[2]) * 0.5 - cx, (b.bbox[1] + b.bbox[3]) * 0.5 - cy) - b.face_size_px * 0.4;
    return da - db;
  })[0];
}

function stratifiedPairSample(pairs: LfwPair[], maxPerClass: number): LfwPair[] {
  const pos = pairs.filter((p) => p.same);
  const neg = pairs.filter((p) => !p.same);
  const take = (arr: LfwPair[], k: number) => {
    if (arr.length <= k) return arr;
    const step = arr.length / k;
    return Array.from({ length: k }, (_, i) => arr[Math.floor(i * step)]);
  };
  return [...take(pos, maxPerClass), ...take(neg, maxPerClass)];
}

async function runLfwSuite(trainMaxPerClass = 200, evalMaxPerClass = 300, clusterIdentities = 30) {
  console.log('\n=== Suite C: LFW Verification (pairsDevTrain -> held-out pairs.txt) & Clustering ===');
  const lfwRoot = path.join(DATA_ROOT, 'lfw');
  const imgRoot = fs.existsSync(path.join(lfwRoot, 'extracted', 'lfw'))
    ? path.join(lfwRoot, 'extracted', 'lfw')
    : path.join(lfwRoot, 'extracted');

  const trainPairsAll = parseLfwPairs(path.join(lfwRoot, 'pairsDevTrain.txt'), imgRoot);
  const evalPairsAll = parseLfwPairs(path.join(lfwRoot, 'pairs.txt'), imgRoot);
  const trainPairs = stratifiedPairSample(trainPairsAll, trainMaxPerClass);
  const evalPairs = stratifiedPairSample(evalPairsAll, evalMaxPerClass);

  const embCache = new Map<string, { face: AnalyzedStageResult['faces'][0] | null; w: number; h: number }>();
  const getEmb = async (p: string) => {
    if (embCache.has(p)) return embCache.get(p)!;
    const dec = decodeImageRgba(p, APP_DEFAULTS.decodeMaxSide);
    if (!dec) {
      embCache.set(p, { face: null, w: 0, h: 0 });
      return embCache.get(p)!;
    }
    const res = await analyzeImageMirrored(dec, { embed: true });
    const entry = { face: selectPrimaryFace(res, dec.width, dec.height), w: dec.width, h: dec.height };
    embCache.set(p, entry);
    return entry;
  };

  const tVer0 = performance.now();
  const scorePairs = async (pairs: LfwPair[]) => {
    const pos: number[] = [];
    const neg: number[] = [];
    let missedPairs = 0;
    for (const pair of pairs) {
      const ea = await getEmb(pair.a);
      const eb = await getEmb(pair.b);
      if (!ea.face || !eb.face) {
        missedPairs++;
        continue;
      }
      const s = cosineSimilarity(ea.face.embedding, eb.face.embedding);
      if (pair.same) pos.push(s);
      else neg.push(s);
    }
    return { pos, neg, missedPairs };
  };

  const trainScored = await scorePairs(trainPairs);
  // Tune threshold STRICTLY on pairsDevTrain.txt (maximize F1; on ties pick midpoint of the optimal plateau)
  let bestF1 = -1;
  let tiedBest: number[] = [];
  for (let t = 0.15; t <= 0.65; t += 0.01) {
    const m = computeVerificationMetrics(trainScored.pos, trainScored.neg, t);
    if (m.f1 > bestF1 + 1e-9) {
      bestF1 = m.f1;
      tiedBest = [t];
    } else if (Math.abs(m.f1 - bestF1) <= 1e-9) {
      tiedBest.push(t);
    }
  }
  const bestT = tiedBest.length > 0 ? tiedBest[Math.floor(tiedBest.length / 2)] : 0.34;
  const trainAtDefault = computeVerificationMetrics(trainScored.pos, trainScored.neg, APP_DEFAULTS.matchThreshold);
  const trainAtTuned = computeVerificationMetrics(trainScored.pos, trainScored.neg, bestT);

  // Evaluate on strictly held-out pairs.txt
  const evalScored = await scorePairs(evalPairs);
  const evalAtDefault = computeVerificationMetrics(evalScored.pos, evalScored.neg, APP_DEFAULTS.matchThreshold);
  const evalAtTuned = computeVerificationMetrics(evalScored.pos, evalScored.neg, bestT);
  const evalRoc = computeRocStats(evalScored.pos, evalScored.neg);
  const verMs = Math.round(performance.now() - tVer0);

  console.log(
    `  Train (${trainScored.pos.length}+/${trainScored.neg.length}-, miss=${trainScored.missedPairs}): default(0.34) F1=${trainAtDefault.f1} acc=${trainAtDefault.accuracy} | tuned(${bestT.toFixed(2)}) F1=${trainAtTuned.f1} acc=${trainAtTuned.accuracy} [plateau ${tiedBest[0]?.toFixed(2)}-${tiedBest[tiedBest.length - 1]?.toFixed(2)}]`
  );
  console.log(
    `  Held-out Eval (${evalScored.pos.length}+/${evalScored.neg.length}-, miss=${evalScored.missedPairs}): default(0.34) acc=${evalAtDefault.accuracy} P=${evalAtDefault.precision} R=${evalAtDefault.recall} F1=${evalAtDefault.f1} | tuned(${bestT.toFixed(2)}) acc=${evalAtTuned.accuracy} P=${evalAtTuned.precision} R=${evalAtTuned.recall} F1=${evalAtTuned.f1} | AUC=${evalRoc.roc_auc} EER=${evalRoc.eer}`
  );

  // Multi-image identity clustering benchmark (top N identities by image count, capped at 8 imgs/person for balanced cluster test)
  const idDirs = fs
    .readdirSync(imgRoot)
    .filter((d) => fs.statSync(path.join(imgRoot, d)).isDirectory())
    .map((d) => ({
      id: d,
      files: fs
        .readdirSync(path.join(imgRoot, d))
        .filter((f) => /\.jpe?g$/i.test(f))
        .sort()
        .map((f) => path.join(imgRoot, d, f)),
    }))
    .filter((x) => x.files.length >= 5)
    .sort((a, b) => b.files.length - a.files.length)
    .slice(0, clusterIdentities);

  const observations: EngineFaceObservation[] = [];
  const gtByFaceId = new Map<string, string>();
  let totalClusterImgs = 0;
  let noFaceImgs = 0;
  const tCl0 = performance.now();

  for (const person of idDirs) {
    const imgs = person.files.slice(0, 8);
    for (const full of imgs) {
      totalClusterImgs++;
      const entry = await getEmb(full);
      if (!entry.face) {
        noFaceImgs++;
        continue;
      }
      const fid = `f_${observations.length}`;
      observations.push({
        face_id: fid,
        photo_path: full,
        bbox: entry.face.bbox,
        landmarks_5: entry.face.landmarks5,
        det_score: entry.face.det_score,
        blur_score: entry.face.blur_score,
        face_size_px: entry.face.face_size_px,
        embedding: entry.face.embedding,
      });
      gtByFaceId.set(fid, person.id);
    }
  }

  const runPipeline = (thresh: number) => {
    const raw = clusterByAverageLink(observations, thresh, APP_DEFAULTS.minDetScore, APP_DEFAULTS.minBlurScore, APP_DEFAULTS.minFaceSizePx);
    const mergedRes = autoMergeConfidentSplits(raw.clusters, observations, Math.max(0.45, thresh + 0.08));
    const sepRes = separateOthersFromClusters(mergedRes.clusters, observations);
    const peopleClusters = sepRes.clusters;
    const othersIds = sepRes.others.map((o) => o.face_id);
    const reviewIds = raw.review.map((r) => (typeof r === 'string' ? r : r.face_id));
    // Build predictions for all detected faces
    const predMap = new Map<string, string>();
    let samePhotoViolations = 0;
    for (const c of peopleClusters) {
      if (hasSamePhotoViolation([c], observations)) samePhotoViolations++;
      for (const fid of c.face_ids) predMap.set(fid, c.cluster_id);
    }
    for (const fid of othersIds) predMap.set(fid, `__others_${fid}`);
    for (const fid of reviewIds) predMap.set(fid, `__review_${fid}`);
    const gtArr: string[] = [];
    const predArr: string[] = [];
    for (const obs of observations) {
      gtArr.push(gtByFaceId.get(obs.face_id)!);
      predArr.push(predMap.get(obs.face_id) ?? `__unassigned_${obs.face_id}`);
    }
    const assignedIds = peopleClusters.flatMap((c) => c.face_ids);
    const gtAssigned = assignedIds.map((fid) => gtByFaceId.get(fid)!);
    const predAssigned = assignedIds.map((fid) => predMap.get(fid)!);
    return {
      threshold: round4(thresh),
      people_clusters: peopleClusters.length,
      merged_splits: mergedRes.mergedCount,
      review_faces: reviewIds.length,
      review_pct: round4(reviewIds.length / Math.max(1, observations.length)),
      others_faces: othersIds.length,
      others_pct: round4(othersIds.length / Math.max(1, observations.length)),
      same_photo_violations: samePhotoViolations,
      all_detected_metrics: computeClusteringMetrics(gtArr, predArr),
      assigned_people_metrics: computeClusteringMetrics(gtAssigned, predAssigned),
    };
  };

  const clusterAtDefault = runPipeline(APP_DEFAULTS.matchThreshold);
  const clusterAtTuned = runPipeline(bestT);
  const clMs = Math.round(performance.now() - tCl0);

  console.log(
    `  Clustering (${idDirs.length} identities, ${totalClusterImgs} imgs, noFace=${noFaceImgs}, ${clMs}ms):`
  );
  console.log(
    `    default(0.34): clusters=${clusterAtDefault.people_clusters} review=${clusterAtDefault.review_faces} others=${clusterAtDefault.others_faces} | ARI=${clusterAtDefault.all_detected_metrics.ari} NMI=${clusterAtDefault.all_detected_metrics.nmi} P=${clusterAtDefault.all_detected_metrics.pairwise_precision} R=${clusterAtDefault.all_detected_metrics.pairwise_recall} F1=${clusterAtDefault.all_detected_metrics.pairwise_f1}`
  );
  console.log(
    `    tuned(${bestT.toFixed(2)}):   clusters=${clusterAtTuned.people_clusters} review=${clusterAtTuned.review_faces} others=${clusterAtTuned.others_faces} | ARI=${clusterAtTuned.all_detected_metrics.ari} NMI=${clusterAtTuned.all_detected_metrics.nmi} P=${clusterAtTuned.all_detected_metrics.pairwise_precision} R=${clusterAtTuned.all_detected_metrics.pairwise_recall} F1=${clusterAtTuned.all_detected_metrics.pairwise_f1}`
  );

  return {
    dataset: 'LFW (Academic/Research-Use Only — NOT commercial validation)',
    commercial_validation_permitted: false,
    verification: {
      train_split: 'pairsDevTrain.txt',
      eval_split: 'pairs.txt (held-out)',
      train_pairs_sampled: trainPairs.length,
      train_pairs_scored: trainScored.pos.length + trainScored.neg.length,
      train_missed_pairs: trainScored.missedPairs,
      eval_pairs_sampled: evalPairs.length,
      eval_pairs_scored: evalScored.pos.length + evalScored.neg.length,
      eval_missed_pairs: evalScored.missedPairs,
      tuned_threshold_from_train_only: round4(bestT),
      train_at_default_0_34: trainAtDefault,
      train_at_tuned: trainAtTuned,
      eval_at_default_0_34: evalAtDefault,
      eval_at_tuned: evalAtTuned,
      eval_roc: evalRoc,
      elapsed_ms: verMs,
    },
    clustering: {
      identities: idDirs.length,
      total_images: totalClusterImgs,
      detected_faces: observations.length,
      no_face_images: noFaceImgs,
      elapsed_ms: clMs,
      at_default_0_34: clusterAtDefault,
      at_tuned_threshold: clusterAtTuned,
    },
  };
}

// ---------------------------------------------------------------------------
// Suite D: WIDER FACE val (CC BY-NC-ND 4.0) — detection boxes by size/pose/blur/occ/illum/crowd
// ---------------------------------------------------------------------------

interface WiderGtBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  size: number;
  blur: number;
  illum: number;
  invalid: number;
  occlusion: number;
  pose: number;
}

interface WiderEntry {
  relPath: string;
  boxes: WiderGtBox[];
}

function parseWiderGt(gtPath: string): WiderEntry[] {
  const lines = fs.readFileSync(gtPath, 'utf8').split(/\r?\n/);
  const entries: WiderEntry[] = [];
  let i = 0;
  while (i < lines.length) {
    const rel = lines[i]?.trim();
    if (!rel) {
      i++;
      continue;
    }
    const count = parseInt(lines[i + 1]?.trim() || '0', 10);
    i += 2;
    const boxes: WiderGtBox[] = [];
    for (let k = 0; k < Math.max(1, count) && i < lines.length; k++, i++) {
      if (count === 0) continue;
      const parts = lines[i].trim().split(/\s+/).map(Number);
      if (parts.length < 10) continue;
      const [x, y, w, h, blur, _expr, illum, invalid, occ, pose] = parts;
      if (w <= 0 || h <= 0) continue;
      boxes.push({
        x1: x,
        y1: y,
        x2: x + w,
        y2: y + h,
        size: Math.max(w, h),
        blur,
        illum,
        invalid,
        occlusion: occ,
        pose,
      });
    }
    entries.push({ relPath: rel, boxes });
  }
  return entries;
}

async function runWiderSuite(sampleCount = 150) {
  console.log(`\n=== Suite D: WIDER FACE val (CC BY-NC-ND 4.0, stratified ${sampleCount} images) ===`);
  const wfRoot = path.join(DATA_ROOT, 'wider_face');
  const gtPath = path.join(wfRoot, 'annotations', 'wider_face_split', 'wider_face_val_bbx_gt.txt');
  const imgRoot = fs.existsSync(path.join(wfRoot, 'val_images', 'WIDER_val', 'images'))
    ? path.join(wfRoot, 'val_images', 'WIDER_val', 'images')
    : path.join(wfRoot, 'val_images');

  const allEntries = parseWiderGt(gtPath).filter((e) => e.boxes.some((b) => b.invalid === 0));
  // Stratified by crowd density: solo (1), small group (2-4), group (5-15), crowd (16+)
  const buckets = {
    solo: allEntries.filter((e) => e.boxes.length === 1),
    small: allEntries.filter((e) => e.boxes.length >= 2 && e.boxes.length <= 4),
    group: allEntries.filter((e) => e.boxes.length >= 5 && e.boxes.length <= 15),
    crowd: allEntries.filter((e) => e.boxes.length >= 16),
  };
  const perBucket = Math.floor(sampleCount / 4);
  const picked: WiderEntry[] = [];
  for (const list of Object.values(buckets)) {
    const step = Math.max(1, Math.floor(list.length / perBucket));
    for (let i = 0; i < list.length && picked.length < sampleCount; i += step) {
      if (picked.filter((p) => list.includes(p)).length >= perBucket) break;
      picked.push(list[i]);
    }
  }

  let totalGt = 0;
  let totalMatched = 0;
  let totalPred = 0;
  let totalFp = 0;
  const bySize: Record<string, { gt: number; hit: number }> = {
    tiny_lt20: { gt: 0, hit: 0 },
    small_20_49: { gt: 0, hit: 0 },
    medium_50_119: { gt: 0, hit: 0 },
    large_ge120: { gt: 0, hit: 0 },
  };
  const byBlur: Record<string, { gt: number; hit: number }> = { clear_0: { gt: 0, hit: 0 }, normal_1: { gt: 0, hit: 0 }, heavy_2: { gt: 0, hit: 0 } };
  const byPose: Record<string, { gt: number; hit: number }> = { typical_0: { gt: 0, hit: 0 }, atypical_1: { gt: 0, hit: 0 } };
  const byIllum: Record<string, { gt: number; hit: number }> = { normal_0: { gt: 0, hit: 0 }, extreme_1: { gt: 0, hit: 0 } };
  const byOcc: Record<string, { gt: number; hit: number }> = { none_0: { gt: 0, hit: 0 }, partial_1: { gt: 0, hit: 0 }, heavy_2: { gt: 0, hit: 0 } };
  const byCrowd: Record<string, { imgs: number; gt: number; hit: number; pred: number; fp: number }> = {
    solo_1: { imgs: 0, gt: 0, hit: 0, pred: 0, fp: 0 },
    small_2_4: { imgs: 0, gt: 0, hit: 0, pred: 0, fp: 0 },
    group_5_15: { imgs: 0, gt: 0, hit: 0, pred: 0, fp: 0 },
    crowd_16p: { imgs: 0, gt: 0, hit: 0, pred: 0, fp: 0 },
  };
  const crowdModeComparison = { images_tested: 0, gt: 0, hit_default: 0, hit_crowd_on: 0, fp_default: 0, fp_crowd_on: 0 };

  let processed = 0;
  const t0 = performance.now();

  for (const entry of picked) {
    const full = path.join(imgRoot, entry.relPath);
    const dec = decodeImageRgba(full, APP_DEFAULTS.decodeMaxSide);
    if (!dec) continue;
    processed++;
    const sx = dec.width / Math.max(1, dec.origWidth);
    const sy = dec.height / Math.max(1, dec.origHeight);
    const validGt = entry.boxes.filter((b) => b.invalid === 0);
    const res = await analyzeImageMirrored(dec, { embed: false, crowdMode: false });
    const preds = res.faces.map((f) => f.bbox);
    const matchedGt = new Set<number>();
    let imgFp = 0;

    for (const pb of preds) {
      let bestIou = 0;
      let bestIdx = -1;
      for (let gi = 0; gi < validGt.length; gi++) {
        if (matchedGt.has(gi)) continue;
        const gb = validGt[gi];
        const scaled: [number, number, number, number] = [gb.x1 * sx, gb.y1 * sy, gb.x2 * sx, gb.y2 * sy];
        const v = iouBox(pb, scaled);
        if (v > bestIou) {
          bestIou = v;
          bestIdx = gi;
        }
      }
      if (bestIdx >= 0 && bestIou >= 0.5) matchedGt.add(bestIdx);
      else imgFp++;
    }

    totalGt += validGt.length;
    totalMatched += matchedGt.size;
    totalPred += preds.length;
    totalFp += imgFp;

    const cKey =
      entry.boxes.length === 1 ? 'solo_1' : entry.boxes.length <= 4 ? 'small_2_4' : entry.boxes.length <= 15 ? 'group_5_15' : 'crowd_16p';
    byCrowd[cKey].imgs++;
    byCrowd[cKey].gt += validGt.length;
    byCrowd[cKey].hit += matchedGt.size;
    byCrowd[cKey].pred += preds.length;
    byCrowd[cKey].fp += imgFp;

    for (let gi = 0; gi < validGt.length; gi++) {
      const gb = validGt[gi];
      const hit = matchedGt.has(gi) ? 1 : 0;
      const szKey = gb.size < 20 ? 'tiny_lt20' : gb.size < 50 ? 'small_20_49' : gb.size < 120 ? 'medium_50_119' : 'large_ge120';
      bySize[szKey].gt++;
      bySize[szKey].hit += hit;
      const bKey = gb.blur === 0 ? 'clear_0' : gb.blur === 1 ? 'normal_1' : 'heavy_2';
      byBlur[bKey].gt++;
      byBlur[bKey].hit += hit;
      const pKey = gb.pose === 0 ? 'typical_0' : 'atypical_1';
      byPose[pKey].gt++;
      byPose[pKey].hit += hit;
      const iKey = gb.illum === 0 ? 'normal_0' : 'extreme_1';
      byIllum[iKey].gt++;
      byIllum[iKey].hit += hit;
      const oKey = gb.occlusion === 0 ? 'none_0' : gb.occlusion === 1 ? 'partial_1' : 'heavy_2';
      byOcc[oKey].gt++;
      byOcc[oKey].hit += hit;
    }

    // Compare crowd mode ON on up to 6 crowd photos (each runs multi-tile SCRFD)
    if (cKey === 'crowd_16p' && crowdModeComparison.images_tested < 6) {
      const cRes = await analyzeImageMirrored(dec, { embed: false, crowdMode: true });
      const cPreds = cRes.faces.map((f) => f.bbox);
      const cMatched = new Set<number>();
      let cFp = 0;
      for (const pb of cPreds) {
        let bestIou = 0;
        let bestIdx = -1;
        for (let gi = 0; gi < validGt.length; gi++) {
          if (cMatched.has(gi)) continue;
          const gb = validGt[gi];
          const v = iouBox(pb, [gb.x1 * sx, gb.y1 * sy, gb.x2 * sx, gb.y2 * sy]);
          if (v > bestIou) {
            bestIou = v;
            bestIdx = gi;
          }
        }
        if (bestIdx >= 0 && bestIou >= 0.5) cMatched.add(bestIdx);
        else cFp++;
      }
      crowdModeComparison.images_tested++;
      crowdModeComparison.gt += validGt.length;
      crowdModeComparison.hit_default += matchedGt.size;
      crowdModeComparison.hit_crowd_on += cMatched.size;
      crowdModeComparison.fp_default += imgFp;
      crowdModeComparison.fp_crowd_on += cFp;
    }
  }
  const elapsedMs = Math.round(performance.now() - t0);

  const fmtRecall = (m: Record<string, { gt: number; hit: number }>) => {
    const o: Record<string, any> = {};
    for (const [k, v] of Object.entries(m)) {
      o[k] = { gt: v.gt, matched: v.hit, recall: round4(v.hit / Math.max(1, v.gt)), missed_rate: round4(1 - v.hit / Math.max(1, v.gt)) };
    }
    return o;
  };
  const precision = totalMatched / Math.max(1, totalPred);
  const recall = totalMatched / Math.max(1, totalGt);
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  console.log(
    `  Images=${processed} | GT=${totalGt} matched=${totalMatched} pred=${totalPred} FP=${totalFp} | P=${(precision * 100).toFixed(1)}% R=${(recall * 100).toFixed(1)}% F1=${(f1 * 100).toFixed(1)}% | ${elapsedMs}ms`
  );
  console.log('  By size:', Object.entries(fmtRecall(bySize)).map(([k, v]) => `${k}=${(v.recall * 100).toFixed(1)}%`).join(' '));
  console.log(
    `  Crowd mode A/B (${crowdModeComparison.images_tested} crowd imgs, ${crowdModeComparison.gt} GT faces): default=${crowdModeComparison.hit_default} vs crowd_ON=${crowdModeComparison.hit_crowd_on} (FP ${crowdModeComparison.fp_default} vs ${crowdModeComparison.fp_crowd_on})`
  );

  return {
    dataset: 'WIDER FACE Validation (CC BY-NC-ND 4.0 — strictly non-commercial)',
    commercial_validation_permitted: false,
    images_evaluated: processed,
    iou_threshold: 0.5,
    elapsed_ms: elapsedMs,
    gt_valid_faces: totalGt,
    matched_faces: totalMatched,
    predicted_faces: totalPred,
    false_positives: totalFp,
    precision: round4(precision),
    recall: round4(recall),
    f1: round4(f1),
    missed_face_rate: round4(1 - recall),
    by_size_orig_px: fmtRecall(bySize),
    by_blur: fmtRecall(byBlur),
    by_pose: fmtRecall(byPose),
    by_illumination: fmtRecall(byIllum),
    by_occlusion: fmtRecall(byOcc),
    by_crowd_density: Object.fromEntries(
      Object.entries(byCrowd).map(([k, v]) => [
        k,
        {
          images: v.imgs,
          gt: v.gt,
          matched: v.hit,
          pred: v.pred,
          fp: v.fp,
          precision: round4(v.hit / Math.max(1, v.pred)),
          recall: round4(v.hit / Math.max(1, v.gt)),
        },
      ])
    ),
    crowd_mode_comparison: crowdModeComparison,
  };
}

// ---------------------------------------------------------------------------
// Suite E: Performance Scaling (50 / 200 / 500 images) + Cache Consistency
// ---------------------------------------------------------------------------

async function runPerfSuite() {
  console.log('\n=== Suite E: Performance Scaling (50 / 200 / 500) & Validation Check ===');
  const ffDir = path.join(DATA_ROOT, 'fairface', 'extracted', 'fairface_val_images');
  const allFiles = fs
    .readdirSync(ffDir)
    .filter((f) => /\.jpe?g$/i.test(f))
    .sort()
    .slice(0, 500)
    .map((f) => path.join(ffDir, f));

  const stages: Array<any> = [];
  const observationsAll: EngineFaceObservation[] = [];
  let detSum = 0;
  let embSum = 0;
  let decSum = 0;
  let peakRssMb = 0;
  const tStart = performance.now();

  for (let i = 0; i < allFiles.length; i++) {
    const td0 = performance.now();
    const dec = decodeImageRgba(allFiles[i], APP_DEFAULTS.decodeMaxSide);
    decSum += performance.now() - td0;
    if (!dec) continue;
    const res = await analyzeImageMirrored(dec, { embed: true });
    detSum += res.detectMs;
    embSum += res.embedMs;
    if (!isValidFaceCacheEntry(res.faces)) {
      throw new Error(`Invalid cache entry produced for ${allFiles[i]}`);
    }
    for (const f of res.faces) {
      observationsAll.push({
        face_id: `p_${observationsAll.length}`,
        photo_path: allFiles[i],
        bbox: f.bbox,
        landmarks_5: f.landmarks5,
        det_score: f.det_score,
        blur_score: f.blur_score,
        face_size_px: f.face_size_px,
        embedding: f.embedding,
      });
    }
    const rss = process.memoryUsage().rss / (1024 * 1024);
    if (rss > peakRssMb) peakRssMb = rss;

    const count = i + 1;
    if (count === 50 || count === 200 || count === 500) {
      const tc0 = performance.now();
      const cl = clusterByAverageLink(observationsAll, APP_DEFAULTS.matchThreshold, APP_DEFAULTS.minDetScore, APP_DEFAULTS.minBlurScore, APP_DEFAULTS.minFaceSizePx);
      const clusterMs = performance.now() - tc0;
      const totalMs = performance.now() - tStart;
      const row = {
        images: count,
        faces_embedded: observationsAll.length,
        clusters: cl.clusters.length,
        decode_ms: Math.round(decSum),
        detect_ms: Math.round(detSum),
        embed_ms: Math.round(embSum),
        cluster_ms: Math.round(clusterMs),
        total_ms: Math.round(totalMs),
        images_per_sec: round4(count / Math.max(0.001, totalMs / 1000)),
        peak_rss_mb: round4(peakRssMb),
      };
      stages.push(row);
      console.log(
        `  n=${String(count).padStart(3)} | faces=${row.faces_embedded} | ${row.images_per_sec} img/s | det=${row.detect_ms}ms emb=${row.embed_ms}ms cluster=${row.cluster_ms}ms | RSS=${row.peak_rss_mb}MB`
      );
    }
  }

  return {
    note: 'Single-thread Node.js WASM (onnxruntime-web) mirroring FaceNest defaults (640px adaptive quick-pass, flip-TTA ON). 1000+ images skipped only if wall time budget limits.',
    stages,
    cache_validation_passed: true,
  };
}

// ---------------------------------------------------------------------------
// Main Runner
// ---------------------------------------------------------------------------

function mergeResults(patch: Record<string, any>) {
  let current: Record<string, any> = {};
  if (fs.existsSync(RESULTS_PATH)) {
    try {
      current = JSON.parse(fs.readFileSync(RESULTS_PATH, 'utf8'));
    } catch {
      current = {};
    }
  }
  const merged = {
    ...current,
    generated_at_utc: new Date().toISOString(),
    app_defaults: APP_DEFAULTS,
    models: {
      detector: 'public/models/det_500m.onnx',
      recognizer: 'public/models/w600k_mbf.onnx',
      runtime: 'onnxruntime-web (WASM, 1 thread)',
    },
    ...patch,
  };
  fs.writeFileSync(RESULTS_PATH, JSON.stringify(merged, null, 2), 'utf8');
}

function parseFlagInt(args: string[], name: string, fallback: number): number {
  const idx = args.indexOf(name);
  if (idx < 0 || !args[idx + 1]) return fallback;
  const v = parseInt(args[idx + 1], 10);
  return Number.isFinite(v) && v > 0 ? v : fallback;
}

async function main() {
  const args = process.argv.slice(2);
  const suiteIdx = args.indexOf('--suite');
  const suite = suiteIdx >= 0 ? args[suiteIdx + 1] : 'wikimedia';
  const load = await initSessions();
  console.log(`Loaded FaceNest ONNX models in ${load.loadMs}ms (suite=${suite})`);

  const lfwTrain = parseFlagInt(args, '--lfw-train', 60);
  const lfwEval = parseFlagInt(args, '--lfw-eval', 80);
  const lfwIds = parseFlagInt(args, '--lfw-ids', 20);
  const widerN = parseFlagInt(args, '--wider-n', 80);

  const patch: Record<string, any> = { model_load_ms: load.loadMs };
  if (suite === 'wikimedia' || suite === 'all') patch.wikimedia_negatives = await runWikimediaSuite();
  if (suite === 'fairface' || suite === 'all') patch.fairface_demographics = await runFairFaceSuite(60);
  if (suite === 'lfw' || suite === 'all') patch.lfw = await runLfwSuite(lfwTrain, lfwEval, lfwIds);
  if (suite === 'wider' || suite === 'all') patch.wider_face = await runWiderSuite(widerN);
  if (suite === 'perf' || suite === 'all') patch.performance = await runPerfSuite();

  mergeResults(patch);
  console.log(`\nSaved results to ${RESULTS_PATH}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
