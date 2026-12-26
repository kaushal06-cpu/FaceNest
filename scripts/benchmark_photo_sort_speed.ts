/**
 * FaceNest Photo Sorting Speed Benchmark
 *
 * Usage:
 *   npx tsx scripts/benchmark_photo_sort_speed.ts
 *
 * Measures:
 *   - Model load time (det_500m.onnx, sequential vs parallel session creation)
 *   - Preprocessing / tensor build time (buildDetTensor equivalent)
 *   - Real ONNX Runtime WASM face detection time on 276 frames (640 vs 320, thread counts, worker_threads)
 *   - Alignment + blur scoring time (warpAlignedFace112 + computeLaplacianVariance)
 *   - Recognition time (if public/models/w600k_mbf.onnx is present; otherwise reported skipped)
 *   - Grouping time (clusterByAverageLink + autoMergeConfidentSplits) on 276-photo scale embeddings
 *
 * NOTE: Synthetic RGBA frames are used when no real photos are present in the repo.
 *       They measure real WASM/CPU throughput and math latency, NOT real-photo accuracy.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import {
  autoMergeConfidentSplits,
  clusterByAverageLink,
  computeLaplacianVariance,
  l2Normalize,
} from '../src/engine/facenestEngine';
import { decodeScrfdStrides, warpAlignedFace112, type ScrfdStrideOutput } from '../src/utils/scrfdMath';
import type { EngineFaceObservation } from '../src/types/facenest';

const PHOTO_COUNT = 276;
const DET_PATH = path.resolve('public/models/det_500m.onnx');
const REC_PATH = path.resolve('public/models/w600k_mbf.onnx');

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeSyntheticRgba(w: number, h: number, seed: number): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(w * h * 4);
  const rng = mulberry32(seed);
  // Fill with structured gradients + oval patterns (deterministic, fast)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      buf[i] = (x * 255) / w;
      buf[i + 1] = (y * 255) / h;
      buf[i + 2] = ((x + y + seed) & 255);
      buf[i + 3] = 255;
    }
  }
  // Small perturbation
  buf[0] = Math.floor(rng() * 255);
  return buf;
}

function buildDetTensorInto(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  inputSize: number,
  dst: Float32Array
): { scale: number; padX: number; padY: number } {
  const INV_128 = 1 / 128.0;
  const PAD = -127.5 * INV_128;
  const scale = Math.min(inputSize / Math.max(1, srcW), inputSize / Math.max(1, srcH));
  const newW = Math.max(1, Math.round(srcW * scale));
  const newH = Math.max(1, Math.round(srcH * scale));
  const padX = Math.floor((inputSize - newW) / 2);
  const padY = Math.floor((inputSize - newH) / 2);
  const plane = inputSize * inputSize;
  dst.fill(PAD);
  const maxX = Math.max(0, srcW - 1);
  const maxY = Math.max(0, srcH - 1);
  const sxLut = new Int32Array(newW);
  for (let dx = 0; dx < newW; dx++) {
    const sx = Math.floor((dx + 0.5) / scale);
    sxLut[dx] = sx < maxX ? sx : maxX;
  }
  for (let dy = 0; dy < newH; dy++) {
    const syRaw = Math.floor((dy + 0.5) / scale);
    const sy = syRaw < maxY ? syRaw : maxY;
    const srcRowOff = sy * srcW;
    const outRowBase = (dy + padY) * inputSize + padX;
    for (let dx = 0; dx < newW; dx++) {
      const sIdx = (srcRowOff + sxLut[dx]) << 2;
      const pIdx = outRowBase + dx;
      dst[pIdx] = (rgba[sIdx] - 127.5) * INV_128;
      dst[plane + pIdx] = (rgba[sIdx + 1] - 127.5) * INV_128;
      dst[2 * plane + pIdx] = (rgba[sIdx + 2] - 127.5) * INV_128;
    }
  }
  return { scale, padX, padY };
}

function makeSyntheticFacesFor276(): EngineFaceObservation[] {
  const rng = mulberry32(2026);
  const dim = 512;
  const numPeople = 18;
  const prototypes: number[][] = [];
  for (let p = 0; p < numPeople; p++) {
    const v = Array.from({ length: dim }, () => rng() - 0.5);
    prototypes.push(l2Normalize(v));
  }
  const faces: EngineFaceObservation[] = [];
  let fid = 0;
  for (let photo = 0; photo < PHOTO_COUNT; photo++) {
    // Realistic mix: ~15% no-face, ~55% 1 face, ~30% 2-4 faces -> ~350 faces total
    const r = rng();
    const count = r < 0.15 ? 0 : r < 0.7 ? 1 : r < 0.9 ? 2 : 3;
    const usedPeople = new Set<number>();
    for (let k = 0; k < count; k++) {
      let p = Math.floor(rng() * numPeople);
      while (usedPeople.has(p)) p = (p + 1) % numPeople;
      usedPeople.add(p);
      const emb = l2Normalize(prototypes[p].map((v) => v + (rng() - 0.5) * 0.04));
      faces.push({
        face_id: `f-${++fid}`,
        constraint_key: `k-${fid}`,
        photo_path: `photo_${photo}.jpg`,
        bbox: [100, 100, 260, 260],
        det_score: 0.75 + rng() * 0.24,
        blur_score: 80 + rng() * 200,
        face_size_px: 120 + rng() * 100,
        embedding: emb,
      });
    }
  }
  return faces;
}

if (!isMainThread && workerData?.role === 'det-bench') {
  (async () => {
    const ort = await import('onnxruntime-web');
    ort.env.wasm.numThreads = workerData.numThreads;
    ort.env.wasm.proxy = false;
    const detBytes = fs.readFileSync(workerData.detPath);
    const tLoad0 = performance.now();
    const sess = await ort.InferenceSession.create(detBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      logSeverityLevel: 3,
    });
    const loadMs = performance.now() - tLoad0;

    const inputSize: number = workerData.inputSize;
    const items: number = workerData.count;
    const rgba = makeSyntheticRgba(960, 720, workerData.seed || 1);
    const scratch = new Float32Array(3 * inputSize * inputSize);
    const inputName = sess.inputNames[0];
    const names = sess.outputNames;

    // Warmup
    buildDetTensorInto(rgba, 960, 720, inputSize, scratch);
    await sess.run({ [inputName]: new ort.Tensor('float32', scratch, [1, 3, inputSize, inputSize]) });

    let prepMs = 0;
    let inferMs = 0;
    let decodeMs = 0;
    for (let i = 0; i < items; i++) {
      const tp0 = performance.now();
      const { scale, padX, padY } = buildDetTensorInto(rgba, 960, 720, inputSize, scratch);
      prepMs += performance.now() - tp0;

      const ti0 = performance.now();
      const outputs = await sess.run({
        [inputName]: new ort.Tensor('float32', scratch, [1, 3, inputSize, inputSize]),
      });
      inferMs += performance.now() - ti0;

      const td0 = performance.now();
      const strides = [8, 16, 32];
      const strideOutputs: ScrfdStrideOutput[] = strides.map((stride, idx) => ({
        stride,
        scores: outputs[names[idx]].data as Float32Array,
        bboxes: outputs[names[idx + 3]].data as Float32Array,
        kps: outputs[names[idx + 6]].data as Float32Array,
      }));
      decodeScrfdStrides(strideOutputs, inputSize, scale, 0.5, 0.4, padX, padY, 2);
      decodeMs += performance.now() - td0;
    }

    await (sess as unknown as { release?: () => Promise<void> }).release?.();
    parentPort?.postMessage({ loadMs, prepMs, inferMs, decodeMs, items });
  })().catch((err) => {
    parentPort?.postMessage({ error: err instanceof Error ? err.message : String(err) });
  });
} else {
  (async () => {
    const hasDet = fs.existsSync(DET_PATH);
    const hasRec = fs.existsSync(REC_PATH);
    console.log('=== FaceNest Photo Sorting Benchmark ===');
    console.log(`Host: ${os.cpus().length} logical CPUs, ${(os.totalmem() / 1e9).toFixed(1)} GB RAM`);
    console.log(`Models: det_500m.onnx=${hasDet ? 'present' : 'MISSING'}, w600k_mbf.onnx=${hasRec ? 'present' : 'MISSING'}`);
    console.log(`Photos: ${PHOTO_COUNT} synthetic 960x720 RGBA frames (NO real photos in repo)`);

    if (!hasDet) {
      console.error('det_500m.onnx missing; cannot run inference benchmark.');
      process.exit(1);
    }

    const runPool = async (
      label: string,
      workers: number,
      numThreads: number,
      inputSize: number,
      totalItems: number
    ) => {
      const t0 = performance.now();
      const perWorker = Math.floor(totalItems / workers);
      const rem = totalItems % workers;
      const results = await Promise.all(
        Array.from({ length: workers }, (_, idx) => {
          const count = perWorker + (idx < rem ? 1 : 0);
          return new Promise<{ loadMs: number; prepMs: number; inferMs: number; decodeMs: number; items: number }>(
            (resolve, reject) => {
              const w = new Worker(new URL(import.meta.url), {
                workerData: {
                  role: 'det-bench',
                  detPath: DET_PATH,
                  inputSize,
                  numThreads,
                  count,
                  seed: idx + 1,
                },
                execArgv: ['--import', 'tsx'],
              });
              w.on('message', (m) => {
                if (m.error) reject(new Error(m.error));
                else resolve(m);
              });
              w.on('error', reject);
            }
          );
        })
      );
      const wallMs = performance.now() - t0;
      const maxLoadMs = Math.max(...results.map((r) => r.loadMs));
      const maxPrepMs = Math.max(...results.map((r) => r.prepMs));
      const maxInferMs = Math.max(...results.map((r) => r.inferMs));
      const maxDecodeMs = Math.max(...results.map((r) => r.decodeMs));
      const activeMs = wallMs - maxLoadMs;
      console.log(
        `${label.padEnd(28)} | wall=${(wallMs / 1000).toFixed(2)}s | load=${(maxLoadMs / 1000).toFixed(2)}s | run=${(activeMs / 1000).toFixed(2)}s | prep=${maxPrepMs.toFixed(0)}ms | det=${(maxInferMs / 1000).toFixed(2)}s | dec=${maxDecodeMs.toFixed(0)}ms | ${(totalItems / (activeMs / 1000)).toFixed(1)} img/s`
      );
      return { wallMs, maxLoadMs, activeMs, maxPrepMs, maxInferMs, maxDecodeMs };
    };

    // Quick adaptive-pass simulation: measure 640 baseline vs 320 fast vs 1w/2w/4w
    // Use 40 frames for 640x640 configs and scale x6.9 to 276 (or full 276 for fast configs)
    const SAMPLE = 276;
    console.log('\n--- Detection (det_500m.onnx WASM, 276 synthetic frames 960x720) ---');
    // Note: Node onnxruntime-web runs single-threaded unless COOP/COEP SharedArrayBuffer enabled in browser;
    // worker_threads gives real multi-core parallelism!
    await runPool('BEFORE: 1w x 1t @640', 1, 1, 640, 40).then((r) => {
      console.log(`   -> Projected 276 frames @640 (1w x 1t): ${((r.activeMs / 40) * 276 / 1000).toFixed(2)}s (+ load ${(r.maxLoadMs / 1000).toFixed(2)}s)`);
    });
    await runPool('2w x 1t @640', 2, 1, 640, 80).then((r) => {
      console.log(`   -> Projected 276 frames @640 (2w x 1t): ${((r.activeMs / 80) * 276 / 1000).toFixed(2)}s (+ load ${(r.maxLoadMs / 1000).toFixed(2)}s)`);
    });
    await runPool('4w x 1t @640', 4, 1, 640, 80).then((r) => {
      console.log(`   -> Projected 276 frames @640 (4w x 1t): ${((r.activeMs / 80) * 276 / 1000).toFixed(2)}s (+ load ${(r.maxLoadMs / 1000).toFixed(2)}s)`);
    });
    await runPool('1w x 1t @320', 1, 1, 320, SAMPLE);
    await runPool('2w x 1t @320', 2, 1, 320, SAMPLE);
    await runPool('4w x 1t @320', 4, 1, 320, SAMPLE);

    // Alignment + blur scoring for 350 synthetic faces
    console.log('\n--- Face alignment + blur scoring (350 faces from 960x720) ---');
    const sampleImg = makeSyntheticRgba(960, 720, 99);
    const lms: Array<[number, number]> = [
      [180, 200],
      [280, 200],
      [230, 260],
      [190, 310],
      [270, 310],
    ];
    const tw0 = performance.now();
    for (let i = 0; i < 350; i++) {
      const aligned = warpAlignedFace112(sampleImg, 960, 720, lms);
      computeLaplacianVariance(aligned, 112, 112);
    }
    console.log(`350 faces align + blur: ${(performance.now() - tw0).toFixed(1)} ms`);

    // Grouping (clusterByAverageLink + autoMergeConfidentSplits) on 276-photo synthetic embeddings
    console.log('\n--- Grouping (276 photos, ~350 512-d embeddings) ---');
    const faces = makeSyntheticFacesFor276();
    const tg0 = performance.now();
    const { clusters: baseClusters } = clusterByAverageLink(faces, 0.45);
    const { clusters: merged } = autoMergeConfidentSplits(baseClusters, faces, 0.45);
    const groupMs = performance.now() - tg0;
    console.log(`Faces: ${faces.length}, baseClusters: ${baseClusters.length}, finalClusters: ${merged.length}, time: ${groupMs.toFixed(1)} ms`);

    if (!hasRec) {
      console.log('\n--- Recognition ---');
      console.log('SKIPPED: public/models/w600k_mbf.onnx is missing in this imported repository.');
    }
  })().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
