/**
 * Honest FaceNest benchmark tool:
 * 1) Evaluates real user runs when given --ground-truth & --results-json.
 * 2) Otherwise runs a deterministic 200-item synthetic labelled embedding benchmark
 *    (clearly labelled NOT real photos) across multiple shuffled orders, plus a
 *    real ONNX Runtime WASM speed benchmark on det_500m.onnx + w600k_mbf.onnx.
 */
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  clusterByCosine,
  cosineSimilarity,
  l2Normalize,
  meanEmbedding,
} from '../src/engine/facenestEngine';
import type { EngineFaceObservation, EnginePersonCluster } from '../src/types/facenest';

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

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Legacy order-dependent greedy centroid clustering (kept here solely for before/after comparison). */
export function legacyGreedyCluster(
  faces: EngineFaceObservation[],
  similarityThreshold = 0.45,
  minDetScore = 0.6,
  minBlurScore = 75,
  minFaceSizePx = 56
): { clusters: EnginePersonCluster[]; review: EngineFaceObservation[] } {
  const good: EngineFaceObservation[] = [];
  const review: EngineFaceObservation[] = [];
  for (const f of faces) {
    if (f.det_score < minDetScore || f.blur_score < minBlurScore || f.face_size_px < minFaceSizePx) {
      review.push(f);
    } else {
      good.push(f);
    }
  }
  const buckets: EngineFaceObservation[][] = [];
  const centroids: number[][] = [];
  for (const face of good) {
    const vec = l2Normalize(face.embedding);
    let bestIdx = -1;
    let bestSim = -1;
    for (let i = 0; i < centroids.length; i++) {
      const sim = cosineSimilarity(vec, centroids[i]);
      if (sim > bestSim) {
        bestSim = sim;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestSim >= similarityThreshold) {
      buckets[bestIdx].push(face);
      centroids[bestIdx] = meanEmbedding(buckets[bestIdx].map((x) => x.embedding));
    } else {
      buckets.push([face]);
      centroids.push(vec);
    }
  }
  const clusters: EnginePersonCluster[] = buckets.map((b, i) => ({
    cluster_id: `person-${i + 1}`,
    name: `Person ${i + 1}`,
    is_named: false,
    face_ids: b.map((f) => f.face_id),
    centroid: centroids[i],
  }));
  return { clusters, review };
}

function makeSynthetic200(seed = 42): {
  faces: EngineFaceObservation[];
  labels: Map<string, string>;
} {
  const rng = mulberry32(seed);
  const dim = 128;
  const numPeople = 20;
  const perPerson = 10;
  const prototypes: number[][] = [];
  for (let p = 0; p < numPeople; p++) {
    const v = Array.from({ length: dim }, () => gaussian(rng));
    prototypes.push(l2Normalize(v));
  }
  // Make 3 pairs of lookalikes (partial prototype overlap) to trigger borderline merges/splits
  prototypes[1] = l2Normalize(prototypes[0].map((v, i) => v * 0.42 + prototypes[1][i] * 0.90));
  prototypes[3] = l2Normalize(prototypes[2].map((v, i) => v * 0.40 + prototypes[3][i] * 0.91));
  prototypes[5] = l2Normalize(prototypes[4].map((v, i) => v * 0.38 + prototypes[5][i] * 0.92));

  const faces: EngineFaceObservation[] = [];
  const labels = new Map<string, string>();
  let seq = 0;
  for (let p = 0; p < numPeople; p++) {
    for (let k = 0; k < perPerson; k++) {
      seq += 1;
      const isHard = k >= 8; // 20% hard pose/lighting samples
      const noiseScale = isHard ? 0.165 : 0.085;
      const emb = l2Normalize(
        prototypes[p].map((v) => v + gaussian(rng) * noiseScale)
      );
      // Add occasional bridge outlier pulling toward a lookalike
      const bridged =
        p % 2 === 1 && p <= 5 && k === 9
          ? l2Normalize(emb.map((v, i) => v * 0.72 + prototypes[p - 1][i] * 0.69))
          : emb;
      const fid = `f_${seq}`;
      faces.push({
        face_id: fid,
        photo_path: `person_${p + 1}_photo_${k + 1}.jpg`,
        det_score: Number((0.8 + rng() * 0.18).toFixed(4)),
        blur_score: 140,
        face_size_px: 120,
        embedding: bridged,
      });
      labels.set(fid, `p_${p}`);
    }
  }
  return { faces, labels };
}

function shuffle<T>(arr: T[], seed: number): T[] {
  const rng = mulberry32(seed);
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function evalPairs(labels: Map<string, string>, clusters: EnginePersonCluster[]) {
  const pred = new Map<string, string>();
  for (const c of clusters) {
    for (const fid of c.face_ids) pred.set(fid, c.cluster_id);
  }
  const keys = Array.from(labels.keys()).filter((k) => pred.has(k));
  let tp = 0;
  let fp = 0; // wrong merges
  let fn = 0; // wrong splits
  for (let i = 0; i < keys.length; i++) {
    for (let j = i + 1; j < keys.length; j++) {
      const sameGt = labels.get(keys[i]) === labels.get(keys[j]);
      const samePred = pred.get(keys[i]) === pred.get(keys[j]);
      if (sameGt && samePred) tp += 1;
      else if (!sameGt && samePred) fp += 1;
      else if (sameGt && !samePred) fn += 1;
    }
  }
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  return { clusters: clusters.length, tp, wrongMerges: fp, wrongSplits: fn, precision, recall, f1 };
}

async function runSpeedBenchmark() {
  const ort = await import('onnxruntime-web');
  const detPath = path.resolve('public/models/det_500m.onnx');
  const recPath = path.resolve('public/models/w600k_mbf.onnx');
  const r50Dir = path.resolve('public/models/w600k_r50');
  const detBytes = fs.readFileSync(detPath);
  const recBytes = fs.readFileSync(recPath);
  const loadMs = async (inputSize: number, count: number, concurrency: number, useR50 = false) => {
    let activeRecBytes = recBytes;
    if (useR50) {
      const manifest = JSON.parse(fs.readFileSync(path.join(r50Dir, 'manifest.json'), 'utf8'));
      const parts = manifest.parts.map((p: string) => fs.readFileSync(path.join(r50Dir, p)));
      activeRecBytes = Buffer.concat(parts);
    }
    const sessions = await Promise.all(
      Array.from({ length: concurrency }, async () => ({
        det: await ort.InferenceSession.create(detBytes, { executionProviders: ['wasm'] }),
        rec: await ort.InferenceSession.create(activeRecBytes, { executionProviders: ['wasm'] }),
      }))
    );
    const detTensor = new ort.Tensor('float32', new Float32Array(3 * inputSize * inputSize), [
      1,
      3,
      inputSize,
      inputSize,
    ]);
    const recTensor = new ort.Tensor('float32', new Float32Array(3 * 112 * 112), [1, 3, 112, 112]);
    // Warmup
    await sessions[0].det.run({ [sessions[0].det.inputNames[0]]: detTensor });
    await sessions[0].rec.run({ [sessions[0].rec.inputNames[0]]: recTensor });

    const t0 = performance.now();
    let idx = 0;
    const workerFn = async (s: (typeof sessions)[number]) => {
      while (true) {
        const cur = idx++;
        if (cur >= count) break;
        await s.det.run({ [s.det.inputNames[0]]: detTensor });
        await s.rec.run({ [s.rec.inputNames[0]]: recTensor });
      }
    };
    await Promise.all(sessions.map((s) => workerFn(s)));
    const sec = (performance.now() - t0) / 1000;
    return { inputSize, count, concurrency, model: useR50 ? 'w600k_r50' : 'w600k_mbf', sec: Number(sec.toFixed(2)), imgPerSec: Number((count / sec).toFixed(2)) };
  };

  console.log('\n=== REAL ONNX WASM INFERENCE BENCHMARK (1 det + 1 rec per image, Node CPU) ===');
  console.log(await loadMs(640, 20, 1, false));
  console.log(await loadMs(640, 20, 2, false));
  console.log(await loadMs(320, 20, 1, false));
  console.log(await loadMs(320, 20, 2, false));
  if (fs.existsSync(path.join(r50Dir, 'manifest.json'))) {
    console.log(await loadMs(640, 6, 1, true));
  }
}

async function main() {
  const args = process.argv.slice(2);
  const gtIdx = args.indexOf('--ground-truth');
  const resIdx = args.indexOf('--results-json');

  if (gtIdx >= 0 && resIdx >= 0) {
    const gt = JSON.parse(fs.readFileSync(args[gtIdx + 1], 'utf8')) as Record<string, string[]>;
    const res = JSON.parse(fs.readFileSync(args[resIdx + 1], 'utf8')) as {
      clusters: EnginePersonCluster[];
      all_faces?: EngineFaceObservation[];
    };
    const labels = new Map<string, string>();
    for (const f of res.all_faces ?? []) {
      const l = gt[f.photo_path];
      if (l && l.length === 1) labels.set(f.face_id, l[0]);
    }
    console.log('Real labelled evaluation:', evalPairs(labels, res.clusters));
    return;
  }

  console.log('NOTE: No real labelled photo dataset present; running 200-face SYNTHETIC embedding benchmark.');
  const { faces, labels } = makeSynthetic200(42);
  const threshold = 0.42;

  const orders = [1, 2, 3, 4, 5].map((s) => shuffle(faces, s * 100));
  console.log('\n=== LEGACY ORDER-DEPENDENT GREEDY CLUSTERING (threshold=' + threshold + ') ===');
  for (let i = 0; i < orders.length; i++) {
    const out = legacyGreedyCluster(orders[i], threshold);
    const m = evalPairs(labels, out.clusters);
    console.log(`order ${i + 1}: clusters=${m.clusters}, wrongMerges=${m.wrongMerges}, wrongSplits=${m.wrongSplits}, F1=${m.f1.toFixed(4)}`);
  }

  console.log('\n=== CURRENT clusterByCosine() ACROSS SAME 5 SHUFFLED ORDERS ===');
  for (let i = 0; i < orders.length; i++) {
    const out = clusterByCosine(orders[i], threshold);
    const m = evalPairs(labels, out.clusters);
    console.log(`order ${i + 1}: clusters=${m.clusters}, wrongMerges=${m.wrongMerges}, wrongSplits=${m.wrongSplits}, F1=${m.f1.toFixed(4)}`);
  }

  if (args.includes('--speed')) {
    await runSpeedBenchmark();
  }
}

void main();
