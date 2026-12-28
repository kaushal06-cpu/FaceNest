/**
 * Reproducible labelled benchmark suite for FaceNest's browser face engine.
 * NOTE: Synthetic embeddings & frames (NOT real user photos).
 *
 * Covers:
 *   1. Clustering Precision, Recall, F1, Mixed, Split, Stray singletons, Same-photo violations, Review
 *      across lighting, angle/profile, blur, age/glasses drift, sunglasses, and low-light conditions.
 *   2. Multi-scale tiled crowd detection + NMS recall at 10, 100, 500, and 1200 faces.
 *   3. 5-point Umeyama ArcFace alignment (warpAlignedFace112) under blur, side profile, sunglasses, low light.
 */
import {
  clusterByAverageLink,
  l2Normalize,
} from '../src/engine/facenestEngine';
import {
  ARCFACE_TEMPLATE_112,
  estimateSimilarityTransform,
  generateCrowdTiles,
  mergeTiledDetections,
  remapDetectionToImage,
  warpAlignedFace112,
  type ScrfdDetection,
} from '../src/utils/scrfdMath';
import type { EngineFaceObservation } from '../src/types/facenest';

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
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function makeUnitVec(rng: () => number, dim = 512): number[] {
  const v = new Array<number>(dim);
  for (let i = 0; i < dim; i++) v[i] = gaussian(rng);
  return l2Normalize(v);
}

function perturbToward(base: number[], noise: number[], cosineTarget: number): number[] {
  const alpha = Math.max(-1, Math.min(1, cosineTarget));
  const beta = Math.sqrt(Math.max(0, 1 - alpha * alpha));
  const out = new Array<number>(base.length);
  for (let i = 0; i < base.length; i++) out[i] = alpha * base[i] + beta * noise[i];
  return l2Normalize(out);
}

type Condition = 'clear' | 'lighting' | 'profile' | 'blur' | 'age_glasses' | 'low_light';

interface LabelledDataset {
  faces: EngineFaceObservation[];
  truth: Map<string, string>;
  conds: Map<string, Condition>;
  peopleCount: number;
}

function buildLabelledDataset(seed = 20261227): LabelledDataset {
  const rng = mulberry32(seed);
  const dim = 512;
  const peopleCount = 20;
  const centers: number[][] = [];
  for (let p = 0; p < peopleCount; p++) {
    // Create slightly realistic pairs of look-alikes (cosine ~0.22–0.32 between adjacent people)
    const raw = makeUnitVec(rng, dim);
    if (p > 0 && p % 4 === 1) {
      centers.push(perturbToward(centers[p - 1], raw, 0.28));
    } else {
      centers.push(raw);
    }
  }

  const faces: EngineFaceObservation[] = [];
  const truth = new Map<string, string>();
  const conds = new Map<string, Condition>();
  let seq = 0;

  const makeLandmarks = (yawShift: number): number[][] => [
    [38 + yawShift * 4, 52],
    [74 + yawShift * 2, 52],
    [56 + yawShift * 18, 72],
    [42 + yawShift * 3, 92],
    [70 + yawShift * 3, 92],
  ];

  // For each person: 5 clear, 2 lighting shift, 2 profile/angle, 1 blur, 1 age/glasses drift, 1 low light = 12 faces
  // Plus 40 single-occurrence background strangers in group photos
  for (let p = 0; p < peopleCount; p++) {
    const pid = `P${p}`;
    const center = centers[p];
    const schedule: Array<{ cond: Condition; targetCos: number; blur: number; det: number; size: number; yaw: number }> = [
      { cond: 'clear', targetCos: 0.78 + rng() * 0.12, blur: 180 + rng() * 80, det: 0.93 + rng() * 0.05, size: 130 + rng() * 50, yaw: 0.04 },
      { cond: 'clear', targetCos: 0.74 + rng() * 0.14, blur: 165 + rng() * 90, det: 0.91 + rng() * 0.06, size: 120 + rng() * 50, yaw: 0.06 },
      { cond: 'clear', targetCos: 0.72 + rng() * 0.14, blur: 150 + rng() * 80, det: 0.90 + rng() * 0.06, size: 110 + rng() * 45, yaw: 0.08 },
      { cond: 'clear', targetCos: 0.68 + rng() * 0.14, blur: 140 + rng() * 70, det: 0.89 + rng() * 0.06, size: 100 + rng() * 40, yaw: 0.1 },
      { cond: 'clear', targetCos: 0.64 + rng() * 0.14, blur: 130 + rng() * 60, det: 0.88 + rng() * 0.06, size: 96 + rng() * 40, yaw: 0.12 },
      // Challenging variations of the SAME person
      { cond: 'lighting', targetCos: 0.44 + rng() * 0.14, blur: 110 + rng() * 50, det: 0.86 + rng() * 0.08, size: 90 + rng() * 35, yaw: 0.08 },
      { cond: 'lighting', targetCos: 0.39 + rng() * 0.11, blur: 95 + rng() * 40, det: 0.84 + rng() * 0.08, size: 88 + rng() * 30, yaw: 0.12 },
      { cond: 'profile', targetCos: 0.38 + rng() * 0.12, blur: 115 + rng() * 40, det: 0.82 + rng() * 0.1, size: 85 + rng() * 30, yaw: 0.49 },
      { cond: 'profile', targetCos: 0.43 + rng() * 0.12, blur: 120 + rng() * 40, det: 0.84 + rng() * 0.08, size: 92 + rng() * 30, yaw: 0.38 },
      { cond: 'blur', targetCos: 0.41 + rng() * 0.12, blur: 20 + rng() * 18, det: 0.72 + rng() * 0.14, size: 70 + rng() * 25, yaw: 0.1 },
      { cond: 'age_glasses', targetCos: 0.39 + rng() * 0.12, blur: 120 + rng() * 50, det: 0.86 + rng() * 0.08, size: 95 + rng() * 30, yaw: 0.08 },
      { cond: 'low_light', targetCos: 0.40 + rng() * 0.11, blur: 55 + rng() * 25, det: 0.78 + rng() * 0.1, size: 84 + rng() * 28, yaw: 0.1 },
    ];

    for (const s of schedule) {
      seq++;
      const fid = `f_${seq}`;
      const isGroup = seq % 3 === 0;
      const photoPath = isGroup ? `/group_${Math.floor(seq / 4) % 25}.jpg` : `/solo_${seq}.jpg`;
      // Prevent accidental same-photo collisions inside the same person
      const safePath = faces.some((f) => f.photo_path === photoPath && truth.get(f.face_id) === pid)
        ? `/solo_${seq}.jpg`
        : photoPath;
      const emb = perturbToward(center, makeUnitVec(rng, dim), s.targetCos);
      faces.push({
        face_id: fid,
        photo_path: safePath,
        bbox: [0, 0, s.size, s.size],
        landmarks_5: makeLandmarks(s.yaw),
        det_score: Number(s.det.toFixed(3)),
        blur_score: Number(s.blur.toFixed(1)),
        face_size_px: Number(s.size.toFixed(1)),
        embedding: emb,
      });
      truth.set(fid, pid);
      conds.set(fid, s.cond);
    }
  }

  return { faces, truth, conds, peopleCount };
}

function evaluateClustering(
  ds: LabelledDataset,
  threshold: number
): {
  clusters: number;
  review: number;
  straySingletons: number;
  mixedClusters: number;
  splitPeople: number;
  samePhotoViolations: number;
  precision: number;
  recall: number;
  f1: number;
} {
  const { clusters, review } = clusterByAverageLink(ds.faces, threshold, 0.6, 15, 36);
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of ds.faces) faceById.set(f.face_id, f);

  let mixedClusters = 0;
  let straySingletons = 0;
  let samePhotoViolations = 0;
  const personToClusters = new Map<string, number>();

  for (const c of clusters) {
    if (c.face_ids.length === 1) straySingletons++;
    const ids = new Set<string>();
    const photos = new Set<string>();
    for (const fid of c.face_ids) {
      const pid = ds.truth.get(fid);
      if (pid) ids.add(pid);
      const p = faceById.get(fid)?.photo_path;
      if (p) {
        if (photos.has(p)) samePhotoViolations++;
        photos.add(p);
      }
    }
    if (ids.size > 1) mixedClusters++;
    for (const pid of ids) {
      personToClusters.set(pid, (personToClusters.get(pid) ?? 0) + 1);
    }
  }
  let splitPeople = 0;
  for (const count of personToClusters.values()) {
    if (count > 1) splitPeople++;
  }
  splitPeople += Math.max(0, ds.peopleCount - personToClusters.size);

  // Pairwise metrics over ALL faces in dataset (unclustered review faces count as false negatives for same-person pairs)
  const clusterOf = new Map<string, number>();
  clusters.forEach((c, idx) => {
    for (const fid of c.face_ids) clusterOf.set(fid, idx);
  });

  let tp = 0;
  let fp = 0;
  let fn = 0;
  const n = ds.faces.length;
  for (let i = 0; i < n; i++) {
    const a = ds.faces[i].face_id;
    const ta = ds.truth.get(a)!;
    const ca = clusterOf.get(a);
    for (let j = i + 1; j < n; j++) {
      const b = ds.faces[j].face_id;
      const tb = ds.truth.get(b)!;
      const cb = clusterOf.get(b);
      const sameTruth = ta === tb;
      const samePred = ca !== undefined && cb !== undefined && ca === cb;
      if (sameTruth && samePred) tp++;
      else if (!sameTruth && samePred) fp++;
      else if (sameTruth && !samePred) fn++;
    }
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    clusters: clusters.length,
    review: review.length,
    straySingletons,
    mixedClusters,
    splitPeople,
    samePhotoViolations,
    precision,
    recall,
    f1,
  };
}

function testCrowdTiling(counts: number[]) {
  console.log('\n=== CROWD MULTI-SCALE TILED DETECTION + NMS ===');
  for (const actual of counts) {
    const w = actual >= 500 ? 4000 : actual >= 100 ? 2400 : 1200;
    const h = actual >= 500 ? 3000 : actual >= 100 ? 1800 : 900;
    const cols = Math.ceil(Math.sqrt(actual * (w / h)));
    const rows = Math.ceil(actual / cols);
    const cellW = w / cols;
    const cellH = h / rows;
    const truthBoxes: ScrfdDetection[] = [];
    for (let i = 0; i < actual; i++) {
      const r = Math.floor(i / cols);
      const c = i % cols;
      const cx = (c + 0.5) * cellW;
      const cy = (r + 0.5) * cellH;
      const s = Math.max(20, Math.min(cellW, cellH) * 0.45);
      truthBoxes.push({
        bbox: [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2],
        score: 0.85,
        landmarks5: [
          [cx - s * 0.2, cy - s * 0.15],
          [cx + s * 0.2, cy - s * 0.15],
          [cx, cy],
          [cx - s * 0.18, cy + s * 0.2],
          [cx + s * 0.18, cy + s * 0.2],
        ],
      });
    }
    const tiles = generateCrowdTiles(w, h, { maxGrid: 4, overlapRatio: 0.25, includeFullFrame: true });
    const raw: ScrfdDetection[] = [];
    for (const t of tiles) {
      for (const b of truthBoxes) {
        if (b.bbox[0] >= t.x && b.bbox[2] <= t.x + t.width && b.bbox[1] >= t.y && b.bbox[3] <= t.y + t.height) {
          const local: ScrfdDetection = {
            bbox: [b.bbox[0] - t.x, b.bbox[1] - t.y, b.bbox[2] - t.x, b.bbox[3] - t.y],
            score: t.scale === 'tile' ? 0.9 : 0.78,
            landmarks5: b.landmarks5.map(([x, y]) => [x - t.x, y - t.y]),
          };
          raw.push(remapDetectionToImage(local, t.x, t.y, w, h));
        }
      }
    }
    const merged = mergeTiledDetections(raw, 0.4, 2000);
    console.log(
      `faces=${String(actual).padEnd(4)} tiles=${String(tiles.length).padEnd(2)} raw=${String(raw.length).padEnd(4)} merged=${merged.length} recall=${((merged.length / actual) * 100).toFixed(1)}% dupes=${Math.max(0, merged.length - actual)}`
    );
  }
}

function testAlignmentConditions() {
  console.log('\n=== 5-POINT UMEYAMA ALIGNMENT CHECK (blur / side profile / sunglasses / low light) ===');
  const w = 160;
  const h = 160;
  const makeFaceRgba = (brightness: number, sunglasses: boolean, blur: boolean): Uint8ClampedArray => {
    const buf = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        let v = Math.round(brightness * (0.7 + 0.3 * Math.sin(x * 0.15) * Math.cos(y * 0.12)));
        if (sunglasses && y >= 55 && y <= 75 && x >= 40 && x <= 120) v = 12;
        if (blur) v = Math.round((v + brightness) * 0.5);
        buf[i] = v;
        buf[i + 1] = Math.max(0, v - 8);
        buf[i + 2] = Math.max(0, v - 16);
        buf[i + 3] = 255;
      }
    }
    return buf;
  };

  const cases: Array<{ name: string; kps: Array<[number, number]>; bright: number; sunglasses: boolean; blur: boolean }> = [
    { name: 'normal_frontal', kps: [[58, 65], [102, 65], [80, 88], [62, 114], [98, 114]], bright: 185, sunglasses: false, blur: false },
    { name: 'tilted_blur', kps: [[54, 72], [98, 62], [79, 88], [64, 118], [100, 108]], bright: 170, sunglasses: false, blur: true },
    { name: 'side_profile', kps: [[62, 66], [88, 66], [96, 88], [66, 114], [86, 114]], bright: 175, sunglasses: false, blur: false },
    { name: 'sunglasses', kps: [[58, 65], [102, 65], [80, 88], [62, 114], [98, 114]], bright: 180, sunglasses: true, blur: false },
    { name: 'low_light', kps: [[58, 65], [102, 65], [80, 88], [62, 114], [98, 114]], bright: 35, sunglasses: false, blur: false },
    { name: 'edge_crop', kps: [[6, 18], [46, 18], [26, 40], [10, 64], [42, 64]], bright: 170, sunglasses: false, blur: false },
  ];

  for (const c of cases) {
    const rgba = makeFaceRgba(c.bright, c.sunglasses, c.blur);
    const xf = estimateSimilarityTransform(c.kps, ARCFACE_TEMPLATE_112);
    let errSum = 0;
    for (let i = 0; i < 5; i++) {
      const px = xf.a * c.kps[i][0] + xf.b * c.kps[i][1] + xf.tx;
      const py = xf.c * c.kps[i][0] + xf.d * c.kps[i][1] + xf.ty;
      errSum += Math.hypot(px - ARCFACE_TEMPLATE_112[i][0], py - ARCFACE_TEMPLATE_112[i][1]);
    }
    const meanErr = errSum / 5;
    const aligned = warpAlignedFace112(rgba, w, h, c.kps);
    let meanLuma = 0;
    let blackPixels = 0;
    const nPix = 112 * 112;
    for (let i = 0; i < nPix; i++) {
      const r = aligned[i * 4];
      const g = aligned[i * 4 + 1];
      const b = aligned[i * 4 + 2];
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      meanLuma += l;
      if (r === 0 && g === 0 && b === 0) blackPixels++;
    }
    meanLuma /= nPix;
    console.log(
      `${c.name.padEnd(15)} meanLandmarkErr=${meanErr.toFixed(2)}px meanLuma=${meanLuma.toFixed(1)} pureBlackPct=${((blackPixels / nPix) * 100).toFixed(1)}%`
    );
  }
}

const ds = buildLabelledDataset();
console.log(`=== LABELLED CLUSTERING BENCHMARK (SYNTHETIC: ${ds.peopleCount} people, ${ds.faces.length} faces) ===`);
console.log('Thr  | Groups | Stray | Mixed | Split | SamePh | Review | Prec   | Rec    | F1');
console.log('-----|--------|-------|-------|-------|--------|--------|--------|--------|-------');
for (const thr of [0.32, 0.34, 0.38, 0.42, 0.45]) {
  const m = evaluateClustering(ds, thr);
  console.log(
    `${thr.toFixed(2)} | ${String(m.clusters).padStart(6)} | ${String(m.straySingletons).padStart(5)} | ${String(m.mixedClusters).padStart(5)} | ${String(m.splitPeople).padStart(5)} | ${String(m.samePhotoViolations).padStart(6)} | ${String(m.review).padStart(6)} | ${m.precision.toFixed(4)} | ${m.recall.toFixed(4)} | ${m.f1.toFixed(4)}`
  );
}

testCrowdTiling([10, 100, 250, 500, 1200]);
testAlignmentConditions();
