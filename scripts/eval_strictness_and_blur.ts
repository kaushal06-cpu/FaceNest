/**
 * 200-photo synthetic accuracy & strictness sweep benchmark.
 * Clearly labeled SYNTHETIC (no real user photos attached in this container).
 * Includes:
 *   - 20 distinct people (including 3 lookalike pairs)
 *   - 200 photos total, 60 blurry/small/side-angle faces (30%), 25 group photos (2 faces each)
 *   - Compares BEFORE (centroid-only + no same-photo Stage 2 guard) vs
 *     AFTER (multi-exemplar + yaw check + strict same-photo guard).
 *   - Reports split people, wrongly mixed people, same-photo violations, Review count, and F1.
 */
import {
  clusterByAverageLink,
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

/** Realistic 200-photo synthetic dataset with >= 50 blurry/small/side faces + group photos. */
function makeDataset200(seed = 2026) {
  const rng = mulberry32(seed);
  const dim = 512;
  const numPeople = 20;
  // Scale prototype noise to resemble ArcFace 512-d cosine distributions:
  //   same-person clear: ~0.62–0.82
  //   same-person blurry/side: ~0.38–0.65
  //   different people: ~-0.05–0.20 (lookalikes: ~0.32–0.44)
  const prototypes: number[][] = [];
  for (let p = 0; p < numPeople; p++) {
    prototypes.push(l2Normalize(Array.from({ length: dim }, () => gaussian(rng))));
  }
  // 3 lookalike pairs (siblings / similar faces) whose prototypes sit close (~0.45–0.52)
  prototypes[1] = l2Normalize(prototypes[0].map((v, i) => v * 0.50 + prototypes[1][i] * 0.866));
  prototypes[3] = l2Normalize(prototypes[2].map((v, i) => v * 0.46 + prototypes[3][i] * 0.888));
  prototypes[5] = l2Normalize(prototypes[4].map((v, i) => v * 0.42 + prototypes[5][i] * 0.907));

  const faces: EngineFaceObservation[] = [];
  const labels = new Map<string, string>();
  const photoOf = new Map<string, string>();
  let fidSeq = 0;
  let photoSeq = 0;

  // 175 single-person photos (140 clear + 35 blurry/small/side) + 25 group photos (2 faces each, 25 blurry)
  // => 200 photos total, 225 faces total, 60 blurry/small/side faces!
  for (let p = 0; p < numPeople; p++) {
    const numSingle = p < 15 ? 9 : 8; // total = 135 + 40 = 175
    for (let k = 0; k < numSingle; k++) {
      photoSeq += 1;
      const photoPath = `photo_${String(photoSeq).padStart(3, '0')}.jpg`;
      const isHard = k >= numSingle - (p < 15 ? 2 : 1); // 30 + 5 = 35 hard singles
      const isSide = isHard && k % 3 === 0;
      const isSmall = isHard && k % 3 === 1;
      const isBlurry = isHard && k % 3 === 2;
      // Clear ~0.48–0.65 pairwise; hard/blurry/side ~0.30–0.55 pairwise; lookalikes ~0.35–0.50 cross
      const noiseScale = isHard ? 0.088 : 0.056;
      let emb = l2Normalize(prototypes[p].map((v) => v + gaussian(rng) * noiseScale));
      // Occasional hard lookalike/lighting drift
      if (isHard && p % 2 === 1 && p <= 5) {
        emb = l2Normalize(emb.map((v, i) => v * 0.78 + prototypes[p - 1][i] * 0.62));
      }
      const fid = `f_${++fidSeq}`;
      const landmarks = isSide
        ? [[30, 40], [70, 40], [70, 60], [35, 80], [65, 80]] // strong yaw ratio = 0.5
        : [[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]];
      faces.push({
        face_id: fid,
        photo_path: photoPath,
        det_score: isHard ? Number((0.52 + rng() * 0.2).toFixed(3)) : Number((0.84 + rng() * 0.14).toFixed(3)),
        blur_score: isBlurry ? Number((18 + rng() * 24).toFixed(1)) : Number((95 + rng() * 140).toFixed(1)),
        face_size_px: isSmall ? Number((28 + rng() * 10).toFixed(1)) : Number((90 + rng() * 90).toFixed(1)),
        landmarks_5: landmarks,
        embedding: emb,
      });
      labels.set(fid, `p_${p}`);
      photoOf.set(fid, photoPath);
    }
  }

  // 25 group photos with 2 people each; second face in each group photo is blurry/hard (25 hard faces)
  for (let g = 0; g < 25; g++) {
    photoSeq += 1;
    const photoPath = `group_${String(photoSeq).padStart(3, '0')}.jpg`;
    const pA = g % numPeople;
    const pB = (g + (g < 6 ? 1 : 3)) % numPeople; // include lookalikes in group photos!
    for (let slot = 0; slot < 2; slot++) {
      const p = slot === 0 ? pA : pB;
      const isHard = slot === 1;
      const noiseScale = isHard ? 0.092 : 0.058;
      let emb = l2Normalize(prototypes[p].map((v) => v + gaussian(rng) * noiseScale));
      if (isHard && g % 4 === 0 && p < numPeople - 1) {
        emb = l2Normalize(emb.map((v, i) => v * 0.80 + prototypes[p + 1][i] * 0.60));
      }
      const fid = `f_${++fidSeq}`;
      faces.push({
        face_id: fid,
        photo_path: photoPath,
        det_score: isHard ? Number((0.54 + rng() * 0.18).toFixed(3)) : Number((0.86 + rng() * 0.12).toFixed(3)),
        blur_score: isHard ? Number((16 + rng() * 26).toFixed(1)) : Number((100 + rng() * 130).toFixed(1)),
        face_size_px: isHard ? Number((34 + rng() * 14).toFixed(1)) : Number((88 + rng() * 80).toFixed(1)),
        landmarks_5: [[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]],
        embedding: emb,
      });
      labels.set(fid, `p_${p}`);
      photoOf.set(fid, photoPath);
    }
  }

  const hardCount = faces.filter((f) => f.blur_score < 45 || f.face_size_px < 40 || f.det_score < 0.58 || (f.landmarks_5 && Math.abs(f.landmarks_5[2][0] - (f.landmarks_5[0][0] + f.landmarks_5[1][0]) * 0.5) / 40 > 0.35)).length;
  return { faces, labels, photoOf, totalPhotos: photoSeq, hardCount, numPeople };
}

/** Evaluates split people, wrongly mixed people, same-photo violations, Review count, and F1. */
function evaluate(
  clusters: EnginePersonCluster[],
  review: EngineFaceObservation[],
  labels: Map<string, string>,
  photoOf: Map<string, string>
) {
  const pred = new Map<string, string>();
  let samePhotoViolations = 0;
  let mixedClusters = 0;
  const clustersPerPerson = new Map<string, Set<string>>();

  for (const c of clusters) {
    const photos = new Set<string>();
    const gtSet = new Set<string>();
    for (const fid of c.face_ids) {
      pred.set(fid, c.cluster_id);
      const pp = photoOf.get(fid);
      if (pp) {
        if (photos.has(pp)) samePhotoViolations += 1;
        photos.add(pp);
      }
      const gt = labels.get(fid);
      if (gt) {
        gtSet.add(gt);
        const s = clustersPerPerson.get(gt) ?? new Set<string>();
        s.add(c.cluster_id);
        clustersPerPerson.set(gt, s);
      }
    }
    if (gtSet.size > 1) mixedClusters += 1;
  }

  let splitPeople = 0;
  for (const s of clustersPerPerson.values()) {
    if (s.size > 1) splitPeople += 1;
  }

  const keys = Array.from(labels.keys()).filter((k) => pred.has(k));
  let tp = 0, fp = 0, fn = 0;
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
  return {
    peopleFound: clusters.length,
    splitPeople,
    mixedClusters,
    samePhotoViolations,
    reviewCount: review.length,
    wrongMerges: fp,
    wrongSplits: fn,
    precision,
    recall,
    f1,
  };
}

/** Legacy Stage-2 (single centroid only, no yaw detection, no same-photo tracking for assigned hard faces). */
function runBeforeLegacyBlur(
  faces: EngineFaceObservation[],
  threshold: number
): { clusters: EnginePersonCluster[]; review: EngineFaceObservation[] } {
  const good: EngineFaceObservation[] = [];
  const review: EngineFaceObservation[] = [];
  for (const f of faces) {
    if (f.det_score < 0.58 || f.blur_score < 45 || f.face_size_px < 40) review.push(f);
    else good.push(f);
  }
  const stage1 = clusterByAverageLink(good, threshold, 0.58, 45, 40);
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of good) faceById.set(f.face_id, f);
  const unsure = review.filter((f) => {
    if (f.det_score < 0.5) return true;
    const vec = l2Normalize(f.embedding);
    let best: EnginePersonCluster | null = null;
    let bestSim = -1;
    let second = -1;
    for (const c of stage1.clusters) {
      let blocked = false;
      for (const mid of c.face_ids) {
        const mf = faceById.get(mid);
        if (mf && mf.photo_path === f.photo_path) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      const s = cosineSimilarity(vec, c.centroid);
      if (s > bestSim) {
        second = bestSim;
        best = c;
        bestSim = s;
      } else if (s > second) second = s;
    }
    const minAcc = threshold - 0.05;
    const ambig = second >= minAcc - 0.06 && bestSim - second < 0.07;
    if (!best || bestSim < minAcc || ambig) return true;
    best.face_ids.push(f.face_id);
    return false;
  });
  return { clusters: stage1.clusters, review: unsure };
}

const ds = makeDataset200(2026);
console.log(`SYNTHETIC DATASET (NOT real user photos): ${ds.totalPhotos} photos, ${ds.faces.length} faces, ${ds.hardCount} blurry/small/side faces, ${ds.numPeople} true people\n`);

const thresholds = [0.30, 0.35, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55, 0.60, 0.65];

console.log('Strict | Mode   | Groups | Split | Mixed | SamePh | Review | Prec   | Rec    | F1');
console.log('-------|--------|--------|-------|-------|--------|--------|--------|--------|-------');
for (const t of thresholds) {
  const bef = runBeforeLegacyBlur(ds.faces, t);
  const mb = evaluate(bef.clusters, bef.review, ds.labels, ds.photoOf);
  const aft = clusterByAverageLink(ds.faces, t, 0.58, 45, 40);
  const ma = evaluate(aft.clusters, aft.review, ds.labels, ds.photoOf);
  const row = (lbl: string, m: typeof ma) =>
    `${t.toFixed(2).padEnd(6)} | ${lbl.padEnd(6)} | ${String(m.peopleFound).padStart(6)} | ${String(m.splitPeople).padStart(5)} | ${String(m.mixedClusters).padStart(5)} | ${String(m.samePhotoViolations).padStart(6)} | ${String(m.reviewCount).padStart(6)} | ${m.precision.toFixed(4)} | ${m.recall.toFixed(4)} | ${m.f1.toFixed(4)}`;
  console.log(row('BEFORE', mb));
  console.log(row('AFTER', ma));
}

// Sanity check: confirm zero same-photo violations on an explicit dual-blurry-face group photo
const alice = { face_id: 'a1', photo_path: 'clear.jpg', det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: [1, 0, 0, 0] };
const b1 = { face_id: 'b1', photo_path: 'group_blur.jpg', det_score: 0.85, blur_score: 25, face_size_px: 60, embedding: [0.95, 0.31, 0, 0] };
const b2 = { face_id: 'b2', photo_path: 'group_blur.jpg', det_score: 0.82, blur_score: 28, face_size_px: 60, embedding: [0.94, 0.34, 0, 0] };
const chk = clusterByAverageLink([alice, b1, b2], 0.45, 0.58, 45, 40);
console.log('\nDual-blurry same-photo guard check: clusters =', chk.clusters.map((c) => c.face_ids), 'review =', chk.review.map((f) => f.face_id));
const hasViolation = chk.clusters.some((c) => {
  const ps = c.face_ids.map((id) => [alice, b1, b2].find((f) => f.face_id === id)?.photo_path);
  return new Set(ps).size !== ps.length;
});
console.log('Same-photo violation present?', hasViolation);
