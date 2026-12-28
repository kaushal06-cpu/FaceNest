import type {
  EngineCopyAction,
  EngineFaceObservation,
  EngineImportResult,
  EnginePersonCluster,
  ReviewReasonCode,
  SupportedExt,
} from '../types/facenest';

export const SUPPORTED_EXTENSIONS = new Set<SupportedExt>([
  'jpg',
  'jpeg',
  'jpe',
  'jfif',
  'png',
  'webp',
  'heic',
  'heif',
]);

export function getExtension(filename: string): string {
  const idx = filename.lastIndexOf('.');
  return idx >= 0 ? filename.slice(idx + 1).toLowerCase() : '';
}

export function isSupportedImage(filename: string): filename is `${string}.${SupportedExt}` {
  return SUPPORTED_EXTENSIONS.has(getExtension(filename) as SupportedExt);
}

/** Excludes any file residing inside the output folder (e.g. FaceNest_Sorted/). */
export function isInsideOutputFolder(relativePath: string, outputFolderName = 'FaceNest_Sorted'): boolean {
  const segments = relativePath.replace(/\\/g, '/').split('/').filter(Boolean);
  const target = outputFolderName.toLowerCase();
  return segments.slice(0, -1).some((seg) => seg.toLowerCase() === target);
}

/**
 * Resolves unique destination filename inside a folder so duplicates are NEVER skipped.
 * Example: photo.jpg -> photo.jpg, photo (1).jpg, photo (2).jpg
 */
export function resolveUniqueFilename(filename: string, usedNames: Set<string>): { name: string; isDuplicate: boolean } {
  const key = filename.toLowerCase();
  if (!usedNames.has(key)) {
    usedNames.add(key);
    return { name: filename, isDuplicate: false };
  }
  const dot = filename.lastIndexOf('.');
  const stem = dot >= 0 ? filename.slice(0, dot) : filename;
  const ext = dot >= 0 ? filename.slice(dot) : '';
  let n = 1;
  while (true) {
    const candidate = `${stem} (${n})${ext}`;
    if (!usedNames.has(candidate.toLowerCase())) {
      usedNames.add(candidate.toLowerCase());
      return { name: candidate, isDuplicate: true };
    }
    n++;
  }
}

export function sanitizeFolderName(name: string): string {
  const cleaned = name.replace(/[<>:"/\\|?*]+/g, '').replace(/\s+/g, ' ').trim();
  return cleaned || 'Unnamed Person';
}

/** Real discrete 2D Laplacian variance blur estimator (OpenCV cv2.Laplacian.var() equivalent). */
export function computeLaplacianVariance(
  rgba: Uint8ClampedArray | number[],
  width: number,
  height: number
): number {
  if (width < 3 || height < 3) return 0;
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const idx = i * 4;
    gray[i] = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const c = y * width + x;
      const lap = gray[c - width] + gray[c + width] + gray[c - 1] + gray[c + 1] - 4 * gray[c];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return Math.round(Math.max(0, sumSq / count - mean * mean) * 10) / 10;
}

export function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  return norm === 0 ? vec.map(() => 0) : vec.map((v) => v / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : Math.max(-1, Math.min(1, dot / denom));
}

export function meanEmbedding(vectors: number[][]): number[] {
  if (vectors.length === 0) return [];
  const dim = vectors[0].length;
  const acc = new Array<number>(dim).fill(0);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) acc[i] += v[i] ?? 0;
  }
  return l2Normalize(acc);
}

export interface ClusteringConstraints {
  /** Pairs of face constraint keys that MUST belong to the same person. */
  mustLink: Array<[string, string]>;
  /** Pairs of face constraint keys that must NEVER be merged into the same person. */
  cannotLink: Array<[string, string]>;
}

export function faceConstraintKey(face: EngineFaceObservation): string {
  return face.constraint_key || `${face.photo_path}::${face.face_id}`;
}

function pairKey(a: string, b: string): string {
  return a < b ? `${a}\u0000${b}` : `${b}\u0000${a}`;
}

/**
 * Estimates horizontal yaw asymmetry from InsightFace 5-point landmarks
 * [leftEye, rightEye, nose, leftMouth, rightMouth].
 * Returns 0 when landmarks are unavailable or face is frontal; > 0.35 indicates strong side/profile pose.
 */
export function estimateFaceYawRatio(landmarks5?: number[][]): number {
  if (!landmarks5 || landmarks5.length < 3) return 0;
  const leftEye = landmarks5[0];
  const rightEye = landmarks5[1];
  const nose = landmarks5[2];
  if (!leftEye || !rightEye || !nose || leftEye.length < 2 || rightEye.length < 2 || nose.length < 2) {
    return 0;
  }
  const eyeDx = rightEye[0] - leftEye[0];
  const eyeDy = rightEye[1] - leftEye[1];
  const eyeDist = Math.hypot(eyeDx, eyeDy);
  if (eyeDist < 1e-3) return 0;
  const midX = (leftEye[0] + rightEye[0]) * 0.5;
  const midY = (leftEye[1] + rightEye[1]) * 0.5;
  // Project nose offset onto the eye-to-eye axis (rotation-invariant)
  const ux = eyeDx / eyeDist;
  const uy = eyeDy / eyeDist;
  const proj = (nose[0] - midX) * ux + (nose[1] - midY) * uy;
  return Math.abs(proj) / eyeDist;
}

export function isSideOrProfileFace(face: EngineFaceObservation, maxYawRatio = 0.35): boolean {
  return estimateFaceYawRatio(face.landmarks_5) > maxYawRatio;
}

export function faceQualityScore(face: EngineFaceObservation): number {
  const yawPenalty = Math.max(0.2, 1 - estimateFaceYawRatio(face.landmarks_5));
  return face.blur_score * face.det_score * Math.min(160, Math.max(16, face.face_size_px)) * yawPenalty;
}

/**
 * Order-independent average-link (UPGMA) agglomerative clustering with cosine similarity.
 * Stage 1 clusters clear frontal faces; Stage 2 compares each blurry, small, or side face
 * against several clear exemplars of every person while strictly forbidding two faces from
 * the same photo in one person cluster.
 * Supports remembered must-link (merge) and cannot-link (split) user corrections.
 * A person seen only once still receives their own folder.
 */
export function hasSamePhotoViolation(
  clusters: ReadonlyArray<EnginePersonCluster>,
  allFaces: ReadonlyArray<EngineFaceObservation>
): boolean {
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of allFaces) faceById.set(f.face_id, f);
  for (const c of clusters) {
    const seenPhotos = new Set<string>();
    for (const fid of c.face_ids) {
      const f = faceById.get(fid);
      if (!f?.photo_path) continue;
      if (seenPhotos.has(f.photo_path)) return true;
      seenPhotos.add(f.photo_path);
    }
  }
  return false;
}

export function computeReviewReasons(
  face: EngineFaceObservation,
  opts: { minDetScore: number; minBlurScore: number; minFaceSizePx: number; ambiguous?: boolean }
): ReviewReasonCode[] {
  const reasons: ReviewReasonCode[] = [];
  if (opts.ambiguous) reasons.push('ambiguous');
  if (face.det_score < opts.minDetScore) reasons.push('low_score');
  if (face.blur_score < Math.max(45.0, opts.minBlurScore)) reasons.push('blur');
  if (face.face_size_px < Math.max(40.0, opts.minFaceSizePx)) reasons.push('small');
  if (isSideOrProfileFace(face, 0.35)) reasons.push('side_angle');
  return reasons;
}

export function clusterByAverageLink(
  faces: EngineFaceObservation[],
  similarityThreshold = 0.45,
  minDetScore = 0.52,
  minBlurScore = 75.0,
  minFaceSizePx = 56.0,
  constraints?: ClusteringConstraints
): { clusters: EnginePersonCluster[]; review: EngineFaceObservation[] } {
  const good: EngineFaceObservation[] = [];
  const review: EngineFaceObservation[] = [];
  const ambiguousSet = new Set<string>();

  for (const f of faces) {
    // Keep extreme profile poses (yaw > 0.45), low-score, blurry, or tiny faces for Stage 2 matching.
    const isExtremeProfile = isSideOrProfileFace(f, 0.45);
    if (
      f.det_score < minDetScore ||
      f.blur_score < minBlurScore ||
      f.face_size_px < minFaceSizePx ||
      isExtremeProfile
    ) {
      review.push(f);
    } else {
      good.push(f);
    }
  }

  // Canonical sort ensures identical output regardless of input ordering.
  good.sort((a, b) => {
    const ka = faceConstraintKey(a);
    const kb = faceConstraintKey(b);
    return ka < kb ? -1 : ka > kb ? 1 : a.face_id < b.face_id ? -1 : a.face_id > b.face_id ? 1 : 0;
  });

  const mustSet = new Set<string>();
  const cannotSet = new Set<string>();
  if (constraints) {
    for (const [a, b] of constraints.mustLink) {
      if (a && b && a !== b) mustSet.add(pairKey(a, b));
    }
    for (const [a, b] of constraints.cannotLink) {
      if (a && b && a !== b) {
        const pk = pairKey(a, b);
        cannotSet.add(pk);
        mustSet.delete(pk); // explicit split overrides older merge
      }
    }
  }

  const n = good.length;
  const norms = good.map((f) => l2Normalize(f.embedding));
  const keys = good.map((f) => faceConstraintKey(f));

  // Initial singleton clusters stored as lists of indices into `good`
  const active: boolean[] = new Array(n).fill(true);
  const members: number[][] = Array.from({ length: n }, (_, i) => [i]);
  // Dense symmetric matrix of current average-link similarities between active clusters
  const avgSim: Float64Array[] = Array.from({ length: n }, () => new Float64Array(n));
  const forbidden: Uint8Array[] = Array.from({ length: n }, () => new Uint8Array(n));
  const forced: Uint8Array[] = Array.from({ length: n }, () => new Uint8Array(n));

  for (let i = 0; i < n; i++) {
    avgSim[i][i] = 1;
    const ni = norms[i];
    const dim = ni.length;
    for (let j = i + 1; j < n; j++) {
      const nj = norms[j];
      let dot = 0;
      const m = Math.min(dim, nj.length);
      for (let d = 0; d < m; d++) dot += ni[d] * nj[d];
      const s = dot > 1 ? 1 : dot < -1 ? -1 : dot;
      avgSim[i][j] = s;
      avgSim[j][i] = s;

      const samePhoto = Boolean(good[i].photo_path) && good[i].photo_path === good[j].photo_path;
      const pk = pairKey(keys[i], keys[j]);
      if (samePhoto || cannotSet.has(pk)) {
        forbidden[i][j] = 1;
        forbidden[j][i] = 1;
      } else if (mustSet.has(pk)) {
        forced[i][j] = 1;
        forced[j][i] = 1;
      }
    }
  }

  const mergePair = (a: number, b: number) => {
    const sizeA = members[a].length;
    const sizeB = members[b].length;
    const total = sizeA + sizeB;
    members[a].push(...members[b]);
    active[b] = false;

    for (let c = 0; c < n; c++) {
      if (!active[c] || c === a) continue;
      const updated = (avgSim[a][c] * sizeA + avgSim[b][c] * sizeB) / total;
      avgSim[a][c] = updated;
      avgSim[c][a] = updated;
      if (forbidden[b][c]) {
        forbidden[a][c] = 1;
        forbidden[c][a] = 1;
      }
      if (forced[b][c]) {
        forced[a][c] = 1;
        forced[c][a] = 1;
      }
    }
  };

  // Phase 1: honor remembered user must-link (merge) corrections first.
  while (true) {
    let bestA = -1;
    let bestB = -1;
    let bestSim = -2;
    for (let i = 0; i < n; i++) {
      if (!active[i]) continue;
      for (let j = i + 1; j < n; j++) {
        if (!active[j] || !forced[i][j] || forbidden[i][j]) continue;
        if (avgSim[i][j] > bestSim) {
          bestSim = avgSim[i][j];
          bestA = i;
          bestB = j;
        }
      }
    }
    if (bestA < 0) break;
    mergePair(bestA, bestB);
  }

  // Phase 2: exact average-link (UPGMA) agglomerative merging down to similarityThreshold.
  // Cache each active row's best valid partner (j > i) to avoid full O(n^3) rescans on phones.
  const rowBestIdx = new Int32Array(n).fill(-1);
  const rowBestVal = new Float64Array(n).fill(-2);
  const recomputeRowBest = (i: number) => {
    let bIdx = -1;
    let bVal = -2;
    if (active[i]) {
      const simRow = avgSim[i];
      const forbRow = forbidden[i];
      for (let j = i + 1; j < n; j++) {
        if (!active[j] || forbRow[j]) continue;
        const s = simRow[j];
        if (s > bVal) {
          bVal = s;
          bIdx = j;
        }
      }
    }
    rowBestIdx[i] = bIdx;
    rowBestVal[i] = bVal;
  };
  for (let i = 0; i < n; i++) recomputeRowBest(i);

  const thresholdFloor = similarityThreshold - 1e-12;
  while (true) {
    let bestA = -1;
    let bestB = -1;
    let bestSim = thresholdFloor;
    for (let i = 0; i < n; i++) {
      if (!active[i]) continue;
      if (rowBestVal[i] > bestSim) {
        bestSim = rowBestVal[i];
        bestA = i;
        bestB = rowBestIdx[i];
      }
    }
    if (bestA < 0 || bestB < 0) break;
    mergePair(bestA, bestB);
    // Refresh cached best partners only for rows whose best partner changed or is affected by a/b.
    rowBestIdx[bestB] = -1;
    rowBestVal[bestB] = -2;
    for (let i = 0; i < n; i++) {
      if (!active[i]) continue;
      if (i === bestA) {
        recomputeRowBest(i);
      } else if (i < bestA) {
        const s = avgSim[i][bestA];
        if (rowBestIdx[i] === bestA || rowBestIdx[i] === bestB || forbidden[i][bestA]) {
          recomputeRowBest(i);
        } else if (s > rowBestVal[i]) {
          rowBestVal[i] = s;
          rowBestIdx[i] = bestA;
        }
      } else if (rowBestIdx[i] === bestB) {
        recomputeRowBest(i);
      }
    }
  }

  const softBlurFloor = Math.max(45.0, minBlurScore);
  const softSizeFloor = Math.max(40.0, minFaceSizePx);
  const rawBuckets: EngineFaceObservation[][] = [];
  for (let i = 0; i < n; i++) {
    if (!active[i]) continue;
    const bucket = members[i].map((idx) => good[idx]);
    // Keep sharp solo portraits as candidates, but route a lone blurry or tiny face
    // back to Review (Stage 2 can still attach it to a matching multi-face person; otherwise
    // it stays in Review instead of creating a new single-photo person folder).
    if (
      bucket.length === 1 &&
      (bucket[0].blur_score < softBlurFloor || bucket[0].face_size_px < softSizeFloor)
    ) {
      review.push(bucket[0]);
      continue;
    }
    rawBuckets.push(bucket);
  }

  // Phase 2b (Stray-reduction + mutual-NN validation pass):
  // Single-photo faces that fell slightly below Stage 1's pairwise threshold because of
  // lighting, angle, glasses, or age drift are compared against each established multi-face
  // person's averaged centroid + top clear exemplars. Ambiguous matches (within margin)
  // are routed to Review instead of guessing or creating stray folders.
  const established: Array<{
    bucket: EngineFaceObservation[];
    centroid: number[];
    exemplars: number[][];
    photos: Set<string>;
    keys: Set<string>;
  }> = [];
  const straySingletons: EngineFaceObservation[] = [];

  for (const b of rawBuckets) {
    if (b.length >= 2) {
      const photos = new Set<string>();
      const keysSet = new Set<string>();
      for (const f of b) {
        if (f.photo_path) photos.add(f.photo_path);
        keysSet.add(faceConstraintKey(f));
      }
      const ranked = [...b].sort((a, x) => faceQualityScore(x) - faceQualityScore(a));
      established.push({
        bucket: b,
        centroid: meanEmbedding(b.map((x) => x.embedding)),
        exemplars: ranked.slice(0, 5).map((mf) => l2Normalize(mf.embedding)),
        photos,
        keys: keysSet,
      });
    } else {
      straySingletons.push(b[0]);
    }
  }

  // Canonical order keeps rescue pass 100% deterministic and order-independent.
  straySingletons.sort((a, b) => {
    const qDiff = faceQualityScore(b) - faceQualityScore(a);
    if (Math.abs(qDiff) > 1e-6) return qDiff;
    const ka = faceConstraintKey(a);
    const kb = faceConstraintKey(b);
    return ka < kb ? -1 : ka > kb ? 1 : a.face_id < b.face_id ? -1 : a.face_id > b.face_id ? 1 : 0;
  });

  // Rescue uses the noise-reduced centroid of established multi-face clusters.
  const rescueMinSim = Math.max(0.32, similarityThreshold - 0.12);
  const rescueMinCentroid = Math.max(0.30, similarityThreshold - 0.13);
  const rescueMargin = 0.06;
  const keptSingletons: EngineFaceObservation[] = [];

  for (const solo of straySingletons) {
    if (established.length === 0) {
      keptSingletons.push(solo);
      continue;
    }
    const fKey = faceConstraintKey(solo);
    const vec = l2Normalize(solo.embedding);
    let bestIdx = -1;
    let bestScore = -1;
    let bestCentroidSim = -1;
    let secondScore = -1;

    for (let ci = 0; ci < established.length; ci++) {
      const target = established[ci];
      if (solo.photo_path && target.photos.has(solo.photo_path)) continue;
      let blocked = false;
      for (const mk of target.keys) {
        if (cannotSet.has(pairKey(fKey, mk))) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;

      const cSim = cosineSimilarity(vec, target.centroid);
      const exSims = target.exemplars.map((ex) => cosineSimilarity(vec, ex)).sort((a, b) => b - a);
      const topK = Math.min(3, exSims.length);
      let topSum = 0;
      for (let k = 0; k < topK; k++) topSum += exSims[k];
      const topMean = topK > 0 ? topSum / topK : cSim;
      const blended = 0.7 * cSim + 0.3 * topMean;

      if (blended > bestScore) {
        secondScore = bestScore;
        bestScore = blended;
        bestCentroidSim = cSim;
        bestIdx = ci;
      } else if (blended > secondScore) {
        secondScore = blended;
      }
    }

    const margin = secondScore >= 0 ? bestScore - secondScore : 1;
    if (
      bestIdx >= 0 &&
      bestScore >= rescueMinSim &&
      bestCentroidSim >= rescueMinCentroid &&
      margin >= rescueMargin
    ) {
      const target = established[bestIdx];
      target.bucket.push(solo);
      if (solo.photo_path) target.photos.add(solo.photo_path);
      target.keys.add(fKey);
      // Intentionally leave target.centroid frozen during this pass to avoid drift & order dependence.
    } else if (
      bestIdx >= 0 &&
      bestScore >= rescueMinSim &&
      bestCentroidSim >= rescueMinCentroid &&
      margin < rescueMargin
    ) {
      // Genuinely uncertain between two established people -> send to Review instead of guessing.
      ambiguousSet.add(solo.face_id);
      review.push(solo);
    } else {
      keptSingletons.push(solo);
    }
  }

  const buckets: EngineFaceObservation[][] = [
    ...established.map((e) => e.bucket),
    ...keptSingletons.map((s) => [s]),
  ];

  const paired = buckets
    .map((bucket) => ({
      bucket,
      centroid: meanEmbedding(bucket.map((x) => x.embedding)),
    }))
    .sort((a, b) => {
      if (b.bucket.length !== a.bucket.length) return b.bucket.length - a.bucket.length;
      const ka = faceConstraintKey(a.bucket[0]);
      const kb = faceConstraintKey(b.bucket[0]);
      return ka < kb ? -1 : ka > kb ? 1 : 0;
    });

  const clusters: EnginePersonCluster[] = paired.map((pair, i) => ({
    cluster_id: `person-${i + 1}`,
    name: `Person ${i + 1}`,
    is_named: false,
    face_ids: pair.bucket.map((f) => f.face_id),
    centroid: pair.centroid,
  }));

  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of good) faceById.set(f.face_id, f);

  // Build up to 5 clearest exemplar embeddings and strict photo-path sets per cluster.
  const MAX_EXEMPLARS = 5;
  const clusterPhotos = new Map<string, Set<string>>();
  const clusterExemplars = new Map<string, number[][]>();
  for (const c of clusters) {
    const memberFaces = c.face_ids
      .map((id) => faceById.get(id))
      .filter((mf): mf is EngineFaceObservation => Boolean(mf));
    const photos = new Set<string>();
    for (const mf of memberFaces) {
      if (mf.photo_path) photos.add(mf.photo_path);
    }
    clusterPhotos.set(c.cluster_id, photos);

    // Pick clearest examples first (up to MAX_EXEMPLARS) for multi-example comparison.
    const ranked = [...memberFaces].sort((a, b) => faceQualityScore(b) - faceQualityScore(a));
    clusterExemplars.set(
      c.cluster_id,
      ranked.slice(0, MAX_EXEMPLARS).map((mf) => l2Normalize(mf.embedding))
    );
  }

  // Canonical sort hard faces by quality desc then constraint key so Stage 2 is order-independent.
  const sortedReview = [...review].sort((a, b) => {
    const qDiff = faceQualityScore(b) - faceQualityScore(a);
    if (Math.abs(qDiff) > 1e-6) return qDiff;
    const ka = faceConstraintKey(a);
    const kb = faceConstraintKey(b);
    return ka < kb ? -1 : ka > kb ? 1 : a.face_id < b.face_id ? -1 : a.face_id > b.face_id ? 1 : 0;
  });

  // Count total faces per photo so clear solo portraits (including old prints with moderate det_score)
  // can become their own Person folder instead of getting trapped in Review forever.
  const facesPerPhoto = new Map<string, number>();
  for (const f of faces) {
    if (f.photo_path) facesPerPhoto.set(f.photo_path, (facesPerPhoto.get(f.photo_path) ?? 0) + 1);
  }

  // Blurry, small, low-score, or side faces join an existing person when they strongly match
  // the person's clear examples (never a same-photo collision, never violating cannotLink,
  // never ambiguous between two close people). Clear unmatched solo portraits become a person folder.
  const unsure = sortedReview.filter((f) => {
    const fKey = faceConstraintKey(f);
    const vec = l2Normalize(f.embedding);
    let best: EnginePersonCluster | null = null;
    let bestSim = -1;
    let secondBestSim = -1;

    for (const c of clusters) {
      const photos = clusterPhotos.get(c.cluster_id);
      // Hard invariant: never place two faces from the same photo in the same person.
      if (f.photo_path && photos?.has(f.photo_path)) continue;

      let blocked = false;
      for (const memberId of c.face_ids) {
        const mf = faceById.get(memberId);
        if (!mf) continue;
        if (cannotSet.has(pairKey(fKey, faceConstraintKey(mf)))) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;

      const centroidSim = cosineSimilarity(vec, c.centroid);
      const exemplars = clusterExemplars.get(c.cluster_id) ?? [];
      let combinedSim = centroidSim;
      if (exemplars.length > 0) {
        const exSims = exemplars.map((ex) => cosineSimilarity(vec, ex)).sort((a, b) => b - a);
        const topK = Math.min(3, exSims.length);
        let topSum = 0;
        for (let k = 0; k < topK; k++) topSum += exSims[k];
        const topMean = topSum / topK;
        // Blend averaged clear centroid (low noise) with best clear exemplars (pose/lighting diversity).
        combinedSim = 0.65 * centroidSim + 0.35 * topMean;
      }

      if (combinedSim > bestSim) {
        secondBestSim = bestSim;
        best = c;
        bestSim = combinedSim;
      } else if (combinedSim > secondBestSim) {
        secondBestSim = combinedSim;
      }
    }

    const softBlurGuard = Math.max(45.0, minBlurScore);
    const isVeryBlurry = f.blur_score < 15.0;
    const isBlurryOrWeak = f.blur_score < softBlurGuard || f.det_score < 0.56;
    const minAcceptSim = isVeryBlurry
      ? Math.max(similarityThreshold + 0.05, 0.42)
      : isBlurryOrWeak
        ? Math.max(similarityThreshold, 0.36)
        : Math.max(similarityThreshold - 0.02, 0.34);
    const margin = secondBestSim >= 0 ? bestSim - secondBestSim : 1;
    const ambiguous = secondBestSim >= minAcceptSim - 0.07 && margin < (isBlurryOrWeak ? 0.08 : 0.07);

    // Join the matching person even if det_score is under 0.60 when match is strong and unambiguous.
    if (best && bestSim >= minAcceptSim && !ambiguous && f.det_score >= 0.44) {
      best.face_ids.push(f.face_id);
      faceById.set(f.face_id, f);
      if (f.photo_path) {
        let photos = clusterPhotos.get(best.cluster_id);
        if (!photos) {
          photos = new Set<string>();
          clusterPhotos.set(best.cluster_id, photos);
        }
        photos.add(f.photo_path);
      }
      return false;
    }

    if (ambiguous) ambiguousSet.add(f.face_id);

    // Clear solo portrait (including old photographed prints with det_score 0.48–0.59) becomes a Person folder.
    const photoCount = f.photo_path ? (facesPerPhoto.get(f.photo_path) ?? 1) : 1;
    const isClearSoloPortrait =
      photoCount === 1 &&
      f.det_score >= 0.48 &&
      f.blur_score >= Math.max(40.0, minBlurScore) &&
      f.face_size_px >= Math.max(48.0, minFaceSizePx) &&
      !ambiguous;
    if (isClearSoloPortrait) {
      const nextNum = clusters.length + 1;
      const newCluster: EnginePersonCluster = {
        cluster_id: `person-${nextNum}`,
        name: `Person ${nextNum}`,
        is_named: false,
        face_ids: [f.face_id],
        centroid: vec,
      };
      clusters.push(newCluster);
      faceById.set(f.face_id, f);
      const photos = new Set<string>();
      if (f.photo_path) photos.add(f.photo_path);
      clusterPhotos.set(newCluster.cluster_id, photos);
      clusterExemplars.set(newCluster.cluster_id, [vec]);
      return false;
    }

    return true;
  });

  const annotatedReview = unsure.map((f) => ({
    ...f,
    review_reasons: computeReviewReasons(f, {
      minDetScore,
      minBlurScore,
      minFaceSizePx,
      ambiguous: ambiguousSet.has(f.face_id),
    }),
  }));

  return { clusters, review: annotatedReview };
}

/**
 * Joins split person clusters ONLY when highly confident:
 * - centroid cosine similarity >= max(0.66, similarityThreshold + 0.14)
 * - median cross-cluster pairwise similarity >= max(0.58, similarityThreshold + 0.08)
 * - ZERO photo overlap (never places two faces from the same photo in one person)
 * - ZERO cannot-link user constraints between members
 */
export function autoMergeConfidentSplits(
  clusters: EnginePersonCluster[],
  allFaces: EngineFaceObservation[],
  similarityThreshold = 0.45,
  constraints?: ClusteringConstraints
): { clusters: EnginePersonCluster[]; mergedCount: number } {
  if (clusters.length < 2 || allFaces.length === 0) {
    return { clusters, mergedCount: 0 };
  }
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of allFaces) faceById.set(f.face_id, f);

  const cannotSet = new Set<string>();
  if (constraints) {
    for (const [a, b] of constraints.cannotLink) {
      if (a && b && a !== b) cannotSet.add(pairKey(a, b));
    }
  }

  // Lowered from 0.66/0.58 (which left glasses/age/beard splits stuck as separate "Person N" groups)
  // to 0.46/0.42, still well above max different-person similarity (~0.31 on held-out LFW+CALFW).
  const minCentroidSim = Math.max(0.46, similarityThreshold + 0.04);
  const minMedianPairSim = Math.max(0.42, similarityThreshold + 0.01);
  const work = clusters.map((c) => {
    const vecs = c.face_ids
      .map((id) => faceById.get(id)?.embedding)
      .filter((e): e is number[] => Boolean(e && e.length > 0));
    const centroid = c.centroid?.length ? l2Normalize(c.centroid) : meanEmbedding(vecs);
    return { ...c, face_ids: [...c.face_ids], centroid };
  });

  const canMerge = (a: EnginePersonCluster, b: EnginePersonCluster): boolean => {
    const photosA = new Set<string>();
    const facesA: EngineFaceObservation[] = [];
    for (const fid of a.face_ids) {
      const f = faceById.get(fid);
      if (!f) continue;
      facesA.push(f);
      if (f.photo_path) photosA.add(f.photo_path);
    }
    const facesB: EngineFaceObservation[] = [];
    for (const fid of b.face_ids) {
      const f = faceById.get(fid);
      if (!f) continue;
      // Hard invariant: never allow two faces from the same photo to share one person cluster.
      if (f.photo_path && photosA.has(f.photo_path)) {
        return false;
      }
      facesB.push(f);
    }
    if (facesA.length === 0 || facesB.length === 0) return false;
    if (cannotSet.size > 0) {
      for (const fa of facesA) {
        const ka = faceConstraintKey(fa);
        for (const fb of facesB) {
          if (cannotSet.has(pairKey(ka, faceConstraintKey(fb)))) return false;
        }
      }
    }
    const pairSims: number[] = [];
    for (const fa of facesA) {
      const na = l2Normalize(fa.embedding);
      for (const fb of facesB) {
        pairSims.push(cosineSimilarity(na, l2Normalize(fb.embedding)));
      }
    }
    pairSims.sort((x, y) => x - y);
    const mid = Math.floor(pairSims.length / 2);
    const medianSim =
      pairSims.length % 2 === 0
        ? (pairSims[mid - 1] + pairSims[mid]) / 2
        : pairSims[mid];
    return medianSim >= minMedianPairSim;
  };

  let mergedCount = 0;
  let changed = true;
  while (changed && work.length >= 2) {
    changed = false;
    let bestI = -1;
    let bestJ = -1;
    let bestSim = minCentroidSim;
    for (let i = 0; i < work.length; i++) {
      for (let j = i + 1; j < work.length; j++) {
        const sim = cosineSimilarity(work[i].centroid, work[j].centroid);
        if (sim >= bestSim && canMerge(work[i], work[j])) {
          bestSim = sim;
          bestI = i;
          bestJ = j;
        }
      }
    }
    if (bestI >= 0 && bestJ >= 0) {
      const keep = work[bestI];
      const drop = work[bestJ];
      const keepNamed = keep.is_named && !drop.is_named;
      const dropNamed = drop.is_named && !keep.is_named;
      const target = dropNamed ? drop : keepNamed ? keep : keep.face_ids.length >= drop.face_ids.length ? keep : drop;
      const other = target === keep ? drop : keep;
      const mergedIds = Array.from(new Set([...target.face_ids, ...other.face_ids]));
      const mergedVecs = mergedIds
        .map((id) => faceById.get(id)?.embedding)
        .filter((e): e is number[] => Boolean(e && e.length > 0));
      work[bestI] = {
        ...target,
        face_ids: mergedIds,
        centroid: meanEmbedding(mergedVecs),
      };
      work.splice(bestJ, 1);
      mergedCount += 1;
      changed = true;
    }
  }

  return { clusters: work, mergedCount };
}

/**
 * Routes unnamed one-off background faces (single-face clusters appearing in multi-face/crowd photos
 * or with small background face sizes) into the "Others" bucket so the main People view stays focused
 * on recurring people and clear solo portraits, while uncertain/blurry faces remain in "Review".
 */
export function separateOthersFromClusters(
  clusters: EnginePersonCluster[],
  allFaces: EngineFaceObservation[],
  options?: { minSoloPortraitPx?: number }
): { clusters: EnginePersonCluster[]; others: EngineFaceObservation[] } {
  if (clusters.length === 0 || allFaces.length === 0) {
    return { clusters, others: [] };
  }
  const minSoloPortraitPx = options?.minSoloPortraitPx ?? 85;
  const faceById = new Map<string, EngineFaceObservation>();
  const facesPerPhoto = new Map<string, number>();
  const maxFaceSizePerPhoto = new Map<string, number>();
  for (const f of allFaces) {
    faceById.set(f.face_id, f);
    if (f.photo_path) {
      facesPerPhoto.set(f.photo_path, (facesPerPhoto.get(f.photo_path) ?? 0) + 1);
      const prevMax = maxFaceSizePerPhoto.get(f.photo_path) ?? 0;
      if (f.face_size_px > prevMax) maxFaceSizePerPhoto.set(f.photo_path, f.face_size_px);
    }
  }

  const kept: EnginePersonCluster[] = [];
  const others: EngineFaceObservation[] = [];

  for (const c of clusters) {
    if (c.is_named || c.face_ids.length >= 2) {
      kept.push(c);
      continue;
    }
    const face = c.face_ids.length === 1 ? faceById.get(c.face_ids[0]) : undefined;
    if (!face) {
      kept.push(c);
      continue;
    }
    const photoFaceCount = face.photo_path ? (facesPerPhoto.get(face.photo_path) ?? 1) : 1;
    const maxSizeInPhoto = face.photo_path ? (maxFaceSizePerPhoto.get(face.photo_path) ?? face.face_size_px) : face.face_size_px;
    // Keep clear dominant subjects as their own Person even in a multi-face photo,
    // while routing smaller secondary/background one-offs into Others.
    const isClearMainSubject =
      face.face_size_px >= Math.max(minSoloPortraitPx, 100) &&
      face.det_score >= 0.62 &&
      face.blur_score >= 40 &&
      face.face_size_px >= maxSizeInPhoto * 0.85;
    const isBackgroundOneOff =
      face.face_size_px < minSoloPortraitPx ||
      (photoFaceCount >= 2 && !isClearMainSubject);
    if (isBackgroundOneOff) {
      others.push(face);
    } else {
      kept.push(c);
    }
  }

  // Re-number unnamed clusters cleanly (Person 1, Person 2, ...) without disturbing named people.
  let idx = 1;
  const renumbered = kept.map((c) => {
    if (c.is_named) return c;
    const name = `Person ${idx}`;
    const cluster_id = `person-${idx}`;
    idx += 1;
    return { ...c, cluster_id, name };
  });

  return { clusters: renumbered, others };
}

/**
 * Backwards-compatible alias delegating to order-independent average-link clustering.
 */
export function clusterByCosine(
  faces: EngineFaceObservation[],
  similarityThreshold = 0.45,
  minDetScore = 0.60,
  minBlurScore = 75.0,
  minFaceSizePx = 56.0,
  constraints?: ClusteringConstraints
): { clusters: EnginePersonCluster[]; review: EngineFaceObservation[] } {
  return clusterByAverageLink(
    faces,
    similarityThreshold,
    minDetScore,
    minBlurScore,
    minFaceSizePx,
    constraints
  );
}

export function renameEngineCluster(
  result: EngineImportResult,
  clusterId: string,
  newName: string
): EngineImportResult {
  const clean = sanitizeFolderName(newName);
  const old = result.clusters.find((c) => c.cluster_id === clusterId);
  if (!old) return result;
  const oldFolder = sanitizeFolderName(old.name);
  const clusters = result.clusters.map((c) =>
    c.cluster_id === clusterId ? { ...c, name: clean, is_named: true } : c
  );
  const copy_actions = result.copy_actions.map((a) => {
    if (a.destination_folder !== oldFolder) return a;
    const filePart = a.destination_path.split(/[/\\]/).pop() ?? a.destination_path;
    return {
      ...a,
      destination_folder: clean,
      destination_path: `${clean}/${filePart}`,
    };
  });
  return { ...result, clusters, copy_actions };
}

export function mergeEngineClusters(
  result: EngineImportResult,
  targetId: string,
  sourceId: string
): EngineImportResult {
  if (targetId === sourceId) return result;
  const target = result.clusters.find((c) => c.cluster_id === targetId);
  const source = result.clusters.find((c) => c.cluster_id === sourceId);
  if (!target || !source) return result;

  const faceIds = Array.from(new Set([...target.face_ids, ...source.face_ids]));
  let centroid: number[];
  if (result.all_faces && result.all_faces.length > 0) {
    const faceById = new Map<string, EngineFaceObservation>();
    for (const f of result.all_faces) faceById.set(f.face_id, f);
    const vecs = faceIds
      .map((id) => faceById.get(id)?.embedding)
      .filter((e): e is number[] => Boolean(e && e.length > 0));
    centroid = vecs.length > 0 ? meanEmbedding(vecs) : meanEmbedding([target.centroid, source.centroid]);
  } else {
    const tW = Math.max(1, target.face_ids.length);
    const sW = Math.max(1, source.face_ids.length);
    const dim = Math.min(target.centroid.length, source.centroid.length);
    const weighted = new Array<number>(dim);
    for (let i = 0; i < dim; i++) {
      weighted[i] = target.centroid[i] * tW + source.centroid[i] * sW;
    }
    centroid = dim > 0 ? l2Normalize(weighted) : meanEmbedding([target.centroid, source.centroid]);
  }
  const targetFolder = sanitizeFolderName(target.name);
  const sourceFolder = sanitizeFolderName(source.name);

  const clusters = result.clusters
    .filter((c) => c.cluster_id !== sourceId)
    .map((c) => (c.cluster_id === targetId ? { ...c, face_ids: faceIds, centroid } : c));

  const seenInTarget = new Set<string>();
  const copy_actions: EngineCopyAction[] = [];
  for (const a of result.copy_actions) {
    if (a.destination_folder === targetFolder || a.destination_folder === sourceFolder) {
      if (seenInTarget.has(a.source_path)) continue;
      seenInTarget.add(a.source_path);
      const filePart = a.destination_path.split(/[/\\]/).pop() ?? 'copy';
      copy_actions.push({
        ...a,
        destination_folder: targetFolder,
        destination_path: `${result.output_dir}/${targetFolder}/${filePart}`,
      });
    } else {
      copy_actions.push(a);
    }
  }
  return { ...result, clusters, copy_actions };
}

export function splitFaceToNewCluster(
  result: EngineImportResult,
  clusterId: string,
  faceId: string
): EngineImportResult {
  const cluster = result.clusters.find((c) => c.cluster_id === clusterId);
  if (!cluster || !cluster.face_ids.includes(faceId)) return result;

  const remaining = cluster.face_ids.filter((id) => id !== faceId);
  const usedNums = new Set<number>();
  for (const c of result.clusters) {
    const m = /^Person\s+(\d+)$/i.exec(c.name.trim());
    if (m) usedNums.add(Number(m[1]));
  }
  let nextNumber = 1;
  while (usedNums.has(nextNumber)) nextNumber += 1;
  const newName = `Person ${nextNumber}`;

  const updatedClusters =
    remaining.length > 0
      ? result.clusters.map((c) => (c.cluster_id === clusterId ? { ...c, face_ids: remaining } : c))
      : result.clusters.filter((c) => c.cluster_id !== clusterId);

  const newCluster: EnginePersonCluster = {
    cluster_id: `person-split-${Date.now().toString(36)}`,
    name: newName,
    is_named: false,
    face_ids: [faceId],
    centroid: cluster.centroid,
  };
  return { ...result, clusters: [...updatedClusters, newCluster] };
}
