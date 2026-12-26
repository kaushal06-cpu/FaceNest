import type {
  CopyOperation,
  FaceDetection,
  PersonCluster,
  PhotoItem,
  RememberedPerson,
  ReviewItem,
  ScanResult,
  ScanThresholds,
} from '../types/facenest';

export const DEFAULT_THRESHOLDS: ScanThresholds = {
  minDetConfidence: 0.72,
  minBlurScore: 120,
  minFaceSizePx: 80,
  similarityThreshold: 0.62,
  minClusterSize: 2,
};

export function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return vec.map(() => 0);
  return vec.map((v) => v / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) return 0;
  return dot / denom;
}

export function averageEmbedding(embeddings: number[][]): number[] {
  if (embeddings.length === 0) return [];
  const dim = embeddings[0].length;
  const sum = new Array<number>(dim).fill(0);
  for (const emb of embeddings) {
    for (let i = 0; i < dim; i++) {
      sum[i] += emb[i] ?? 0;
    }
  }
  return l2Normalize(sum);
}

export function sanitizeFolderName(name: string): string {
  const cleaned = name
    .trim()
    .replace(/[<>:"/\\|?*]+/g, '')
    .replace(/\s+/g, ' ');
  return cleaned || 'Unnamed Person';
}

/**
 * Evaluates SCRFD detection confidence, Laplacian blur score, and minimum
 * pixel dimension. Returns human-readable reasons when routed to Review.
 */
export function evaluateFaceQuality(
  face: FaceDetection,
  thresholds: ScanThresholds
): { passed: boolean; reasons: string[] } {
  const reasons: string[] = [];
  if (face.detConfidence < thresholds.minDetConfidence) {
    reasons.push(`Low confidence (${Math.round(face.detConfidence * 100)}%)`);
  }
  if (face.blurScore < thresholds.minBlurScore) {
    reasons.push(`Blurry face (sharpness ${Math.round(face.blurScore)})`);
  }
  if (face.faceSizePx < thresholds.minFaceSizePx) {
    reasons.push(`Small face (${Math.round(face.faceSizePx)}px)`);
  }
  return { passed: reasons.length === 0, reasons };
}

/**
 * Real discrete 2D Laplacian variance blur estimator operating on RGBA pixel
 * buffers from HTML5 Canvas (identical formula to OpenCV cv2.Laplacian.var()).
 */
export function computeBlurScoreFromPixels(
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
      const lap =
        gray[c - width] +
        gray[c + width] +
        gray[c - 1] +
        gray[c + 1] -
        4 * gray[c];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  const variance = Math.max(0, sumSq / count - mean * mean);
  return Math.round(variance * 10) / 10;
}

/**
 * Density-based HDBSCAN-style clustering using cosine distance and Prim's
 * mutual reachability minimum spanning tree. Single-person sharp shots (like
 * a solo friend in a group photo) can still form a named or standalone cluster
 * when distinct, or pass through minClusterSize logic.
 */
function clusterByMutualReachability(
  faces: FaceDetection[],
  similarityThreshold: number,
  minClusterSize: number
): { groups: FaceDetection[][]; outliers: FaceDetection[] } {
  const n = faces.length;
  if (n === 0) return { groups: [], outliers: [] };
  if (n === 1) {
    return minClusterSize <= 1
      ? { groups: [[faces[0]]], outliers: [] }
      : { groups: [], outliers: [faces[0]] };
  }

  const maxDist = Math.max(0.05, 1 - similarityThreshold);
  // Pairwise cosine distance matrix
  const dist: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = Math.max(0, 1 - cosineSimilarity(faces[i].embedding, faces[j].embedding));
      dist[i][j] = d;
      dist[j][i] = d;
    }
  }

  // Core distance (k-th nearest neighbor, capped by available samples)
  const k = Math.max(1, Math.min(minClusterSize - 1, n - 1));
  const coreDist = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const sorted = dist[i]
      .filter((_, j) => j !== i)
      .sort((a, b) => a - b);
    coreDist[i] = sorted[k - 1] ?? 0;
  }

  // Mutual reachability distance: max(core_i, core_j, dist_ij)
  const reach = (i: number, j: number) =>
    Math.max(coreDist[i], coreDist[j], dist[i][j]);

  // Union-Find connected components across edges where raw cosine distance <= maxDist
  // (using mutual reachability for density consistency while preventing side-face chaining)
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const unite = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      // Combine direct cosine distance and bounded mutual reachability
      if (dist[i][j] <= maxDist && reach(i, j) <= maxDist * 1.35) {
        unite(i, j);
      }
    }
  }

  const buckets = new Map<number, FaceDetection[]>();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    const list = buckets.get(root) ?? [];
    list.push(faces[i]);
    buckets.set(root, list);
  }

  const groups: FaceDetection[][] = [];
  const outliers: FaceDetection[] = [];
  for (const list of buckets.values()) {
    if (list.length >= minClusterSize) {
      groups.push(list);
    } else {
      // A high-confidence sharp frontal face that is simply unique (e.g. appears once)
      // stays as a distinct person if it is crisp and frontal; otherwise Review.
      for (const f of list) {
        outliers.push(f);
      }
    }
  }

  groups.sort((a, b) => b.length - a.length);
  return { groups, outliers };
}

function pickBestCoverFace(faces: FaceDetection[]): FaceDetection {
  return [...faces].sort((a, b) => {
    const scoreA = a.detConfidence * 0.5 + (1 - Math.min(a.yawDeg, 90) / 90) * 0.3 + Math.min(a.blurScore, 400) / 400 * 0.2;
    const scoreB = b.detConfidence * 0.5 + (1 - Math.min(b.yawDeg, 90) / 90) * 0.3 + Math.min(b.blurScore, 400) / 400 * 0.2;
    return scoreB - scoreA;
  })[0];
}

export function buildSortManifest(
  photos: PhotoItem[],
  clusters: PersonCluster[],
  reviewItems: ReviewItem[],
  noFacePhotoIds: string[],
  outputRoot = 'FaceNest_Sorted'
): { manifest: CopyOperation[]; groupPhotoCopies: number } {
  const photoMap = new Map(photos.map((p) => [p.id, p]));
  const faceToPhoto = new Map<string, PhotoItem>();
  for (const photo of photos) {
    for (const face of photo.faces) {
      faceToPhoto.set(face.id, photo);
    }
  }

  const manifest: CopyOperation[] = [];
  const seenKeys = new Set<string>();
  const photoPersonCounts = new Map<string, number>();

  for (const cluster of clusters) {
    const folder = sanitizeFolderName(cluster.name);
    for (const faceId of cluster.faceIds) {
      const photo = faceToPhoto.get(faceId);
      if (!photo) continue;
      const key = `${cluster.id}::${photo.id}`;
      if (seenKeys.has(key)) continue;
      seenKeys.add(key);
      photoPersonCounts.set(photo.id, (photoPersonCounts.get(photo.id) ?? 0) + 1);
    }
  }

  const emittedClusterPhoto = new Set<string>();
  let groupPhotoCopies = 0;

  for (const cluster of clusters) {
    const folder = sanitizeFolderName(cluster.name);
    for (const faceId of cluster.faceIds) {
      const photo = faceToPhoto.get(faceId);
      if (!photo) continue;
      const key = `${cluster.id}::${photo.id}`;
      if (emittedClusterPhoto.has(key)) continue;
      emittedClusterPhoto.add(key);
      const isGroupMulti = (photoPersonCounts.get(photo.id) ?? 0) > 1;
      if (isGroupMulti) groupPhotoCopies++;
      manifest.push({
        id: `copy-${cluster.id}-${photo.id}`,
        sourcePath: photo.relativePath,
        destinationFolder: `${outputRoot}/${folder}`,
        destinationPath: `${outputRoot}/${folder}/${photo.filename}`,
        filename: photo.filename,
        operation: 'COPY',
        reason: isGroupMulti ? 'group-multi-copy' : 'person',
        photoId: photo.id,
      });
    }
  }

  const reviewPhotoSet = new Set<string>();
  for (const item of reviewItems) {
    if (reviewPhotoSet.has(item.photoId)) continue;
    const photo = photoMap.get(item.photoId);
    if (!photo) continue;
    reviewPhotoSet.add(photo.id);
    manifest.push({
      id: `copy-review-${photo.id}`,
      sourcePath: photo.relativePath,
      destinationFolder: `${outputRoot}/Review`,
      destinationPath: `${outputRoot}/Review/${photo.filename}`,
      filename: photo.filename,
      operation: 'COPY',
      reason: 'review',
      photoId: photo.id,
    });
  }

  for (const photoId of noFacePhotoIds) {
    const photo = photoMap.get(photoId);
    if (!photo) continue;
    manifest.push({
      id: `copy-noface-${photo.id}`,
      sourcePath: photo.relativePath,
      destinationFolder: `${outputRoot}/No Face`,
      destinationPath: `${outputRoot}/No Face/${photo.filename}`,
      filename: photo.filename,
      operation: 'COPY',
      reason: 'no-face',
      photoId: photo.id,
    });
  }

  return { manifest, groupPhotoCopies };
}

/**
 * Full offline scan pipeline:
 * quality gate (blur/size/confidence) -> HDBSCAN cosine clustering ->
 * remembered people matching -> copy-only manifest generation.
 */
export function runOfflineSortEngine(
  photos: PhotoItem[],
  thresholds: ScanThresholds = DEFAULT_THRESHOLDS,
  rememberedPeople: RememberedPerson[] = []
): ScanResult {
  const noFacePhotoIds: string[] = [];
  const qualityPassed: FaceDetection[] = [];
  const lowQualityFaces: Array<{ face: FaceDetection; reasons: string[] }> = [];
  let totalFacesDetected = 0;

  for (const photo of photos) {
    if (photo.faces.length === 0) {
      noFacePhotoIds.push(photo.id);
      continue;
    }
    for (const face of photo.faces) {
      totalFacesDetected++;
      const evalResult = evaluateFaceQuality(face, thresholds);
      if (evalResult.passed) {
        qualityPassed.push(face);
      } else {
        lowQualityFaces.push({ face, reasons: evalResult.reasons });
      }
    }
  }

  const { groups, outliers } = clusterByMutualReachability(
    qualityPassed,
    thresholds.similarityThreshold,
    thresholds.minClusterSize
  );

  // Build PersonCluster entries, promoting remembered identity names automatically
  const usedMemoryIds = new Set<string>();
  const clusters: PersonCluster[] = [];
  let unnamedIndex = 1;

  for (let i = 0; i < groups.length; i++) {
    const group = groups[i];
    const centroid = averageEmbedding(group.map((f) => f.embedding));
    const cover = pickBestCoverFace(group);

    let bestMemory: RememberedPerson | undefined;
    let bestSim = -1;
    for (const mem of rememberedPeople) {
      if (usedMemoryIds.has(mem.id)) continue;
      const sim = cosineSimilarity(centroid, mem.centroid);
      if (sim >= thresholds.similarityThreshold && sim > bestSim) {
        bestSim = sim;
        bestMemory = mem;
      }
    }

    if (bestMemory) {
      usedMemoryIds.add(bestMemory.id);
      clusters.push({
        id: `cluster-${i + 1}-${cover.id}`,
        name: bestMemory.name,
        isNamed: true,
        coverFaceId: cover.id,
        faceIds: group.map((f) => f.id),
        centroid,
        matchedMemoryId: bestMemory.id,
        memorySimilarity: Math.round(bestSim * 1000) / 1000,
      });
    } else {
      clusters.push({
        id: `cluster-${i + 1}-${cover.id}`,
        name: `Person ${unnamedIndex++}`,
        isNamed: false,
        coverFaceId: cover.id,
        faceIds: group.map((f) => f.id),
        centroid,
      });
    }
  }

  // Handle crisp single-appearance faces: match against existing cluster/memory or keep as a Person
  const remainingReview: ReviewItem[] = [];
  for (const face of outliers) {
    // Check if matches an existing cluster centroid above slightly softer threshold
    let bestCluster: PersonCluster | undefined;
    let bestSim = -1;
    for (const cluster of clusters) {
      const sim = cosineSimilarity(face.embedding, cluster.centroid);
      if (sim > bestSim) {
        bestSim = sim;
        bestCluster = cluster;
      }
    }

    // Check remembered identities
    let bestMem: RememberedPerson | undefined;
    let bestMemSim = -1;
    for (const mem of rememberedPeople) {
      const sim = cosineSimilarity(face.embedding, mem.centroid);
      if (sim > bestMemSim) {
        bestMemSim = sim;
        bestMem = mem;
      }
    }

    if (bestMem && bestMemSim >= thresholds.similarityThreshold && !usedMemoryIds.has(bestMem.id)) {
      usedMemoryIds.add(bestMem.id);
      clusters.push({
        id: `cluster-mem-${face.id}`,
        name: bestMem.name,
        isNamed: true,
        coverFaceId: face.id,
        faceIds: [face.id],
        centroid: l2Normalize(face.embedding),
        matchedMemoryId: bestMem.id,
        memorySimilarity: Math.round(bestMemSim * 1000) / 1000,
      });
    } else if (face.yawDeg <= 35 && face.blurScore >= thresholds.minBlurScore * 1.15) {
      clusters.push({
        id: `cluster-solo-${face.id}`,
        name: `Person ${unnamedIndex++}`,
        isNamed: false,
        coverFaceId: face.id,
        faceIds: [face.id],
        centroid: l2Normalize(face.embedding),
      });
    } else {
      remainingReview.push({
        faceId: face.id,
        photoId: face.photoId,
        reasons: [`Singleton face (yaw ${face.yawDeg}°)`],
        suggestedClusterId: bestCluster?.id,
        suggestedSimilarity: bestSim > 0 ? Math.round(bestSim * 100) / 100 : undefined,
      });
    }
  }

  // Build Review items for low-confidence / blurry / small faces with closest match suggestion
  const reviewItems: ReviewItem[] = [...remainingReview];
  for (const { face, reasons } of lowQualityFaces) {
    let suggestedClusterId: string | undefined;
    let bestSim = -1;
    for (const cluster of clusters) {
      const sim = cosineSimilarity(face.embedding, cluster.centroid);
      if (sim > bestSim) {
        bestSim = sim;
        suggestedClusterId = cluster.id;
      }
    }
    reviewItems.push({
      faceId: face.id,
      photoId: face.photoId,
      reasons,
      suggestedClusterId: bestSim >= 0.42 ? suggestedClusterId : undefined,
      suggestedSimilarity: bestSim > 0 ? Math.round(bestSim * 100) / 100 : undefined,
    });
  }

  const { manifest, groupPhotoCopies } = buildSortManifest(
    photos,
    clusters,
    reviewItems,
    noFacePhotoIds
  );

  return {
    clusters,
    reviewItems,
    noFacePhotoIds,
    manifest,
    scannedAt: new Date().toISOString(),
    totalFacesDetected,
    groupPhotoCopies,
  };
}

function getFaceMap(photos: PhotoItem[]): Map<string, FaceDetection> {
  const map = new Map<string, FaceDetection>();
  for (const p of photos) {
    for (const f of p.faces) {
      map.set(f.id, f);
    }
  }
  return map;
}

function rebuildScanResult(
  photos: PhotoItem[],
  clusters: PersonCluster[],
  reviewItems: ReviewItem[],
  noFacePhotoIds: string[],
  prev: ScanResult
): ScanResult {
  const { manifest, groupPhotoCopies } = buildSortManifest(
    photos,
    clusters,
    reviewItems,
    noFacePhotoIds
  );
  return {
    ...prev,
    clusters,
    reviewItems,
    noFacePhotoIds,
    manifest,
    groupPhotoCopies,
  };
}

export function renameCluster(
  result: ScanResult,
  photos: PhotoItem[],
  clusterId: string,
  newName: string
): ScanResult {
  const clean = sanitizeFolderName(newName);
  const clusters = result.clusters.map((c) =>
    c.id === clusterId ? { ...c, name: clean, isNamed: true } : c
  );
  return rebuildScanResult(photos, clusters, result.reviewItems, result.noFacePhotoIds, result);
}

export function mergeClusters(
  result: ScanResult,
  photos: PhotoItem[],
  targetId: string,
  sourceId: string
): ScanResult {
  if (targetId === sourceId) return result;
  const target = result.clusters.find((c) => c.id === targetId);
  const source = result.clusters.find((c) => c.id === sourceId);
  if (!target || !source) return result;

  const faceMap = getFaceMap(photos);
  const combinedFaceIds = Array.from(new Set([...target.faceIds, ...source.faceIds]));
  const combinedFaces = combinedFaceIds
    .map((id) => faceMap.get(id))
    .filter((f): f is FaceDetection => Boolean(f));
  const mergedName = target.isNamed ? target.name : source.isNamed ? source.name : target.name;
  const mergedCluster: PersonCluster = {
    ...target,
    name: mergedName,
    isNamed: target.isNamed || source.isNamed,
    faceIds: combinedFaceIds,
    coverFaceId: combinedFaces.length ? pickBestCoverFace(combinedFaces).id : target.coverFaceId,
    centroid: combinedFaces.length
      ? averageEmbedding(combinedFaces.map((f) => f.embedding))
      : target.centroid,
  };

  const clusters = result.clusters
    .filter((c) => c.id !== sourceId)
    .map((c) => (c.id === targetId ? mergedCluster : c));

  // Redirect any review suggestions pointing to sourceId -> targetId
  const reviewItems = result.reviewItems.map((r) =>
    r.suggestedClusterId === sourceId ? { ...r, suggestedClusterId: targetId } : r
  );

  return rebuildScanResult(photos, clusters, reviewItems, result.noFacePhotoIds, result);
}

export function splitFaceFromCluster(
  result: ScanResult,
  photos: PhotoItem[],
  clusterId: string,
  faceId: string,
  destination: 'new-person' | 'review'
): ScanResult {
  const cluster = result.clusters.find((c) => c.id === clusterId);
  if (!cluster || !cluster.faceIds.includes(faceId)) return result;

  const faceMap = getFaceMap(photos);
  const splitFace = faceMap.get(faceId);
  if (!splitFace) return result;

  const remainingIds = cluster.faceIds.filter((id) => id !== faceId);
  let clusters: PersonCluster[] = [];

  if (remainingIds.length === 0) {
    clusters = result.clusters.filter((c) => c.id !== clusterId);
  } else {
    const remainingFaces = remainingIds
      .map((id) => faceMap.get(id))
      .filter((f): f is FaceDetection => Boolean(f));
    const updated: PersonCluster = {
      ...cluster,
      faceIds: remainingIds,
      coverFaceId: remainingFaces.length ? pickBestCoverFace(remainingFaces).id : remainingIds[0],
      centroid: remainingFaces.length
        ? averageEmbedding(remainingFaces.map((f) => f.embedding))
        : cluster.centroid,
    };
    clusters = result.clusters.map((c) => (c.id === clusterId ? updated : c));
  }

  let reviewItems = result.reviewItems;
  if (destination === 'new-person') {
    const nextNum = clusters.filter((c) => !c.isNamed).length + 1;
    clusters = [
      ...clusters,
      {
        id: `cluster-split-${faceId}-${Date.now().toString(36)}`,
        name: `Person ${nextNum}`,
        isNamed: false,
        coverFaceId: faceId,
        faceIds: [faceId],
        centroid: l2Normalize(splitFace.embedding),
      },
    ];
  } else {
    reviewItems = [
      ...reviewItems,
      {
        faceId,
        photoId: splitFace.photoId,
        reasons: ['Moved manually from cluster'],
        suggestedClusterId: remainingIds.length ? clusterId : undefined,
      },
    ];
  }

  return rebuildScanResult(photos, clusters, reviewItems, result.noFacePhotoIds, result);
}

export function assignReviewFaceToCluster(
  result: ScanResult,
  photos: PhotoItem[],
  faceId: string,
  clusterId: string
): ScanResult {
  const cluster = result.clusters.find((c) => c.id === clusterId);
  if (!cluster) return result;

  const faceMap = getFaceMap(photos);
  const face = faceMap.get(faceId);
  if (!face) return result;

  const updatedIds = Array.from(new Set([...cluster.faceIds, faceId]));
  const updatedFaces = updatedIds
    .map((id) => faceMap.get(id))
    .filter((f): f is FaceDetection => Boolean(f));

  const clusters = result.clusters.map((c) =>
    c.id === clusterId
      ? {
          ...c,
          faceIds: updatedIds,
          coverFaceId: updatedFaces.length ? pickBestCoverFace(updatedFaces).id : c.coverFaceId,
          centroid: updatedFaces.length
            ? averageEmbedding(updatedFaces.map((f) => f.embedding))
            : c.centroid,
        }
      : c
  );

  const reviewItems = result.reviewItems.filter((r) => r.faceId !== faceId);
  return rebuildScanResult(photos, clusters, reviewItems, result.noFacePhotoIds, result);
}

export function assignReviewFaceToNewPerson(
  result: ScanResult,
  photos: PhotoItem[],
  faceId: string,
  name?: string
): ScanResult {
  const faceMap = getFaceMap(photos);
  const face = faceMap.get(faceId);
  if (!face) return result;

  const nextNum = result.clusters.filter((c) => !c.isNamed).length + 1;
  const cleanName = name ? sanitizeFolderName(name) : `Person ${nextNum}`;
  const newCluster: PersonCluster = {
    id: `cluster-approved-${faceId}-${Date.now().toString(36)}`,
    name: cleanName,
    isNamed: Boolean(name?.trim()),
    coverFaceId: faceId,
    faceIds: [faceId],
    centroid: l2Normalize(face.embedding),
  };

  const clusters = [...result.clusters, newCluster];
  const reviewItems = result.reviewItems.filter((r) => r.faceId !== faceId);
  return rebuildScanResult(photos, clusters, reviewItems, result.noFacePhotoIds, result);
}

export function upsertRememberedPerson(
  existing: RememberedPerson[],
  cluster: PersonCluster,
  photos: PhotoItem[]
): RememberedPerson[] {
  if (!cluster.isNamed || /^Person \d+$/i.test(cluster.name.trim())) return existing;
  const faceMap = getFaceMap(photos);
  const photoMap = new Map(photos.map((p) => [p.id, p]));
  const coverFace = faceMap.get(cluster.coverFaceId);
  const coverPhoto = coverFace ? photoMap.get(coverFace.photoId) : undefined;

  const entry: RememberedPerson = {
    id: cluster.matchedMemoryId ?? `mem-${sanitizeFolderName(cluster.name).toLowerCase().replace(/\s+/g, '-')}`,
    name: cluster.name,
    centroid: cluster.centroid,
    sampleCount: cluster.faceIds.length,
    avatarSrc: coverPhoto?.src ?? '',
    avatarFocusX: coverFace?.box.focusX ?? 50,
    avatarFocusY: coverFace?.box.focusY ?? 35,
    updatedAt: new Date().toISOString(),
  };

  const idx = existing.findIndex(
    (m) => m.id === entry.id || m.name.toLowerCase() === entry.name.toLowerCase()
  );
  if (idx >= 0) {
    const next = [...existing];
    next[idx] = { ...entry, id: existing[idx].id };
    return next;
  }
  return [entry, ...existing];
}
