import type { EngineFaceObservation, EngineImportResult } from '../types/facenest';

export interface SuspiciousMatchFlag {
  faceId: string;
  photoPath: string;
  clusterId: string;
  clusterName: string;
  ownSimilarity: number;
  closestOtherClusterId?: string;
  closestOtherClusterName?: string;
  closestOtherSimilarity?: number;
  reason: string;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function meanNormalized(vectors: number[][]): number[] {
  if (vectors.length === 0) return [];
  const dim = vectors[0].length;
  const sum = new Array<number>(dim).fill(0);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) sum[i] += v[i];
  }
  let normSq = 0;
  for (let i = 0; i < dim; i++) normSq += sum[i] * sum[i];
  const norm = Math.sqrt(normSq);
  if (norm < 1e-12) return sum;
  return sum.map((x) => x / norm);
}

/**
 * Checks every assigned face against its person's average embedding and every other person's centroid.
 * Flags outliers (low own similarity) and potential mis-matches (closer to another person).
 */
export function findSuspiciousMatches(
  result: EngineImportResult,
  matchThreshold = 0.45
): SuspiciousMatchFlag[] {
  const faces = result.all_faces ?? [];
  if (faces.length === 0 || result.clusters.length === 0) return [];

  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of faces) faceById.set(f.face_id, f);

  const centroids = new Map<string, number[]>();
  for (const c of result.clusters) {
    const vecs = c.face_ids
      .map((id) => faceById.get(id)?.embedding)
      .filter((e): e is number[] => Boolean(e && e.length > 0));
    if (vecs.length > 0) centroids.set(c.cluster_id, meanNormalized(vecs));
  }

  const flags: SuspiciousMatchFlag[] = [];
  const weakCut = Math.max(0.28, matchThreshold - 0.08);

  for (const c of result.clusters) {
    if (c.face_ids.length < 2) continue;
    const ownCentroid = centroids.get(c.cluster_id);
    if (!ownCentroid) continue;

    for (const fid of c.face_ids) {
      const f = faceById.get(fid);
      if (!f || !f.embedding?.length) continue;

      const ownSim = dot(f.embedding, ownCentroid);
      let bestOtherId: string | undefined;
      let bestOtherName: string | undefined;
      let bestOtherSim = -1;

      for (const other of result.clusters) {
        if (other.cluster_id === c.cluster_id) continue;
        const oc = centroids.get(other.cluster_id);
        if (!oc) continue;
        const sim = dot(f.embedding, oc);
        if (sim > bestOtherSim) {
          bestOtherSim = sim;
          bestOtherId = other.cluster_id;
          bestOtherName = other.name;
        }
      }

      const closerToOther =
        bestOtherId !== undefined && bestOtherSim >= matchThreshold - 0.04 && bestOtherSim > ownSim - 0.02;
      const weakOwn = ownSim < weakCut;

      if (closerToOther || weakOwn) {
        flags.push({
          faceId: f.face_id,
          photoPath: f.photo_path,
          clusterId: c.cluster_id,
          clusterName: c.name,
          ownSimilarity: Number(ownSim.toFixed(3)),
          closestOtherClusterId: closerToOther ? bestOtherId : undefined,
          closestOtherClusterName: closerToOther ? bestOtherName : undefined,
          closestOtherSimilarity: closerToOther ? Number(bestOtherSim.toFixed(3)) : undefined,
          reason: closerToOther
            ? `Looks closer to ${bestOtherName} (${(bestOtherSim * 100).toFixed(0)}% vs ${(ownSim * 100).toFixed(0)}%)`
            : `Low similarity to ${c.name} (${(ownSim * 100).toFixed(0)}%)`,
        });
      }
    }
  }

  return flags.sort((a, b) => a.ownSimilarity - b.ownSimilarity);
}

/**
 * Computes which photo IDs contain 2 or more detected faces (group photos).
 */
export function getGroupPhotoIds(result: EngineImportResult): Set<string> {
  const counts = new Map<string, number>();
  for (const f of result.all_faces ?? []) {
    counts.set(f.photo_path, (counts.get(f.photo_path) ?? 0) + 1);
  }
  const groups = new Set<string>();
  for (const [photoPath, n] of counts.entries()) {
    if (n >= 2) groups.add(photoPath);
  }
  return groups;
}

/**
 * Estimates total IndexedDB bytes required to extract video frames at a given size limit.
 */
export function estimateVideoStorageBytes(
  expectedFrames: number,
  maxEdge: number,
  sourceWidth = 1280,
  sourceHeight = 720
): number {
  const w = maxEdge > 0 ? Math.min(sourceWidth || 640, maxEdge) : sourceWidth || 1280;
  const h = maxEdge > 0 ? Math.min(sourceHeight || 360, Math.round(maxEdge * 0.5625)) : sourceHeight || 720;
  const pixels = Math.max(160 * 90, w * h);
  // Empirically ~0.09–0.14 bytes/pixel at JPEG quality 0.80
  const approxPerFrame = Math.max(8 * 1024, Math.min(350 * 1024, Math.round(pixels * 0.11)));
  return Math.max(0, expectedFrames) * approxPerFrame;
}

/**
 * Moves a face from its current cluster into an existing target cluster.
 */
export function moveFaceToCluster(
  result: EngineImportResult,
  sourceClusterId: string,
  targetClusterId: string,
  faceId: string
): EngineImportResult {
  if (sourceClusterId === targetClusterId) return result;
  const clusters = result.clusters
    .map((c) => {
      if (c.cluster_id === sourceClusterId) {
        return { ...c, face_ids: c.face_ids.filter((id) => id !== faceId) };
      }
      if (c.cluster_id === targetClusterId) {
        return { ...c, face_ids: Array.from(new Set([...c.face_ids, faceId])) };
      }
      return c;
    })
    .filter((c) => c.face_ids.length > 0);
  return { ...result, clusters };
}

export interface MoveAllFlaggedResult {
  result: EngineImportResult;
  movedCount: number;
  skippedSamePhotoCount: number;
  movedFlags: SuspiciousMatchFlag[];
}

/**
 * Atomically moves all flagged faces that have a closestOtherClusterId to their
 * suggested target cluster in a single step (for single-tap Undo), while never
 * placing two faces from the same photo into the same cluster.
 */
export function moveAllFlaggedFaces(
  result: EngineImportResult,
  flags: SuspiciousMatchFlag[]
): MoveAllFlaggedResult {
  const candidates = flags.filter(
    (f) => f.closestOtherClusterId && f.closestOtherClusterId !== f.clusterId
  );
  if (candidates.length === 0) {
    return { result, movedCount: 0, skippedSamePhotoCount: 0, movedFlags: [] };
  }

  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceById.set(f.face_id, f);

  const clusterMembers = new Map<string, Set<string>>();
  const clusterPhotos = new Map<string, Set<string>>();
  for (const c of result.clusters) {
    clusterMembers.set(c.cluster_id, new Set(c.face_ids));
    const photos = new Set<string>();
    for (const fid of c.face_ids) {
      const pp = faceById.get(fid)?.photo_path;
      if (pp) photos.add(pp);
    }
    clusterPhotos.set(c.cluster_id, photos);
  }

  let movedCount = 0;
  let skippedSamePhotoCount = 0;
  const movedFlags: SuspiciousMatchFlag[] = [];

  for (const flag of candidates) {
    const targetId = flag.closestOtherClusterId!;
    const srcSet = clusterMembers.get(flag.clusterId);
    const dstSet = clusterMembers.get(targetId);
    const srcPhotos = clusterPhotos.get(flag.clusterId);
    const dstPhotos = clusterPhotos.get(targetId);
    if (!srcSet || !dstSet || !srcSet.has(flag.faceId)) continue;

    const photoPath = faceById.get(flag.faceId)?.photo_path ?? flag.photoPath;
    if (photoPath && dstPhotos?.has(photoPath)) {
      skippedSamePhotoCount += 1;
      continue;
    }

    srcSet.delete(flag.faceId);
    if (photoPath && srcPhotos) {
      // Remove photo only if no other face from that same photo remains in source
      const stillHasPhoto = Array.from(srcSet).some(
        (fid) => faceById.get(fid)?.photo_path === photoPath
      );
      if (!stillHasPhoto) srcPhotos.delete(photoPath);
    }
    dstSet.add(flag.faceId);
    if (photoPath && dstPhotos) dstPhotos.add(photoPath);

    movedCount += 1;
    movedFlags.push(flag);
  }

  if (movedCount === 0) {
    return { result, movedCount: 0, skippedSamePhotoCount, movedFlags: [] };
  }

  const nextClusters = result.clusters
    .map((c) => {
      const ids = Array.from(clusterMembers.get(c.cluster_id) ?? []);
      return { ...c, face_ids: ids };
    })
    .filter((c) => c.face_ids.length > 0);

  return {
    result: { ...result, clusters: nextClusters },
    movedCount,
    skippedSamePhotoCount,
    movedFlags,
  };
}

export interface SuggestedClusterMerge {
  targetClusterId: string;
  targetName: string;
  targetCount: number;
  sourceClusterId: string;
  sourceName: string;
  sourceCount: number;
  similarity: number;
}

/**
 * Finds pairs of clusters that look close enough to be the same person split into two folders,
 * so the user can merge split groups with one tap.
 */
export function findSuggestedClusterMerges(
  result: EngineImportResult,
  matchThreshold = 0.45,
  limit = 12
): SuggestedClusterMerge[] {
  if (result.clusters.length < 2) return [];
  const faces = result.all_faces ?? [];
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of faces) faceById.set(f.face_id, f);

  const centroids = result.clusters.map((c) => {
    if (c.centroid?.length) return meanNormalized([c.centroid]);
    const vecs = c.face_ids
      .map((id) => faceById.get(id)?.embedding)
      .filter((e): e is number[] => Boolean(e && e.length > 0));
    return meanNormalized(vecs);
  });

  const minSim = Math.max(0.28, matchThreshold - 0.14);
  const suggestions: SuggestedClusterMerge[] = [];

  for (let i = 0; i < result.clusters.length; i++) {
    const ci = result.clusters[i];
    const vi = centroids[i];
    if (!vi.length) continue;
    for (let j = i + 1; j < result.clusters.length; j++) {
      const cj = result.clusters[j];
      const vj = centroids[j];
      if (!vj.length || vj.length !== vi.length) continue;
      const sim = dot(vi, vj);
      if (sim >= minSim) {
        const countI = ci.photo_count ?? ci.photo_paths?.length ?? ci.face_ids.length;
        const countJ = cj.photo_count ?? cj.photo_paths?.length ?? cj.face_ids.length;
        // Prefer keeping the named cluster or the larger one as target
        const keepI = ci.is_named && !cj.is_named ? true : !ci.is_named && cj.is_named ? false : countI >= countJ;
        const target = keepI ? ci : cj;
        const source = keepI ? cj : ci;
        suggestions.push({
          targetClusterId: target.cluster_id,
          targetName: target.name,
          targetCount: keepI ? countI : countJ,
          sourceClusterId: source.cluster_id,
          sourceName: source.name,
          sourceCount: keepI ? countJ : countI,
          similarity: Number(sim.toFixed(3)),
        });
      }
    }
  }

  return suggestions.sort((a, b) => b.similarity - a.similarity).slice(0, limit);
}
