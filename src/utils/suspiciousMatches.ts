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
