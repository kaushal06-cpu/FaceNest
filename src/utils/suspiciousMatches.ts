import {
  faceConstraintKey,
  faceQualityScore,
  mergeEngineClusters,
  type ClusteringConstraints,
} from '../engine/facenestEngine';
import type { EngineFaceObservation, EngineImportResult, EnginePersonCluster } from '../types/facenest';

function pairKeyLocal(a: string, b: string): string {
  return a < b ? `${a}\u0000${b}` : `${b}\u0000${a}`;
}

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
  matchThreshold = 0.34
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

function recomputeClusterCentroid(
  faceIds: string[],
  faceById: Map<string, EngineFaceObservation>,
  fallback: number[]
): number[] {
  const vecs = faceIds
    .map((id) => faceById.get(id)?.embedding)
    .filter((e): e is number[] => Boolean(e && e.length > 0));
  return vecs.length > 0 ? meanNormalized(vecs) : fallback;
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
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceById.set(f.face_id, f);
  const clusters = result.clusters
    .map((c) => {
      if (c.cluster_id === sourceClusterId) {
        const nextIds = c.face_ids.filter((id) => id !== faceId);
        return {
          ...c,
          face_ids: nextIds,
          centroid: recomputeClusterCentroid(nextIds, faceById, c.centroid),
        };
      }
      if (c.cluster_id === targetClusterId) {
        const nextIds = Array.from(new Set([...c.face_ids, faceId]));
        return {
          ...c,
          face_ids: nextIds,
          centroid: recomputeClusterCentroid(nextIds, faceById, c.centroid),
        };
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
  skippedMissingCount: number;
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
    return { result, movedCount: 0, skippedSamePhotoCount: 0, skippedMissingCount: 0, movedFlags: [] };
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
  let skippedMissingCount = 0;
  const movedFlags: SuspiciousMatchFlag[] = [];
  const touchedClusterIds = new Set<string>();

  for (const flag of candidates) {
    const targetId = flag.closestOtherClusterId!;
    const srcSet = clusterMembers.get(flag.clusterId);
    const dstSet = clusterMembers.get(targetId);
    const srcPhotos = clusterPhotos.get(flag.clusterId);
    const dstPhotos = clusterPhotos.get(targetId);
    if (!srcSet || !dstSet || !srcSet.has(flag.faceId)) {
      skippedMissingCount += 1;
      continue;
    }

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
    touchedClusterIds.add(flag.clusterId);
    touchedClusterIds.add(targetId);

    movedCount += 1;
    movedFlags.push(flag);
  }

  if (movedCount === 0) {
    return { result, movedCount: 0, skippedSamePhotoCount, skippedMissingCount, movedFlags: [] };
  }

  const nextClusters = result.clusters
    .map((c) => {
      const ids = Array.from(clusterMembers.get(c.cluster_id) ?? []);
      if (!touchedClusterIds.has(c.cluster_id)) {
        return { ...c, face_ids: ids };
      }
      return {
        ...c,
        face_ids: ids,
        centroid: recomputeClusterCentroid(ids, faceById, c.centroid),
      };
    })
    .filter((c) => c.face_ids.length > 0);

  return {
    result: { ...result, clusters: nextClusters },
    movedCount,
    skippedSamePhotoCount,
    skippedMissingCount,
    movedFlags,
  };
}

export interface SuggestedClusterMerge {
  id: string;
  targetClusterId: string;
  targetName: string;
  targetCount: number;
  sourceClusterId: string;
  sourceName: string;
  sourceCount: number;
  similarity: number;
  doubtful: boolean;
  doubtfulReason?: string;
  round?: number;
}

export interface ReviewFaceSuggestion {
  clusterId: string;
  clusterName: string;
  similarity: number;
}

export function clusterPairId(a: string, b: string): string {
  return a < b ? `${a}::${b}` : `${b}::${a}`;
}

/**
 * Checks whether merging two clusters would violate same-photo uniqueness
 * or any saved cannot-link ("Not the same person") constraint.
 */
export function checkClusterMergeBlocked(
  a: EnginePersonCluster,
  b: EnginePersonCluster,
  faceById: Map<string, EngineFaceObservation>,
  cannotSet: Set<string>
): 'same_photo' | 'cannot_link' | null {
  if (a.cluster_id === b.cluster_id) return 'same_photo';
  const photosA = new Set<string>();
  const keysA: string[] = [];
  for (const fid of a.face_ids) {
    const f = faceById.get(fid);
    if (!f) continue;
    if (f.photo_path) photosA.add(f.photo_path);
    keysA.push(faceConstraintKey(f));
  }
  for (const fid of b.face_ids) {
    const f = faceById.get(fid);
    if (!f) continue;
    if (f.photo_path && photosA.has(f.photo_path)) return 'same_photo';
    if (cannotSet.size > 0) {
      const kb = faceConstraintKey(f);
      for (const ka of keysA) {
        if (cannotSet.has(pairKeyLocal(ka, kb))) return 'cannot_link';
      }
    }
  }
  return null;
}

/**
 * Returns the top candidate person clusters for a Review face, comparing against
 * up to 5 clearest examples of each person plus its centroid.
 * Skips clusters that already contain a face from the same photo or have a cannotLink conflict.
 */
export function getReviewTopSuggestions(
  face: EngineFaceObservation,
  clusters: EnginePersonCluster[],
  allFaces: EngineFaceObservation[],
  maxSuggestions = 3,
  constraints?: ClusteringConstraints
): ReviewFaceSuggestion[] {
  if (!face.embedding?.length || clusters.length === 0) return [];
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of allFaces) faceById.set(f.face_id, f);

  const cannotSet = new Set<string>();
  if (constraints) {
    for (const [a, b] of constraints.cannotLink) {
      if (a && b && a !== b) cannotSet.add(pairKeyLocal(a, b));
    }
  }
  const fKey = faceConstraintKey(face);
  const fVec = meanNormalized([face.embedding]);
  const scored: ReviewFaceSuggestion[] = [];

  for (const c of clusters) {
    const members = c.face_ids
      .map((id) => faceById.get(id))
      .filter((mf): mf is EngineFaceObservation => Boolean(mf));
    // Skip same-photo collision
    if (face.photo_path && members.some((m) => m.photo_path === face.photo_path)) continue;
    // Skip cannotLink collision
    if (cannotSet.size > 0 && members.some((m) => cannotSet.has(pairKeyLocal(fKey, faceConstraintKey(m))))) {
      continue;
    }
    const centroidVec = c.centroid?.length
      ? meanNormalized([c.centroid])
      : meanNormalized(members.map((m) => m.embedding).filter((e) => e?.length));
    if (!centroidVec.length) continue;
    const centroidSim = dot(fVec, centroidVec);

    const ranked = [...members]
      .filter((m) => m.embedding?.length)
      .sort((a, b) => faceQualityScore(b) - faceQualityScore(a))
      .slice(0, 5);
    let combined = centroidSim;
    if (ranked.length > 0) {
      const exSims = ranked.map((m) => dot(fVec, meanNormalized([m.embedding]))).sort((a, b) => b - a);
      const topK = Math.min(3, exSims.length);
      let sum = 0;
      for (let k = 0; k < topK; k++) sum += exSims[k];
      combined = 0.45 * centroidSim + 0.55 * (sum / topK);
    }
    scored.push({
      clusterId: c.cluster_id,
      clusterName: c.name,
      similarity: Number(combined.toFixed(3)),
    });
  }

  return scored.sort((a, b) => b.similarity - a.similarity).slice(0, maxSuggestions);
}

/**
 * Finds ALL pairs of clusters that look close enough to be the same person split into two folders,
 * with no 12-item cap. Marks borderline or both-named pairs as doubtful so the user can untick them.
 */
export function findSuggestedClusterMerges(
  result: EngineImportResult,
  matchThreshold = 0.34,
  limit = Infinity,
  constraints?: ClusteringConstraints
): SuggestedClusterMerge[] {
  if (result.clusters.length < 2) return [];
  const faces = result.all_faces ?? [];
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of faces) faceById.set(f.face_id, f);

  const cannotSet = new Set<string>();
  if (constraints) {
    for (const [a, b] of constraints.cannotLink) {
      if (a && b && a !== b) cannotSet.add(pairKeyLocal(a, b));
    }
  }

  const centroids = result.clusters.map((c) => {
    if (c.centroid?.length) return meanNormalized([c.centroid]);
    const vecs = c.face_ids
      .map((id) => faceById.get(id)?.embedding)
      .filter((e): e is number[] => Boolean(e && e.length > 0));
    return meanNormalized(vecs);
  });

  const minSim = Math.max(0.28, matchThreshold - 0.14);
  const confidentSim = Math.max(matchThreshold + 0.04, 0.50);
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
      if (sim < minSim) continue;

      if (faceById.size > 0 && checkClusterMergeBlocked(ci, cj, faceById, cannotSet)) {
        continue;
      }

      const countI = ci.photo_count ?? ci.photo_paths?.length ?? ci.face_ids.length;
      const countJ = cj.photo_count ?? cj.photo_paths?.length ?? cj.face_ids.length;
      // Prefer keeping the named cluster or the larger one as target
      const keepI = ci.is_named && !cj.is_named ? true : !ci.is_named && cj.is_named ? false : countI >= countJ;
      const target = keepI ? ci : cj;
      const source = keepI ? cj : ci;

      const reasons: string[] = [];
      if (target.is_named && source.is_named && target.name.toLowerCase() !== source.name.toLowerCase()) {
        reasons.push('Both groups are named');
      }
      if (sim < confidentSim) {
        reasons.push('Borderline match');
      }
      if (faceById.size > 0 && reasons.length === 0) {
        // Double-check median cross-cluster face similarity for multi-photo clusters
        const vecsI = ci.face_ids
          .map((id) => faceById.get(id)?.embedding)
          .filter((e): e is number[] => Boolean(e && e.length > 0))
          .slice(0, 6)
          .map((e) => meanNormalized([e]));
        const vecsJ = cj.face_ids
          .map((id) => faceById.get(id)?.embedding)
          .filter((e): e is number[] => Boolean(e && e.length > 0))
          .slice(0, 6)
          .map((e) => meanNormalized([e]));
        if (vecsI.length > 0 && vecsJ.length > 0) {
          const sims: number[] = [];
          for (const a of vecsI) {
            for (const b of vecsJ) sims.push(dot(a, b));
          }
          sims.sort((a, b) => a - b);
          const median = sims[Math.floor(sims.length / 2)];
          if (median < Math.max(0.32, matchThreshold - 0.10)) {
            reasons.push('Mixed face-to-face match');
          }
        }
      }

      suggestions.push({
        id: clusterPairId(target.cluster_id, source.cluster_id),
        targetClusterId: target.cluster_id,
        targetName: target.name,
        targetCount: keepI ? countI : countJ,
        sourceClusterId: source.cluster_id,
        sourceName: source.name,
        sourceCount: keepI ? countJ : countI,
        similarity: Number(sim.toFixed(3)),
        doubtful: reasons.length > 0,
        doubtfulReason: reasons.length > 0 ? reasons.join(' · ') : undefined,
      });
    }
  }

  const sorted = suggestions.sort((a, b) => b.similarity - a.similarity);
  return Number.isFinite(limit) ? sorted.slice(0, Math.max(0, limit)) : sorted;
}

export interface MergeAllFixedPointResult {
  result: EngineImportResult;
  mergedPairs: SuggestedClusterMerge[];
  totalMerges: number;
  rounds: number;
  followUpMerges: number;
  doubtfulCount: number;
  peopleBefore: number;
  peopleAfter: number;
  constraintRecords: Array<{ targetKeys: string[]; sourceKeys: string[] }>;
}

/**
 * Iteratively merges ALL eligible split-group pairs (with no 12-pair cap) until
 * no new eligible pairs appear after centroid updates.
 * Skips pairs in `excludedPairIds` (unticked by user), same-photo conflicts, and cannotLink pairs.
 */
export function runMergeAllFixedPoint(
  initialResult: EngineImportResult,
  matchThreshold = 0.34,
  options?: {
    excludedPairIds?: Set<string>;
    constraints?: ClusteringConstraints;
    maxPasses?: number;
  }
): MergeAllFixedPointResult {
  const excluded = options?.excludedPairIds ?? new Set<string>();
  const maxPasses = options?.maxPasses ?? 50;
  const peopleBefore = initialResult.clusters.length;
  const allFaces = initialResult.all_faces ?? [];
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of allFaces) faceById.set(f.face_id, f);

  const cannotSet = new Set<string>();
  if (options?.constraints) {
    for (const [a, b] of options.constraints.cannotLink) {
      if (a && b && a !== b) cannotSet.add(pairKeyLocal(a, b));
    }
  }

  let current: EngineImportResult = {
    ...initialResult,
    clusters: initialResult.clusters.map((c) => ({ ...c, face_ids: [...c.face_ids], centroid: [...c.centroid] })),
  };
  const mergedPairs: SuggestedClusterMerge[] = [];
  const constraintRecords: Array<{ targetKeys: string[]; sourceKeys: string[] }> = [];
  let rounds = 0;

  for (let round = 1; round <= maxPasses; round++) {
    const candidates = findSuggestedClusterMerges(current, matchThreshold, Infinity, options?.constraints).filter(
      (p) => !excluded.has(p.id)
    );
    if (candidates.length === 0) break;

    let mergedThisRound = 0;
    const redirected = new Map<string, string>();
    const resolveId = (id: string) => {
      let cur = id;
      const seen = new Set<string>();
      while (redirected.has(cur) && !seen.has(cur)) {
        seen.add(cur);
        cur = redirected.get(cur)!;
      }
      return cur;
    };

    for (const pair of candidates) {
      const targetId = resolveId(pair.targetClusterId);
      const sourceId = resolveId(pair.sourceClusterId);
      if (targetId === sourceId) continue;

      const targetCluster = current.clusters.find((c) => c.cluster_id === targetId);
      const sourceCluster = current.clusters.find((c) => c.cluster_id === sourceId);
      if (!targetCluster || !sourceCluster) continue;

      if (faceById.size > 0 && checkClusterMergeBlocked(targetCluster, sourceCluster, faceById, cannotSet)) {
        continue;
      }

      const targetKeys = targetCluster.face_ids
        .map((fid) => faceById.get(fid))
        .filter((f): f is EngineFaceObservation => Boolean(f))
        .map(faceConstraintKey);
      const sourceKeys = sourceCluster.face_ids
        .map((fid) => faceById.get(fid))
        .filter((f): f is EngineFaceObservation => Boolean(f))
        .map(faceConstraintKey);
      if (targetKeys.length > 0 && sourceKeys.length > 0) {
        constraintRecords.push({ targetKeys, sourceKeys });
      }

      current = mergeEngineClusters(current, targetId, sourceId);
      redirected.set(sourceId, targetId);
      mergedPairs.push({ ...pair, round });
      mergedThisRound += 1;
    }

    if (mergedThisRound === 0) break;
    rounds = round;
  }

  return {
    result: current,
    mergedPairs,
    totalMerges: mergedPairs.length,
    rounds,
    followUpMerges: mergedPairs.filter((p) => (p.round ?? 1) > 1).length,
    doubtfulCount: mergedPairs.filter((p) => p.doubtful).length,
    peopleBefore,
    peopleAfter: current.clusters.length,
    constraintRecords,
  };
}

