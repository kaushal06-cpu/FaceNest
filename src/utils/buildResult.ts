/**
 * Turns scanned faces into people and copy actions. Kept free of DOM access so it can
 * run in groupWorker.ts: on thousands of faces it takes seconds, which would freeze the page.
 */
import {
  autoMergeConfidentSplits,
  clusterByAverageLink,
  resolveUniqueFilename,
  sanitizeFolderName,
  separateOthersFromClusters,
  type ClusteringConstraints,
} from '../engine/facenestEngine';
import type { EngineCopyAction, EngineFaceObservation, EngineImportResult } from '../types/facenest';
import { loadClusteringConstraints } from './clusteringConstraints';
import { applyKnownPeopleNames, loadKnownPeople } from './knownPeople';
import { hydrateClusterPhotoPaths } from './scrfdMath';

export function buildResultFromObservations(
  runId: string,
  sourceLabel: string,
  allFaces: EngineFaceObservation[],
  noFacePaths: string[],
  unreadableFiles: Array<{ path: string; reason: string }>,
  totalItems: number,
  matchThreshold: number,
  provider: string,
  cacheHits: number,
  elapsedSeconds: number,
  constraints?: ClusteringConstraints,
  applyKnownNames = true,
  options?: { exactThreshold?: boolean; known?: ReturnType<typeof loadKnownPeople> }
): EngineImportResult {
  const effectiveConstraints = constraints ?? loadClusteringConstraints();
  const { clusters: baseClusters, review } = clusterByAverageLink(
    allFaces,
    matchThreshold,
    0.52,
    15.0,
    36.0,
    effectiveConstraints
  );
  const rawClusters = options?.exactThreshold
    ? baseClusters
    : autoMergeConfidentSplits(
        baseClusters,
        allFaces,
        matchThreshold,
        effectiveConstraints
      ).clusters;
  const known = applyKnownNames ? (options?.known ?? loadKnownPeople()) : [];
  const { clusters: namedClusters } =
    known.length > 0 ? applyKnownPeopleNames(rawClusters, known) : { clusters: rawClusters };
  const { clusters: separatedClusters, others } = options?.exactThreshold
    ? { clusters: namedClusters, others: [] as EngineFaceObservation[] }
    : separateOthersFromClusters(namedClusters, allFaces);
  const clusters = hydrateClusterPhotoPaths(separatedClusters, allFaces);
  const othersPaths = Array.from(new Set(others.map((f) => f.photo_path)));
  const reviewPaths = Array.from(new Set(review.map((f) => f.photo_path)));

  const copy_actions: EngineCopyAction[] = [];
  const usedPerFolder = new Map<string, Set<string>>();
  const faceToPhoto = new Map<string, string>();
  for (const f of allFaces) faceToPhoto.set(f.face_id, f.photo_path);

  const pushCopy = (sourcePath: string, folder: string, reason: EngineCopyAction['reason']) => {
    const cleanFolder = sanitizeFolderName(folder);
    const used = usedPerFolder.get(cleanFolder) ?? new Set<string>();
    usedPerFolder.set(cleanFolder, used);
    const filePart = sourcePath.split(/[/\\]/).pop() ?? 'photo.jpg';
    const { name } = resolveUniqueFilename(filePart, used);
    copy_actions.push({
      source_path: sourcePath,
      destination_folder: cleanFolder,
      destination_path: `${cleanFolder}/${name}`,
      reason,
    });
  };

  const photoClusterCount = new Map<string, number>();
  for (const c of clusters) {
    for (const p of c.photo_paths ?? []) {
      photoClusterCount.set(p, (photoClusterCount.get(p) ?? 0) + 1);
    }
  }
  for (const c of clusters) {
    for (const p of c.photo_paths ?? []) {
      pushCopy(p, c.name, (photoClusterCount.get(p) ?? 1) > 1 ? 'group' : 'person');
    }
  }
  for (const op of othersPaths) pushCopy(op, 'Others', 'others');
  for (const rp of reviewPaths) pushCopy(rp, 'Review', 'review');
  for (const nf of noFacePaths) pushCopy(nf, 'No Face', 'no_face');

  return {
    run_id: runId,
    input_dir: sourceLabel,
    output_dir: `FaceNest_${runId}`,
    similarity_threshold: matchThreshold,
    match_threshold: matchThreshold,
    total_images_scanned: totalItems,
    model_name: 'On-device face sorting',
    provider,
    cache_hits: cacheHits,
    images_per_sec: elapsedSeconds > 0 ? Number((totalItems / elapsedSeconds).toFixed(2)) : 0,
    elapsed_seconds: Number(elapsedSeconds.toFixed(2)),
    clusters,
    others_faces: others,
    others_paths: othersPaths,
    review_faces: review,
    review_paths: reviewPaths,
    no_face_paths: noFacePaths,
    unreadable_files: unreadableFiles,
    copy_actions,
    all_faces: allFaces,
  };
}
