import type { EngineImportResult } from '../types/facenest';

export interface TogetherSearchResult {
  photoPaths: string[];
  selectedPeople: Array<{ clusterId: string; name: string }>;
  matchCount: number;
}

/**
 * Finds all photos that contain EVERY selected person (2 or more chosen clusters).
 * Purely read-only — never modifies runs or deletes photos.
 */
export function findPhotosWithAllPeople(
  result: EngineImportResult,
  selectedClusterIds: string[]
): TogetherSearchResult {
  const uniqueIds = Array.from(new Set(selectedClusterIds.filter(Boolean)));
  if (uniqueIds.length < 2) {
    return { photoPaths: [], selectedPeople: [], matchCount: 0 };
  }

  const clusterById = new Map(result.clusters.map((c) => [c.cluster_id, c]));
  const faceToPhoto = new Map<string, string>();
  for (const f of result.all_faces ?? []) {
    faceToPhoto.set(f.face_id, f.photo_path);
  }

  const selectedPeople: Array<{ clusterId: string; name: string }> = [];
  const sets: Array<Set<string>> = [];

  for (const id of uniqueIds) {
    const c = clusterById.get(id);
    if (!c) return { photoPaths: [], selectedPeople: [], matchCount: 0 };
    selectedPeople.push({ clusterId: c.cluster_id, name: c.name });
    const photos = new Set<string>(c.photo_paths ?? []);
    if (photos.size === 0) {
      for (const fid of c.face_ids) {
        const pp = faceToPhoto.get(fid);
        if (pp) photos.add(pp);
      }
    }
    sets.push(photos);
  }

  const [first, ...rest] = sets;
  const common: string[] = [];
  for (const pp of first) {
    if (rest.every((s) => s.has(pp))) common.push(pp);
  }
  common.sort((a, b) => a.localeCompare(b));

  return {
    photoPaths: common,
    selectedPeople,
    matchCount: common.length,
  };
}
