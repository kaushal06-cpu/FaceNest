/**
 * Remembers named people's face embeddings locally (localStorage) so future sorts
 * automatically suggest/apply saved names across runs.
 */
import { cosineSimilarity, l2Normalize, meanEmbedding } from '../engine/facenestEngine';
import type { EnginePersonCluster } from '../types/facenest';

const STORAGE_KEY = 'facenest_known_people_v1';
const MAX_KNOWN_PEOPLE = 500;

export interface KnownPersonRecord {
  id: string;
  name: string;
  embedding: number[];
  sampleCount: number;
  updatedAt: number;
}

const GENERIC_NAME_RE = /^(person|unnamed person)\s*\d*$/i;

export function isRememberableName(name: string): boolean {
  const trimmed = name.trim();
  if (!trimmed || trimmed.length < 2) return false;
  return !GENERIC_NAME_RE.test(trimmed);
}

export function loadKnownPeople(): KnownPersonRecord[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (p): p is KnownPersonRecord =>
        Boolean(p) &&
        typeof p.id === 'string' &&
        typeof p.name === 'string' &&
        Array.isArray(p.embedding) &&
        p.embedding.length > 0
    );
  } catch {
    return [];
  }
}

export function saveKnownPeopleList(list: KnownPersonRecord[]): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(list.slice(-MAX_KNOWN_PEOPLE)));
  } catch {
    // ignore storage quota errors
  }
}

export function rememberKnownPerson(
  name: string,
  embedding: number[],
  sampleCount = 1
): KnownPersonRecord[] {
  const cleanName = name.trim();
  if (!isRememberableName(cleanName) || !embedding || embedding.length === 0) {
    return loadKnownPeople();
  }
  const normalized = l2Normalize(embedding);
  const current = loadKnownPeople();
  const key = cleanName.toLowerCase();
  const existingIdx = current.findIndex((p) => p.name.trim().toLowerCase() === key);

  if (existingIdx >= 0) {
    const existing = current[existingIdx];
    const combinedCount = Math.min(200, Math.max(1, existing.sampleCount) + Math.max(1, sampleCount));
    const blended =
      existing.embedding.length === normalized.length
        ? meanEmbedding([existing.embedding, normalized])
        : normalized;
    current[existingIdx] = {
      ...existing,
      name: cleanName,
      embedding: blended,
      sampleCount: combinedCount,
      updatedAt: Date.now(),
    };
  } else {
    current.push({
      id: `kp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      name: cleanName,
      embedding: normalized,
      sampleCount: Math.max(1, sampleCount),
      updatedAt: Date.now(),
    });
  }

  saveKnownPeopleList(current);
  return current;
}

export function forgetKnownPerson(id: string): KnownPersonRecord[] {
  const next = loadKnownPeople().filter((p) => p.id !== id);
  saveKnownPeopleList(next);
  return next;
}

export function clearKnownPeople(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

/**
 * Matches unnamed clusters one-to-one against remembered named people.
 * Returns a new cluster list with matched names applied (`is_named: true`) and match count.
 */
export function applyKnownPeopleNames(
  clusters: EnginePersonCluster[],
  knownPeople: KnownPersonRecord[],
  threshold = 0.52
): { clusters: EnginePersonCluster[]; matchedCount: number } {
  if (clusters.length === 0 || knownPeople.length === 0) {
    return { clusters, matchedCount: 0 };
  }

  const candidates: Array<{ cIdx: number; kIdx: number; sim: number }> = [];
  for (let cIdx = 0; cIdx < clusters.length; cIdx++) {
    const c = clusters[cIdx];
    if (c.is_named || !c.centroid?.length) continue;
    for (let kIdx = 0; kIdx < knownPeople.length; kIdx++) {
      const kp = knownPeople[kIdx];
      if (!kp.embedding?.length || kp.embedding.length !== c.centroid.length) continue;
      const sim = cosineSimilarity(c.centroid, kp.embedding);
      if (sim >= threshold) {
        candidates.push({ cIdx, kIdx, sim });
      }
    }
  }

  candidates.sort((a, b) => b.sim - a.sim);
  const usedClusters = new Set<number>();
  const usedKnown = new Set<number>();
  // Pre-seed names held by clusters already explicitly named by the user,
  // unless another unnamed cluster has a strictly stronger match to the remembered person
  // (in which case we only leave existing manual name untouched and avoid duplicating names).
  const assigned = new Map<number, string>();
  const manualNameToIdx = new Map<string, number>();
  const existingNameLower = new Set<string>();
  for (let i = 0; i < clusters.length; i++) {
    if (clusters[i].is_named) {
      const lower = clusters[i].name.trim().toLowerCase();
      existingNameLower.add(lower);
      manualNameToIdx.set(lower, i);
    }
  }

  // First pass: optimal greedy matching among unnamed clusters for names not held manually.
  // If a remembered name IS held by an existing named cluster whose centroid matches worse
  // than this unnamed cluster by a clear margin (> 0.08), promote the stronger match ONLY
  // if the existing cluster is unnamed/auto-named or has zero centroid; keep one name per person.
  const promotedSwap = new Map<number, string>();
  const demotedToGeneric = new Set<number>();

  for (const cand of candidates) {
    if (usedClusters.has(cand.cIdx) || usedKnown.has(cand.kIdx)) continue;
    const kp = knownPeople[cand.kIdx];
    const candidateName = kp.name.trim().toLowerCase();

    if (existingNameLower.has(candidateName)) {
      const holderIdx = manualNameToIdx.get(candidateName);
      if (holderIdx !== undefined) {
        const holder = clusters[holderIdx];
        const holderSim =
          holder.centroid?.length === kp.embedding.length
            ? cosineSimilarity(holder.centroid, kp.embedding)
            : -1;
        // Reassign only when the new cluster is a substantially stronger match (> +0.08) than the existing holder
        // and the holder is clearly NOT a strong match (< 0.45) to that remembered person.
        if (cand.sim > holderSim + 0.08 && holderSim < 0.45) {
          usedClusters.add(cand.cIdx);
          usedKnown.add(cand.kIdx);
          promotedSwap.set(cand.cIdx, kp.name);
          demotedToGeneric.add(holderIdx);
        }
      }
      continue;
    }

    usedClusters.add(cand.cIdx);
    usedKnown.add(cand.kIdx);
    existingNameLower.add(candidateName);
    assigned.set(cand.cIdx, kp.name);
  }

  if (assigned.size === 0 && promotedSwap.size === 0) return { clusters, matchedCount: 0 };

  let nextPersonNum = 1;
  const takenLower = new Set<string>(
    clusters.map((c, idx) => (demotedToGeneric.has(idx) ? '' : c.name.trim().toLowerCase()))
  );
  for (const v of assigned.values()) takenLower.add(v.trim().toLowerCase());
  for (const v of promotedSwap.values()) takenLower.add(v.trim().toLowerCase());

  const nextGenericName = () => {
    while (takenLower.has(`person ${nextPersonNum}`)) nextPersonNum += 1;
    const n = `Person ${nextPersonNum}`;
    takenLower.add(n.toLowerCase());
    nextPersonNum += 1;
    return n;
  };

  const next = clusters.map((c, idx) => {
    const promoted = promotedSwap.get(idx);
    if (promoted) return { ...c, name: promoted, is_named: true };
    if (demotedToGeneric.has(idx)) {
      return { ...c, name: nextGenericName(), is_named: false };
    }
    const matchedName = assigned.get(idx);
    return matchedName ? { ...c, name: matchedName, is_named: true } : c;
  });
  return { clusters: next, matchedCount: assigned.size + promotedSwap.size };
}
