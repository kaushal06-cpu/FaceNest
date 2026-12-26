/**
 * Persists user merge (must-link) and split (cannot-link) corrections locally
 * so regrouping and future sorts remember the user's feedback.
 */
import type { ClusteringConstraints } from '../engine/facenestEngine';

const STORAGE_KEY = 'facenest_clustering_constraints_v1';
const MAX_PAIRS_PER_LIST = 2000;

function canonicalPair(a: string, b: string): [string, string] {
  return a < b ? [a, b] : [b, a];
}

function pairId(a: string, b: string): string {
  return a < b ? `${a}\u0000${b}` : `${b}\u0000${a}`;
}

export function loadClusteringConstraints(): ClusteringConstraints {
  if (typeof window === 'undefined' || !window.localStorage) {
    return { mustLink: [], cannotLink: [] };
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { mustLink: [], cannotLink: [] };
    const parsed = JSON.parse(raw) as Partial<ClusteringConstraints>;
    return {
      mustLink: Array.isArray(parsed.mustLink) ? parsed.mustLink : [],
      cannotLink: Array.isArray(parsed.cannotLink) ? parsed.cannotLink : [],
    };
  } catch {
    return { mustLink: [], cannotLink: [] };
  }
}

export function saveClusteringConstraints(constraints: ClusteringConstraints): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    const trimmed: ClusteringConstraints = {
      mustLink: constraints.mustLink.slice(-MAX_PAIRS_PER_LIST),
      cannotLink: constraints.cannotLink.slice(-MAX_PAIRS_PER_LIST),
    };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
  } catch {
    // ignore storage quota errors
  }
}

export function recordMergeConstraint(targetKeys: string[], sourceKeys: string[]): ClusteringConstraints {
  const current = loadClusteringConstraints();
  const mustMap = new Map<string, [string, string]>();
  for (const [a, b] of current.mustLink) mustMap.set(pairId(a, b), canonicalPair(a, b));
  const cannotSet = new Set(current.cannotLink.map(([a, b]) => pairId(a, b)));

  // Anchor merge between representative keys (up to 4x4) to keep storage compact
  const tSample = targetKeys.filter(Boolean).slice(0, 4);
  const sSample = sourceKeys.filter(Boolean).slice(0, 4);
  for (const a of tSample) {
    for (const b of sSample) {
      if (a === b) continue;
      const id = pairId(a, b);
      cannotSet.delete(id);
      mustMap.set(id, canonicalPair(a, b));
    }
  }

  const next: ClusteringConstraints = {
    mustLink: Array.from(mustMap.values()),
    cannotLink: current.cannotLink.filter(([a, b]) => cannotSet.has(pairId(a, b))),
  };
  saveClusteringConstraints(next);
  return next;
}

export function recordSplitConstraint(splitKey: string, remainingKeys: string[]): ClusteringConstraints {
  const current = loadClusteringConstraints();
  if (!splitKey) return current;
  const cannotMap = new Map<string, [string, string]>();
  for (const [a, b] of current.cannotLink) cannotMap.set(pairId(a, b), canonicalPair(a, b));
  const mustSet = new Set(current.mustLink.map(([a, b]) => pairId(a, b)));

  for (const other of remainingKeys.filter(Boolean)) {
    if (other === splitKey) continue;
    const id = pairId(splitKey, other);
    mustSet.delete(id);
    cannotMap.set(id, canonicalPair(splitKey, other));
  }

  const next: ClusteringConstraints = {
    mustLink: current.mustLink.filter(([a, b]) => mustSet.has(pairId(a, b))),
    cannotLink: Array.from(cannotMap.values()),
  };
  saveClusteringConstraints(next);
  return next;
}

export function recordClusterPairCannotLink(
  keysA: string[],
  keysB: string[]
): ClusteringConstraints {
  const current = loadClusteringConstraints();
  const cannotMap = new Map<string, [string, string]>();
  for (const [a, b] of current.cannotLink) cannotMap.set(pairId(a, b), canonicalPair(a, b));
  const mustSet = new Set(current.mustLink.map(([a, b]) => pairId(a, b)));

  const sampleA = keysA.filter(Boolean).slice(0, 4);
  const sampleB = keysB.filter(Boolean).slice(0, 4);
  for (const a of sampleA) {
    for (const b of sampleB) {
      if (a === b) continue;
      const id = pairId(a, b);
      mustSet.delete(id);
      cannotMap.set(id, canonicalPair(a, b));
    }
  }

  const next: ClusteringConstraints = {
    mustLink: current.mustLink.filter(([a, b]) => mustSet.has(pairId(a, b))),
    cannotLink: Array.from(cannotMap.values()),
  };
  saveClusteringConstraints(next);
  return next;
}

export function removeCannotLinkPair(a: string, b: string): ClusteringConstraints {
  const current = loadClusteringConstraints();
  const target = pairId(a, b);
  const next: ClusteringConstraints = {
    mustLink: current.mustLink,
    cannotLink: current.cannotLink.filter(([x, y]) => pairId(x, y) !== target),
  };
  saveClusteringConstraints(next);
  return next;
}

export function clearClusteringConstraints(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function countClusteringConstraints(c?: ClusteringConstraints): number {
  const cur = c ?? loadClusteringConstraints();
  return cur.mustLink.length + cur.cannotLink.length;
}

