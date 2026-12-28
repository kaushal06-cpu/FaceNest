import { cosineSimilarity, isSideOrProfileFace, l2Normalize } from '../engine/facenestEngine';

export interface FindPersonRef {
  id: string;
  fileName: string;
  cropDataUrl?: string;
  embedding: number[];
  bboxNorm: [number, number, number, number];
  blurScore: number;
  faceSizePx: number;
  detScore: number;
  isBlurry: boolean;
  isSmall: boolean;
  isSide: boolean;
  warnings: string[];
}

export interface FindPerson {
  id: string;
  name: string;
  references: FindPersonRef[];
  confirmedEmbeddings: number[][];
  rejectedEmbeddings: number[][];
  createdAt: number;
}

export type FindSourceKind = 'image' | 'pdf-page' | 'video-frame';

export interface FindSearchSourceItem {
  id: string;
  sourceKind: FindSourceKind;
  fileName: string;
  relPath: string;
  /** For PDF pages (1-based). */
  pageNumber?: number;
  totalPages?: number;
  /** For video frames. */
  videoId?: string;
  videoFileName?: string;
  timestampSeconds?: number;
  durationSeconds?: number;
}

export interface FindDetectedFace {
  faceIndex: number;
  bboxNorm: [number, number, number, number];
  detScore: number;
  blurScore: number;
  faceSizePx: number;
  landmarks_5?: number[][];
  embedding: number[];
}

export type FindMatchStatus = 'confident' | 'possible' | 'confirmed' | 'rejected';

export interface FindMatchEntry {
  id: string;
  personId: string;
  sourceItem: FindSearchSourceItem;
  faceIndex: number;
  faceCountInSource: number;
  bboxNorm: [number, number, number, number];
  /** Blended similarity score in [0, 1]. */
  score: number;
  /** Raw best similarity across references before rejection penalties. */
  rawScore: number;
  status: FindMatchStatus;
  autoStatus: 'confident' | 'possible';
  reasonTags: string[];
  blurScore: number;
  faceSizePx: number;
  embedding: number[];
}

export interface VideoTimeRange {
  videoId: string;
  videoFileName: string;
  startSeconds: number;
  endSeconds: number;
  peakScore: number;
  peakTimestampSeconds: number;
  frameCount: number;
  bestMatchId: string;
}

export interface FindMatchOptions {
  confidentThreshold?: number;
  possibleThreshold?: number;
  blurThreshold?: number;
  minFaceSizePx?: number;
  /** Minimum lead over the closest competing person before entering Confident (default 0.06). */
  competitorMargin?: number;
  /** Optional extra non-target face embeddings (e.g. from Sort clusters) to guard against lookalikes. */
  competitorEmbeddings?: number[][];
  /** Optional map of matchId -> user override ('confirmed' | 'rejected'). */
  overrides?: Map<string, 'confirmed' | 'rejected'>;
}

export const DEFAULT_FIND_CONFIDENT_THRESHOLD = 0.48;
export const DEFAULT_FIND_POSSIBLE_THRESHOLD = 0.38;
export const DEFAULT_FIND_BLUR_THRESHOLD = 55;
export const DEFAULT_FIND_MIN_FACE_PX = 48;
export const DEFAULT_FIND_COMPETITOR_MARGIN = 0.06;

/**
 * Computes the "Maybe pending" cut-off from the chosen Confident threshold.
 * Grounded in held-out + occlusion tests where impostors reached 0.363 (beard/glasses)
 * and dropped to 0 false positives at 0.38.
 */
export function computePossibleThreshold(confidentThreshold: number): number {
  const safeConf = Math.max(0.32, confidentThreshold);
  if (safeConf <= DEFAULT_FIND_POSSIBLE_THRESHOLD + 0.04) {
    return Math.max(0.28, Number((safeConf - 0.04).toFixed(2)));
  }
  return DEFAULT_FIND_POSSIBLE_THRESHOLD;
}

export interface FindMatchCounts {
  pending: number;
  confirmed: number;
  rejected: number;
  total: number;
  surePending: number;
  maybePending: number;
}

export interface FindRecheckDiffItem {
  matchId: string;
  personId: string;
  fileName: string;
  kind: 'added' | 'removed' | 'tier_changed' | 'score_changed';
  prevStatus?: FindMatchStatus;
  nextStatus?: FindMatchStatus;
  prevScore?: number;
  nextScore?: number;
}

export interface FindRecheckPlan {
  proposedMatches: FindMatchEntry[];
  added: FindRecheckDiffItem[];
  removed: FindRecheckDiffItem[];
  tierChanged: FindRecheckDiffItem[];
  scoreChanged: FindRecheckDiffItem[];
  keptConfirmed: number;
  keptRejected: number;
  unchangedCount: number;
}

/**
 * Deterministic stable match ID keyed to person + source + face index.
 * Stays identical across re-checks, reloads, and History reopen.
 */
export function buildFindMatchId(
  personId: string,
  sourceItem: Pick<FindSearchSourceItem, 'id' | 'sourceKind' | 'relPath' | 'fileName' | 'pageNumber' | 'timestampSeconds'>,
  faceIndex: number
): string {
  const srcKey =
    sourceItem.id ||
    `${sourceItem.sourceKind}|${sourceItem.relPath || sourceItem.fileName}|p${sourceItem.pageNumber ?? ''}|t${sourceItem.timestampSeconds ?? ''}`;
  return `${personId}::${srcKey}::${faceIndex}`;
}

/**
 * Exact counts invariant: pending + confirmed + rejected === total.
 */
export function computeFindMatchCounts(matches: FindMatchEntry[]): FindMatchCounts {
  let surePending = 0;
  let maybePending = 0;
  let confirmed = 0;
  let rejected = 0;
  for (const m of matches) {
    if (m.status === 'confirmed') confirmed += 1;
    else if (m.status === 'rejected') rejected += 1;
    else if (m.status === 'confident') surePending += 1;
    else maybePending += 1;
  }
  const pending = surePending + maybePending;
  return {
    pending,
    confirmed,
    rejected,
    total: pending + confirmed + rejected,
    surePending,
    maybePending,
  };
}

/**
 * Updates ONLY the matches whose stable IDs are in targetIds.
 * Never re-scores, moves, reorders, adds, or removes any other match.
 */
export function applyDecisionToMatches(
  matches: FindMatchEntry[],
  targetIds: Iterable<string>,
  decision: 'confirmed' | 'rejected'
): { matches: FindMatchEntry[]; changedCount: number; changedMatches: FindMatchEntry[] } {
  const targets = new Set(targetIds);
  if (targets.size === 0) {
    return { matches, changedCount: 0, changedMatches: [] };
  }
  const changedMatches: FindMatchEntry[] = [];
  const next = matches.map((m) => {
    if (!targets.has(m.id)) return m;
    if (m.status === decision) return m;
    const updated: FindMatchEntry = { ...m, status: decision };
    changedMatches.push(updated);
    return updated;
  });
  return {
    matches: next,
    changedCount: changedMatches.length,
    changedMatches,
  };
}

export function assessFaceQuality(face: {
  blurScore: number;
  faceSizePx: number;
  detScore: number;
  landmarks_5?: number[][];
}): {
  isBlurry: boolean;
  isSmall: boolean;
  isSide: boolean;
  isLowDet: boolean;
  warnings: string[];
  tags: string[];
} {
  const isBlurry = face.blurScore > 0 && face.blurScore < DEFAULT_FIND_BLUR_THRESHOLD;
  const isSmall = face.faceSizePx > 0 && face.faceSizePx < DEFAULT_FIND_MIN_FACE_PX;
  const isLowDet = face.detScore > 0 && face.detScore < 0.62;
  const isSide = isSideOrProfileFace({
    face_id: '',
    photo_path: '',
    det_score: face.detScore,
    blur_score: face.blurScore,
    face_size_px: face.faceSizePx,
    landmarks_5: face.landmarks_5,
    embedding: [],
  });

  const warnings: string[] = [];
  const tags: string[] = [];
  if (isBlurry) {
    warnings.push('Too blurry — results may be less accurate. Add a sharper photo if possible.');
    tags.push('Blurry');
  }
  if (isSmall) {
    warnings.push('Face is small in this photo — a closer shot works better.');
    tags.push('Small face');
  }
  if (isSide) {
    warnings.push('Side/turned angle detected — add a front-facing photo too for best matches.');
    tags.push('Side angle');
  }
  if (isLowDet) {
    tags.push('Low confidence');
  }

  return { isBlurry, isSmall, isSide, isLowDet, warnings, tags };
}

/**
 * Scores a single detected face against ALL references (and learned confirmations/rejections)
 * of one target person.
 * - Uses 60% best single reference + 40% top-2 mean when >= 2 positive embeddings exist.
 * - Applies a strong penalty when the face closely resembles a user-rejected embedding.
 */
export function scoreFaceAgainstPerson(
  faceEmbedding: number[],
  person: FindPerson
): { score: number; rawScore: number; rejectedSimilarity: number } {
  const positives = [
    ...person.references.map((r) => r.embedding),
    ...person.confirmedEmbeddings,
  ].filter((e) => e && e.length > 0);

  if (!faceEmbedding.length || positives.length === 0) {
    return { score: 0, rawScore: 0, rejectedSimilarity: 0 };
  }

  const fNorm = l2Normalize(faceEmbedding);
  const sims: number[] = positives
    .map((ref) => cosineSimilarity(fNorm, l2Normalize(ref)))
    .sort((a, b) => b - a);

  const best = sims[0] ?? 0;
  const rawScore =
    sims.length >= 2 ? 0.6 * best + 0.4 * ((sims[0] + sims[1]) / 2) : best;

  let rejectedSimilarity = 0;
  for (const rej of person.rejectedEmbeddings) {
    if (!rej || !rej.length) continue;
    const rs = cosineSimilarity(fNorm, l2Normalize(rej));
    if (rs > rejectedSimilarity) rejectedSimilarity = rs;
  }

  // If the face looks very similar to something the user explicitly rejected, push it down.
  let penalty = 0;
  if (rejectedSimilarity >= 0.85) {
    penalty = 0.25;
  } else if (rejectedSimilarity >= 0.72 && rejectedSimilarity >= rawScore + 0.05) {
    penalty = 0.14;
  }

  const score = Math.max(0, Math.min(1, rawScore - penalty));
  return { score, rawScore, rejectedSimilarity };
}

/**
 * Matches all detected faces in a single image, PDF page, or video frame against every
 * target person.
 *
 * Guarantee: Within one source item (image/page/frame), **at most one face** is assigned to
 * the same person. Greedy assignment runs in descending match-score order so the clearest
 * matching face wins and two faces in one image are never given to the same person.
 */
export function matchFacesInSourceToPeople(
  sourceItem: FindSearchSourceItem,
  faces: FindDetectedFace[],
  people: FindPerson[],
  options: FindMatchOptions = {}
): FindMatchEntry[] {
  if (faces.length === 0 || people.length === 0) return [];

  const confidentThresh = options.confidentThreshold ?? DEFAULT_FIND_CONFIDENT_THRESHOLD;
  const possibleThresh = Math.min(
    confidentThresh - 0.04,
    options.possibleThreshold ?? computePossibleThreshold(confidentThresh)
  );
  const competitorMargin = options.competitorMargin ?? DEFAULT_FIND_COMPETITOR_MARGIN;
  const competitorVecs = (options.competitorEmbeddings ?? [])
    .filter((e) => e && e.length > 0)
    .map((e) => l2Normalize(e));
  const overrides = options.overrides;

  // Precompute each person's raw score against every face so we can apply a competitor-margin check.
  const personFaceScore = new Map<string, number>();
  for (const person of people) {
    if (person.references.length === 0 && person.confirmedEmbeddings.length === 0) continue;
    for (const face of faces) {
      if (!face.embedding?.length) continue;
      const { score } = scoreFaceAgainstPerson(face.embedding, person);
      personFaceScore.set(`${person.id}::${face.faceIndex}`, score);
    }
  }

  interface Candidate {
    person: FindPerson;
    face: FindDetectedFace;
    score: number;
    rawScore: number;
    rejectedSimilarity: number;
    bestOtherScore: number;
    quality: ReturnType<typeof assessFaceQuality>;
  }

  const candidates: Candidate[] = [];
  for (const person of people) {
    if (person.references.length === 0 && person.confirmedEmbeddings.length === 0) continue;
    for (const face of faces) {
      if (!face.embedding?.length) continue;
      const { score, rawScore, rejectedSimilarity } = scoreFaceAgainstPerson(
        face.embedding,
        person
      );
      let bestOtherScore = 0;
      for (const other of people) {
        if (other.id === person.id) continue;
        const otherScore = personFaceScore.get(`${other.id}::${face.faceIndex}`) ?? 0;
        if (otherScore > bestOtherScore) bestOtherScore = otherScore;
      }
      if (competitorVecs.length > 0) {
        const fNorm = l2Normalize(face.embedding);
        for (const cv of competitorVecs) {
          const cs = cosineSimilarity(fNorm, cv);
          if (cs > bestOtherScore) bestOtherScore = cs;
        }
      }
      const quality = assessFaceQuality(face);
      const minPossible = possibleThresh;
      const matchId = buildFindMatchId(person.id, sourceItem, face.faceIndex);
      if (score >= minPossible || overrides?.has(matchId)) {
        candidates.push({ person, face, score, rawScore, rejectedSimilarity, bestOtherScore, quality });
      }
    }
  }

  // Descending score order ensures the best face wins each (person, sourceItem) slot.
  candidates.sort((a, b) => b.score - a.score);

  const usedPersons = new Set<string>();
  const usedFaces = new Set<number>();
  const results: FindMatchEntry[] = [];

  for (const c of candidates) {
    const matchId = buildFindMatchId(c.person.id, sourceItem, c.face.faceIndex);
    const override = overrides?.get(matchId);
    const isHard =
      c.quality.isBlurry || c.quality.isSmall || c.quality.isSide || c.quality.isLowDet;
    const isAmbiguous =
      competitorMargin > 0 &&
      c.bestOtherScore > 0 &&
      c.score - c.bestOtherScore < competitorMargin;
    const reasonTags = isAmbiguous && !c.quality.tags.includes('Close match')
      ? [...c.quality.tags, 'Close match']
      : c.quality.tags;

    // Blurry, small, side, low-detection, or ambiguous lookalike faces always stay in Possible until confirmed.
    const autoStatus: 'confident' | 'possible' =
      !isHard && !isAmbiguous && c.score >= confidentThresh ? 'confident' : 'possible';

    // Always preserve explicit rejected decision so it never returns for that person.
    // Do NOT let a rejected face take a slot away from another valid face in the same photo.
    if (override === 'rejected') {
      results.push({
        id: matchId,
        personId: c.person.id,
        sourceItem,
        faceIndex: c.face.faceIndex,
        faceCountInSource: faces.length,
        bboxNorm: c.face.bboxNorm,
        score: c.score,
        rawScore: c.rawScore,
        status: 'rejected',
        autoStatus,
        reasonTags,
        blurScore: c.face.blurScore,
        faceSizePx: c.face.faceSizePx,
        embedding: c.face.embedding,
      });
      continue;
    }

    if (usedPersons.has(c.person.id)) continue;
    if (usedFaces.has(c.face.faceIndex)) continue;

    usedPersons.add(c.person.id);
    usedFaces.add(c.face.faceIndex);

    results.push({
      id: matchId,
      personId: c.person.id,
      sourceItem,
      faceIndex: c.face.faceIndex,
      faceCountInSource: faces.length,
      bboxNorm: c.face.bboxNorm,
      score: c.score,
      rawScore: c.rawScore,
      status: override ?? autoStatus,
      autoStatus,
      reasonTags,
      blurScore: c.face.blurScore,
      faceSizePx: c.face.faceSizePx,
      embedding: c.face.embedding,
    });
  }

  return results;
}

/**
 * Re-matches an entire collection of already-scanned sources (no rescanning!)
 * whenever the user changes strictness or confirms/rejects a match.
 */
export function rematchAllSources(
  scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }>,
  people: FindPerson[],
  options: FindMatchOptions = {}
): FindMatchEntry[] {
  const all: FindMatchEntry[] = [];
  for (const item of scanned) {
    all.push(...matchFacesInSourceToPeople(item.sourceItem, item.faces, people, options));
  }
  return all;
}

/**
 * Computes a preview of what "Re-check matches" would change using current feedback/strictness,
 * while strictly preserving every confirmed and rejected decision by stable match ID.
 * A rejected match NEVER returns as pending/confident/possible for that person.
 */
export function computeRecheckPlan(
  currentMatches: FindMatchEntry[],
  scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }>,
  people: FindPerson[],
  options: FindMatchOptions = {}
): FindRecheckPlan {
  const lockedDecisions = new Map<string, 'confirmed' | 'rejected'>(options.overrides);
  const currentById = new Map<string, FindMatchEntry>();
  for (const m of currentMatches) {
    currentById.set(m.id, m);
    if (m.status === 'confirmed' || m.status === 'rejected') {
      lockedDecisions.set(m.id, m.status);
    }
  }

  const rawProposed = rematchAllSources(scanned, people, {
    ...options,
    overrides: lockedDecisions,
  });

  const proposedById = new Map<string, FindMatchEntry>();
  const proposedMatches: FindMatchEntry[] = [];
  for (const p of rawProposed) {
    const locked = lockedDecisions.get(p.id);
    const prev = currentById.get(p.id);
    const entry: FindMatchEntry =
      locked && prev
        ? { ...prev, status: locked }
        : locked
          ? { ...p, status: locked }
          : p;
    if (proposedById.has(entry.id)) continue;
    proposedById.set(entry.id, entry);
    proposedMatches.push(entry);
  }

  // Guarantee NO confirmed or rejected decision is ever lost even if score dipped below threshold.
  for (const [id, decision] of lockedDecisions.entries()) {
    if (!proposedById.has(id)) {
      const prev = currentById.get(id);
      if (prev) {
        const preserved: FindMatchEntry = { ...prev, status: decision };
        proposedById.set(id, preserved);
        proposedMatches.push(preserved);
      }
    }
  }

  const added: FindRecheckDiffItem[] = [];
  const removed: FindRecheckDiffItem[] = [];
  const tierChanged: FindRecheckDiffItem[] = [];
  const scoreChanged: FindRecheckDiffItem[] = [];
  let keptConfirmed = 0;
  let keptRejected = 0;
  let unchangedCount = 0;

  for (const next of proposedMatches) {
    const prev = currentById.get(next.id);
    if (!prev) {
      if (next.status === 'confirmed') keptConfirmed += 1;
      else if (next.status === 'rejected') keptRejected += 1;
      else {
        added.push({
          matchId: next.id,
          personId: next.personId,
          fileName: next.sourceItem.fileName,
          kind: 'added',
          nextStatus: next.status,
          nextScore: next.score,
        });
      }
      continue;
    }
    if (next.status === 'confirmed') {
      keptConfirmed += 1;
      unchangedCount += 1;
      continue;
    }
    if (next.status === 'rejected') {
      keptRejected += 1;
      unchangedCount += 1;
      continue;
    }
    const scoreDelta = Math.abs(next.score - prev.score);
    if (prev.status !== next.status) {
      tierChanged.push({
        matchId: next.id,
        personId: next.personId,
        fileName: next.sourceItem.fileName,
        kind: 'tier_changed',
        prevStatus: prev.status,
        nextStatus: next.status,
        prevScore: prev.score,
        nextScore: next.score,
      });
    } else if (scoreDelta >= 0.005) {
      scoreChanged.push({
        matchId: next.id,
        personId: next.personId,
        fileName: next.sourceItem.fileName,
        kind: 'score_changed',
        prevStatus: prev.status,
        nextStatus: next.status,
        prevScore: prev.score,
        nextScore: next.score,
      });
    } else {
      unchangedCount += 1;
    }
  }

  for (const prev of currentMatches) {
    if (!proposedById.has(prev.id)) {
      removed.push({
        matchId: prev.id,
        personId: prev.personId,
        fileName: prev.sourceItem.fileName,
        kind: 'removed',
        prevStatus: prev.status,
        prevScore: prev.score,
      });
    }
  }

  return {
    proposedMatches,
    added,
    removed,
    tierChanged,
    scoreChanged,
    keptConfirmed,
    keptRejected,
    unchangedCount,
  };
}

/**
 * Applies a user's Confirm or Reject feedback to a target person's learned embeddings.
 * Blurry confirmed faces (when blurScore is supplied and below DEFAULT_FIND_BLUR_THRESHOLD)
 * are never added to confirmedEmbeddings so they cannot degrade the query template.
 */
export function applyPersonFeedback(
  person: FindPerson,
  embedding: number[],
  decision: 'confirmed' | 'rejected',
  blurScore?: number
): FindPerson {
  if (!embedding.length) return person;
  const target = l2Normalize(embedding);
  const notSameVec = (v: number[]) => cosineSimilarity(l2Normalize(v), target) < 0.995;

  if (decision === 'confirmed') {
    const isBlurry = typeof blurScore === 'number' && blurScore > 0 && blurScore < DEFAULT_FIND_BLUR_THRESHOLD;
    const nextConfirmed = isBlurry
      ? person.confirmedEmbeddings
      : [...person.confirmedEmbeddings.filter(notSameVec), target].slice(-25);
    const nextRejected = person.rejectedEmbeddings.filter(notSameVec);
    return { ...person, confirmedEmbeddings: nextConfirmed, rejectedEmbeddings: nextRejected };
  }

  const nextRejected = [...person.rejectedEmbeddings.filter(notSameVec), target].slice(-50);
  const nextConfirmed = person.confirmedEmbeddings.filter(notSameVec);
  return { ...person, confirmedEmbeddings: nextConfirmed, rejectedEmbeddings: nextRejected };
}

/**
 * Explicitly promotes a confirmed match into a person's saved reference list.
 * Never called automatically so poor/wrong matches cannot silently alter references.
 */
export function addMatchAsReference(
  person: FindPerson,
  match: FindMatchEntry,
  cropDataUrl?: string
): { person: FindPerson; addedRefId: string | null; reason?: 'not_confirmed' | 'duplicate' | 'no_embedding' } {
  if (match.status !== 'confirmed') {
    return { person, addedRefId: null, reason: 'not_confirmed' };
  }
  if (!match.embedding?.length) {
    return { person, addedRefId: null, reason: 'no_embedding' };
  }
  const target = l2Normalize(match.embedding);
  const alreadyPresent = person.references.some(
    (r) => r.embedding?.length > 0 && cosineSimilarity(l2Normalize(r.embedding), target) >= 0.992
  );
  if (alreadyPresent) {
    return { person, addedRefId: null, reason: 'duplicate' };
  }
  const q = assessFaceQuality({
    blurScore: match.blurScore,
    faceSizePx: match.faceSizePx,
    detScore: 0.8,
  });
  const refId = `ref_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const newRef: FindPersonRef = {
    id: refId,
    fileName: match.sourceItem.fileName,
    cropDataUrl,
    embedding: target,
    bboxNorm: match.bboxNorm,
    blurScore: match.blurScore,
    faceSizePx: match.faceSizePx,
    detScore: 0.8,
    isBlurry: q.isBlurry,
    isSmall: q.isSmall,
    isSide: q.isSide,
    warnings: q.warnings,
  };
  return {
    person: {
      ...person,
      references: [...person.references, newRef],
    },
    addedRefId: refId,
  };
}

export function removeReferenceFromPerson(person: FindPerson, refId: string): FindPerson {
  return {
    ...person,
    references: person.references.filter((r) => r.id !== refId),
  };
}

/**
 * Groups matched video frames into continuous time ranges per (personId, videoId).
 */
export function computeVideoTimeRanges(
  matches: FindMatchEntry[],
  personId: string,
  gapSeconds = 1.6
): VideoTimeRange[] {
  const videoMatches = matches
    .filter(
      (m) =>
        m.personId === personId &&
        m.status !== 'rejected' &&
        m.sourceItem.sourceKind === 'video-frame' &&
        typeof m.sourceItem.timestampSeconds === 'number'
    )
    .sort((a, b) => {
      const va = a.sourceItem.videoId ?? a.sourceItem.fileName;
      const vb = b.sourceItem.videoId ?? b.sourceItem.fileName;
      if (va !== vb) return va.localeCompare(vb);
      return (a.sourceItem.timestampSeconds ?? 0) - (b.sourceItem.timestampSeconds ?? 0);
    });

  const ranges: VideoTimeRange[] = [];
  for (const m of videoMatches) {
    const vid = m.sourceItem.videoId ?? m.sourceItem.fileName;
    const vname = m.sourceItem.videoFileName ?? m.sourceItem.fileName;
    const t = m.sourceItem.timestampSeconds ?? 0;
    const last = ranges[ranges.length - 1];
    if (last && last.videoId === vid && t - last.endSeconds <= gapSeconds) {
      last.endSeconds = Math.max(last.endSeconds, t);
      last.frameCount += 1;
      if (m.score > last.peakScore) {
        last.peakScore = m.score;
        last.peakTimestampSeconds = t;
        last.bestMatchId = m.id;
      }
    } else {
      ranges.push({
        videoId: vid,
        videoFileName: vname,
        startSeconds: t,
        endSeconds: t,
        peakScore: m.score,
        peakTimestampSeconds: t,
        frameCount: 1,
        bestMatchId: m.id,
      });
    }
  }
  return ranges;
}

export function formatTimecode(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function csvEscape(val: string): string {
  if (/[",\n\r]/.test(val)) {
    return `"${val.replace(/"/g, '""')}"`;
  }
  return val;
}

export function buildFindPeopleCsv(
  matches: FindMatchEntry[],
  people: FindPerson[],
  includePossible = true
): string {
  const personName = new Map(people.map((p) => [p.id, p.name]));
  const rows: string[] = ['person,status,source_type,file,page_or_time,score_percent,bbox_norm'];

  const filtered = matches
    .filter((m) => m.status === 'confident' || m.status === 'confirmed' || (includePossible && m.status === 'possible'))
    .sort((a, b) => {
      const na = personName.get(a.personId) ?? '';
      const nb = personName.get(b.personId) ?? '';
      if (na !== nb) return na.localeCompare(nb);
      return b.score - a.score;
    });

  for (const m of filtered) {
    const pName = personName.get(m.personId) ?? m.personId;
    const fileLabel =
      m.sourceItem.sourceKind === 'video-frame'
        ? m.sourceItem.videoFileName ?? m.sourceItem.fileName
        : m.sourceItem.relPath || m.sourceItem.fileName;
    const pageOrTime =
      m.sourceItem.sourceKind === 'pdf-page'
        ? `Page ${m.sourceItem.pageNumber ?? 1}`
        : m.sourceItem.sourceKind === 'video-frame'
          ? formatTimecode(m.sourceItem.timestampSeconds ?? 0)
          : '';
    const bboxStr = m.bboxNorm.map((v) => v.toFixed(4)).join(';');
    rows.push(
      [
        csvEscape(pName),
        csvEscape(m.status),
        csvEscape(m.sourceItem.sourceKind),
        csvEscape(fileLabel),
        csvEscape(pageOrTime),
        (m.score * 100).toFixed(1),
        csvEscape(bboxStr),
      ].join(',')
    );
  }
  return rows.join('\n') + '\n';
}

export function categorizeFindResults(
  people: FindPerson[],
  matches: FindMatchEntry[]
): {
  confidentByPerson: Map<string, FindMatchEntry[]>;
  possibleByPerson: Map<string, FindMatchEntry[]>;
  notFoundPeople: FindPerson[];
} {
  const confidentByPerson = new Map<string, FindMatchEntry[]>();
  const possibleByPerson = new Map<string, FindMatchEntry[]>();

  for (const p of people) {
    confidentByPerson.set(p.id, []);
    possibleByPerson.set(p.id, []);
  }

  for (const m of matches) {
    if (m.status === 'rejected') continue;
    if (m.status === 'confident' || m.status === 'confirmed') {
      const list = confidentByPerson.get(m.personId) ?? [];
      list.push(m);
      confidentByPerson.set(m.personId, list);
    } else if (m.status === 'possible') {
      const list = possibleByPerson.get(m.personId) ?? [];
      list.push(m);
      possibleByPerson.set(m.personId, list);
    }
  }

  for (const list of confidentByPerson.values()) {
    list.sort((a, b) => b.score - a.score);
  }
  for (const list of possibleByPerson.values()) {
    list.sort((a, b) => b.score - a.score);
  }

  const notFoundPeople = people.filter(
    (p) =>
      (confidentByPerson.get(p.id)?.length ?? 0) === 0 &&
      (possibleByPerson.get(p.id)?.length ?? 0) === 0
  );

  return { confidentByPerson, possibleByPerson, notFoundPeople };
}

export interface SortClusterFaceInput {
  face_id: string;
  photo_path: string;
  det_score: number;
  blur_score: number;
  face_size_px: number;
  bbox_norm?: [number, number, number, number];
  landmarks_5?: number[][];
  embedding: number[];
}

export interface SortClusterSummaryInput {
  cluster_id: string;
  name: string;
  face_ids: string[];
}

/**
 * Selects up to `maxRefs` clearest, diverse face embeddings from a Sort group
 * to seed Find People without adding near-duplicate frames.
 */
export function buildReferencesFromSortCluster(
  cluster: SortClusterSummaryInput,
  allFaces: SortClusterFaceInput[],
  maxRefs = 6
): FindPersonRef[] {
  const idSet = new Set(cluster.face_ids);
  const candidates = allFaces
    .filter((f) => idSet.has(f.face_id) && f.embedding && f.embedding.length > 0)
    .map((f) => {
      const q = assessFaceQuality({
        blurScore: f.blur_score,
        faceSizePx: f.face_size_px,
        detScore: f.det_score,
        landmarks_5: f.landmarks_5,
      });
      const qualityRank =
        (q.isBlurry ? 0 : 40) +
        (q.isSmall ? 0 : 30) +
        (q.isSide ? 0 : 20) +
        Math.min(10, Math.max(0, (f.det_score || 0) * 10)) +
        Math.min(15, (f.blur_score || 0) / 20) +
        Math.min(15, (f.face_size_px || 0) / 20);
      return { f, q, qualityRank, norm: l2Normalize(f.embedding) };
    })
    .sort((a, b) => b.qualityRank - a.qualityRank);

  const chosen: FindPersonRef[] = [];
  const chosenNorms: number[][] = [];
  for (const cand of candidates) {
    if (chosen.length >= maxRefs) break;
    // Skip near-identical frames so references cover diverse poses/lighting/ages.
    if (chosenNorms.some((prev) => cosineSimilarity(prev, cand.norm) >= 0.96)) continue;
    chosenNorms.push(cand.norm);
    chosen.push({
      id: `sortref_${cluster.cluster_id}_${cand.f.face_id}`,
      fileName: cand.f.photo_path || cluster.name,
      embedding: cand.norm,
      bboxNorm: cand.f.bbox_norm ?? [0, 0, 1, 1],
      blurScore: cand.f.blur_score,
      faceSizePx: cand.f.face_size_px,
      detScore: cand.f.det_score,
      isBlurry: cand.q.isBlurry,
      isSmall: cand.q.isSmall,
      isSide: cand.q.isSide,
      warnings: cand.q.warnings,
    });
  }
  return chosen;
}

/**
 * Re-searches already-scanned sources using each person's current references +
 * confirmed embeddings and returns ONLY newly discovered candidate matches
 * (never duplicating IDs already confirmed, rejected, or pending).
 */
export function findMoreLikeConfirmed(
  scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }>,
  people: FindPerson[],
  existingMatches: FindMatchEntry[],
  options: FindMatchOptions = {}
): FindMatchEntry[] {
  const existingIds = new Set(existingMatches.map((m) => m.id));
  const locked = new Map<string, 'confirmed' | 'rejected'>(options.overrides);
  for (const m of existingMatches) {
    if (m.status === 'confirmed' || m.status === 'rejected') {
      locked.set(m.id, m.status);
    }
  }
  const fresh = rematchAllSources(scanned, people, { ...options, overrides: locked });
  return fresh.filter(
    (m) =>
      !existingIds.has(m.id) &&
      (m.status === 'confident' || m.status === 'possible')
  );
}

export interface PhotoFaceExplanation {
  faceIndex: number;
  bboxNorm: [number, number, number, number];
  detScore: number;
  blurScore: number;
  faceSizePx: number;
  tags: string[];
  rawScore: number;
  score: number;
  rejectedSimilarity: number;
  verdict: 'matched_confident' | 'matched_possible' | 'blocked_by_quality' | 'blocked_by_rejection' | 'below_cutoff';
  reason: string;
}

export interface PhotoMissExplanation {
  fileName: string;
  personName: string;
  confidentThreshold: number;
  possibleThreshold: number;
  faceCount: number;
  faces: PhotoFaceExplanation[];
  summary: string;
}

/**
 * Explains why a given photo matched or missed a person: whether any face was
 * detected, each face's quality, similarity score, rejection penalty, and cut-offs.
 */
export function explainPhotoForPerson(
  fileName: string,
  faces: FindDetectedFace[],
  person: FindPerson,
  confidentThreshold = DEFAULT_FIND_CONFIDENT_THRESHOLD,
  possibleThreshold = computePossibleThreshold(confidentThreshold)
): PhotoMissExplanation {
  if (!faces.length) {
    return {
      fileName,
      personName: person.name,
      confidentThreshold,
      possibleThreshold,
      faceCount: 0,
      faces: [],
      summary: 'No face was detected in this photo. Try a brighter, closer, or less blurred crop.',
    };
  }

  const explained: PhotoFaceExplanation[] = faces
    .map((face) => {
      const q = assessFaceQuality(face);
      const { score, rawScore, rejectedSimilarity } = scoreFaceAgainstPerson(face.embedding, person);
      const isHard = q.isBlurry || q.isSmall || q.isSide || q.isLowDet;
      let verdict: PhotoFaceExplanation['verdict'];
      let reason: string;

      if (score < possibleThreshold && rawScore >= possibleThreshold && rejectedSimilarity >= 0.72) {
        verdict = 'blocked_by_rejection';
        reason = `Raw match ${(rawScore * 100).toFixed(1)}% was lowered to ${(score * 100).toFixed(1)}% because it resembles a rejected face (${(rejectedSimilarity * 100).toFixed(0)}%).`;
      } else if (score >= confidentThreshold && !isHard) {
        verdict = 'matched_confident';
        reason = `Matches clearly (${(score * 100).toFixed(1)}% ≥ ${(confidentThreshold * 100).toFixed(0)}% Confident cut-off).`;
      } else if (score >= confidentThreshold && isHard) {
        verdict = 'blocked_by_quality';
        reason = `Score ${(score * 100).toFixed(1)}% met Confident, but held in Maybe due to quality (${q.tags.join(', ')}).`;
      } else if (score >= possibleThreshold) {
        verdict = 'matched_possible';
        reason = `In Maybe range (${(score * 100).toFixed(1)}% between ${(possibleThreshold * 100).toFixed(0)}% and ${(confidentThreshold * 100).toFixed(0)}%).${q.tags.length ? ` Quality: ${q.tags.join(', ')}.` : ''}`;
      } else {
        verdict = 'below_cutoff';
        const gapPct = ((possibleThreshold - score) * 100).toFixed(1);
        reason = `Score ${(score * 100).toFixed(1)}% is ${gapPct}% below the ${(possibleThreshold * 100).toFixed(0)}% Maybe cut-off.${q.tags.length ? ` Quality: ${q.tags.join(', ')}.` : ' Add another clear reference photo (angle, age, glasses) to help.'}`;
      }

      return {
        faceIndex: face.faceIndex,
        bboxNorm: face.bboxNorm,
        detScore: face.detScore,
        blurScore: face.blurScore,
        faceSizePx: face.faceSizePx,
        tags: q.tags,
        rawScore,
        score,
        rejectedSimilarity,
        verdict,
        reason,
      };
    })
    .sort((a, b) => b.score - a.score);

  const best = explained[0];
  return {
    fileName,
    personName: person.name,
    confidentThreshold,
    possibleThreshold,
    faceCount: faces.length,
    faces: explained,
    summary: `Found ${faces.length} face(s). Best match: ${(best.score * 100).toFixed(1)}% — ${best.reason}`,
  };
}

