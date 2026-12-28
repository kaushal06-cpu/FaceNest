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
  /** Optional map of matchId -> user override ('confirmed' | 'rejected'). */
  overrides?: Map<string, 'confirmed' | 'rejected'>;
}

export const DEFAULT_FIND_CONFIDENT_THRESHOLD = 0.48;
export const DEFAULT_FIND_POSSIBLE_THRESHOLD = 0.34;
export const DEFAULT_FIND_BLUR_THRESHOLD = 55;
export const DEFAULT_FIND_MIN_FACE_PX = 48;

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
 * - Uses the BEST (max) single reference similarity across all positive photos so adding
 *   extra reference photos NEVER lowers a score or reduces matches.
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
  let best = 0;
  for (const ref of positives) {
    const s = cosineSimilarity(fNorm, l2Normalize(ref));
    if (s > best) best = s;
  }
  const rawScore = best;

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
    options.possibleThreshold ?? Math.max(0.28, confidentThresh - 0.14)
  );
  const overrides = options.overrides;

  interface Candidate {
    person: FindPerson;
    face: FindDetectedFace;
    score: number;
    rawScore: number;
    rejectedSimilarity: number;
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
      const quality = assessFaceQuality(face);
      const isHard = quality.isBlurry || quality.isSmall || quality.isSide || quality.isLowDet;
      // Blurry/small/side faces get a tiny leeway ONLY into "Possible", never into "Confident".
      const minPossible = isHard ? Math.max(0.26, possibleThresh - 0.04) : possibleThresh;
      const matchId = buildFindMatchId(person.id, sourceItem, face.faceIndex);
      if (score >= minPossible || overrides?.has(matchId)) {
        candidates.push({ person, face, score, rawScore, rejectedSimilarity, quality });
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

    // Hard faces (blurry/small/side/low-det) stay in Possible for safety unless score is very strong or user confirmed.
    const confidentCut = isHard ? Math.max(confidentThresh + 0.06, 0.56) : confidentThresh;
    const autoStatus: 'confident' | 'possible' =
      c.score >= confidentCut ? 'confident' : 'possible';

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
        reasonTags: c.quality.tags,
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
      reasonTags: c.quality.tags,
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
 */
export function applyPersonFeedback(
  person: FindPerson,
  embedding: number[],
  decision: 'confirmed' | 'rejected'
): FindPerson {
  if (!embedding.length) return person;
  const target = l2Normalize(embedding);
  const notSameVec = (v: number[]) => cosineSimilarity(l2Normalize(v), target) < 0.995;

  if (decision === 'confirmed') {
    const nextConfirmed = [...person.confirmedEmbeddings.filter(notSameVec), target].slice(-25);
    const nextRejected = person.rejectedEmbeddings.filter(notSameVec);
    return { ...person, confirmedEmbeddings: nextConfirmed, rejectedEmbeddings: nextRejected };
  }

  const nextRejected = [...person.rejectedEmbeddings.filter(notSameVec), target].slice(-50);
  const nextConfirmed = person.confirmedEmbeddings.filter(notSameVec);
  return { ...person, confirmedEmbeddings: nextConfirmed, rejectedEmbeddings: nextRejected };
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

export interface ReferenceConsistencyResult {
  hasMismatch: boolean;
  minPairSimilarity: number;
  suspiciousPairCount: number;
  pairIndices: Array<[number, number]>;
  warning: string | null;
}

/**
 * Checks whether multiple reference photos saved under the same person name look like
 * different people (pairwise cosine below minSameSim, tuned from disjoint LFW/CALFW).
 */
export function checkPersonReferenceConsistency(
  person: FindPerson,
  minSameSim = 0.30
): ReferenceConsistencyResult {
  const refs = person.references.filter((r) => r.embedding && r.embedding.length > 0);
  if (refs.length < 2) {
    return { hasMismatch: false, minPairSimilarity: 1, suspiciousPairCount: 0, pairIndices: [], warning: null };
  }
  const norms = refs.map((r) => l2Normalize(r.embedding));
  let minPairSimilarity = 1;
  const pairIndices: Array<[number, number]> = [];
  for (let i = 0; i < norms.length; i++) {
    for (let j = i + 1; j < norms.length; j++) {
      const sim = cosineSimilarity(norms[i], norms[j]);
      if (sim < minPairSimilarity) minPairSimilarity = sim;
      if (sim < minSameSim) pairIndices.push([i, j]);
    }
  }
  if (pairIndices.length === 0) {
    return { hasMismatch: false, minPairSimilarity, suspiciousPairCount: 0, pairIndices: [], warning: null };
  }
  return {
    hasMismatch: true,
    minPairSimilarity,
    suspiciousPairCount: pairIndices.length,
    pairIndices,
    warning: `Some reference photos under "${person.name}" look like different people (lowest similarity ${(minPairSimilarity * 100).toFixed(0)}%). Review or split them for accurate matches.`,
  };
}

export interface FaceGroupSuggestion {
  id: string;
  personId: string;
  personName: string;
  matchIds: string[];
  matches: FindMatchEntry[];
  faceCount: number;
  avgScore: number;
  bestScore: number;
  minScore: number;
}

/**
 * Groups pending matches that look like the same person (via embedding similarity) so
 * Find People can offer "Add all / Pick / Reject" on whole face groups before confirming any.
 */
export function buildFaceGroupSuggestions(
  matches: FindMatchEntry[],
  people: FindPerson[],
  groupSimilarityThreshold = 0.42
): FaceGroupSuggestion[] {
  const personName = new Map(people.map((p) => [p.id, p.name]));
  const byPerson = new Map<string, FindMatchEntry[]>();
  for (const m of matches) {
    if (m.status !== 'confident' && m.status !== 'possible') continue;
    if (!m.embedding || m.embedding.length === 0) continue;
    const list = byPerson.get(m.personId) ?? [];
    list.push(m);
    byPerson.set(m.personId, list);
  }

  const suggestions: FaceGroupSuggestion[] = [];
  for (const [personId, pending] of byPerson.entries()) {
    if (pending.length < 2) continue;
    // Greedy connected-component grouping over normalized embeddings (deterministic by score desc, id asc).
    const sorted = [...pending].sort((a, b) =>
      b.score !== a.score ? b.score - a.score : a.id.localeCompare(b.id)
    );
    const norms = sorted.map((m) => l2Normalize(m.embedding));
    const visited = new Array<boolean>(sorted.length).fill(false);
    let groupIdx = 0;

    for (let i = 0; i < sorted.length; i++) {
      if (visited[i]) continue;
      const clusterIdxs: number[] = [i];
      visited[i] = true;
      for (let j = i + 1; j < sorted.length; j++) {
        if (visited[j]) continue;
        // Require similarity to the anchor AND positive mean similarity to the group to avoid chaining.
        const anchorSim = cosineSimilarity(norms[i], norms[j]);
        if (anchorSim < groupSimilarityThreshold) continue;
        let sum = 0;
        for (const k of clusterIdxs) sum += cosineSimilarity(norms[k], norms[j]);
        if (sum / clusterIdxs.length >= groupSimilarityThreshold) {
          visited[j] = true;
          clusterIdxs.push(j);
        }
      }
      if (clusterIdxs.length < 2) continue;
      const members = clusterIdxs.map((idx) => sorted[idx]);
      const scores = members.map((m) => m.score);
      const avgScore = scores.reduce((a, b) => a + b, 0) / scores.length;
      groupIdx += 1;
      suggestions.push({
        id: `grp_${personId}_${groupIdx}_${members[0].id}`,
        personId,
        personName: personName.get(personId) ?? personId,
        matchIds: members.map((m) => m.id),
        matches: members,
        faceCount: members.length,
        avgScore,
        bestScore: Math.max(...scores),
        minScore: Math.min(...scores),
      });
    }
  }

  return suggestions.sort((a, b) =>
    b.faceCount !== a.faceCount ? b.faceCount - a.faceCount : b.avgScore - a.avgScore
  );
}

export interface AllDetectedFaceRef {
  key: string;
  sourceItem: FindSearchSourceItem;
  faceIndex: number;
  faceCountInSource: number;
  bboxNorm: [number, number, number, number];
  detScore: number;
  blurScore: number;
  faceSizePx: number;
  embedding: number[];
  scoreToPerson: number;
  alreadyMatchedStatus: FindMatchStatus | null;
}

export interface AllDetectedFaceGroup {
  id: string;
  personId: string;
  personName: string;
  allFaces: AllDetectedFaceRef[];
  /** Faces in this group that were below threshold or not yet confirmed/rejected — suggested for user approval only. */
  newSuggestedFaces: AllDetectedFaceRef[];
  totalFaceCount: number;
  newSuggestedCount: number;
  bestScore: number;
  avgScore: number;
}

/**
 * Groups ALL detected faces across every scanned source (including faces BELOW the Find People threshold),
 * then matches each face group against each target person. Any group containing at least one strong match
 * (or centroid match >= groupMatchThreshold) surfaces the remaining un-matched faces in that group as
 * approval-only suggestions — never adding them automatically.
 */
export function buildAllDetectedFaceGroups(
  scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }>,
  existingMatches: FindMatchEntry[],
  people: FindPerson[],
  options?: {
    groupSimilarityThreshold?: number;
    groupMatchThreshold?: number;
  }
): AllDetectedFaceGroup[] {
  const groupSimThresh = options?.groupSimilarityThreshold ?? 0.44;
  const groupMatchThresh = options?.groupMatchThreshold ?? 0.36;

  // Flatten every detected face with a non-empty embedding
  const flat: Array<{
    key: string;
    sourceItem: FindSearchSourceItem;
    face: FindDetectedFace;
    faceCountInSource: number;
    norm: number[];
  }> = [];
  for (const s of scanned) {
    for (const f of s.faces) {
      if (!f.embedding?.length) continue;
      flat.push({
        key: `${s.sourceItem.id}::${f.faceIndex}`,
        sourceItem: s.sourceItem,
        face: f,
        faceCountInSource: s.faces.length,
        norm: l2Normalize(f.embedding),
      });
    }
  }
  if (flat.length < 2 || people.length === 0) return [];

  // Map existing match status by (personId::sourceId::faceIndex)
  const existingStatusById = new Map<string, FindMatchStatus>();
  for (const m of existingMatches) {
    existingStatusById.set(m.id, m.status);
  }

  // Deterministic average-link style grouping over ALL detected faces (never put two faces from the same source in one group)
  const visited = new Array<boolean>(flat.length).fill(false);
  const rawGroups: number[][] = [];
  for (let i = 0; i < flat.length; i++) {
    if (visited[i]) continue;
    const cluster = [i];
    const usedSrc = new Set<string>([flat[i].sourceItem.id]);
    visited[i] = true;
    for (let j = i + 1; j < flat.length; j++) {
      if (visited[j]) continue;
      if (usedSrc.has(flat[j].sourceItem.id)) continue;
      const anchorSim = cosineSimilarity(flat[i].norm, flat[j].norm);
      if (anchorSim < groupSimThresh) continue;
      let sum = 0;
      for (const k of cluster) sum += cosineSimilarity(flat[k].norm, flat[j].norm);
      if (sum / cluster.length >= groupSimThresh) {
        visited[j] = true;
        usedSrc.add(flat[j].sourceItem.id);
        cluster.push(j);
      }
    }
    if (cluster.length >= 2) rawGroups.push(cluster);
  }

  const out: AllDetectedFaceGroup[] = [];
  for (let gi = 0; gi < rawGroups.length; gi++) {
    const idxs = rawGroups[gi];
    // Compute group centroid
    const dim = flat[idxs[0]].norm.length;
    const sumVec = new Array<number>(dim).fill(0);
    for (const idx of idxs) {
      const v = flat[idx].norm;
      for (let d = 0; d < dim; d++) sumVec[d] += v[d];
    }
    const centroid = l2Normalize(sumVec);

    // Find best matching person for this whole face group
    let bestPerson: FindPerson | null = null;
    let bestGroupScore = 0;
    for (const p of people) {
      if (p.references.length === 0 && p.confirmedEmbeddings.length === 0) continue;
      const cScore = scoreFaceAgainstPerson(centroid, p).score;
      let mBest = cScore;
      for (const idx of idxs) {
        const s = scoreFaceAgainstPerson(flat[idx].face.embedding, p).score;
        if (s > mBest) mBest = s;
      }
      const combined = Math.max(cScore, mBest * 0.96);
      if (combined > bestGroupScore) {
        bestGroupScore = combined;
        bestPerson = p;
      }
    }
    if (!bestPerson || bestGroupScore < groupMatchThresh) continue;

    const allFaces: AllDetectedFaceRef[] = idxs.map((idx) => {
      const item = flat[idx];
      const matchId = buildFindMatchId(bestPerson!.id, item.sourceItem, item.face.faceIndex);
      const existing = existingStatusById.get(matchId) ?? null;
      const scoreToPerson = scoreFaceAgainstPerson(item.face.embedding, bestPerson!).score;
      return {
        key: item.key,
        sourceItem: item.sourceItem,
        faceIndex: item.face.faceIndex,
        faceCountInSource: item.faceCountInSource,
        bboxNorm: item.face.bboxNorm,
        detScore: item.face.detScore,
        blurScore: item.face.blurScore,
        faceSizePx: item.face.faceSizePx,
        embedding: item.face.embedding,
        scoreToPerson,
        alreadyMatchedStatus: existing,
      };
    });

    const newSuggestedFaces = allFaces.filter((f) => f.alreadyMatchedStatus === null);
    if (newSuggestedFaces.length === 0) continue;

    const scores = allFaces.map((f) => f.scoreToPerson);
    const avgScore = scores.reduce((a, b) => a + b, 0) / scores.length;
    out.push({
      id: `allgrp_${bestPerson.id}_${gi}_${flat[idxs[0]].key}`,
      personId: bestPerson.id,
      personName: bestPerson.name,
      allFaces,
      newSuggestedFaces,
      totalFaceCount: allFaces.length,
      newSuggestedCount: newSuggestedFaces.length,
      bestScore: Math.max(...scores),
      avgScore,
    });
  }

  return out.sort((a, b) =>
    b.newSuggestedCount !== a.newSuggestedCount
      ? b.newSuggestedCount - a.newSuggestedCount
      : b.bestScore - a.bestScore
  );
}

/**
 * Returns all candidate matches sorted into one ranked list (highest score first),
 * with deterministic tie-breaking by rawScore and stable match ID.
 */
export function sortMatchesRanked(matches: FindMatchEntry[]): FindMatchEntry[] {
  return [...matches].sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (b.rawScore !== a.rawScore) return b.rawScore - a.rawScore;
    return a.id.localeCompare(b.id);
  });
}
