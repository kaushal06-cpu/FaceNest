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
      if (score >= minPossible || overrides?.has(`${person.id}::${sourceItem.id}::${face.faceIndex}`)) {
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
    if (usedPersons.has(c.person.id)) continue;
    if (usedFaces.has(c.face.faceIndex)) continue;

    const matchId = `${c.person.id}::${sourceItem.id}::${c.face.faceIndex}`;
    const override = overrides?.get(matchId);
    const isHard =
      c.quality.isBlurry || c.quality.isSmall || c.quality.isSide || c.quality.isLowDet;

    // Hard faces (blurry/small/side/low-det) stay in Possible for safety unless score is very strong or user confirmed.
    const confidentCut = isHard ? Math.max(confidentThresh + 0.06, 0.56) : confidentThresh;
    const autoStatus: 'confident' | 'possible' =
      c.score >= confidentCut ? 'confident' : 'possible';

    // If rejected by override, skip claiming the person slot? Keep it visible under rejected so user sees their choice
    // and can undo if desired — do NOT let a rejected face take a slot away from another valid face if user rejected it.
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
