/**
 * On-device automatic learning engine for FaceNest.
 *
 * Design principles:
 * - Never retrains the face embedding model; learns a lightweight logistic scorer
 *   and per-person thresholds on top of user feedback and embeddings.
 * - 100% local (localStorage). Zero network calls.
 * - Single user actions carry full weight (1.0); bulk actions carry lower weight (0.35).
 * - User decisions always override provisional high-confidence auto-examples.
 * - Hard cannot-link pairs are never grouped together.
 * - Versioned model updates only promote if accuracy/F1 on confirmed pairs is >= previous.
 */

export type FeedbackAction = 'merge' | 'move' | 'rename' | 'confirm' | 'reject' | 'split';
export type RejectReason = 'wrong_person' | 'too_blurry' | 'not_a_face';

/** Feature vector: [similarity, blurNorm, faceSizeNorm, posePenalty] */
export type MatchFeatures = [number, number, number, number];

export interface LearningFeedbackEntry {
  id: string;
  ts: number;
  sourceRunId?: string;
  action: FeedbackAction;
  label: 0 | 1;
  weight: number;
  reason?: RejectReason;
  personId?: string;
  personName?: string;
  faceAKey?: string;
  faceBKey?: string;
  features: MatchFeatures;
}

export interface PersonReferenceExample {
  id: string;
  ts: number;
  sourceRunId?: string;
  provisional: boolean;
  blurScore: number;
  faceSizePx: number;
  poseTag: 'front' | 'side' | 'blurred';
  embedding: number[];
}

export interface LearnedPersonProfile {
  personId: string;
  personName: string;
  threshold: number;
  references: PersonReferenceExample[];
}

export interface MatchScorerModel {
  version: number;
  createdAt: number;
  /** Weights for [similarity, blurNorm, faceSizeNorm, posePenalty] */
  weights: [number, number, number, number];
  bias: number;
  evalScore: number;
  pairCount: number;
  perPersonThresholds: Record<string, number>;
  rolledBackFrom?: number;
  rollbackReason?: string;
}

export interface LocalLearningState {
  version: 1;
  feedback: LearningFeedbackEntry[];
  cannotLink: Array<[string, string]>;
  people: Record<string, LearnedPersonProfile>;
  model: MatchScorerModel;
  history: Array<{
    version: number;
    createdAt: number;
    evalScore: number;
    pairCount: number;
    status: 'active' | 'rolled_back';
    reason?: string;
  }>;
}

const STORAGE_KEY = 'facenest_local_learner_v1';
const MAX_FEEDBACK = 1500;
const MAX_REFS_PER_PERSON = 12;
export const SINGLE_ACTION_WEIGHT = 1.0;
export const BULK_ACTION_WEIGHT = 0.35;
export const PROVISIONAL_AUTO_THRESHOLD = 0.72;

export function defaultModel(): MatchScorerModel {
  return {
    version: 1,
    createdAt: Date.now(),
    weights: [6.0, 0.35, 0.25, -0.4],
    bias: -2.6,
    evalScore: 0,
    pairCount: 0,
    perPersonThresholds: {},
  };
}

export function createEmptyLearningState(): LocalLearningState {
  return {
    version: 1,
    feedback: [],
    cannotLink: [],
    people: {},
    model: defaultModel(),
    history: [],
  };
}

function pairKey(a: string, b: string): [string, string] {
  return a < b ? [a, b] : [b, a];
}

export function extractMatchFeatures(input: {
  similarity: number;
  blurScore?: number;
  faceSizePx?: number;
  isSidePose?: boolean;
}): MatchFeatures {
  const sim = Math.max(-1, Math.min(1, Number.isFinite(input.similarity) ? input.similarity : 0));
  const blurNorm = Math.max(0, Math.min(1, (input.blurScore ?? 100) / 200));
  const faceSizeNorm = Math.max(0, Math.min(1, (input.faceSizePx ?? 96) / 180));
  const posePenalty = input.isSidePose ? 1 : 0;
  return [sim, blurNorm, faceSizeNorm, posePenalty];
}

export function sigmoid(z: number): number {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

export function scoreWithModel(model: MatchScorerModel, features: MatchFeatures): number {
  const z =
    model.bias +
    model.weights[0] * features[0] +
    model.weights[1] * features[1] +
    model.weights[2] * features[2] +
    model.weights[3] * features[3];
  return sigmoid(z);
}

export function evaluateModelAccuracy(
  model: MatchScorerModel,
  entries: LearningFeedbackEntry[]
): number {
  if (entries.length === 0) return 0;
  let weightSum = 0;
  let correctWeight = 0;
  for (const e of entries) {
    const p = scoreWithModel(model, e.features);
    const pred: 0 | 1 = p >= 0.5 ? 1 : 0;
    const w = Math.max(0.1, e.weight);
    weightSum += w;
    if (pred === e.label) correctWeight += w;
  }
  return weightSum > 0 ? Number((correctWeight / weightSum).toFixed(4)) : 0;
}

function calibratePerPersonThresholds(
  entries: LearningFeedbackEntry[],
  existing: Record<string, number>
): Record<string, number> {
  const next: Record<string, number> = { ...existing };
  const byPerson = new Map<string, LearningFeedbackEntry[]>();
  for (const e of entries) {
    if (!e.personId) continue;
    const list = byPerson.get(e.personId) ?? [];
    list.push(e);
    byPerson.set(e.personId, list);
  }
  for (const [pid, list] of byPerson.entries()) {
    const pos = list.filter((e) => e.label === 1).map((e) => e.features[0]);
    const neg = list.filter((e) => e.label === 0 && e.reason !== 'not_a_face').map((e) => e.features[0]);
    if (pos.length === 0 && neg.length === 0) continue;
    const base = next[pid] ?? 0.42;
    let delta = 0;
    if (neg.length > 0) {
      const maxNeg = Math.max(...neg);
      if (maxNeg >= base - 0.02) delta += Math.min(0.08, (maxNeg - base + 0.04) * 0.5);
    }
    if (pos.length > 0) {
      const minPos = Math.min(...pos);
      if (minPos < base - 0.02) delta -= Math.min(0.06, (base - minPos) * 0.4);
    }
    next[pid] = Number(Math.max(0.28, Math.min(0.72, base + delta)).toFixed(3));
  }
  return next;
}

/**
 * Trains a tiny L2-regularized logistic regression match scorer over recorded feedback.
 * Only promotes the candidate model if its weighted accuracy on confirmed pairs is >= previous.
 */
export function trainMatchScorer(state: LocalLearningState): LocalLearningState {
  const trainable = state.feedback.filter(
    (e) => Number.isFinite(e.features[0]) && e.reason !== 'not_a_face'
  );
  if (trainable.length < 4) {
    return state;
  }

  const prevModel = state.model;
  const prevScore = evaluateModelAccuracy(prevModel, trainable);

  const w: [number, number, number, number] = [...prevModel.weights];
  let bias = prevModel.bias;
  const lr = 0.25;
  const l2 = 0.02;
  const epochs = 80;

  for (let ep = 0; ep < epochs; ep++) {
    const grad: [number, number, number, number] = [0, 0, 0, 0];
    let gBias = 0;
    let wTotal = 0;
    for (const e of trainable) {
      const wt = Math.max(0.1, e.weight);
      const p = sigmoid(
        bias + w[0] * e.features[0] + w[1] * e.features[1] + w[2] * e.features[2] + w[3] * e.features[3]
      );
      const diff = (p - e.label) * wt;
      for (let j = 0; j < 4; j++) grad[j] += diff * e.features[j];
      gBias += diff;
      wTotal += wt;
    }
    if (wTotal <= 0) break;
    // Enforce positive weight on similarity so higher similarity never lowers match score.
    w[0] = Math.max(1.5, w[0] - lr * (grad[0] / wTotal + l2 * (w[0] - 6.0)));
    for (let j = 1; j < 4; j++) {
      w[j] = Math.max(-3.0, Math.min(3.0, w[j] - lr * (grad[j] / wTotal + l2 * w[j])));
    }
    bias = Math.max(-8, Math.min(4, bias - lr * (gBias / wTotal)));
  }

  const perPersonThresholds = calibratePerPersonThresholds(trainable, prevModel.perPersonThresholds);
  const candidateVersion = prevModel.version + 1;
  const candidate: MatchScorerModel = {
    version: candidateVersion,
    createdAt: Date.now(),
    weights: w.map((x) => Number(x.toFixed(4))) as [number, number, number, number],
    bias: Number(bias.toFixed(4)),
    evalScore: 0,
    pairCount: trainable.length,
    perPersonThresholds,
  };
  candidate.evalScore = evaluateModelAccuracy(candidate, trainable);

  // Version gate: roll back automatically if accuracy dropped compared to the active model.
  if (prevModel.pairCount > 0 && candidate.evalScore < prevScore) {
    const kept: MatchScorerModel = {
      ...prevModel,
      evalScore: prevScore,
      rolledBackFrom: candidateVersion,
      rollbackReason: `Version ${candidateVersion} scored ${(candidate.evalScore * 100).toFixed(1)}% vs ${(prevScore * 100).toFixed(1)}% — kept version ${prevModel.version}.`,
    };
    return {
      ...state,
      model: kept,
      history: [
        {
          version: candidateVersion,
          createdAt: Date.now(),
          evalScore: candidate.evalScore,
          pairCount: trainable.length,
          status: 'rolled_back' as const,
          reason: kept.rollbackReason,
        },
        ...state.history,
      ].slice(0, 20),
    };
  }

  return {
    ...state,
    model: candidate,
    people: Object.fromEntries(
      Object.entries(state.people).map(([id, prof]) => [
        id,
        {
          ...prof,
          threshold: perPersonThresholds[id] ?? prof.threshold,
        },
      ])
    ),
    history: [
      {
        version: candidateVersion,
        createdAt: Date.now(),
        evalScore: candidate.evalScore,
        pairCount: trainable.length,
        status: 'active' as const,
      },
      ...state.history,
    ].slice(0, 20),
  };
}

export function cosineSim(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

/**
 * Adds a reference face while keeping a diverse set (front, side, blurred, different ages).
 * User-confirmed examples always displace provisional auto-examples.
 */
export function addPersonReference(
  state: LocalLearningState,
  input: {
    personId: string;
    personName: string;
    embedding: number[];
    blurScore?: number;
    faceSizePx?: number;
    poseTag?: 'front' | 'side' | 'blurred';
    provisional?: boolean;
    similarityToPerson?: number;
    sourceRunId?: string;
  }
): LocalLearningState {
  if (input.embedding.length === 0) return state;
  if (
    input.provisional &&
    (input.similarityToPerson ?? 0) < PROVISIONAL_AUTO_THRESHOLD
  ) {
    // Only very high-confidence faces may be added provisionally without user confirmation.
    return state;
  }
  const existing = state.people[input.personId] ?? {
    personId: input.personId,
    personName: input.personName,
    threshold: state.model.perPersonThresholds[input.personId] ?? 0.42,
    references: [],
  };

  const refs = [...existing.references];
  // Avoid storing near-duplicate embeddings with the same pose tag.
  const isNearDup = refs.some(
    (r) =>
      r.poseTag === (input.poseTag ?? 'front') &&
      cosineSim(r.embedding, input.embedding) > 0.96 &&
      r.provisional === Boolean(input.provisional)
  );
  if (isNearDup) return state;

  const newRef: PersonReferenceExample = {
    id: `ref_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    ts: Date.now(),
    sourceRunId: input.sourceRunId,
    provisional: Boolean(input.provisional),
    blurScore: input.blurScore ?? 100,
    faceSizePx: input.faceSizePx ?? 96,
    poseTag: input.poseTag ?? ((input.blurScore ?? 100) < 40 ? 'blurred' : 'front'),
    embedding: input.embedding,
  };
  refs.push(newRef);

  // Evict provisional examples first, then oldest duplicate-pose items, keeping diversity.
  while (refs.length > MAX_REFS_PER_PERSON) {
    const provIdx = refs.findIndex((r) => r.provisional);
    if (provIdx >= 0) {
      refs.splice(provIdx, 1);
      continue;
    }
    const counts = new Map<string, number>();
    for (const r of refs) counts.set(r.poseTag, (counts.get(r.poseTag) ?? 0) + 1);
    const evictIdx = refs.findIndex((r) => (counts.get(r.poseTag) ?? 0) > 2);
    refs.splice(evictIdx >= 0 ? evictIdx : 0, 1);
  }

  return {
    ...state,
    people: {
      ...state.people,
      [input.personId]: {
        ...existing,
        personName: input.personName,
        references: refs,
      },
    },
  };
}

export function recordFeedbackInState(
  state: LocalLearningState,
  input: {
    action: FeedbackAction;
    label: 0 | 1;
    bulk?: boolean;
    reason?: RejectReason;
    sourceRunId?: string;
    personId?: string;
    personName?: string;
    faceAKey?: string;
    faceBKey?: string;
    similarity: number;
    blurScore?: number;
    faceSizePx?: number;
    isSidePose?: boolean;
    embedding?: number[];
  }
): LocalLearningState {
  const entry: LearningFeedbackEntry = {
    id: `fb_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
    ts: Date.now(),
    sourceRunId: input.sourceRunId,
    action: input.action,
    label: input.label,
    weight: input.bulk ? BULK_ACTION_WEIGHT : SINGLE_ACTION_WEIGHT,
    reason: input.reason,
    personId: input.personId,
    personName: input.personName,
    faceAKey: input.faceAKey,
    faceBKey: input.faceBKey,
    features: extractMatchFeatures({
      similarity: input.similarity,
      blurScore: input.blurScore,
      faceSizePx: input.faceSizePx,
      isSidePose: input.isSidePose,
    }),
  };

  let next: LocalLearningState = {
    ...state,
    feedback: [entry, ...state.feedback].slice(0, MAX_FEEDBACK),
  };

  if (input.label === 0 && input.faceAKey && input.faceBKey) {
    const [a, b] = pairKey(input.faceAKey, input.faceBKey);
    const exists = next.cannotLink.some(([x, y]) => x === a && y === b);
    if (!exists) {
      next = { ...next, cannotLink: [...next.cannotLink, [a, b]] };
    }
  }

  // User rejection overrides any provisional auto-added reference matching that face.
  if (input.label === 0 && input.personId && input.embedding && next.people[input.personId]) {
    const prof = next.people[input.personId];
    const filtered = prof.references.filter(
      (r) => !(r.provisional && cosineSim(r.embedding, input.embedding!) > 0.85)
    );
    next = {
      ...next,
      people: {
        ...next.people,
        [input.personId]: { ...prof, references: filtered },
      },
    };
  }

  // User confirmation adds a durable reference example (overrides provisional).
  if (input.label === 1 && input.personId && input.personName && input.embedding) {
    next = addPersonReference(next, {
      personId: input.personId,
      personName: input.personName,
      embedding: input.embedding,
      blurScore: input.blurScore,
      faceSizePx: input.faceSizePx,
      poseTag: input.isSidePose ? 'side' : (input.blurScore ?? 100) < 40 ? 'blurred' : 'front',
      provisional: false,
      sourceRunId: input.sourceRunId,
    });
  }

  return next;
}

export function wouldViolateCannotLink(
  state: LocalLearningState,
  faceKeysA: string[],
  faceKeysB: string[]
): boolean {
  if (state.cannotLink.length === 0) return false;
  const setA = new Set(faceKeysA);
  const setB = new Set(faceKeysB);
  for (const [x, y] of state.cannotLink) {
    if ((setA.has(x) && setB.has(y)) || (setA.has(y) && setB.has(x))) {
      return true;
    }
  }
  return false;
}

export function purgeLearningForRunInState(
  state: LocalLearningState,
  sourceRunId: string
): LocalLearningState {
  if (!sourceRunId) return state;
  const feedback = state.feedback.filter((f) => f.sourceRunId !== sourceRunId);
  const people: Record<string, LearnedPersonProfile> = {};
  for (const [id, prof] of Object.entries(state.people)) {
    const refs = prof.references.filter((r) => r.sourceRunId !== sourceRunId);
    if (refs.length > 0) {
      people[id] = { ...prof, references: refs };
    }
  }
  return { ...state, feedback, people };
}

export function loadLocalLearningState(): LocalLearningState {
  if (typeof window === 'undefined' || !window.localStorage) {
    return createEmptyLearningState();
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return createEmptyLearningState();
    const parsed = JSON.parse(raw) as Partial<LocalLearningState>;
    if (!parsed || parsed.version !== 1 || !Array.isArray(parsed.feedback)) {
      return createEmptyLearningState();
    }
    return {
      version: 1,
      feedback: parsed.feedback,
      cannotLink: Array.isArray(parsed.cannotLink) ? parsed.cannotLink : [],
      people: parsed.people ?? {},
      model: parsed.model ?? defaultModel(),
      history: Array.isArray(parsed.history) ? parsed.history : [],
    };
  } catch {
    return createEmptyLearningState();
  }
}

export function saveLocalLearningState(state: LocalLearningState): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // non-fatal quota error
  }
}

export function resetAllLearning(): LocalLearningState {
  const fresh = createEmptyLearningState();
  saveLocalLearningState(fresh);
  return fresh;
}

export function purgeLearningForRun(sourceRunId: string): LocalLearningState {
  const next = purgeLearningForRunInState(loadLocalLearningState(), sourceRunId);
  saveLocalLearningState(next);
  return next;
}
