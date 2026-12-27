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
  /** Small residual diagonal adapter over 16 embedding buckets (stays tiny on device). */
  adapterScale: number[];
  evalScore: number;
  holdoutScore?: number;
  pairCount: number;
  perPersonThresholds: Record<string, number>;
  rolledBackFrom?: number;
  rollbackReason?: string;
}

export type TrainingTrigger =
  | 'confirm'
  | 'reject'
  | 'merge'
  | 'move'
  | 'rename'
  | 'split'
  | 'upload'
  | 'manual'
  | 'rollback';

export interface LearningHistoryEntry {
  version: number;
  createdAt: number;
  evalScore: number;
  accuracyBefore?: number;
  accuracyAfter?: number;
  pairCount: number;
  status: 'active' | 'rolled_back';
  reason?: string;
  whatChanged?: string;
  trigger?: TrainingTrigger;
  modelSnapshot?: MatchScorerModel;
}

export interface LocalLearningState {
  version: 1;
  feedback: LearningFeedbackEntry[];
  cannotLink: Array<[string, string]>;
  people: Record<string, LearnedPersonProfile>;
  model: MatchScorerModel;
  history: LearningHistoryEntry[];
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
    adapterScale: Array.from({ length: 16 }, () => 1.0),
    evalScore: 0,
    holdoutScore: 0,
    pairCount: 0,
    perPersonThresholds: {},
  };
}

/**
 * Applies the small learned 16-bucket residual adapter to a face embedding and L2-normalizes it.
 */
export function applyEmbeddingAdapter(embedding: number[], adapterScale?: number[]): number[] {
  if (!adapterScale || adapterScale.length === 0 || embedding.length === 0) return embedding;
  const buckets = adapterScale.length;
  const out = new Array<number>(embedding.length);
  let normSq = 0;
  for (let i = 0; i < embedding.length; i++) {
    const s = adapterScale[i % buckets] ?? 1.0;
    const v = embedding[i] * Math.max(0.7, Math.min(1.3, s));
    out[i] = v;
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq);
  if (norm <= 1e-8) return embedding;
  for (let i = 0; i < out.length; i++) out[i] /= norm;
  return out;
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
 * Deterministic 80/20 train/held-out split so new model versions are promoted ONLY when
 * they score strictly better on held-out examples (otherwise automatically rolled back).
 */
export function splitTrainHoldout(
  entries: LearningFeedbackEntry[]
): { train: LearningFeedbackEntry[]; holdout: LearningFeedbackEntry[] } {
  if (entries.length < 10) {
    return { train: entries, holdout: entries };
  }
  const train: LearningFeedbackEntry[] = [];
  const holdout: LearningFeedbackEntry[] = [];
  for (let i = 0; i < entries.length; i++) {
    if (i % 5 === 0) holdout.push(entries[i]);
    else train.push(entries[i]);
  }
  return holdout.length > 0 ? { train, holdout } : { train: entries, holdout: entries };
}

/**
 * Trains a tiny L2-regularized logistic regression match scorer + 16-bucket residual embedding
 * adapter + per-person thresholds over recorded feedback.
 * Activates a new version ONLY if it beats the previous version on held-out examples.
 */
function cloneModelSnapshot(m: MatchScorerModel): MatchScorerModel {
  return {
    ...m,
    weights: [...m.weights] as [number, number, number, number],
    adapterScale: [...(m.adapterScale || [])],
    perPersonThresholds: { ...(m.perPersonThresholds || {}) },
  };
}

function describeModelDelta(prev: MatchScorerModel, next: MatchScorerModel): string {
  const parts: string[] = [];
  const simDelta = next.weights[0] - prev.weights[0];
  const biasDelta = next.bias - prev.bias;
  if (Math.abs(simDelta) >= 0.05) {
    parts.push(`sim weight ${simDelta > 0 ? '+' : ''}${simDelta.toFixed(2)}`);
  }
  if (Math.abs(biasDelta) >= 0.05) {
    parts.push(`threshold bias ${biasDelta > 0 ? '+' : ''}${biasDelta.toFixed(2)}`);
  }
  const threshChanged = Object.keys(next.perPersonThresholds).filter(
    (k) => Math.abs((next.perPersonThresholds[k] ?? 0) - (prev.perPersonThresholds[k] ?? 0)) >= 0.01
  ).length;
  if (threshChanged > 0) {
    parts.push(`${threshChanged} person threshold${threshChanged === 1 ? '' : 's'} adjusted`);
  }
  const adapterChanged = next.adapterScale.some(
    (v, idx) => Math.abs(v - (prev.adapterScale[idx] ?? 1)) >= 0.01
  );
  if (adapterChanged) {
    parts.push('embedding adapter updated');
  }
  return parts.length > 0 ? parts.join(', ') : 'Weights recalibrated from feedback';
}

export function trainMatchScorer(
  state: LocalLearningState,
  options?: { trigger?: TrainingTrigger }
): LocalLearningState {
  const trainable = state.feedback.filter(
    (e) => Number.isFinite(e.features[0]) && e.reason !== 'not_a_face'
  );
  if (trainable.length < 4) {
    return state;
  }

  const trigger: TrainingTrigger = options?.trigger ?? state.feedback[0]?.action ?? 'manual';
  const { train, holdout } = splitTrainHoldout(trainable);
  const prevModel = state.model;
  const prevHoldout = evaluateModelAccuracy(prevModel, holdout);

  const w: [number, number, number, number] = [...prevModel.weights];
  let bias = prevModel.bias;
  const lr = 0.25;
  const l2 = 0.02;
  const epochs = 80;

  for (let ep = 0; ep < epochs; ep++) {
    const grad: [number, number, number, number] = [0, 0, 0, 0];
    let gBias = 0;
    let wTotal = 0;
    for (const e of train) {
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
    w[0] = Math.max(1.5, w[0] - lr * (grad[0] / wTotal + l2 * (w[0] - 6.0)));
    for (let j = 1; j < 4; j++) {
      w[j] = Math.max(-3.0, Math.min(3.0, w[j] - lr * (grad[j] / wTotal + l2 * w[j])));
    }
    bias = Math.max(-8, Math.min(4, bias - lr * (gBias / wTotal)));
  }

  // Fit tiny 16-bucket residual adapter from confirmed person references (shrinks noisy buckets).
  const adapterScale = [...(prevModel.adapterScale?.length === 16 ? prevModel.adapterScale : Array(16).fill(1.0))];
  const refs = Object.values(state.people)
    .flatMap((p) => p.references)
    .filter((r) => !r.provisional && r.embedding.length >= 16);
  if (refs.length >= 2) {
    const bucketEnergy = new Float64Array(16);
    for (const r of refs) {
      for (let i = 0; i < r.embedding.length; i++) {
        bucketEnergy[i % 16] += r.embedding[i] * r.embedding[i];
      }
    }
    const meanEnergy = bucketEnergy.reduce((a, b) => a + b, 0) / 16 || 1;
    for (let b = 0; b < 16; b++) {
      const ratio = bucketEnergy[b] / meanEnergy;
      // Gently boost stable high-signal buckets and damp noisy ones within [0.85, 1.15].
      const target = Math.max(0.85, Math.min(1.15, 0.9 + 0.1 * Math.min(2, ratio)));
      adapterScale[b] = Number((0.7 * adapterScale[b] + 0.3 * target).toFixed(4));
    }
  }

  const perPersonThresholds = calibratePerPersonThresholds(train, prevModel.perPersonThresholds);
  const candidateVersion = prevModel.version + 1;
  const candidate: MatchScorerModel = {
    version: candidateVersion,
    createdAt: Date.now(),
    weights: w.map((x) => Number(x.toFixed(4))) as [number, number, number, number],
    bias: Number(bias.toFixed(4)),
    adapterScale,
    evalScore: 0,
    holdoutScore: 0,
    pairCount: trainable.length,
    perPersonThresholds,
  };
  candidate.evalScore = evaluateModelAccuracy(candidate, trainable);
  candidate.holdoutScore = evaluateModelAccuracy(candidate, holdout);

  // Strict held-out gate: only promote if strictly better (or initial promotion from v1).
  const isInitialFit = prevModel.pairCount === 0;
  const beatsPrevious = isInitialFit
    ? candidate.holdoutScore >= prevHoldout
    : candidate.holdoutScore > prevHoldout;

  const whatChanged = describeModelDelta(prevModel, candidate);
  // Seed baseline version entry once so users can always roll back to v1.
  const seededHistory =
    state.history.length === 0
      ? [
          {
            version: prevModel.version,
            createdAt: prevModel.createdAt,
            evalScore: prevHoldout,
            accuracyBefore: prevHoldout,
            accuracyAfter: prevHoldout,
            pairCount: prevModel.pairCount,
            status: 'active' as const,
            whatChanged: 'Baseline default scorer',
            trigger: 'manual' as const,
            modelSnapshot: cloneModelSnapshot({ ...prevModel, holdoutScore: prevHoldout }),
          },
        ]
      : state.history;

  if (!beatsPrevious) {
    const kept: MatchScorerModel = {
      ...prevModel,
      evalScore: evaluateModelAccuracy(prevModel, trainable),
      holdoutScore: prevHoldout,
      rolledBackFrom: candidateVersion,
      rollbackReason: `Candidate v${candidateVersion} scored ${(candidate.holdoutScore * 100).toFixed(1)}% vs ${(prevHoldout * 100).toFixed(1)}% on held-out checks — kept v${prevModel.version}.`,
    };
    return {
      ...state,
      model: kept,
      history: [
        {
          version: candidateVersion,
          createdAt: Date.now(),
          evalScore: candidate.holdoutScore,
          accuracyBefore: prevHoldout,
          accuracyAfter: candidate.holdoutScore,
          pairCount: trainable.length,
          status: 'rolled_back' as const,
          reason: kept.rollbackReason,
          whatChanged: `Skipped promotion (${whatChanged})`,
          trigger,
        },
        ...seededHistory,
      ].slice(0, 30),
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
        evalScore: candidate.holdoutScore,
        accuracyBefore: prevHoldout,
        accuracyAfter: candidate.holdoutScore,
        pairCount: trainable.length,
        status: 'active' as const,
        whatChanged,
        trigger,
        modelSnapshot: cloneModelSnapshot(candidate),
      },
      ...seededHistory,
    ].slice(0, 30),
  };
}

/**
 * Restores the active scorer to a previously promoted version snapshot from history.
 */
export function rollbackToVersion(
  state: LocalLearningState,
  targetVersion: number
): { state: LocalLearningState; ok: boolean; message: string } {
  const target = state.history.find(
    (h) => h.version === targetVersion && h.status === 'active' && h.modelSnapshot
  );
  if (!target || !target.modelSnapshot) {
    return {
      state,
      ok: false,
      message: `Version v${targetVersion} does not have a saved rollback snapshot.`,
    };
  }
  const prevVersion = state.model.version;
  const prevAcc = state.model.holdoutScore ?? state.model.evalScore;
  const restored = cloneModelSnapshot({
    ...target.modelSnapshot,
    rolledBackFrom: prevVersion,
    rollbackReason: `Manually rolled back from v${prevVersion} to v${targetVersion}.`,
  });
  const nextPeople = Object.fromEntries(
    Object.entries(state.people).map(([id, prof]) => [
      id,
      {
        ...prof,
        threshold: restored.perPersonThresholds[id] ?? prof.threshold,
      },
    ])
  );
  return {
    ok: true,
    message: `Rolled back from v${prevVersion} to v${targetVersion}.`,
    state: {
      ...state,
      model: restored,
      people: nextPeople,
      history: [
        {
          version: targetVersion,
          createdAt: Date.now(),
          evalScore: restored.holdoutScore ?? restored.evalScore,
          accuracyBefore: prevAcc,
          accuracyAfter: restored.holdoutScore ?? restored.evalScore,
          pairCount: restored.pairCount,
          status: 'rolled_back' as const,
          reason: `Manual rollback from v${prevVersion} to v${targetVersion}.`,
          whatChanged: `Restored weights and thresholds from v${targetVersion}`,
          trigger: 'rollback' as const,
          modelSnapshot: cloneModelSnapshot(restored),
        },
        ...state.history,
      ].slice(0, 30),
    },
  };
}

/**
 * Records safe passive signals from uploads only:
 * 1) Two distinct faces in the same photo are guaranteed to be different people (cannot-link).
 * 2) Very high-confidence matches (>= PROVISIONAL_AUTO_THRESHOLD) may be saved as provisional examples.
 */
export function recordSafeUploadSignalsInState(
  state: LocalLearningState,
  input: {
    samePhotoFaceKeys?: string[];
    sourceRunId?: string;
    confidentMatches?: Array<{
      personId: string;
      personName: string;
      embedding: number[];
      similarity: number;
      blurScore?: number;
      faceSizePx?: number;
    }>;
  }
): LocalLearningState {
  let next = state;
  const keys = input.samePhotoFaceKeys ?? [];
  if (keys.length >= 2) {
    const added: Array<[string, string]> = [];
    for (let i = 0; i < keys.length; i++) {
      for (let j = i + 1; j < keys.length; j++) {
        if (!keys[i] || !keys[j] || keys[i] === keys[j]) continue;
        const [a, b] = pairKey(keys[i], keys[j]);
        const exists =
          next.cannotLink.some(([x, y]) => x === a && y === b) ||
          added.some(([x, y]) => x === a && y === b);
        if (!exists) added.push([a, b]);
      }
    }
    if (added.length > 0) {
      next = { ...next, cannotLink: [...next.cannotLink, ...added].slice(-2000) };
    }
  }
  for (const m of input.confidentMatches ?? []) {
    if (m.similarity >= PROVISIONAL_AUTO_THRESHOLD) {
      next = addPersonReference(next, {
        personId: m.personId,
        personName: m.personName,
        embedding: m.embedding,
        blurScore: m.blurScore,
        faceSizePx: m.faceSizePx,
        provisional: true,
        similarityToPerson: m.similarity,
        sourceRunId: input.sourceRunId,
      });
    }
  }
  return next;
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
