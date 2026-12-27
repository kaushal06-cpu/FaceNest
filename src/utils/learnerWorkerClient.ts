import {
  loadLocalLearningState,
  recordFeedbackInState,
  recordSafeUploadSignalsInState,
  saveLocalLearningState,
  trainMatchScorer,
  type FeedbackAction,
  type LocalLearningState,
  type RejectReason,
} from './localLearner';
import type { TrainResponse } from '../workers/learnerWorker';

let activeTimer: number | null = null;
let activeIdleHandle: number | null = null;

export const LEARNING_UPDATED_EVENT = 'facenest:learning-updated';

function emitLearningUpdated(): void {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(LEARNING_UPDATED_EVENT));
  }
}

let pendingTrigger: 'confirm' | 'reject' | 'merge' | 'move' | 'rename' | 'split' | 'upload' | 'manual' = 'manual';

export function scheduleBackgroundTraining(
  delayMs = 1200,
  trigger?: 'confirm' | 'reject' | 'merge' | 'move' | 'rename' | 'split' | 'upload' | 'manual'
): void {
  if (typeof window === 'undefined') return;
  if (trigger) pendingTrigger = trigger;
  if (activeTimer !== null) window.clearTimeout(activeTimer);
  const idleCancel = (window as Window & { cancelIdleCallback?: (id: number) => void }).cancelIdleCallback;
  if (activeIdleHandle !== null && idleCancel) {
    idleCancel(activeIdleHandle);
    activeIdleHandle = null;
  }
  const runTraining = () => {
    const tr = pendingTrigger;
    pendingTrigger = 'manual';
    void trainLearningStateInWorker(loadLocalLearningState(), tr).then((next) => {
      saveLocalLearningState(next);
      emitLearningUpdated();
    });
  };
  activeTimer = window.setTimeout(() => {
    activeTimer = null;
    const reqIdle = (
      window as Window & {
        requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
      }
    ).requestIdleCallback;
    if (reqIdle) {
      activeIdleHandle = reqIdle(() => {
        activeIdleHandle = null;
        runTraining();
      }, { timeout: 3000 });
    } else {
      runTraining();
    }
  }, delayMs);
}

export async function trainLearningStateInWorker(
  state: LocalLearningState,
  trigger?: 'confirm' | 'reject' | 'merge' | 'move' | 'rename' | 'split' | 'upload' | 'manual'
): Promise<LocalLearningState> {
  if (typeof Worker === 'undefined') {
    return trainMatchScorer(state, { trigger });
  }
  return new Promise<LocalLearningState>((resolve) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('../workers/learnerWorker.ts', import.meta.url), {
        type: 'module',
      });
    } catch {
      resolve(trainMatchScorer(state, { trigger }));
      return;
    }
    const id = `tr_${Date.now().toString(36)}`;
    const cleanup = () => {
      try {
        worker.terminate();
      } catch {
        // ignore
      }
    };
    worker.onmessage = (ev: MessageEvent<TrainResponse>) => {
      if (ev.data.id !== id) return;
      cleanup();
      resolve(ev.data.state);
    };
    worker.onerror = () => {
      cleanup();
      resolve(trainMatchScorer(state, { trigger }));
    };
    worker.postMessage({ id, state, trigger });
  });
}

export function cancelBackgroundTraining(): void {
  if (typeof window === 'undefined') return;
  if (activeTimer !== null) {
    window.clearTimeout(activeTimer);
    activeTimer = null;
  }
  const idleCancel = (window as Window & { cancelIdleCallback?: (id: number) => void }).cancelIdleCallback;
  if (activeIdleHandle !== null && idleCancel) {
    idleCancel(activeIdleHandle);
    activeIdleHandle = null;
  }
}

export function snapshotLearningState(): LocalLearningState {
  const current = loadLocalLearningState();
  try {
    return JSON.parse(JSON.stringify(current)) as LocalLearningState;
  } catch {
    return current;
  }
}

export function restoreLearningState(snapshot: LocalLearningState): void {
  cancelBackgroundTraining();
  saveLocalLearningState(snapshot);
  emitLearningUpdated();
}

export function recordUserLearningFeedback(input: {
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
}): LocalLearningState {
  const next = recordFeedbackInState(loadLocalLearningState(), input);
  saveLocalLearningState(next);
  emitLearningUpdated();
  scheduleBackgroundTraining(1200, input.action);
  return next;
}

export function recordBulkUserLearningFeedback(
  inputs: Array<{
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
  }>
): LocalLearningState {
  let next = loadLocalLearningState();
  for (const input of inputs) {
    next = recordFeedbackInState(next, input);
  }
  saveLocalLearningState(next);
  emitLearningUpdated();
  if (inputs.length > 0) scheduleBackgroundTraining(1200, inputs[0].action);
  return next;
}

/**
 * Records safe passive signals from uploads (two faces in one photo cannot be the same person,
 * and very high-confidence matches). Never blocks sorting and never leaves the device.
 */
export function recordSafeUploadSignals(input: {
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
}): void {
  const next = recordSafeUploadSignalsInState(loadLocalLearningState(), input);
  saveLocalLearningState(next);
  emitLearningUpdated();
  if ((input.confidentMatches?.length ?? 0) > 0) {
    scheduleBackgroundTraining(2500, 'upload');
  }
}

