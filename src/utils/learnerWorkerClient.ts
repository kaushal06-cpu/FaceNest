import {
  loadLocalLearningState,
  recordFeedbackInState,
  saveLocalLearningState,
  trainMatchScorer,
  type FeedbackAction,
  type LocalLearningState,
  type RejectReason,
} from './localLearner';
import type { TrainResponse } from '../workers/learnerWorker';

let activeTimer: number | null = null;

/**
 * Runs logistic scorer training inside an idle Web Worker (with direct fallback)
 * and persists the promoted or rolled-back model version back to localStorage.
 */
export function scheduleBackgroundTraining(delayMs = 800): void {
  if (typeof window === 'undefined') return;
  if (activeTimer !== null) window.clearTimeout(activeTimer);
  activeTimer = window.setTimeout(() => {
    activeTimer = null;
    void trainLearningStateInWorker(loadLocalLearningState()).then((next) => {
      saveLocalLearningState(next);
    });
  }, delayMs);
}

export async function trainLearningStateInWorker(
  state: LocalLearningState
): Promise<LocalLearningState> {
  if (typeof Worker === 'undefined') {
    return trainMatchScorer(state);
  }
  return new Promise<LocalLearningState>((resolve) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('../workers/learnerWorker.ts', import.meta.url), {
        type: 'module',
      });
    } catch {
      resolve(trainMatchScorer(state));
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
      resolve(trainMatchScorer(state));
    };
    worker.postMessage({ id, state });
  });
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
  scheduleBackgroundTraining();
  return next;
}
