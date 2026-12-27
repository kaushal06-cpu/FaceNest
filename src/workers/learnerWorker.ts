/// <reference lib="webworker" />
import { trainMatchScorer, type LocalLearningState } from '../utils/localLearner';

interface TrainRequest {
  id: string;
  state: LocalLearningState;
}

export interface TrainResponse {
  id: string;
  state: LocalLearningState;
}

self.onmessage = (event: MessageEvent<TrainRequest>) => {
  const { id, state } = event.data;
  const updated = trainMatchScorer(state);
  const res: TrainResponse = { id, state: updated };
  self.postMessage(res);
};
