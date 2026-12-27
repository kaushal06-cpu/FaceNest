/// <reference lib="webworker" />
import { trainMatchScorer, type LocalLearningState, type TrainingTrigger } from '../utils/localLearner';

interface TrainRequest {
  id: string;
  state: LocalLearningState;
  trigger?: TrainingTrigger;
}

export interface TrainResponse {
  id: string;
  state: LocalLearningState;
}

self.onmessage = (event: MessageEvent<TrainRequest>) => {
  const { id, state, trigger } = event.data;
  const updated = trainMatchScorer(state, { trigger });
  const res: TrainResponse = { id, state: updated };
  self.postMessage(res);
};
