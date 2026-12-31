import { buildResultFromObservations } from '../utils/buildResult';

self.onmessage = (event: MessageEvent) => {
  const { id, args } = event.data as { id: number; args: Parameters<typeof buildResultFromObservations> };
  try {
    self.postMessage({ id, result: buildResultFromObservations(...args) });
  } catch (err) {
    self.postMessage({ id, error: err instanceof Error ? err.message : String(err) });
  }
};
