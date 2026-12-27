import type { ThumbRequest, ThumbResponse } from '../workers/thumbWorker';

let sharedWorker: Worker | null = null;
let workerFailed = false;
let seq = 0;
const pending = new Map<string, (blob: Blob | null) => void>();

function getWorker(): Worker | null {
  if (workerFailed || typeof Worker === 'undefined') return null;
  if (sharedWorker) return sharedWorker;
  try {
    const w = new Worker(new URL('../workers/thumbWorker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (event: MessageEvent<ThumbResponse>) => {
      const cb = pending.get(event.data.id);
      if (!cb) return;
      pending.delete(event.data.id);
      cb(event.data.ok && event.data.blob ? event.data.blob : null);
    };
    w.onerror = () => {
      workerFailed = true;
      for (const [, cb] of pending) cb(null);
      pending.clear();
      try {
        w.terminate();
      } catch {
        // ignore
      }
      sharedWorker = null;
    };
    sharedWorker = w;
    return w;
  } catch {
    workerFailed = true;
    return null;
  }
}

export async function generateThumbnailInWorker(
  blob: Blob,
  maxEdge = 280,
  quality = 0.72
): Promise<Blob | null> {
  const worker = getWorker();
  if (!worker) return null;
  const id = `th_${++seq}`;
  return new Promise<Blob | null>((resolve) => {
    const timer = setTimeout(() => {
      if (pending.has(id)) {
        pending.delete(id);
        resolve(null);
      }
    }, 8000);
    pending.set(id, (res) => {
      clearTimeout(timer);
      resolve(res);
    });
    const req: ThumbRequest = { id, blob, maxEdge, quality };
    try {
      worker.postMessage(req);
    } catch {
      clearTimeout(timer);
      pending.delete(id);
      resolve(null);
    }
  });
}

export function disposeThumbWorker(): void {
  if (!sharedWorker) return;
  for (const [, cb] of pending) cb(null);
  pending.clear();
  try {
    sharedWorker.terminate();
  } catch {
    // ignore
  }
  sharedWorker = null;
}
