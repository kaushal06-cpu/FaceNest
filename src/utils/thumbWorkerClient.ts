import type { ThumbWorkerRequest, ThumbWorkerResponse } from '../workers/thumbWorker';

type PendingEntry =
  | { kind: 'thumb'; resolve: (blob: Blob | null) => void }
  | {
      kind: 'decode-rgba';
      resolve: (res: { rgba: ArrayBuffer; width: number; height: number; thumbBlob?: Blob } | null) => void;
    };

let sharedWorker: Worker | null = null;
let workerFailed = false;
let seq = 0;
const pending = new Map<string, PendingEntry>();

function getWorker(): Worker | null {
  if (workerFailed || typeof Worker === 'undefined') return null;
  if (sharedWorker) return sharedWorker;
  try {
    const w = new Worker(new URL('../workers/thumbWorker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (event: MessageEvent<ThumbWorkerResponse>) => {
      const data = event.data;
      const entry = pending.get(data.id);
      if (!entry) return;
      pending.delete(data.id);
      if (entry.kind === 'decode-rgba') {
        if (data.kind === 'decode-rgba' && data.ok && data.rgba && data.width && data.height) {
          entry.resolve({
            rgba: data.rgba,
            width: data.width,
            height: data.height,
            thumbBlob: data.thumbBlob,
          });
        } else {
          entry.resolve(null);
        }
      } else {
        entry.resolve(data.kind !== 'decode-rgba' && data.ok && data.blob ? data.blob : null);
      }
    };
    w.onerror = () => {
      workerFailed = true;
      for (const [, entry] of pending) entry.resolve(null);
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
    pending.set(id, {
      kind: 'thumb',
      resolve: (res) => {
        clearTimeout(timer);
        resolve(res);
      },
    });
    const req: ThumbWorkerRequest = { kind: 'thumb', id, blob, maxEdge, quality };
    try {
      worker.postMessage(req);
    } catch {
      clearTimeout(timer);
      pending.delete(id);
      resolve(null);
    }
  });
}

/**
 * Decodes and downscales a photo once off the main thread, returning a transferable
 * RGBA buffer and optional compact JPEG preview thumbnail. Returns null if the
 * worker or OffscreenCanvas is unavailable so callers can fall back to <canvas>.
 */
export async function decodeRgbaInWorker(
  blob: Blob,
  maxSide: number,
  options?: { makeThumb?: boolean; thumbMaxEdge?: number; thumbQuality?: number }
): Promise<{ rgba: ArrayBuffer; width: number; height: number; thumbBlob?: Blob } | null> {
  const worker = getWorker();
  if (!worker || typeof OffscreenCanvas === 'undefined') return null;
  const id = `dec_${++seq}`;
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      if (pending.has(id)) {
        pending.delete(id);
        resolve(null);
      }
    }, 15000);
    pending.set(id, {
      kind: 'decode-rgba',
      resolve: (res) => {
        clearTimeout(timer);
        resolve(res);
      },
    });
    const req: ThumbWorkerRequest = {
      kind: 'decode-rgba',
      id,
      blob,
      maxSide,
      makeThumb: options?.makeThumb,
      thumbMaxEdge: options?.thumbMaxEdge,
      thumbQuality: options?.thumbQuality,
    };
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
  for (const [, entry] of pending) entry.resolve(null);
  pending.clear();
  try {
    sharedWorker.terminate();
  } catch {
    // ignore
  }
  sharedWorker = null;
}
