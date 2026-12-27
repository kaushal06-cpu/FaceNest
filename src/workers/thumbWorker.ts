/**
 * Lightweight Web Worker for decoding/downscaling photos to RGBA and generating
 * compact JPEG preview thumbnails off the main thread using
 * createImageBitmap + OffscreenCanvas so phone and PC UIs stay responsive.
 */

export type ThumbWorkerRequest =
  | {
      kind?: 'thumb';
      id: string;
      blob: Blob;
      maxEdge: number;
      quality: number;
    }
  | {
      kind: 'decode-rgba';
      id: string;
      blob: Blob;
      maxSide: number;
      makeThumb?: boolean;
      thumbMaxEdge?: number;
      thumbQuality?: number;
    };

export type ThumbWorkerResponse =
  | {
      kind?: 'thumb';
      id: string;
      ok: boolean;
      blob?: Blob;
      error?: string;
    }
  | {
      kind: 'decode-rgba';
      id: string;
      ok: boolean;
      rgba?: ArrayBuffer;
      width?: number;
      height?: number;
      thumbBlob?: Blob;
      error?: string;
    };

export type ThumbRequest = Extract<ThumbWorkerRequest, { kind?: 'thumb' }>;
export type ThumbResponse = Extract<ThumbWorkerResponse, { kind?: 'thumb' }>;

async function openOrientedBitmap(blob: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    return await createImageBitmap(blob);
  }
}

self.onmessage = async (event: MessageEvent<ThumbWorkerRequest>) => {
  const req = event.data;
  if (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas === 'undefined') {
    if (req.kind === 'decode-rgba') {
      self.postMessage({ kind: 'decode-rgba', id: req.id, ok: false, error: 'OffscreenCanvas unsupported' } satisfies ThumbWorkerResponse);
    } else {
      self.postMessage({ id: req.id, ok: false, error: 'OffscreenCanvas unsupported' } satisfies ThumbResponse);
    }
    return;
  }

  try {
    const bitmap = await openOrientedBitmap(req.blob);
    try {
      if (req.kind === 'decode-rgba') {
        const longest = Math.max(bitmap.width, bitmap.height, 1);
        const scale = Math.min(1, (req.maxSide || 960) / longest);
        const w = Math.max(1, Math.round(bitmap.width * scale));
        const h = Math.max(1, Math.round(bitmap.height * scale));
        const canvas = new OffscreenCanvas(w, h);
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          self.postMessage({ kind: 'decode-rgba', id: req.id, ok: false, error: '2D context unavailable' } satisfies ThumbWorkerResponse);
          return;
        }
        ctx.drawImage(bitmap, 0, 0, w, h);
        const imgData = ctx.getImageData(0, 0, w, h);
        const rgba: ArrayBuffer =
          imgData.data.byteOffset === 0 && imgData.data.byteLength === imgData.data.buffer.byteLength
            ? imgData.data.buffer
            : imgData.data.buffer.slice(imgData.data.byteOffset, imgData.data.byteOffset + imgData.data.byteLength);

        let thumbBlob: Blob | undefined;
        if (req.makeThumb) {
          try {
            const tMax = req.thumbMaxEdge ?? 360;
            const tScale = Math.min(1, tMax / Math.max(1, w, h));
            const tw = Math.max(1, Math.round(w * tScale));
            const th = Math.max(1, Math.round(h * tScale));
            const tc = new OffscreenCanvas(tw, th);
            const tctx = tc.getContext('2d');
            if (tctx) {
              tctx.drawImage(canvas, 0, 0, tw, th);
              thumbBlob = await tc.convertToBlob({ type: 'image/jpeg', quality: req.thumbQuality ?? 0.76 });
            }
          } catch {
            // optional preview thumbnail
          }
        }

        const resp: ThumbWorkerResponse = {
          kind: 'decode-rgba',
          id: req.id,
          ok: true,
          rgba,
          width: w,
          height: h,
          thumbBlob,
        };
        (self as unknown as DedicatedWorkerGlobalScope).postMessage(resp, [rgba]);
        return;
      }

      const maxEdge = req.maxEdge ?? 280;
      const quality = req.quality ?? 0.72;
      const longest = Math.max(bitmap.width, bitmap.height, 1);
      const scale = Math.min(1, maxEdge / longest);
      const w = Math.max(1, Math.round(bitmap.width * scale));
      const h = Math.max(1, Math.round(bitmap.height * scale));
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        self.postMessage({ id: req.id, ok: false, error: '2D context unavailable' } satisfies ThumbResponse);
        return;
      }
      ctx.drawImage(bitmap, 0, 0, w, h);
      const out = await canvas.convertToBlob({ type: 'image/jpeg', quality });
      self.postMessage({ id: req.id, ok: true, blob: out } satisfies ThumbResponse);
    } finally {
      bitmap.close();
    }
  } catch (err) {
    const error = err instanceof Error ? err.message : 'Worker decode failed';
    if (req.kind === 'decode-rgba') {
      self.postMessage({ kind: 'decode-rgba', id: req.id, ok: false, error } satisfies ThumbWorkerResponse);
    } else {
      self.postMessage({ id: req.id, ok: false, error } satisfies ThumbResponse);
    }
  }
};
