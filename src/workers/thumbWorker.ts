/**
 * Lightweight Web Worker for generating small JPEG preview thumbnails off the main thread
 * using createImageBitmap + OffscreenCanvas so phone UIs stay responsive during large folder loads.
 */

export interface ThumbRequest {
  id: string;
  blob: Blob;
  maxEdge: number;
  quality: number;
}

export interface ThumbResponse {
  id: string;
  ok: boolean;
  blob?: Blob;
  error?: string;
}

self.onmessage = async (event: MessageEvent<ThumbRequest>) => {
  const { id, blob, maxEdge = 280, quality = 0.72 } = event.data;
  try {
    if (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas === 'undefined') {
      const resp: ThumbResponse = { id, ok: false, error: 'OffscreenCanvas unsupported' };
      self.postMessage(resp);
      return;
    }
    const bitmap = await createImageBitmap(blob);
    try {
      const longest = Math.max(bitmap.width, bitmap.height, 1);
      const scale = Math.min(1, maxEdge / longest);
      const w = Math.max(1, Math.round(bitmap.width * scale));
      const h = Math.max(1, Math.round(bitmap.height * scale));
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        self.postMessage({ id, ok: false, error: '2D context unavailable' } satisfies ThumbResponse);
        return;
      }
      ctx.drawImage(bitmap, 0, 0, w, h);
      const out = await canvas.convertToBlob({ type: 'image/jpeg', quality });
      self.postMessage({ id, ok: true, blob: out } satisfies ThumbResponse);
    } finally {
      bitmap.close();
    }
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : 'Thumbnail encode failed',
    } satisfies ThumbResponse);
  }
};
