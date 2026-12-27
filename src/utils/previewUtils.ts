/**
 * Preview & thumbnail utilities for mobile-safe photo display in FaceNest.
 * - Detects HEIC/HEIF and non-previewable formats with clear user explanations.
 * - Lazily converts HEIC/HEIF blobs to JPEG using heic2any when native decoding fails.
 * - Maintains a bounded LRU cache of ObjectURLs so iOS Safari / Android Chrome never
 *   exhaust memory when browsing hundreds of photos.
 * - Crops compact face thumbnails from normalized bounding boxes for person cards.
 */

const HEIC_EXT = /\.(heic|heif)$/i;
const RAW_OR_TIFF_EXT = /\.(tif|tiff|cr2|cr3|nef|arw|dng|rw2|orf|raf|srw|raw|psd)$/i;

export function isHeicFileOrName(info: { name?: string; mimeType?: string }): boolean {
  const mime = (info.mimeType ?? '').toLowerCase();
  const name = info.name ?? '';
  return mime.includes('heic') || mime.includes('heif') || HEIC_EXT.test(name);
}

export function isRawOrTiffName(info: { name?: string; mimeType?: string }): boolean {
  const mime = (info.mimeType ?? '').toLowerCase();
  const name = info.name ?? '';
  return mime.includes('tiff') || RAW_OR_TIFF_EXT.test(name);
}

export function getUnpreviewableReason(
  name: string,
  mimeType?: string,
  convertedFailed?: boolean
): string {
  if (isHeicFileOrName({ name, mimeType })) {
    if (convertedFailed) {
      return 'HEIC photo — your browser cannot show this format directly, and automatic conversion failed. Convert to JPG or open on iPhone/Safari to preview.';
    }
    return 'HEIC photo — converting preview for this browser. If it stays unavailable, convert to JPG or open on iPhone/Safari.';
  }
  if (isRawOrTiffName({ name, mimeType })) {
    return 'RAW/TIFF photo format — browsers cannot preview this directly. Convert to JPG or PNG to view.';
  }
  return 'This photo format could not be displayed on this device. Try converting to JPG or reselecting the original file.';
}

// ---------------------------------------------------------------------------
// Bounded LRU cache for converted HEIC -> JPEG blobs (avoids repeat conversion
// while capping phone RAM strictly).
// ---------------------------------------------------------------------------
const MAX_HEIC_CACHE = 48;
const heicCache = new Map<Blob, Blob>();
const heicInFlight = new Map<Blob, Promise<Blob | null>>();

export async function convertHeicBlobToJpeg(
  blob: Blob,
  quality = 0.78
): Promise<Blob | null> {
  const cached = heicCache.get(blob);
  if (cached) {
    // Refresh LRU order
    heicCache.delete(blob);
    heicCache.set(blob, cached);
    return cached;
  }
  const existing = heicInFlight.get(blob);
  if (existing) return existing;

  const task = (async (): Promise<Blob | null> => {
    try {
      const mod = await import('heic2any');
      const heic2any = (mod.default ?? mod) as (opts: {
        blob: Blob;
        toType: string;
        quality?: number;
      }) => Promise<Blob | Blob[]>;
      const result = await heic2any({
        blob,
        toType: 'image/jpeg',
        quality,
      });
      const out = Array.isArray(result) ? result[0] : result;
      if (!out || !(out instanceof Blob) || out.size === 0) return null;
      if (heicCache.size >= MAX_HEIC_CACHE) {
        const oldest = heicCache.keys().next().value;
        if (oldest) heicCache.delete(oldest);
      }
      heicCache.set(blob, out);
      return out;
    } catch {
      return null;
    } finally {
      heicInFlight.delete(blob);
    }
  })();

  heicInFlight.set(blob, task);
  return task;
}

// ---------------------------------------------------------------------------
// Bounded LRU ObjectURL pool with ref-counting so visible thumbnails share
// URLs without flashing while offscreen / old blobs are revoked cleanly.
// ---------------------------------------------------------------------------
const MAX_IDLE_URLS = 96;

interface UrlPoolEntry {
  url: string;
  refs: number;
  lastUsed: number;
}

const urlPool = new Map<Blob, UrlPoolEntry>();

function evictIdleUrls(): void {
  if (urlPool.size <= MAX_IDLE_URLS) return;
  const idle: Array<[Blob, UrlPoolEntry]> = [];
  for (const entry of urlPool.entries()) {
    if (entry[1].refs <= 0) idle.push(entry);
  }
  idle.sort((a, b) => a[1].lastUsed - b[1].lastUsed);
  while (urlPool.size > MAX_IDLE_URLS && idle.length > 0) {
    const next = idle.shift()!;
    URL.revokeObjectURL(next[1].url);
    urlPool.delete(next[0]);
  }
}

export function retainBlobUrl(blob: Blob): string {
  const existing = urlPool.get(blob);
  if (existing) {
    existing.refs += 1;
    existing.lastUsed = Date.now();
    return existing.url;
  }
  const url = URL.createObjectURL(blob);
  urlPool.set(blob, { url, refs: 1, lastUsed: Date.now() });
  evictIdleUrls();
  return url;
}

export function releaseBlobUrl(blob: Blob): void {
  const existing = urlPool.get(blob);
  if (!existing) return;
  existing.refs = Math.max(0, existing.refs - 1);
  existing.lastUsed = Date.now();
  evictIdleUrls();
}

// ---------------------------------------------------------------------------
// Face crop thumbnail helper using normalized bbox [x1, y1, x2, y2] in 0..1
// ---------------------------------------------------------------------------
export async function makeFaceCropDataUrl(
  blob: Blob,
  bboxNorm: [number, number, number, number] | undefined,
  outSize = 160,
  quality = 0.78
): Promise<string> {
  if (!blob || blob.size === 0) return '';
  const canvas = document.createElement('canvas');
  canvas.width = outSize;
  canvas.height = outSize;
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) return '';

    const drawFrom = (src: CanvasImageSource, srcW: number, srcH: number) => {
      if (srcW <= 0 || srcH <= 0) return false;
      ctx.fillStyle = '#e8e4dc';
      ctx.fillRect(0, 0, outSize, outSize);
      if (bboxNorm && bboxNorm.length === 4) {
        const [nx1, ny1, nx2, ny2] = bboxNorm;
        const fx = nx1 * srcW;
        const fy = ny1 * srcH;
        const fw = Math.max(1, (nx2 - nx1) * srcW);
        const fh = Math.max(1, (ny2 - ny1) * srcH);
        const side = Math.max(fw, fh) * 1.65;
        const cx = fx + fw / 2;
        const cy = fy + fh * 0.48;
        let sx = cx - side / 2;
        let sy = cy - side / 2;
        let sw = side;
        let sh = side;
        if (sw > srcW || sh > srcH) {
          const maxSide = Math.min(srcW, srcH);
          sw = maxSide;
          sh = maxSide;
          sx = Math.max(0, Math.min(srcW - sw, cx - sw / 2));
          sy = Math.max(0, Math.min(srcH - sh, cy - sh / 2));
        } else {
          sx = Math.max(0, Math.min(srcW - sw, sx));
          sy = Math.max(0, Math.min(srcH - sh, sy));
        }
        ctx.drawImage(src, sx, sy, sw, sh, 0, 0, outSize, outSize);
      } else {
        const minSide = Math.min(srcW, srcH);
        const sx = (srcW - minSide) / 2;
        const sy = (srcH - minSide) * 0.3;
        ctx.drawImage(src, sx, sy, minSide, minSide, 0, 0, outSize, outSize);
      }
      return true;
    };

    if (typeof createImageBitmap === 'function') {
      try {
        const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }).catch(() =>
          createImageBitmap(blob)
        );
        try {
          if (!drawFrom(bmp, bmp.width, bmp.height)) return '';
        } finally {
          bmp.close();
        }
        return canvas.toDataURL('image/jpeg', quality);
      } catch {
        // Fall through to HTMLImageElement / HEIC conversion fallback.
      }
    }

    const tryImageDecode = async (srcBlob: Blob): Promise<string> => {
      const url = retainBlobUrl(srcBlob);
      try {
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('decode failed'));
          el.src = url;
        });
        if (!drawFrom(img, img.naturalWidth, img.naturalHeight)) return '';
        return canvas.toDataURL('image/jpeg', quality);
      } finally {
        releaseBlobUrl(srcBlob);
      }
    };

    try {
      return await tryImageDecode(blob);
    } catch {
      const fileName = typeof File !== 'undefined' && blob instanceof File ? blob.name : '';
      if (isHeicFileOrName({ name: fileName, mimeType: blob.type })) {
        const converted = await convertHeicBlobToJpeg(blob, quality);
        if (converted) return await tryImageDecode(converted);
      }
      return '';
    }
  } catch {
    return '';
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

export function normalizeBbox(
  bbox: number[] | undefined,
  imgW: number,
  imgH: number
): [number, number, number, number] | undefined {
  if (!bbox || bbox.length < 4 || imgW <= 0 || imgH <= 0) return undefined;
  const x1 = Math.max(0, Math.min(1, bbox[0] / imgW));
  const y1 = Math.max(0, Math.min(1, bbox[1] / imgH));
  const x2 = Math.max(0, Math.min(1, bbox[2] / imgW));
  const y2 = Math.max(0, Math.min(1, bbox[3] / imgH));
  if (x2 <= x1 || y2 <= y1) return undefined;
  return [
    Number(x1.toFixed(4)),
    Number(y1.toFixed(4)),
    Number(x2.toFixed(4)),
    Number(y2.toFixed(4)),
  ];
}
