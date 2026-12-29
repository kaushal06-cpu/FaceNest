/**
 * Pure-browser media helpers for FaceNest.
 * Enables picking, previewing, SHA-256 duplicate finding, streaming video frame
 * extraction (including long 10-minute videos), contact-sheet PDF generation,
 * slideshow WebM recording, and ZIP downloads — completely offline in the browser.
 */

import { computeLaplacianVariance } from '../engine/facenestEngine';

const IMAGE_EXT = /\.(jpe?g|jpe|jfif|png|webp|bmp|gif|heic|heif)$/i;
const VIDEO_EXT = /\.(mp4|mov|avi|mkv|webm|m4v|3gp)$/i;
const AUDIO_EXT = /\.(mp3|wav|m4a|aac|flac|ogg)$/i;
const PDF_EXT = /\.pdf$/i;

export function isImageFile(file: File): boolean {
  return file.type.startsWith('image/') || IMAGE_EXT.test(file.name);
}

export function isVideoFile(file: File): boolean {
  return file.type.startsWith('video/') || VIDEO_EXT.test(file.name);
}

export function isAudioFile(file: File): boolean {
  return file.type.startsWith('audio/') || AUDIO_EXT.test(file.name);
}

export function isPdfFile(file: File): boolean {
  return file.type === 'application/pdf' || PDF_EXT.test(file.name);
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function triggerUrlDownload(url: string, filename: string): void {
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function sanitizeFilename(name: string, fallback = 'facenest_output'): string {
  const cleaned = name.trim().replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^_+|_+$/g, '');
  return cleaned || fallback;
}

// ---------------------------------------------------------------------------
// Zero-dependency CRC32 + PKZIP (STORE) builder for multi-file downloads
// ---------------------------------------------------------------------------
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export interface ZipEntry {
  name: string;
  data: Uint8Array;
}

export function createZipBlob(entries: ZipEntry[]): Blob {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const data = entry.data;
    const crc = crc32(data);

    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0, true);
    lv.setUint16(8, 0, true);
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, data.length, true);
    lv.setUint32(22, data.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    localHeader.set(nameBytes, 30);

    const centralHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    centralHeader.set(nameBytes, 46);

    localParts.push(localHeader, data);
    centralParts.push(centralHeader);
    offset += localHeader.length + data.length;
  }

  let centralSize = 0;
  for (const part of centralParts) centralSize += part.length;

  const endRecord = new Uint8Array(22);
  const ev = new DataView(endRecord.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const allParts: BlobPart[] = [
    ...localParts.map((u) => new Uint8Array(u)),
    ...centralParts.map((u) => new Uint8Array(u)),
    endRecord,
  ];
  return new Blob(allParts, { type: 'application/zip' });
}

export interface ZipSourceItem {
  name: string;
  sizeBytes: number;
  readBytes: () => Promise<Uint8Array>;
}

export const DEFAULT_ZIP_PART_MAX_BYTES = 200 * 1024 * 1024;
export const DEFAULT_ZIP_PART_MAX_FILES = 350;

/**
 * Pure planner that splits a list of ZIP source items into bounded parts
 * so large exports never allocate one huge archive in browser memory.
 */
export function planZipParts<T extends { sizeBytes: number }>(
  items: T[],
  maxPartBytes = DEFAULT_ZIP_PART_MAX_BYTES,
  maxPartFiles = DEFAULT_ZIP_PART_MAX_FILES
): T[][] {
  if (items.length === 0) return [];
  const safeMaxBytes = Math.max(1, maxPartBytes);
  const safeMaxFiles = Math.max(1, maxPartFiles);
  const parts: T[][] = [];
  let current: T[] = [];
  let currentBytes = 0;

  for (const item of items) {
    const size = Math.max(0, item.sizeBytes || 0);
    const exceedsBytes = current.length > 0 && currentBytes + size > safeMaxBytes;
    const exceedsFiles = current.length >= safeMaxFiles;
    if (exceedsBytes || exceedsFiles) {
      parts.push(current);
      current = [];
      currentBytes = 0;
    }
    current.push(item);
    currentBytes += size;
  }
  if (current.length > 0) parts.push(current);
  return parts;
}

/**
 * Reads, packs, and triggers downloads one ZIP part at a time so previous
 * part buffers can be garbage-collected before reading the next batch.
 */
export async function downloadZipInParts(
  items: ZipSourceItem[],
  baseFilename: string,
  options?: {
    maxPartBytes?: number;
    maxPartFiles?: number;
    onPart?: (partIndex: number, totalParts: number, fileCount: number) => void;
  }
): Promise<{ totalParts: number; totalFiles: number }> {
  const parts = planZipParts(
    items,
    options?.maxPartBytes ?? DEFAULT_ZIP_PART_MAX_BYTES,
    options?.maxPartFiles ?? DEFAULT_ZIP_PART_MAX_FILES
  );
  if (parts.length === 0) return { totalParts: 0, totalFiles: 0 };

  const cleanBase = baseFilename.replace(/\.zip$/i, '');
  let totalFiles = 0;

  for (let p = 0; p < parts.length; p++) {
    const batch = parts[p];
    const entries: ZipEntry[] = [];
    for (const item of batch) {
      const data = await item.readBytes();
      entries.push({ name: item.name, data });
    }
    const zipBlob = createZipBlob(entries);
    const filename =
      parts.length === 1
        ? `${cleanBase}.zip`
        : `${cleanBase}_part${p + 1}of${parts.length}.zip`;
    triggerBlobDownload(zipBlob, filename);
    totalFiles += entries.length;
    options?.onPart?.(p + 1, parts.length, entries.length);
    entries.length = 0;
    if (p + 1 < parts.length) {
      await new Promise((r) => window.setTimeout(r, 250));
    }
  }
  return { totalParts: parts.length, totalFiles };
}

// ---------------------------------------------------------------------------
// Browser-side SHA-256 duplicate finder
// ---------------------------------------------------------------------------
export interface BrowserDuplicateGroup {
  sha256: string;
  count: number;
  wastedBytes: number;
  files: Array<{ name: string; size: number }>;
}

export async function findBrowserDuplicates(files: File[]): Promise<BrowserDuplicateGroup[]> {
  const buckets = new Map<string, Array<{ name: string; size: number }>>();
  for (const file of files) {
    const buf = await file.arrayBuffer();
    const digest = await crypto.subtle.digest('SHA-256', buf);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    const list = buckets.get(hex) ?? [];
    list.push({ name: file.name, size: file.size });
    buckets.set(hex, list);
  }
  const groups: BrowserDuplicateGroup[] = [];
  for (const [sha256, list] of buckets.entries()) {
    if (list.length > 1) {
      groups.push({
        sha256,
        count: list.length,
        wastedBytes: list.slice(1).reduce((acc, f) => acc + f.size, 0),
        files: list,
      });
    }
  }
  return groups;
}

// ---------------------------------------------------------------------------
// Whole-photo blur measurement (Laplacian variance, memory-safe for phones)
// ---------------------------------------------------------------------------

export async function measureWholePhotoBlurScore(
  blob: Blob,
  maxEdge = 320
): Promise<number> {
  const canvas = document.createElement('canvas');
  const drawScaled = (src: CanvasImageSource, natW: number, natH: number): number => {
    if (natW <= 0 || natH <= 0) return 0;
    const scale = Math.min(1, maxEdge / Math.max(natW, natH));
    const w = Math.max(3, Math.round(natW * scale));
    const h = Math.max(3, Math.round(natH * scale));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return 0;
    ctx.drawImage(src, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return computeLaplacianVariance(imgData.data, w, h);
  };

  try {
    if (typeof createImageBitmap === 'function') {
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }).catch(() =>
        createImageBitmap(blob)
      );
      try {
        return drawScaled(bmp, bmp.width, bmp.height);
      } finally {
        bmp.close();
      }
    }
    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Could not decode image.'));
        el.src = url;
      });
      return drawScaled(img, img.naturalWidth, img.naturalHeight);
    } finally {
      URL.revokeObjectURL(url);
    }
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

// ---------------------------------------------------------------------------
// Browser-side streaming video frame extractor (memory-safe for long videos)
// ---------------------------------------------------------------------------
export interface BrowserExtractedFrameMeta {
  index: number;
  timestampSeconds: number;
  name: string;
  sizeBytes: number;
}

export interface BrowserExtractedFrame extends BrowserExtractedFrameMeta {
  blob: Blob;
}

function normalizeVideoBlobForPlayback(file: File): Blob {
  if (file.type && file.type.startsWith('video/') && file.type !== 'application/octet-stream') {
    return file;
  }
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.mp4') || lower.endsWith('.m4v')) return file.slice(0, file.size, 'video/mp4');
  if (lower.endsWith('.mov')) return file.slice(0, file.size, 'video/quicktime');
  if (lower.endsWith('.webm')) return file.slice(0, file.size, 'video/webm');
  if (lower.endsWith('.3gp')) return file.slice(0, file.size, 'video/3gpp');
  return file;
}

export async function probeBrowserVideo(file: File): Promise<{
  width: number;
  height: number;
  durationSeconds: number;
  estimatedSourceFps: number;
}> {
  const playable = normalizeVideoBlobForPlayback(file);
  const url = URL.createObjectURL(playable);
  const video = document.createElement('video');
  video.preload = 'metadata';
  video.muted = true;
  video.playsInline = true;
  video.setAttribute('playsinline', '');
  video.setAttribute('webkit-playsinline', '');
  try {
    await new Promise<void>((resolve, reject) => {
      let settled = false;
      const done = (fn: () => void) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timeoutId);
        video.onloadedmetadata = null;
        video.onloadeddata = null;
        video.onerror = null;
        fn();
      };
      const timeoutId = window.setTimeout(() => {
        done(() =>
          reject(
            new Error(
              'Timed out waiting for video metadata on this device. Switching to direct/backup decoder.'
            )
          )
        );
      }, 12_000);
      video.onloadedmetadata = () => done(resolve);
      video.onloadeddata = () => done(resolve);
      video.onerror = () => {
        const code = video.error?.code;
        const msg = video.error?.message;
        const codeLabel =
          code === 1
            ? 'MEDIA_ERR_ABORTED'
            : code === 2
              ? 'MEDIA_ERR_NETWORK'
              : code === 3
                ? 'MEDIA_ERR_DECODE'
                : code === 4
                  ? 'MEDIA_ERR_SRC_NOT_SUPPORTED'
                  : '';
        const detail = [codeLabel, msg].filter(Boolean).join(': ');
        done(() =>
          reject(
            new Error(
              detail
                ? `Browser could not decode this video format (${detail}).`
                : 'Browser could not decode this video format.'
            )
          )
        );
      };
      video.src = url;
      video.load();
    });
    const durationSeconds = Number.isFinite(video.duration) ? video.duration : 0;
    return {
      width: video.videoWidth || 0,
      height: video.videoHeight || 0,
      durationSeconds,
      estimatedSourceFps: 30,
    };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

/**
 * Streams extracted frames ONE BY ONE from 0s to the end of the video.
 * Supports either 'fps' (N frames per second) or 'every' (uses requestVideoFrameCallback
 * when available, falling back to fine stepping).
 * Caller stores each Blob in IndexedDB so RAM stays flat even on 10+ minute videos.
 */
export async function streamBrowserVideoFrames(
  file: File,
  options: {
    mode: 'fps' | 'every';
    fps: number;
    maxEdge?: number;
    jpegQuality?: number;
    expectedTotal?: number;
    startTimeSeconds?: number;
    startIndexOffset?: number;
    onFrame: (frame: BrowserExtractedFrame, done: number, expectedTotal: number) => Promise<void> | void;
    waitIfPaused?: () => Promise<void>;
    shouldCancel?: () => boolean;
  }
): Promise<{ extractedCount: number; durationSeconds: number; cancelled: boolean }> {
  const maxEdge = options.maxEdge ?? 800;
  const jpegQuality = Math.max(0.45, Math.min(0.95, options.jpegQuality ?? 0.82));
  const playable = normalizeVideoBlobForPlayback(file);
  const url = URL.createObjectURL(playable);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.setAttribute('playsinline', '');
  video.setAttribute('webkit-playsinline', '');
  video.preload = 'auto';
  let frameCanvas: HTMLCanvasElement | null = null;

  try {
    await new Promise<void>((resolve, reject) => {
      let settled = false;
      const done = (fn: () => void) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timeoutId);
        video.onloadedmetadata = null;
        video.onloadeddata = null;
        video.onerror = null;
        fn();
      };
      const timeoutId = window.setTimeout(() => {
        done(() => reject(new Error('Timed out loading video for frame extraction.')));
      }, 15_000);
      video.onloadedmetadata = () => done(resolve);
      video.onloadeddata = () => done(resolve);
      video.onerror = () => done(() => reject(new Error('Browser could not read this video file.')));
      video.src = url;
      video.load();
    });

    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 360;
    const scale = maxEdge > 0 ? Math.min(1, maxEdge / Math.max(width, height)) : 1;
    const canvas = document.createElement('canvas');
    frameCanvas = canvas;
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context is unavailable.');

    const grabBlob = async (): Promise<Blob | null> => {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      return await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), 'image/jpeg', jpegQuality)
      );
    };

    let count = options.startIndexOffset ?? 0;
    const startT = Math.max(0, options.startTimeSeconds ?? 0);

    // Mode 1: Every decoded frame via requestVideoFrameCallback (plays muted from startT to end)
    if (options.mode === 'every' && typeof video.requestVideoFrameCallback === 'function') {
      const expected = options.expectedTotal ?? Math.max(1, Math.round(duration * 30));
      let cancelled = false;

      await new Promise<void>((resolve, reject) => {
        let finished = false;
        let lastMediaTime = -1;
        const finish = () => {
          if (finished) return;
          finished = true;
          video.pause();
          resolve();
        };

        const onEnded = () => finish();
        const onError = () => {
          if (finished) return;
          finished = true;
          reject(new Error('Video playback failed during frame extraction.'));
        };
        video.addEventListener('ended', onEnded, { once: true });
        video.addEventListener('error', onError, { once: true });

        const step = async (_now: number, meta: VideoFrameCallbackMetadata) => {
          if (finished) return;
          if (options.shouldCancel?.()) {
            cancelled = true;
            finish();
            return;
          }
          if (options.waitIfPaused) {
            video.pause();
            await options.waitIfPaused();
            if (options.shouldCancel?.()) {
              cancelled = true;
              finish();
              return;
            }
          }
          if (meta.mediaTime !== lastMediaTime && meta.mediaTime + 0.001 >= startT) {
            lastMediaTime = meta.mediaTime;
            video.pause();
            const blob = await grabBlob();
            if (blob) {
              count += 1;
              await options.onFrame(
                {
                  index: count,
                  timestampSeconds: Number(meta.mediaTime.toFixed(2)),
                  name: `frame_${String(count).padStart(6, '0')}.jpg`,
                  sizeBytes: blob.size,
                  blob,
                },
                count,
                Math.max(count, expected)
              );
            }
            if (options.shouldCancel?.()) {
              cancelled = true;
              finish();
              return;
            }
            if (video.ended || meta.mediaTime >= duration - 0.02) {
              finish();
              return;
            }
            video.play().catch(() => finish());
          }
          video.requestVideoFrameCallback(step);
        };

        video.currentTime = Math.min(startT, Math.max(0, duration - 0.01));
        video.requestVideoFrameCallback(step);
        video.play().catch(() => finish());
      });

      return { extractedCount: count, durationSeconds: duration, cancelled };
    }

    // Mode 2: Seek-based extraction (exact integer step indices avoid cumulative floating-point drift)
    const effectiveFps = options.mode === 'every' ? 15 : Math.max(0.05, Math.min(30, options.fps));
    const maxT = Math.max(0, duration - 0.01);
    const span = Math.max(0, maxT - startT);
    const frameCount = Math.max(1, Math.floor(span * effectiveFps + 1e-6) + 1);
    const timestamps: number[] = [];
    for (let i = 0; i < frameCount; i++) {
      const t = startT + i / effectiveFps;
      if (t <= maxT + 1e-6) {
        timestamps.push(Math.min(maxT, t));
      }
    }
    if (timestamps.length === 0) timestamps.push(startT);

    const totalExpected = (options.startIndexOffset ?? 0) + timestamps.length;
    let cancelled = false;
    let skippedSeeks = 0;
    let firstSeekError: Error | null = null;
    for (let i = 0; i < timestamps.length; i++) {
      if (options.shouldCancel?.()) {
        cancelled = true;
        break;
      }
      if (options.waitIfPaused) await options.waitIfPaused();
      if (options.shouldCancel?.()) {
        cancelled = true;
        break;
      }
      const t = timestamps[i];
      const targetT = Math.min(t, Math.max(0, duration - 0.001));
      try {
        await new Promise<void>((resolve, reject) => {
          // Some browsers never fire 'seeked' when assigning the same currentTime (e.g. t = 0 on frame 1).
          if (Math.abs(video.currentTime - targetT) < 0.004 && video.readyState >= 2) {
            resolve();
            return;
          }
          let settled = false;
          const finishSeek = (fn: () => void) => {
            if (settled) return;
            settled = true;
            window.clearTimeout(seekTimer);
            video.removeEventListener('seeked', onSeeked);
            video.removeEventListener('loadeddata', onReady);
            video.removeEventListener('canplay', onReady);
            video.removeEventListener('error', onError);
            fn();
          };
          const seekTimer = window.setTimeout(() => {
            if (video.readyState >= 2) {
              finishSeek(resolve);
              return;
            }
            finishSeek(() => reject(new Error(`Timed out seeking to ${t.toFixed(2)}s on this device.`)));
          }, 8_000);
          let sought = false;
          const onSeeked = () => {
            sought = true;
            if (video.readyState >= 2) {
              finishSeek(resolve);
            }
          };
          const onReady = () => {
            if (sought || Math.abs(video.currentTime - targetT) < 0.02) {
              finishSeek(resolve);
            }
          };
          const onError = () => finishSeek(() => reject(new Error(`Failed to read frame at ${t.toFixed(2)}s.`)));
          video.addEventListener('seeked', onSeeked);
          video.addEventListener('loadeddata', onReady);
          video.addEventListener('canplay', onReady);
          video.addEventListener('error', onError);
          try {
            video.currentTime = targetT;
          } catch (seekErr) {
            finishSeek(() => reject(seekErr instanceof Error ? seekErr : new Error('Seek failed.')));
          }
        });
      } catch (frameErr) {
        skippedSeeks += 1;
        if (!firstSeekError) {
          firstSeekError = frameErr instanceof Error ? frameErr : new Error('Failed to seek frame.');
        }
        // Only abort if the entire video fails to yield any readable frames.
        continue;
      }

      const blob = await grabBlob();
      if (blob) {
        count += 1;
        await options.onFrame(
          {
            index: count,
            timestampSeconds: Number(t.toFixed(2)),
            name: `frame_${String(count).padStart(6, '0')}.jpg`,
            sizeBytes: blob.size,
            blob,
          },
          count,
          totalExpected
        );
      }
    }

    if (!cancelled && count === (options.startIndexOffset ?? 0) && skippedSeeks > 0 && firstSeekError) {
      throw firstSeekError;
    }

    return { extractedCount: count, durationSeconds: duration, cancelled };
  } finally {
    if (frameCanvas) {
      frameCanvas.width = 0;
      frameCanvas.height = 0;
      frameCanvas = null;
    }
    video.src = '';
    URL.revokeObjectURL(url);
  }
}

// ---------------------------------------------------------------------------
// Zero-dependency browser Contact Sheet PDF generator (embeds real JPEGs)
// ---------------------------------------------------------------------------
function loadImageElementFromBlob(blob: Blob, label = 'image'): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not decode image: ${label}`));
    };
    img.src = url;
  });
}

async function renderBlobToJpegBytes(
  blob: Blob,
  label: string,
  maxDim = 480
): Promise<{ bytes: Uint8Array; width: number; height: number }> {
  const img = await loadImageElementFromBlob(blob, label);
  const scale = Math.min(1, maxDim / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
  const w = Math.max(1, Math.round((img.naturalWidth || 1) * scale));
  const h = Math.max(1, Math.round((img.naturalHeight || 1) * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable.');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);
  const outBlob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.86));
  if (!outBlob) throw new Error(`Could not encode JPEG for ${label}`);
  return { bytes: new Uint8Array(await outBlob.arrayBuffer()), width: w, height: h };
}

function pdfEscape(text: string): string {
  return text.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');
}

export async function generateBrowserContactSheetPdf(
  items: Array<{ name: string; blob: Blob }>,
  title = 'FaceNest Contact Sheet',
  cols = 4,
  rows = 5
): Promise<{ blob: Blob; pages: number; imageCount: number }> {
  if (items.length === 0) throw new Error('Choose at least one photo first.');
  const encoded: Array<{ name: string; bytes: Uint8Array; width: number; height: number }> = [];
  for (const it of items) {
    try {
      const jpg = await renderBlobToJpegBytes(it.blob, it.name, 480);
      encoded.push({ name: it.name, ...jpg });
    } catch {
      // skip undecodable files gracefully
    }
  }
  if (encoded.length === 0) throw new Error('None of the selected images could be decoded.');

  const pageW = 595.28;
  const pageH = 841.89;
  const margin = 32;
  const headerH = 38;
  const gap = 10;
  const perPage = cols * rows;
  const cellW = (pageW - margin * 2 - gap * (cols - 1)) / cols;
  const cellH = (pageH - margin * 2 - headerH - gap * (rows - 1)) / rows;
  const totalPages = Math.ceil(encoded.length / perPage);

  const enc = new TextEncoder();
  const chunks: Uint8Array[] = [];
  const offsets: number[] = [0];
  let cursor = 0;

  const pushBytes = (b: Uint8Array) => {
    chunks.push(b);
    cursor += b.length;
  };
  const pushStr = (s: string) => pushBytes(enc.encode(s));

  pushStr('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n');

  const pageObjIds: number[] = [];
  const rawObjects: Array<{ id: number; write: () => void }> = [];
  let nextId = 4;

  for (let p = 0; p < totalPages; p++) {
    const slice = encoded.slice(p * perPage, (p + 1) * perPage);
    const imgsMeta: Array<{ objId: number; name: string; width: number; height: number }> = [];
    for (const item of slice) {
      const id = nextId++;
      imgsMeta.push({ objId: id, name: item.name, width: item.width, height: item.height });
      rawObjects.push({
        id,
        write: () => {
          pushStr(
            `${id} 0 obj\n<< /Type /XObject /Subtype /Image /Width ${item.width} /Height ${item.height} ` +
              `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${item.bytes.length} >>\nstream\n`
          );
          pushBytes(item.bytes);
          pushStr('\nendstream\nendobj\n');
        },
      });
    }

    const contentLines: string[] = [
      'BT /F1 14 Tf 32 802 Td ' + `(${pdfEscape(title)} — Page ${p + 1}/${totalPages}) Tj ET`,
    ];
    const xObjRefs: string[] = [];
    imgsMeta.forEach((im, idx) => {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = margin + c * (cellW + gap);
      const boxTop = pageH - margin - headerH - r * (cellH + gap);
      const imgAreaH = cellH - 14;
      const fitScale = Math.min(cellW / im.width, imgAreaH / im.height);
      const drawW = im.width * fitScale;
      const drawH = im.height * fitScale;
      const drawX = x + (cellW - drawW) / 2;
      const drawY = boxTop - imgAreaH + (imgAreaH - drawH) / 2;
      const refName = `/Im${idx + 1}`;
      xObjRefs.push(`${refName} ${im.objId} 0 R`);
      contentLines.push(
        `q ${drawW.toFixed(2)} 0 0 ${drawH.toFixed(2)} ${drawX.toFixed(2)} ${drawY.toFixed(2)} cm ${refName} Do Q`
      );
      const shortLabel = im.name.length > 18 ? im.name.slice(0, 17) + '...' : im.name;
      contentLines.push(
        `BT /F1 7 Tf ${x.toFixed(2)} ${(boxTop - cellH + 3).toFixed(2)} Td (${pdfEscape(shortLabel)}) Tj ET`
      );
    });

    const contentBytes = enc.encode(contentLines.join('\n'));
    const contentId = nextId++;
    rawObjects.push({
      id: contentId,
      write: () => {
        pushStr(`${contentId} 0 obj\n<< /Length ${contentBytes.length} >>\nstream\n`);
        pushBytes(contentBytes);
        pushStr('\nendstream\nendobj\n');
      },
    });

    const pageId = nextId++;
    pageObjIds.push(pageId);
    rawObjects.push({
      id: pageId,
      write: () => {
        pushStr(
          `${pageId} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pageW} ${pageH}] ` +
            `/Resources << /Font << /F1 3 0 R >> /XObject << ${xObjRefs.join(' ')} >> >> ` +
            `/Contents ${contentId} 0 R >>\nendobj\n`
        );
      },
    });
  }

  const fixedObjects: Array<{ id: number; write: () => void }> = [
    { id: 1, write: () => pushStr('1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n') },
    {
      id: 2,
      write: () =>
        pushStr(
          `2 0 obj\n<< /Type /Pages /Count ${pageObjIds.length} /Kids [${pageObjIds.map((id) => `${id} 0 R`).join(' ')}] >>\nendobj\n`
        ),
    },
    {
      id: 3,
      write: () => pushStr('3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n'),
    },
    ...rawObjects,
  ];

  for (const obj of fixedObjects) {
    offsets[obj.id] = cursor;
    obj.write();
  }

  const xrefPos = cursor;
  pushStr(`xref\n0 ${fixedObjects.length + 1}\n0000000000 65535 f \n`);
  for (let id = 1; id <= fixedObjects.length; id++) {
    pushStr(`${String(offsets[id] ?? 0).padStart(10, '0')} 00000 n \n`);
  }
  pushStr(`trailer\n<< /Size ${fixedObjects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`);

  return {
    blob: new Blob(chunks.map((c) => new Uint8Array(c)), { type: 'application/pdf' }),
    pages: totalPages,
    imageCount: encoded.length,
  };
}

// ---------------------------------------------------------------------------
// Browser-side slideshow WebM recorder (<canvas> + MediaRecorder)
// ---------------------------------------------------------------------------
export async function renderBrowserSlideshowWebM(
  blobs: Blob[],
  options: {
    secondsPerImage: number;
    fadeSeconds?: number;
    resolution: string;
    musicFile?: File | null;
    musicVolume?: number; // 0..1
    musicStartSec?: number;
    musicEndSec?: number | null;
    onProgress?: (pct: number, done?: number, total?: number, etaSeconds?: number | null) => void;
    waitIfPaused?: () => Promise<void>;
    shouldCancel?: () => boolean;
  }
): Promise<{ blob: Blob; durationSeconds: number; mimeType: string; cancelled?: boolean }> {
  if (blobs.length === 0) throw new Error('Select at least one photo first.');
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('This browser cannot export videos directly.');
  }

  const dims: Record<string, [number, number]> = {
    '720p': [1280, 720],
    '1080p': [1920, 1080],
    '1440p': [1280, 720],
    '4k': [1920, 1080],
    vertical: [720, 1280],
  };
  const [w, h] = dims[options.resolution] ?? [1280, 720];
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Drawing surface unavailable.');

  const imgs = await Promise.all(blobs.map((b, i) => loadImageElementFromBlob(b, `slide_${i + 1}`)));
  const stream = canvas.captureStream(24);
  const hasAudioWanted = Boolean(options.musicFile && (options.musicVolume ?? 0.8) > 0);
  const mimeCandidates = hasAudioWanted
    ? [
        'video/mp4;codecs=avc1.42E01E,mp4a.40.2',
        'video/mp4',
        'video/webm;codecs=vp9,opus',
        'video/webm;codecs=vp8,opus',
        'video/webm',
      ]
    : [
        'video/mp4;codecs=avc1.42E01E',
        'video/mp4',
        'video/webm;codecs=vp9',
        'video/webm;codecs=vp8',
        'video/webm',
      ];
  const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? 'video/webm';

  let audioCtx: AudioContext | null = null;
  let bufferSource: AudioBufferSourceNode | null = null;
  let gainNode: GainNode | null = null;
  const musicStart = Math.max(0, options.musicStartSec ?? 0);
  const musicEnd = options.musicEndSec ?? null;
  const musicVol = Math.max(0, Math.min(1, options.musicVolume ?? 0.8));

  if (options.musicFile && musicVol > 0) {
    try {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (AudioCtor) {
        audioCtx = new AudioCtor();
        // Mobile browsers start AudioContext suspended until resumed inside user gesture chain
        await audioCtx.resume().catch(() => {});
        const rawBytes = await options.musicFile.arrayBuffer();
        const audioBuffer = await audioCtx.decodeAudioData(rawBytes.slice(0));
        const dest = audioCtx.createMediaStreamDestination();
        gainNode = audioCtx.createGain();
        gainNode.gain.value = musicVol;
        gainNode.connect(dest);

        bufferSource = audioCtx.createBufferSource();
        bufferSource.buffer = audioBuffer;
        const clampedStart = Math.min(musicStart, Math.max(0, audioBuffer.duration - 0.1));
        const clampedEnd =
          musicEnd !== null && musicEnd > clampedStart
            ? Math.min(musicEnd, audioBuffer.duration)
            : audioBuffer.duration;
        bufferSource.loop = true;
        bufferSource.loopStart = clampedStart;
        bufferSource.loopEnd = Math.max(clampedStart + 0.1, clampedEnd);
        bufferSource.connect(gainNode);
        for (const track of dest.stream.getAudioTracks()) stream.addTrack(track);
        bufferSource.start(0, clampedStart);
      }
    } catch {
      // Proceed without audio only if decoding truly fails
    }
  }

  const recorder = new MediaRecorder(stream, { mimeType });
  const parts: BlobPart[] = [];
  recorder.ondataavailable = (ev) => {
    if (ev.data.size > 0) parts.push(ev.data);
  };

  const perMs = Math.max(400, Math.round(options.secondsPerImage * 1000));
  const fadeMs = Math.min(Math.round((options.fadeSeconds ?? 0) * 1000), Math.floor(perMs * 0.4));
  const totalMs = imgs.length * perMs;
  const exportStartMs = performance.now();

  const done = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => resolve(new Blob(parts, { type: mimeType }));
    recorder.onerror = () => reject(new Error('Could not finish exporting video.'));
  });

  const drawSlide = (img: HTMLImageElement, alpha = 1) => {
    ctx.save();
    ctx.globalAlpha = alpha;
    const scale = Math.min(w / (img.naturalWidth || 1), h / (img.naturalHeight || 1));
    const dw = (img.naturalWidth || 1) * scale;
    const dh = (img.naturalHeight || 1) * scale;
    ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
    ctx.restore();
  };

  let cancelled = false;
  recorder.start(200);
  try {
    for (let i = 0; i < imgs.length; i++) {
      if (options.shouldCancel?.()) {
        cancelled = true;
        break;
      }
      if (options.waitIfPaused) {
        if (audioCtx && audioCtx.state === 'running') {
          await audioCtx.suspend().catch(() => {});
        }
        if (recorder.state === 'recording') recorder.pause();
        await options.waitIfPaused();
        if (options.shouldCancel?.()) {
          cancelled = true;
          break;
        }
        if (recorder.state === 'paused') recorder.resume();
        if (audioCtx && audioCtx.state === 'suspended') {
          await audioCtx.resume().catch(() => {});
        }
      }

      const img = imgs[i];
      const prevImg = i > 0 ? imgs[i - 1] : null;
      const elapsedSec = (performance.now() - exportStartMs) / 1000;
      const rate = elapsedSec > 0.05 && i > 0 ? i / elapsedSec : 0;
      const eta = rate > 0 ? Math.max(0, (imgs.length - i) / rate) : (totalMs - i * perMs) / 1000;

      if (prevImg && fadeMs > 80) {
        const steps = 6;
        const stepMs = Math.max(16, Math.floor(fadeMs / steps));
        for (let s = 1; s <= steps; s++) {
          ctx.fillStyle = '#0A0A0B';
          ctx.fillRect(0, 0, w, h);
          drawSlide(prevImg, 1 - s / steps);
          drawSlide(img, s / steps);
          await new Promise((r) => window.setTimeout(r, stepMs));
        }
        ctx.fillStyle = '#0A0A0B';
        ctx.fillRect(0, 0, w, h);
        drawSlide(img, 1);
        options.onProgress?.(Math.round(((i + 1) / imgs.length) * 100), i + 1, imgs.length, eta);
        await new Promise((r) => window.setTimeout(r, Math.max(80, perMs - fadeMs)));
      } else {
        ctx.fillStyle = '#0A0A0B';
        ctx.fillRect(0, 0, w, h);
        drawSlide(img, 1);
        options.onProgress?.(Math.round(((i + 1) / imgs.length) * 100), i + 1, imgs.length, eta);
        await new Promise((r) => window.setTimeout(r, perMs));
      }
    }
  } finally {
    if (recorder.state !== 'inactive') recorder.stop();
    try {
      bufferSource?.stop();
      bufferSource?.disconnect();
      gainNode?.disconnect();
    } catch {
      // ignore already stopped
    }
    if (audioCtx) {
      await audioCtx.close().catch(() => {});
    }
  }

  const blob = await done;
  return { blob, durationSeconds: Number((totalMs / 1000).toFixed(1)), mimeType, cancelled };
}
