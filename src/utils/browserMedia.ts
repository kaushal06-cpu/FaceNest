/**
 * Pure-browser media helpers for FaceNest.
 * Enables picking, previewing, SHA-256 duplicate finding, video frame extraction,
 * contact-sheet PDF generation, slideshow WebM recording, and ZIP downloads
 * even when the local Python backend is offline.
 */

const IMAGE_EXT = /\.(jpe?g|png|webp|bmp|gif|heic|heif)$/i;
const VIDEO_EXT = /\.(mp4|mov|avi|mkv|webm|m4v|3gp)$/i;
const AUDIO_EXT = /\.(mp3|wav|m4a|aac|flac|ogg)$/i;

export function isImageFile(file: File): boolean {
  return file.type.startsWith('image/') || IMAGE_EXT.test(file.name);
}

export function isVideoFile(file: File): boolean {
  return file.type.startsWith('video/') || VIDEO_EXT.test(file.name);
}

export function isAudioFile(file: File): boolean {
  return file.type.startsWith('audio/') || AUDIO_EXT.test(file.name);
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
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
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
    lv.setUint32(0, 0x04034b50, true); // Local file header signature
    lv.setUint16(4, 20, true); // Version needed
    lv.setUint16(6, 0, true); // Flags
    lv.setUint16(8, 0, true); // Compression = STORE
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
    cv.setUint32(0, 0x02014b50, true); // Central dir signature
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

// ---------------------------------------------------------------------------
// Browser-side SHA-256 duplicate finder (no Python required)
// ---------------------------------------------------------------------------
export interface BrowserDuplicateGroup {
  sha256: string;
  count: number;
  wastedBytes: number;
  files: File[];
}

export async function findBrowserDuplicates(files: File[]): Promise<BrowserDuplicateGroup[]> {
  const buckets = new Map<string, File[]>();
  for (const file of files) {
    const buf = await file.arrayBuffer();
    const digest = await crypto.subtle.digest('SHA-256', buf);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    const list = buckets.get(hex) ?? [];
    list.push(file);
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
// Browser-side video frame extractor (HTML5 <video> + <canvas>)
// ---------------------------------------------------------------------------
export interface BrowserExtractedFrame {
  index: number;
  timestampSeconds: number;
  name: string;
  blob: Blob;
  url: string;
}

export async function probeBrowserVideo(file: File): Promise<{
  width: number;
  height: number;
  durationSeconds: number;
}> {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.preload = 'metadata';
  video.muted = true;
  video.playsInline = true;
  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error('Browser could not decode this video format.'));
      video.src = url;
    });
    return {
      width: video.videoWidth || 0,
      height: video.videoHeight || 0,
      durationSeconds: Number.isFinite(video.duration) ? video.duration : 0,
    };
  } finally {
    video.src = '';
    URL.revokeObjectURL(url);
  }
}

export async function extractBrowserVideoFrames(
  file: File,
  options: {
    fps: number;
    maxFrames?: number;
    jpegQuality?: number;
    onProgress?: (done: number, total: number) => void;
    shouldCancel?: () => boolean;
  }
): Promise<BrowserExtractedFrame[]> {
  const fps = Math.max(0.1, Math.min(30, options.fps));
  const jpegQuality = Math.max(0.4, Math.min(0.95, options.jpegQuality ?? 0.85));
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';

  try {
    await new Promise<void>((resolve, reject) => {
      video.onloadedmetadata = () => resolve();
      video.onerror = () => reject(new Error('Browser could not read this video file.'));
      video.src = url;
    });

    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 360;
    const scale = Math.min(1, 960 / Math.max(width, height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context is unavailable.');

    const step = 1 / fps;
    const maxCap = options.maxFrames && options.maxFrames > 0 ? options.maxFrames : Math.max(1, Math.floor(duration * fps) + 1);
    const timestamps: number[] = [];
    for (let t = 0; t <= Math.max(0, duration - 0.01) && timestamps.length < maxCap; t += step) {
      timestamps.push(t);
    }
    if (timestamps.length === 0) timestamps.push(0);

    const frames: BrowserExtractedFrame[] = [];
    for (let i = 0; i < timestamps.length; i++) {
      if (options.shouldCancel?.()) break;
      const t = timestamps[i];
      await new Promise<void>((resolve, reject) => {
        const onSeeked = () => {
          video.removeEventListener('seeked', onSeeked);
          video.removeEventListener('error', onError);
          resolve();
        };
        const onError = () => {
          video.removeEventListener('seeked', onSeeked);
          video.removeEventListener('error', onError);
          reject(new Error(`Failed to seek video at ${t.toFixed(2)}s.`));
        };
        video.addEventListener('seeked', onSeeked);
        video.addEventListener('error', onError);
        video.currentTime = Math.min(t, Math.max(0, duration - 0.001));
      });

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((b) => resolve(b), 'image/jpeg', jpegQuality)
      );
      if (blob) {
        const name = `frame_${String(i + 1).padStart(5, '0')}.jpg`;
        frames.push({
          index: i + 1,
          timestampSeconds: Number(t.toFixed(2)),
          name,
          blob,
          url: URL.createObjectURL(blob),
        });
      }
      options.onProgress?.(i + 1, timestamps.length);
    }
    return frames;
  } finally {
    video.src = '';
    URL.revokeObjectURL(url);
  }
}

// ---------------------------------------------------------------------------
// Zero-dependency browser Contact Sheet PDF generator (embeds real JPEGs)
// ---------------------------------------------------------------------------
function loadImageElement(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not decode image: ${file.name}`));
    };
    img.src = url;
  });
}

async function renderFileToJpegBytes(file: File, maxDim = 480): Promise<{ bytes: Uint8Array; width: number; height: number }> {
  const img = await loadImageElement(file);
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
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.86));
  if (!blob) throw new Error(`Could not encode JPEG for ${file.name}`);
  return { bytes: new Uint8Array(await blob.arrayBuffer()), width: w, height: h };
}

function pdfEscape(text: string): string {
  return text.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');
}

export async function generateBrowserContactSheetPdf(
  files: File[],
  title = 'FaceNest Contact Sheet',
  cols = 4,
  rows = 5
): Promise<{ blob: Blob; pages: number; imageCount: number }> {
  if (files.length === 0) throw new Error('Choose at least one photo first.');
  const encoded: Array<{ name: string; bytes: Uint8Array; width: number; height: number }> = [];
  for (const f of files) {
    try {
      const jpg = await renderFileToJpegBytes(f, 480);
      encoded.push({ name: f.name, ...jpg });
    } catch {
      // skip undecodable files gracefully
    }
  }
  if (encoded.length === 0) throw new Error('None of the selected images could be decoded.');

  const pageW = 595.28; // A4 width pt
  const pageH = 841.89; // A4 height pt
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

  const objects: Array<() => void> = [];
  const addObj = (writer: () => void): number => {
    objects.push(writer);
    return objects.length;
  };

  // Reserve obj 1 (Catalog), obj 2 (Pages), obj 3 (Helvetica font)
  const catalogId = addObj(() => {
    pushStr(`1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n`);
  });
  const fontId = addObj(() => {
    pushStr(`3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n`);
  });
  // Keep Pages at obj 2 by swapping cleanly: rebuild explicitly with fixed IDs
  void catalogId;
  void fontId;

  const pageObjIds: number[] = [];
  const imgEntriesPerPage: Array<Array<{ objId: number; name: string; width: number; height: number }>> = [];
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
    imgEntriesPerPage.push(imgsMeta);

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
      const shortLabel = im.name.length > 18 ? im.name.slice(0, 17) + '…' : im.name;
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
  files: File[],
  options: {
    secondsPerImage: number;
    resolution: string;
    musicFile?: File | null;
    onProgress?: (pct: number) => void;
  }
): Promise<{ blob: Blob; durationSeconds: number; mimeType: string }> {
  if (files.length === 0) throw new Error('Select at least one photo first.');
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('This browser does not support MediaRecorder video export. Start the local backend for FFmpeg MP4 export.');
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
  if (!ctx) throw new Error('Canvas 2D context unavailable.');

  const imgs = await Promise.all(files.map((f) => loadImageElement(f)));
  const stream = canvas.captureStream(24);
  const mimeCandidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? 'video/webm';

  let audioCtx: AudioContext | null = null;
  let audioEl: HTMLAudioElement | null = null;
  if (options.musicFile) {
    try {
      audioCtx = new AudioContext();
      audioEl = new Audio(URL.createObjectURL(options.musicFile));
      const src = audioCtx.createMediaElementSource(audioEl);
      const dest = audioCtx.createMediaStreamDestination();
      src.connect(dest);
      for (const track of dest.stream.getAudioTracks()) stream.addTrack(track);
      await audioEl.play().catch(() => {});
    } catch {
      // Proceed silently without audio if blocked by browser autoplay policy
    }
  }

  const recorder = new MediaRecorder(stream, { mimeType });
  const parts: BlobPart[] = [];
  recorder.ondataavailable = (ev) => {
    if (ev.data.size > 0) parts.push(ev.data);
  };

  const perMs = Math.max(400, Math.round(options.secondsPerImage * 1000));
  const totalMs = imgs.length * perMs;

  const done = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => resolve(new Blob(parts, { type: mimeType }));
    recorder.onerror = () => reject(new Error('Browser video recorder failed.'));
  });

  recorder.start(200);
  try {
    for (let i = 0; i < imgs.length; i++) {
      const img = imgs[i];
      ctx.fillStyle = '#0A0A0B';
      ctx.fillRect(0, 0, w, h);
      const scale = Math.min(w / (img.naturalWidth || 1), h / (img.naturalHeight || 1));
      const dw = (img.naturalWidth || 1) * scale;
      const dh = (img.naturalHeight || 1) * scale;
      ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
      options.onProgress?.(Math.round(((i + 1) / imgs.length) * 100));
      await new Promise((r) => window.setTimeout(r, perMs));
    }
  } finally {
    recorder.stop();
    if (audioEl) {
      audioEl.pause();
      URL.revokeObjectURL(audioEl.src);
    }
    if (audioCtx) {
      await audioCtx.close().catch(() => {});
    }
  }

  const blob = await done;
  return { blob, durationSeconds: Number((totalMs / 1000).toFixed(1)), mimeType };
}
