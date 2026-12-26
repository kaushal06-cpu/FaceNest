/**
 * Lazy-loaded, self-hosted single-thread ffmpeg.wasm fallback video decoder.
 * - Never loaded until WebCodecs/HTML5 video cannot decode a file.
 * - Mounts the user's File via WORKERFS so 4 GB+ / 90-minute videos are never
 *   copied into browser RAM or WASM heap.
 * - Extracts frames in short time segments, deleting temporary JPEG files from
 *   virtual storage immediately after each frame is saved.
 */
import type { FFmpeg } from '@ffmpeg/ffmpeg';
import { publicAssetUrl } from './assetUrl';
import type { BrowserExtractedFrame } from './browserMedia';

export interface FfmpegVideoMeta {
  width: number;
  height: number;
  durationSeconds: number;
  fps: number;
  exactFrameCount?: number;
  codec?: string;
}

export class FileUnreadableError extends Error {
  readonly code = 'FILE_UNREADABLE';
  constructor(message: string) {
    super(message);
    this.name = 'FileUnreadableError';
  }
}

export function plainUnreadableFileMessage(fileName: string): string {
  return `Your browser could not read "${fileName}". The file may be stored only in the cloud (not downloaded to this device), incomplete, or damaged.`;
}

/**
 * Checks that the selected File is actually readable bytes on disk (catches
 * 0-byte stubs, cloud-only placeholders, or revoked permissions early).
 */
export async function verifyFileIsReadable(file: File): Promise<void> {
  if (!file || file.size <= 0) {
    throw new FileUnreadableError(plainUnreadableFileMessage(file?.name || 'this file'));
  }
  try {
    const sample = await file.slice(0, Math.min(64, file.size)).arrayBuffer();
    if (sample.byteLength === 0) {
      throw new FileUnreadableError(plainUnreadableFileMessage(file.name));
    }
  } catch (err) {
    if (err instanceof FileUnreadableError) throw err;
    throw new FileUnreadableError(plainUnreadableFileMessage(file.name));
  }
}

let cachedFfmpeg: FFmpeg | null = null;
let loadPromise: Promise<FFmpeg> | null = null;
let recentLogs: string[] = [];
let seqCounter = 0;

function clearRecentLogs(): void {
  recentLogs = [];
}

function getLastErrorDetail(): string | null {
  const meaningful = recentLogs.map((l) => l.trim()).filter((l) => l.length > 0 && !/^aborted$/i.test(l));
  if (meaningful.length === 0) return null;
  return meaningful.slice(-2).join(' | ');
}

function nextTag(prefix: string): string {
  seqCounter += 1;
  return `${prefix}_${Date.now().toString(36)}_${seqCounter}`;
}

export function disposeFfmpegWasm(): void {
  const inst = cachedFfmpeg;
  cachedFfmpeg = null;
  loadPromise = null;
  if (inst) {
    try {
      inst.terminate();
    } catch {
      // ignore terminate errors
    }
  }
}

async function loadFfmpegIfNeeded(onStatus?: (message: string) => void): Promise<FFmpeg> {
  if (cachedFfmpeg) return cachedFfmpeg;
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    onStatus?.('Loading built-in backup video decoder (one-time download)...');
    const { FFmpeg: FFmpegClass } = await import('@ffmpeg/ffmpeg');
    const inst = new FFmpegClass();
    inst.on('log', ({ message }) => {
      if (message) {
        recentLogs.push(message);
        if (recentLogs.length > 25) recentLogs.shift();
      }
    });
    const coreURL = new URL(publicAssetUrl('ffmpeg/ffmpeg-core.js'), window.location.origin).href;
    const wasmURL = new URL(publicAssetUrl('ffmpeg/ffmpeg-core.wasm'), window.location.origin).href;
    try {
      await inst.load({ coreURL, wasmURL });
      cachedFfmpeg = inst;
      return inst;
    } catch (err) {
      try {
        inst.terminate();
      } catch {
        // ignore
      }
      loadPromise = null;
      const detail = err instanceof Error ? (err.message || err.name) : String(err);
      throw new Error(
        `Could not load the built-in video decoder from ${coreURL} / ${wasmURL}: ${detail}`
      );
    }
  })();

  return loadPromise;
}

function parseFrameRate(raw?: string): number {
  if (!raw || raw === '0/0') return 0;
  const parts = raw.split('/');
  if (parts.length === 2) {
    const num = Number(parts[0]);
    const den = Number(parts[1]);
    if (Number.isFinite(num) && Number.isFinite(den) && den > 0 && num > 0) {
      return Number((num / den).toFixed(3));
    }
  }
  const v = Number(raw);
  return Number.isFinite(v) && v > 0 ? Number(v.toFixed(3)) : 0;
}

function jpegQualityToFfmpegQ(jpegQuality: number): string {
  // Map 0.45..0.95 -> FFmpeg mjpeg -q:v 12..2 (lower is sharper)
  const clamped = Math.max(0.45, Math.min(0.95, jpegQuality));
  const q = Math.round(12 - ((clamped - 0.45) / 0.5) * 10);
  return String(Math.max(2, Math.min(15, q)));
}

function buildScaleFilter(maxEdge: number): string | null {
  if (!maxEdge || maxEdge <= 0) return null;
  // Preserve aspect ratio, never upscale, keep even dimensions
  return `scale='if(gt(iw,ih),min(iw,${maxEdge}),-2)':'if(gt(iw,ih),-2,min(ih,${maxEdge}))'`;
}

async function cleanupDirs(ffmpeg: FFmpeg, mountDir: string, outDir: string): Promise<void> {
  try {
    const entries = await ffmpeg.listDir(outDir);
    for (const entry of entries) {
      if (entry.name === '.' || entry.name === '..' || entry.isDir) continue;
      await ffmpeg.deleteFile(`${outDir}/${entry.name}`).catch(() => {});
    }
  } catch {
    // directory may not exist
  }
  await ffmpeg.deleteDir(outDir).catch(() => {});
  await ffmpeg.unmount(mountDir).catch(() => {});
  await ffmpeg.deleteDir(mountDir).catch(() => {});
}

export async function probeVideoWithFfmpegWasm(
  file: File,
  onStatus?: (message: string) => void
): Promise<FfmpegVideoMeta> {
  await verifyFileIsReadable(file);
  const ffmpeg = await loadFfmpegIfNeeded(onStatus);
  const { FFFSType } = await import('@ffmpeg/ffmpeg');

  const tag = nextTag('probe');
  const mountDir = `/in_${tag}`;
  const probeFile = `/probe_${tag}.json`;

  onStatus?.('Reading video details with backup decoder...');
  clearRecentLogs();
  await ffmpeg.createDir(mountDir);
  try {
    await ffmpeg.mount(FFFSType.WORKERFS, { files: [file] }, mountDir);
    const inputPath = `${mountDir}/${file.name}`;
    const ret = await ffmpeg.ffprobe([
      '-v',
      'error',
      '-select_streams',
      'v:0',
      '-show_entries',
      'stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration',
      '-of',
      'json',
      '-o',
      probeFile,
      inputPath,
    ]);
    if (ret !== 0) {
      const cause = getLastErrorDetail();
      throw new FileUnreadableError(
        cause
          ? `${plainUnreadableFileMessage(file.name)} Details: ${cause}`
          : plainUnreadableFileMessage(file.name)
      );
    }
    const raw = await ffmpeg.readFile(probeFile, 'utf8');
    const jsonText = typeof raw === 'string' ? raw : new TextDecoder().decode(raw);
    const parsed = JSON.parse(jsonText) as {
      streams?: Array<{
        codec_name?: string;
        width?: number;
        height?: number;
        r_frame_rate?: string;
        avg_frame_rate?: string;
        nb_frames?: string;
        duration?: string;
      }>;
      format?: { duration?: string };
    };
    const stream = parsed.streams?.[0];
    if (!stream) {
      throw new FileUnreadableError(`No video stream was found inside "${file.name}".`);
    }
    const duration = Number(stream.duration ?? parsed.format?.duration ?? 0);
    const fps = parseFrameRate(stream.avg_frame_rate) || parseFrameRate(stream.r_frame_rate) || 30;
    const nb = Number(stream.nb_frames ?? 0);
    return {
      width: Number(stream.width) || 0,
      height: Number(stream.height) || 0,
      durationSeconds: Number.isFinite(duration) && duration > 0 ? duration : 0,
      fps,
      exactFrameCount: Number.isFinite(nb) && nb > 0 ? nb : undefined,
      codec: stream.codec_name || undefined,
    };
  } catch (err) {
    if (err instanceof FileUnreadableError) throw err;
    const detail = err instanceof Error ? err.message : String(err);
    const cause = getLastErrorDetail();
    throw new FileUnreadableError(
      `${plainUnreadableFileMessage(file.name)} Details: ${cause || detail}`
    );
  } finally {
    await ffmpeg.deleteFile(probeFile).catch(() => {});
    await ffmpeg.unmount(mountDir).catch(() => {});
    await ffmpeg.deleteDir(mountDir).catch(() => {});
  }
}

export interface SegmentedFfmpegOptions {
  mode: 'fps' | 'every';
  fps: number;
  maxEdge?: number;
  jpegQuality?: number;
  durationSeconds: number;
  sourceFps?: number;
  startTimeSeconds?: number;
  startIndexOffset?: number;
  onFrame: (frame: BrowserExtractedFrame, done: number, expectedTotal: number) => Promise<void> | void;
  onStatus?: (message: string) => void;
  waitIfPaused?: () => Promise<void>;
  shouldCancel?: () => boolean;
}

/**
 * Extracts frames in short time segments using WORKERFS so even 4 GB+ and
 * 90-minute videos stay memory-safe, stream frames live, and support
 * pause, cancel, and resume after reload.
 */
export async function extractFramesWithFfmpegWasm(
  file: File,
  options: SegmentedFfmpegOptions
): Promise<{
  extractedCount: number;
  durationSeconds: number;
  cancelled: boolean;
  method: 'ffmpeg-wasm';
}> {
  await verifyFileIsReadable(file);
  const ffmpeg = await loadFfmpegIfNeeded(options.onStatus);
  const { FFFSType } = await import('@ffmpeg/ffmpeg');

  const duration = Math.max(0, options.durationSeconds);
  const safeFps = Math.max(0.05, Math.min(60, options.fps || 1));
  const srcFps = Math.max(1, options.sourceFps || 30);
  const maxEdge = options.maxEdge ?? 640;
  const qVal = jpegQualityToFfmpegQ(options.jpegQuality ?? 0.8);
  const scaleFilter = buildScaleFilter(maxEdge);

  // Short time segments keep virtual MEMFS tiny and allow live frames + pause/cancel.
  const segmentSec =
    options.mode === 'every'
      ? Math.max(2, Math.min(10, Math.round(60 / srcFps)))
      : Math.max(5, Math.min(30, Math.round(20 / safeFps)));

  const startT = Math.max(0, options.startTimeSeconds ?? 0);
  let savedCount = Math.max(0, options.startIndexOffset ?? 0);
  let cancelled = false;
  let aborted = false;

  const expectedTotal =
    options.mode === 'every'
      ? Math.max(1, Math.round(duration * srcFps))
      : Math.max(1, Math.floor(duration * safeFps) + 1);

  const tag = nextTag('ext');
  const mountDir = `/in_${tag}`;
  const outDir = `/out_${tag}`;

  await ffmpeg.createDir(mountDir);
  await ffmpeg.createDir(outDir);

  try {
    await ffmpeg.mount(FFFSType.WORKERFS, { files: [file] }, mountDir);
    const inputPath = `${mountDir}/${file.name}`;

    const totalLen = duration > 0 ? duration : Number.MAX_SAFE_INTEGER;
    let segStart = startT;
    let sawAnyFrames = savedCount > 0;
    let lastTimestamp = startT;

    while (segStart < totalLen - 0.005) {
      if (options.shouldCancel?.()) {
        cancelled = true;
        break;
      }
      if (options.waitIfPaused) await options.waitIfPaused();
      if (options.shouldCancel?.()) {
        cancelled = true;
        break;
      }

      const segLen = duration > 0 ? Math.min(segmentSec, Math.max(0.05, duration - segStart)) : segmentSec;
      const segEnd = segStart + segLen;
      options.onStatus?.(
        duration > 0
          ? `Backup decoder: reading ${segStart.toFixed(0)}s–${segEnd.toFixed(0)}s of ${duration.toFixed(0)}s`
          : `Backup decoder: reading from ${segStart.toFixed(0)}s...`
      );

      // Clear any leftover files in outDir before the segment
      try {
        const old = await ffmpeg.listDir(outDir);
        for (const entry of old) {
          if (entry.name !== '.' && entry.name !== '..' && !entry.isDir) {
            await ffmpeg.deleteFile(`${outDir}/${entry.name}`).catch(() => {});
          }
        }
      } catch {
        // ignore
      }

      const vfParts: string[] = [];
      if (options.mode === 'fps') vfParts.push(`fps=${safeFps}`);
      if (scaleFilter) vfParts.push(scaleFilter);

      const args: string[] = ['-hide_banner', '-loglevel', 'error'];
      if (segStart > 0) args.push('-ss', segStart.toFixed(3));
      args.push('-i', inputPath, '-t', segLen.toFixed(3));
      if (vfParts.length > 0) args.push('-vf', vfParts.join(','));
      if (options.mode === 'every') args.push('-fps_mode', 'passthrough');
      args.push('-an', '-sn', '-dn', '-q:v', qVal, `${outDir}/f_%05d.jpg`);

      const controller = new AbortController();
      const cancelPoll = window.setInterval(() => {
        if (options.shouldCancel?.()) controller.abort();
      }, 150);

      clearRecentLogs();
      let ret = 0;
      try {
        ret = await ffmpeg.exec(args, -1, { signal: controller.signal });
      } catch (err) {
        if (controller.signal.aborted || options.shouldCancel?.()) {
          cancelled = true;
          aborted = true;
          break;
        }
        throw err;
      } finally {
        window.clearInterval(cancelPoll);
      }

      // List and sort extracted JPEG files in this segment
      const listing = await ffmpeg.listDir(outDir);
      const frameFiles = listing
        .filter((n) => !n.isDir && n.name.endsWith('.jpg'))
        .map((n) => n.name)
        .sort();

      if (ret !== 0 && frameFiles.length === 0 && !sawAnyFrames) {
        const cause = getLastErrorDetail();
        throw new FileUnreadableError(
          cause
            ? `${plainUnreadableFileMessage(file.name)} Details: ${cause}`
            : plainUnreadableFileMessage(file.name)
        );
      }

      const stepWithinSeg =
        options.mode === 'fps'
          ? 1 / safeFps
          : frameFiles.length > 0
            ? segLen / frameFiles.length
            : 1 / srcFps;

      for (let i = 0; i < frameFiles.length; i++) {
        const fname = frameFiles[i];
        const fullPath = `${outDir}/${fname}`;
        if (options.shouldCancel?.()) {
          cancelled = true;
          await ffmpeg.deleteFile(fullPath).catch(() => {});
          continue;
        }
        if (options.waitIfPaused) await options.waitIfPaused();
        if (options.shouldCancel?.()) {
          cancelled = true;
          await ffmpeg.deleteFile(fullPath).catch(() => {});
          continue;
        }

        const data = await ffmpeg.readFile(fullPath);
        // Delete temp file from virtual MEMFS immediately so RAM stays flat.
        await ffmpeg.deleteFile(fullPath).catch(() => {});

        if (!(data instanceof Uint8Array) || data.byteLength === 0) continue;
        // Copy into a standalone ArrayBuffer for Blob storage
        const bytes = new Uint8Array(data.byteLength);
        bytes.set(data);
        const blob = new Blob([bytes], { type: 'image/jpeg' });
        const idx = ++savedCount;
        const ts =
          options.mode === 'fps'
            ? Number((segStart + (i + 0.5) * stepWithinSeg).toFixed(2))
            : Number((segStart + i * stepWithinSeg).toFixed(2));
        lastTimestamp = Math.min(duration > 0 ? duration : ts, ts);
        sawAnyFrames = true;

        await options.onFrame(
          {
            index: idx,
            timestampSeconds: lastTimestamp,
            name: `frame_${String(idx).padStart(6, '0')}.jpg`,
            sizeBytes: blob.size,
            blob,
          },
          idx,
          Math.max(idx, expectedTotal)
        );
      }

      if (cancelled) break;

      // If duration was unknown and a segment produced 0 frames, we've reached the end.
      if (duration <= 0 && frameFiles.length === 0) break;
      segStart = segEnd;
    }

    if (!cancelled && savedCount === 0) {
      throw new FileUnreadableError(plainUnreadableFileMessage(file.name));
    }

    return {
      extractedCount: savedCount,
      durationSeconds: duration > 0 ? duration : lastTimestamp,
      cancelled,
      method: 'ffmpeg-wasm',
    };
  } finally {
    if (aborted) {
      disposeFfmpegWasm();
    } else {
      await cleanupDirs(ffmpeg, mountDir, outDir);
    }
  }
}
