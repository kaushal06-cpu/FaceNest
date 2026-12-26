/**
 * Frame-accurate video decoding helper using WebCodecs + mp4box for MP4 files,
 * plus audio-from-video extraction and plain-English unsupported format guidance.
 */
import { createFile, DataStream, Endianness, type Sample, type Track } from 'mp4box';
import type { BrowserExtractedFrame } from './browserMedia';

export function isWebCodecsSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof (window as unknown as { VideoDecoder?: unknown }).VideoDecoder === 'function' &&
    typeof (window as unknown as { EncodedVideoChunk?: unknown }).EncodedVideoChunk === 'function'
  );
}

export function isMp4File(file: File): boolean {
  return file.type === 'video/mp4' || /\.(mp4|m4v|mov)$/i.test(file.name);
}

export function isWebmFile(file: File): boolean {
  return file.type === 'video/webm' || /\.webm$/i.test(file.name);
}

export function explainUnsupportedVideoFormat(file: File, rawError?: string): string {
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  if (ext === 'avi' || ext === 'wmv' || ext === 'flv') {
    return `"${file.name}" uses an older format (.${ext}) that web browsers cannot play or read directly. Convert it to MP4 (H.264) or WebM first.`;
  }
  if (ext === 'mkv') {
    return `"${file.name}" is an MKV container. Most phone and desktop browsers only read MP4 (H.264) or WebM. Convert or remux it to MP4 first.`;
  }
  if (/hevc|hvc1|hev1|h\.265/i.test(rawError ?? '')) {
    return `"${file.name}" uses H.265/HEVC video, which this browser cannot decode directly. Try Safari on Apple devices, or convert the video to standard MP4 (H.264).`;
  }
  if (/av01|av1/i.test(rawError ?? '')) {
    return `"${file.name}" uses AV1 video, which this device does not support yet. Convert it to MP4 (H.264) or WebM (VP9).`;
  }
  return rawError
    ? `This browser could not open "${file.name}". ${rawError} For best compatibility across phones and PCs, use MP4 (H.264) or WebM (VP8/VP9).`
    : `This browser could not read "${file.name}". For best compatibility across phones and PCs, use MP4 (H.264) or WebM (VP8/VP9).`;
}

function getCodecDescription(mp4file: ReturnType<typeof createFile>, track: Track): Uint8Array | undefined {
  const trak = mp4file.getTrackById(track.id) as {
    mdia?: {
      minf?: {
        stbl?: {
          stsd?: {
            entries?: Array<{
              avcC?: { write: (s: DataStream) => void };
              hvcC?: { write: (s: DataStream) => void };
              vpcC?: { write: (s: DataStream) => void };
              av1C?: { write: (s: DataStream) => void };
            }>;
          };
        };
      };
    };
  } | null;
  const entries = trak?.mdia?.minf?.stbl?.stsd?.entries ?? [];
  for (const entry of entries) {
    const box = entry.avcC ?? entry.hvcC ?? entry.vpcC ?? entry.av1C;
    if (box) {
      const stream = new DataStream(undefined, 0, Endianness.BIG_ENDIAN);
      box.write(stream);
      return new Uint8Array(stream.buffer, 8);
    }
  }
  return undefined;
}

export interface AccurateMp4Meta {
  width: number;
  height: number;
  durationSeconds: number;
  exactFrameCount: number;
  fps: number;
  codec: string;
}

export async function probeMp4AccurateMeta(file: File): Promise<AccurateMp4Meta | null> {
  if (!isMp4File(file)) return null;
  try {
    const mp4file = createFile();
    const meta = await new Promise<AccurateMp4Meta | null>((resolve) => {
      let settled = false;
      const done = (v: AccurateMp4Meta | null) => {
        if (!settled) {
          settled = true;
          resolve(v);
        }
      };
      mp4file.onReady = (info) => {
        const vt = info.videoTracks?.[0];
        if (!vt) return done(null);
        const dur = vt.duration && vt.timescale ? vt.duration / vt.timescale : info.duration / info.timescale;
        const nb = vt.nb_samples || 0;
        const fps = dur > 0 && nb > 0 ? nb / dur : 30;
        done({
          width: vt.video?.width || vt.track_width || 0,
          height: vt.video?.height || vt.track_height || 0,
          durationSeconds: Number.isFinite(dur) ? dur : 0,
          exactFrameCount: nb,
          fps: Number(fps.toFixed(3)),
          codec: vt.codec || '',
        });
      };
      mp4file.onError = () => done(null);

      // Read first up to 16MB (faststart MP4s), and tail if needed for non-faststart moov
      const CHUNK = 2 * 1024 * 1024;
      (async () => {
        let offset = 0;
        const maxHead = Math.min(file.size, 16 * 1024 * 1024);
        while (!settled && offset < maxHead) {
          const end = Math.min(file.size, offset + CHUNK);
          const buf = await file.slice(offset, end).arrayBuffer();
          const ab = Object.assign(buf, { fileStart: offset });
          mp4file.appendBuffer(ab as Parameters<typeof mp4file.appendBuffer>[0]);
          offset = end;
        }
        if (!settled && file.size > maxHead) {
          const tailStart = Math.max(maxHead, file.size - 8 * 1024 * 1024);
          const tailBuf = await file.slice(tailStart, file.size).arrayBuffer();
          const ab = Object.assign(tailBuf, { fileStart: tailStart });
          mp4file.appendBuffer(ab as Parameters<typeof mp4file.appendBuffer>[0]);
        }
        if (!settled) done(null);
      })().catch(() => done(null));
    });
    return meta;
  } catch {
    return null;
  }
}

/**
 * Extracts frames from an MP4 file using WebCodecs VideoDecoder + mp4box.
 * In 'every' mode, decodes and saves EVERY single frame with ZERO skipped frames.
 * Streams chunks from disk via file.slice() so even 60-minute files don't blow up RAM.
 */
export async function extractMp4FramesWithWebCodecs(
  file: File,
  options: {
    mode: 'fps' | 'every';
    fps: number;
    maxEdge?: number;
    jpegQuality?: number;
    startTimeSeconds?: number;
    startIndexOffset?: number;
    onFrame: (frame: BrowserExtractedFrame, done: number, expectedTotal: number) => Promise<void> | void;
    waitIfPaused?: () => Promise<void>;
    shouldCancel?: () => boolean;
  }
): Promise<{
  extractedCount: number;
  durationSeconds: number;
  cancelled: boolean;
  exactTotalFrames: number;
  method: 'webcodecs';
}> {
  if (!isWebCodecsSupported()) {
    throw new Error('Frame-accurate decoder is not available in this browser.');
  }

  const maxEdge = options.maxEdge ?? 640;
  const jpegQuality = Math.max(0.45, Math.min(0.95, options.jpegQuality ?? 0.8));
  const targetStepSec = options.mode === 'fps' ? 1 / Math.max(0.05, Math.min(60, options.fps)) : 0;

  const mp4file = createFile();
  let track: Track | null = null;
  let durationSec = 0;
  let exactTotal = 0;
  let codecConfig: VideoDecoderConfig | null = null;
  let readyResolve: (() => void) | null = null;
  let readyReject: ((e: Error) => void) | null = null;

  const readyPromise = new Promise<void>((res, rej) => {
    readyResolve = res;
    readyReject = rej;
  });

  let canvas: HTMLCanvasElement | null = null;
  let ctx: CanvasRenderingContext2D | null = null;
  let decoder: VideoDecoder | null = null;
  const startT = Math.max(0, options.startTimeSeconds ?? 0);
  let savedCount = Math.max(0, options.startIndexOffset ?? 0);
  let nextTargetTime = startT;
  let cancelled = false;
  let decodeError: Error | null = null;
  let frameWriteChain = Promise.resolve();
  let pendingWriteCount = 0;

  const waitBackpressure = async () => {
    while (pendingWriteCount >= 8 && !cancelled && !decodeError) {
      await new Promise((r) => window.setTimeout(r, 10));
    }
  };

  mp4file.onError = (e: string) => {
    const err = new Error(`MP4 read error: ${e}`);
    decodeError = err;
    readyReject?.(err);
  };

  mp4file.onReady = async (info) => {
    try {
      const vt = info.videoTracks?.[0];
      if (!vt) {
        readyReject?.(new Error('No video track found in this MP4 file.'));
        return;
      }
      track = vt;
      durationSec = vt.duration && vt.timescale ? vt.duration / vt.timescale : info.duration / info.timescale;
      exactTotal = vt.nb_samples || Math.max(1, Math.round(durationSec * 30));

      const description = getCodecDescription(mp4file, vt);
      codecConfig = {
        codec: vt.codec,
        codedWidth: vt.video?.width || vt.track_width || undefined,
        codedHeight: vt.video?.height || vt.track_height || undefined,
        ...(description ? { description } : {}),
      };

      const support = await VideoDecoder.isConfigSupported(codecConfig);
      if (!support.supported) {
        readyReject?.(
          new Error(`Unsupported video codec (${vt.codec}) for frame-accurate decoding in this browser.`)
        );
        return;
      }

      decoder = new VideoDecoder({
        output: (videoFrame: VideoFrame) => {
          if (cancelled || decodeError) {
            videoFrame.close();
            return;
          }
          const tSec = Math.max(0, (videoFrame.timestamp ?? 0) / 1_000_000);
          if (startT > 0 && tSec + 0.0005 < startT) {
            videoFrame.close();
            return;
          }
          const shouldKeep = options.mode === 'every' || tSec + 0.0005 >= nextTargetTime;
          if (!shouldKeep) {
            videoFrame.close();
            return;
          }
          if (options.mode === 'fps') {
            while (nextTargetTime <= tSec + 0.0005) nextTargetTime += targetStepSec;
          }

          if (!canvas) {
            const w = videoFrame.displayWidth || videoFrame.codedWidth || 640;
            const h = videoFrame.displayHeight || videoFrame.codedHeight || 360;
            const scale = maxEdge > 0 ? Math.min(1, maxEdge / Math.max(w, h)) : 1;
            canvas = document.createElement('canvas');
            canvas.width = Math.max(1, Math.round(w * scale));
            canvas.height = Math.max(1, Math.round(h * scale));
            ctx = canvas.getContext('2d');
          }

          if (!ctx || !canvas) {
            videoFrame.close();
            return;
          }
          ctx.drawImage(videoFrame, 0, 0, canvas.width, canvas.height);
          videoFrame.close();

          const localCanvas = canvas;
          const idx = ++savedCount;
          pendingWriteCount += 1;
          frameWriteChain = frameWriteChain
            .then(async () => {
              if (cancelled) return;
              const blob = await new Promise<Blob | null>((resolve) =>
                localCanvas.toBlob(resolve, 'image/jpeg', jpegQuality)
              );
              if (blob && !cancelled) {
                const expTotal =
                  options.mode === 'every'
                    ? exactTotal
                    : Math.max(idx, Math.floor(durationSec / targetStepSec) + 1);
                await options.onFrame(
                  {
                    index: idx,
                    timestampSeconds: Number(tSec.toFixed(2)),
                    name: `frame_${String(idx).padStart(6, '0')}.jpg`,
                    sizeBytes: blob.size,
                    blob,
                  },
                  idx,
                  expTotal
                );
              }
            })
            .finally(() => {
              pendingWriteCount -= 1;
            });
        },
        error: (e: DOMException) => {
          decodeError = new Error(e.message || 'Video frame decoding failed.');
        },
      });

      decoder.configure(codecConfig);
      mp4file.setExtractionOptions(vt.id, null, { nbSamples: 64 });
      mp4file.start();
      readyResolve?.();
    } catch (err) {
      readyReject?.(err instanceof Error ? err : new Error('Could not start video decoder.'));
    }
  };

  let sampleQueue: Sample[] = [];
  mp4file.onSamples = (_id: number, _user: unknown, samples: Sample[]) => {
    sampleQueue.push(...samples);
  };

  // Feed file in 2MB chunks, draining decoder queue as we go
  const CHUNK_SIZE = 2 * 1024 * 1024;
  const drainSamples = async () => {
    while (sampleQueue.length > 0 && decoder && !decodeError) {
      if (options.shouldCancel?.()) {
        cancelled = true;
        return;
      }
      if (options.waitIfPaused) await options.waitIfPaused();
      if (options.shouldCancel?.()) {
        cancelled = true;
        return;
      }
      const batch = sampleQueue.splice(0, 16);
      for (const s of batch) {
        if (!s.data || !decoder || cancelled || decodeError) break;
        const chunk = new EncodedVideoChunk({
          type: s.is_sync ? 'key' : 'delta',
          timestamp: (1_000_000 * s.cts) / s.timescale,
          duration: (1_000_000 * s.duration) / s.timescale,
          data: s.data,
        });
        decoder.decode(chunk);
        while (decoder.decodeQueueSize > 16 && !cancelled && !decodeError) {
          await new Promise((r) => window.setTimeout(r, 4));
        }
        await waitBackpressure();
      }
      if (track) mp4file.releaseUsedSamples(track.id, batch[batch.length - 1].number + 1);
    }
  };

  let offset = 0;
  const append = async () => {
    const end = Math.min(file.size, offset + CHUNK_SIZE);
    const buf = await file.slice(offset, end).arrayBuffer();
    const ab = Object.assign(buf, { fileStart: offset });
    const next = mp4file.appendBuffer(ab as Parameters<typeof mp4file.appendBuffer>[0]) as unknown as number | undefined;
    return { end, next };
  };

  try {
    // Pass 1: read the index (phones often store it at the END of the file).
    while (offset < file.size && !track && !decodeError) {
      const { end, next } = await append();
      offset = typeof next === 'number' && next > offset ? next : end;
    }
    if (!track) mp4file.flush();
    await readyPromise;

    // Pass 2: rewind to the first frame and decode to the end.
    offset = mp4file.seek(0, true).offset;
    while (offset < file.size) {
      if (options.shouldCancel?.()) {
        cancelled = true;
        break;
      }
      if (options.waitIfPaused) await options.waitIfPaused();
      offset = (await append()).end;
      await drainSamples();
      if (decodeError) throw decodeError;
    }
    if (!cancelled) {
      mp4file.flush();
      await drainSamples();
      const activeDecoder = decoder as VideoDecoder | null;
      if (activeDecoder && activeDecoder.state === 'configured') {
        await activeDecoder.flush();
      }
    }
    await frameWriteChain;
    if (decodeError) throw decodeError;
    if (!cancelled && savedCount === 0) throw new Error('The fast decoder returned no frames.');
  } finally {
    try {
      const activeDecoder = decoder as VideoDecoder | null;
      if (activeDecoder && activeDecoder.state !== 'closed') activeDecoder.close();
    } catch {
      // ignore close errors
    }
  }

  return {
    extractedCount: savedCount,
    durationSeconds: durationSec,
    cancelled,
    exactTotalFrames: exactTotal,
    method: 'webcodecs',
  };
}

/**
 * Extracts audio from a user's video file into a WAV File using Web Audio API.
 */
export async function extractAudioFromVideoFile(file: File): Promise<File> {
  const arrBuf = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('This browser cannot extract audio from video files.');
  }
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrBuf);
    const numChannels = Math.min(2, decoded.numberOfChannels);
    const sr = decoded.sampleRate;
    const len = decoded.length;
    const dataSize = len * numChannels * 2;
    const wavBuf = new ArrayBuffer(44 + dataSize);
    const v = new DataView(wavBuf);

    const writeStr = (off: number, s: string) => {
      for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    v.setUint32(4, 36 + dataSize, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true);
    v.setUint16(22, numChannels, true);
    v.setUint32(24, sr, true);
    v.setUint32(28, sr * numChannels * 2, true);
    v.setUint16(32, numChannels * 2, true);
    v.setUint16(34, 16, true);
    writeStr(36, 'data');
    v.setUint32(40, dataSize, true);

    const channels = Array.from({ length: numChannels }, (_, c) => decoded.getChannelData(c));
    let pos = 44;
    for (let i = 0; i < len; i++) {
      for (let c = 0; c < numChannels; c++) {
        const s = Math.max(-1, Math.min(1, channels[c][i]));
        v.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        pos += 2;
      }
    }

    const base = file.name.replace(/\.[^.]+$/, '') || 'video_audio';
    return new File([wavBuf], `${base}_audio.wav`, { type: 'audio/wav' });
  } catch {
    throw new Error(
      `Could not extract an audio track from "${file.name}". Make sure the video contains sound in a supported format (MP4/AAC or WebM/Opus).`
    );
  } finally {
    await ctx.close().catch(() => {});
  }
}
