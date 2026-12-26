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

export function formatCodecLabel(codec: string): string {
  const c = codec.trim().toLowerCase();
  if (!c) return 'Unknown codec';
  if (c.startsWith('avc1') || c.startsWith('avc3')) return `H.264 / AVC (${codec})`;
  if (c.startsWith('hvc1') || c.startsWith('hev1')) return `H.265 / HEVC (${codec})`;
  if (c.startsWith('dvh1') || c.startsWith('dvhe')) return `Dolby Vision / HEVC (${codec})`;
  if (c.startsWith('av01')) return `AV1 (${codec})`;
  if (c.startsWith('vp09') || c === 'vp9') return `VP9 (${codec})`;
  if (c.startsWith('vp08') || c === 'vp8') return `VP8 (${codec})`;
  if (c.startsWith('mp4v')) return `MPEG-4 Part 2 (${codec})`;
  if (c.startsWith('theo')) return `Theora (${codec})`;
  return codec;
}

export function explainUnsupportedVideoFormat(
  file: File,
  rawError?: string,
  detectedCodec?: string
): string {
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  const safeName = file.name.replace(/"/g, '\\"');
  const ffmpegCmd = `ffmpeg -i "${safeName}" -c:v libx264 -pix_fmt yuv420p -c:a aac -movflags +faststart converted.mp4`;
  const hint = `Convert to standard MP4 (H.264) using HandBrake (Fast 1080p30 preset) or: ${ffmpegCmd}`;

  const codecStr = `${detectedCodec ?? ''} ${rawError ?? ''}`.toLowerCase();
  const label = detectedCodec ? formatCodecLabel(detectedCodec) : null;

  if (ext === 'avi' || ext === 'wmv' || ext === 'flv') {
    return `"${file.name}" uses an older format (.${ext})${label ? ` with codec ${label}` : ''} that web browsers cannot decode directly. ${hint}`;
  }
  if (ext === 'mkv') {
    return `"${file.name}" is an MKV container${label ? ` using ${label}` : ''}. Most phone and desktop browsers only read MP4 (H.264) or WebM. ${hint}`;
  }
  if (/dvhe|dvh1|dolby/i.test(codecStr)) {
    return `"${file.name}" uses ${label ?? 'Dolby Vision (HDR)'}, which this browser cannot decode directly. Turn off HDR/Dolby Vision when recording, or convert it to standard 8-bit MP4 (H.264). ${hint}`;
  }
  if (/hevc|hvc1|hev1|h\.265/i.test(codecStr)) {
    return `"${file.name}" uses ${label ?? 'H.265/HEVC video'}, which this browser cannot decode directly. Try Safari on Apple devices, switch your phone camera to "Most compatible" (H.264), or convert it. ${hint}`;
  }
  if (/av01|\bav1\b/i.test(codecStr)) {
    return `"${file.name}" uses ${label ?? 'AV1 video'}, which this device cannot decode yet. ${hint}`;
  }
  if (/mp4v/i.test(codecStr)) {
    return `"${file.name}" uses ${label ?? 'MPEG-4 Part 2'}, which modern browsers no longer decode. ${hint}`;
  }
  if (label) {
    return `This browser cannot decode "${file.name}" (detected codec: ${label}). ${hint}`;
  }
  return rawError
    ? `This browser could not open "${file.name}". ${rawError} ${hint}`
    : `This browser could not read "${file.name}". ${hint}`;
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
  description?: Uint8Array;
}

export interface VideoFileSignatureInfo {
  sizeBytes: number;
  container: string;
  brand?: string;
  hasMoov?: boolean;
  hasMoof?: boolean;
  codecFourCC?: string;
  headerHex?: string;
}

const KNOWN_VIDEO_FOURCCS = [
  'hvc1',
  'hev1',
  'dvh1',
  'dvhe',
  'avc1',
  'avc3',
  'av01',
  'vp09',
  'vp08',
  'mp4v',
  'apch',
  'apcn',
  'apcs',
  'apco',
  'ap4h',
  's263',
  'h263',
  'MJPG',
  'XVID',
  'DIVX',
];

function scanForCodecFourCC(bytes: Uint8Array): string | undefined {
  // Search inside every `stsd` box in `moov` (audio/metadata tracks can precede video).
  const text = new TextDecoder('latin1').decode(bytes);
  const checkSlice = (start: number, end: number): string | undefined => {
    const region = text.slice(start, end);
    for (const tag of KNOWN_VIDEO_FOURCCS) {
      let idx = region.indexOf(tag);
      while (idx >= 0) {
        const off = start + idx;
        if (off >= 4 && off + 4 <= bytes.length) {
          const size =
            ((bytes[off - 4] << 24) >>> 0) +
            (bytes[off - 3] << 16) +
            (bytes[off - 2] << 8) +
            bytes[off - 1];
          if (size >= 16 && size <= 65536) return tag;
        }
        idx = region.indexOf(tag, idx + 4);
      }
    }
    return undefined;
  };

  let stsdPos = text.indexOf('stsd');
  let foundStsd = false;
  while (stsdPos >= 0) {
    foundStsd = true;
    const hit = checkSlice(stsdPos, Math.min(text.length, stsdPos + 4096));
    if (hit) return hit;
    stsdPos = text.indexOf('stsd', stsdPos + 4);
  }
  return foundStsd ? undefined : checkSlice(0, text.length);
}

export async function inspectVideoFileSignature(file: File): Promise<VideoFileSignatureInfo> {
  if (!file.size) return { sizeBytes: 0, container: 'empty file (0 bytes)' };
  const headBuf = await file.slice(0, Math.min(file.size, 64)).arrayBuffer();
  const h = new Uint8Array(headBuf);
  const headerHex = Array.from(h.slice(0, 12))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join(' ');
  const ascii4 = (off: number) =>
    off + 4 <= h.length ? String.fromCharCode(h[off], h[off + 1], h[off + 2], h[off + 3]) : '';

  if (h[0] === 0x1a && h[1] === 0x45 && h[2] === 0xdf && h[3] === 0xa3) {
    return { sizeBytes: file.size, container: 'Matroska/WebM (EBML)', headerHex };
  }
  if (ascii4(0) === 'RIFF' && ascii4(8) === 'AVI ') {
    return { sizeBytes: file.size, container: 'AVI (RIFF)', headerHex };
  }
  if (ascii4(0) === 'OggS') {
    return { sizeBytes: file.size, container: 'Ogg', headerHex };
  }
  if (ascii4(0).startsWith('FLV')) {
    return { sizeBytes: file.size, container: 'FLV', headerHex };
  }
  const headText = new TextDecoder('latin1').decode(h).trimStart().toLowerCase();
  if (headText.startsWith('<!doctype') || headText.startsWith('<html') || headText.startsWith('{')) {
    return { sizeBytes: file.size, container: 'text/HTML (not a video file)', headerHex };
  }

  const box4 = ascii4(4);
  if (box4 === 'ftyp' || box4 === 'moov' || box4 === 'mdat' || box4 === 'wide' || box4 === 'free') {
    const brand = box4 === 'ftyp' ? ascii4(8).trim() : undefined;
    // Walk top-level boxes to find moov / moof
    let pos = 0;
    let hops = 0;
    let moovOffset = -1;
    let moovSize = 0;
    let hasMoof = false;
    while (pos + 8 <= file.size && hops < 512) {
      hops += 1;
      const bHdr = await file.slice(pos, Math.min(file.size, pos + 16)).arrayBuffer();
      if (bHdr.byteLength < 8) break;
      const dv = new DataView(bHdr);
      let bSize = dv.getUint32(0, false);
      const bType = String.fromCharCode(
        dv.getUint8(4),
        dv.getUint8(5),
        dv.getUint8(6),
        dv.getUint8(7)
      );
      if (bSize === 1) {
        if (bHdr.byteLength < 16) break;
        bSize = dv.getUint32(8, false) * 0x100000000 + dv.getUint32(12, false);
      } else if (bSize === 0) {
        bSize = file.size - pos;
      }
      if (bSize < 8) break;
      if (bType === 'moov' && moovOffset < 0) {
        moovOffset = pos;
        moovSize = bSize;
      } else if (bType === 'moof') {
        hasMoof = true;
      }
      pos += bSize;
    }

    let codecFourCC: string | undefined;
    if (moovOffset >= 0 && moovSize > 0) {
      const scanLen = Math.min(moovSize, 4 * 1024 * 1024, file.size - moovOffset);
      const moovBytes = new Uint8Array(
        await file.slice(moovOffset, moovOffset + scanLen).arrayBuffer()
      );
      codecFourCC = scanForCodecFourCC(moovBytes);
    }

    return {
      sizeBytes: file.size,
      container: hasMoof ? 'Fragmented MP4' : 'MP4/MOV (ISOBMFF)',
      brand,
      hasMoov: moovOffset >= 0,
      hasMoof,
      codecFourCC,
      headerHex,
    };
  }

  return { sizeBytes: file.size, container: 'unrecognized header', headerHex };
}

/**
 * Finds the file byte offset and size of the top-level MP4 `moov` box without reading
 * the entire `mdat` payload — handles large non-faststart phone recordings in milliseconds.
 */
async function findTopLevelMoovRange(file: File): Promise<{ offset: number; size: number } | null> {
  let pos = 0;
  let hops = 0;
  while (pos + 8 <= file.size && hops < 512) {
    hops += 1;
    const hdr = await file.slice(pos, Math.min(file.size, pos + 16)).arrayBuffer();
    if (hdr.byteLength < 8) return null;
    const dv = new DataView(hdr);
    let size = dv.getUint32(0, false);
    const type = String.fromCharCode(
      dv.getUint8(4),
      dv.getUint8(5),
      dv.getUint8(6),
      dv.getUint8(7)
    );
    if (size === 1) {
      if (hdr.byteLength < 16) return null;
      const hi = dv.getUint32(8, false);
      const lo = dv.getUint32(12, false);
      size = hi * 0x100000000 + lo;
    } else if (size === 0) {
      size = file.size - pos;
    }
    if (size < 8) return null;
    if (type === 'moov') return { offset: pos, size };
    pos += size;
  }
  return null;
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
        const description = getCodecDescription(mp4file, vt);
        done({
          width: vt.video?.width || vt.track_width || 0,
          height: vt.video?.height || vt.track_height || 0,
          durationSeconds: Number.isFinite(dur) ? dur : 0,
          exactFrameCount: nb,
          fps: Number(fps.toFixed(3)),
          codec: vt.codec || '',
          description,
        });
      };
      mp4file.onError = () => done(null);

      (async () => {
        // Fast path: jump straight to top-level `moov` box (handles large non-faststart Android MP4s)
        const moovRange = await findTopLevelMoovRange(file);
        if (moovRange && moovRange.size <= 32 * 1024 * 1024) {
          const headEnd = Math.min(file.size, 64 * 1024);
          if (moovRange.offset > headEnd) {
            const ftypBuf = await file.slice(0, headEnd).arrayBuffer();
            mp4file.appendBuffer(Object.assign(ftypBuf, { fileStart: 0 }) as Parameters<typeof mp4file.appendBuffer>[0]);
            const moovBuf = await file
              .slice(moovRange.offset, Math.min(file.size, moovRange.offset + moovRange.size))
              .arrayBuffer();
            mp4file.appendBuffer(
              Object.assign(moovBuf, { fileStart: moovRange.offset }) as Parameters<typeof mp4file.appendBuffer>[0]
            );
          } else {
            const combinedBuf = await file
              .slice(0, Math.min(file.size, moovRange.offset + moovRange.size))
              .arrayBuffer();
            mp4file.appendBuffer(
              Object.assign(combinedBuf, { fileStart: 0 }) as Parameters<typeof mp4file.appendBuffer>[0]
            );
          }
          if (!settled) mp4file.flush();
          if (settled) return;
        }

        // Fallback: read first up to 16MB (faststart MP4s), and tail up to 16MB
        const CHUNK = 2 * 1024 * 1024;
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
          const tailStart = Math.max(maxHead, file.size - 16 * 1024 * 1024);
          const tailBuf = await file.slice(tailStart, file.size).arrayBuffer();
          const ab = Object.assign(tailBuf, { fileStart: tailStart });
          mp4file.appendBuffer(ab as Parameters<typeof mp4file.appendBuffer>[0]);
        }
        if (!settled) mp4file.flush();
        if (!settled) done(null);
      })().catch(() => done(null));
    });
    return meta;
  } catch {
    return null;
  }
}

export async function isMp4WebCodecsConfigSupported(meta: AccurateMp4Meta): Promise<boolean> {
  if (!isWebCodecsSupported() || !meta.codec) return false;
  try {
    const res = await VideoDecoder.isConfigSupported({
      codec: meta.codec,
      codedWidth: meta.width || undefined,
      codedHeight: meta.height || undefined,
      ...(meta.description ? { description: meta.description } : {}),
    });
    return Boolean(res.supported);
  } catch {
    return false;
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
