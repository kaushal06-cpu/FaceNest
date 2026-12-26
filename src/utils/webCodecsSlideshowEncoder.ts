/**
 * Hardware-accelerated MP4 slideshow encoder using WebCodecs VideoEncoder (+ AudioEncoder)
 * and mp4-muxer (`fastStart: 'in-memory'`) for fast, sharp, seekable H.264/AAC MP4 output.
 * Preserves aspect ratio, supports synced trimmed music, and reports exact render time.
 */
import { ArrayBufferTarget, Muxer } from 'mp4-muxer';
import { getSlideshowDimensions, type BrowserSlideshowMp4Options, type BrowserSlideshowMp4Result } from './ffmpegWasmExtractor';

export interface HardwareSlideshowMp4Result extends BrowserSlideshowMp4Result {
  encoder: 'webcodecs-mp4';
  renderSeconds: number;
  hasAudio: boolean;
}

export function isWebCodecsVideoEncoderSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof (window as unknown as { VideoEncoder?: unknown }).VideoEncoder === 'function' &&
    typeof (window as unknown as { VideoFrame?: unknown }).VideoFrame === 'function'
  );
}

async function pickSupportedAvcConfig(
  width: number,
  height: number,
  fps: number,
  bitrate: number
): Promise<VideoEncoderConfig | null> {
  if (!isWebCodecsVideoEncoderSupported()) return null;
  const codecs = [
    'avc1.640028', // H.264 High L4.0 (sharp, widely hardware accelerated)
    'avc1.4d0028', // H.264 Main L4.0
    'avc1.42001f', // H.264 Baseline L3.1 (broadest fallback)
  ];
  for (const codec of codecs) {
    const cfg: VideoEncoderConfig = {
      codec,
      width,
      height,
      bitrate,
      framerate: fps,
      hardwareAcceleration: 'prefer-hardware',
      latencyMode: 'quality',
    };
    try {
      const res = await VideoEncoder.isConfigSupported(cfg);
      if (res.supported) return res.config ?? cfg;
    } catch {
      // try next codec profile
    }
  }
  return null;
}

async function pickSupportedAacConfig(
  sampleRate: number,
  numberOfChannels: number
): Promise<AudioEncoderConfig | null> {
  if (typeof (window as unknown as { AudioEncoder?: unknown }).AudioEncoder !== 'function') {
    return null;
  }
  const cfg: AudioEncoderConfig = {
    codec: 'mp4a.40.2',
    sampleRate,
    numberOfChannels,
    bitrate: 128_000,
  };
  try {
    const res = await AudioEncoder.isConfigSupported(cfg);
    return res.supported ? res.config ?? cfg : null;
  } catch {
    return null;
  }
}

async function loadImageDrawable(blob: Blob): Promise<{
  source: CanvasImageSource;
  width: number;
  height: number;
  close: () => void;
}> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
      return { source: bmp, width: bmp.width || 1, height: bmp.height || 1, close: () => bmp.close() };
    } catch {
      // fallback to HTMLImageElement
    }
  }
  const url = URL.createObjectURL(blob);
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode slide image for hardware video encoding.'));
    };
    el.src = url;
  });
  return {
    source: img,
    width: img.naturalWidth || 1,
    height: img.naturalHeight || 1,
    close: () => URL.revokeObjectURL(url),
  };
}

function drawAspectFitSlide(
  ctx: CanvasRenderingContext2D,
  targetW: number,
  targetH: number,
  drawable: { source: CanvasImageSource; width: number; height: number },
  alpha = 1
) {
  ctx.save();
  ctx.globalAlpha = alpha;
  const scale = Math.min(targetW / drawable.width, targetH / drawable.height);
  const dw = Math.round(drawable.width * scale);
  const dh = Math.round(drawable.height * scale);
  const dx = Math.round((targetW - dw) / 2);
  const dy = Math.round((targetH - dh) / 2);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(drawable.source, dx, dy, dw, dh);
  ctx.restore();
}

function pickVideoBitrate(width: number, height: number): number {
  const px = width * height;
  if (px >= 3840 * 2160) return 14_000_000;
  if (px >= 2560 * 1440) return 9_000_000;
  if (px >= 1920 * 1080) return 6_000_000;
  return 3_500_000;
}

export async function renderBrowserSlideshowMp4WebCodecs(
  blobs: Blob[],
  options: BrowserSlideshowMp4Options
): Promise<HardwareSlideshowMp4Result> {
  if (!isWebCodecsVideoEncoderSupported()) {
    throw new Error('Hardware video encoder (WebCodecs) is not supported on this browser.');
  }
  if (blobs.length === 0) {
    throw new Error('No photos provided for slideshow export.');
  }

  const startWall = performance.now();
  const rawDims = getSlideshowDimensions(options.resolution);
  // H.264 requires even dimensions
  const width = rawDims.width - (rawDims.width % 2);
  const height = rawDims.height - (rawDims.height % 2);
  const secPerImg = Math.max(0.5, options.secondsPerImage || 2);
  const fade = Math.max(0, Math.min(secPerImg * 0.4, options.fadeSeconds || 0));
  const fps = fade >= 0.1 ? 30 : 24;
  const framesPerSlide = Math.max(1, Math.round(secPerImg * fps));
  const fadeFrames = fade >= 0.1 ? Math.min(Math.floor(framesPerSlide * 0.4), Math.round(fade * fps)) : 0;
  const totalFrames = blobs.length * framesPerSlide;
  const totalDuration = Number((totalFrames / fps).toFixed(2));
  const bitrate = pickVideoBitrate(width, height);

  const videoConfig = await pickSupportedAvcConfig(width, height, fps, bitrate);
  if (!videoConfig) {
    throw new Error('No hardware H.264 VideoEncoder profile is supported on this device.');
  }

  // Decode & prepare optional music track BEFORE muxer setup so we know exact audio config
  let decodedAudio: AudioBuffer | null = null;
  let audioConfig: AudioEncoderConfig | null = null;
  if (options.musicFile && (options.musicVolume ?? 0.8) > 0) {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (AudioCtx) {
      const ctx = new AudioCtx();
      try {
        const rawBuf = await options.musicFile.arrayBuffer();
        const full = await ctx.decodeAudioData(rawBuf);
        const sr = full.sampleRate;
        const ch = Math.min(2, full.numberOfChannels);
        const cfg = await pickSupportedAacConfig(sr, ch);
        if (cfg) {
          decodedAudio = full;
          audioConfig = cfg;
        }
      } catch {
        // Proceed cleanly without audio if browser cannot decode track
      } finally {
        await ctx.close().catch(() => {});
      }
    }
  }

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: 'avc',
      width,
      height,
      frameRate: fps,
    },
    ...(audioConfig
      ? {
          audio: {
            codec: 'aac',
            numberOfChannels: audioConfig.numberOfChannels,
            sampleRate: audioConfig.sampleRate,
          },
        }
      : {}),
    fastStart: 'in-memory',
  });

  let encodeError: Error | null = null;
  const videoEncoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (e) => {
      encodeError = e instanceof Error ? e : new Error(String(e));
    },
  });
  videoEncoder.configure(videoConfig);

  let audioEncoder: AudioEncoder | null = null;
  if (audioConfig) {
    audioEncoder = new AudioEncoder({
      output: (chunk, meta) => muxer.addAudioChunk(chunk, meta),
      error: (e) => {
        encodeError = e instanceof Error ? e : new Error(String(e));
      },
    });
    audioEncoder.configure(audioConfig);
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    videoEncoder.close();
    audioEncoder?.close();
    throw new Error('Could not create canvas context for hardware video encoding.');
  }

  let prevDrawable: { source: CanvasImageSource; width: number; height: number; close: () => void } | null = null;
  let globalFrameIdx = 0;

  try {
    const frameDurUs = Math.round(1_000_000 / fps);
    const keyframeInterval = fps * 2; // seek every 2 seconds cleanly

    for (let i = 0; i < blobs.length; i++) {
      if (options.waitIfPaused) await options.waitIfPaused();
      if (options.shouldCancel?.()) {
        return {
          blob: new Blob(),
          durationSeconds: 0,
          mimeType: 'video/mp4',
          cancelled: true,
          encoder: 'webcodecs-mp4',
          renderSeconds: Number(((performance.now() - startWall) / 1000).toFixed(2)),
          hasAudio: Boolean(audioEncoder),
        };
      }

      const cur = await loadImageDrawable(blobs[i]);
      for (let f = 0; f < framesPerSlide; f++) {
        if (encodeError) throw encodeError;
        if (options.shouldCancel?.()) {
          cur.close();
          return {
            blob: new Blob(),
            durationSeconds: 0,
            mimeType: 'video/mp4',
            cancelled: true,
            encoder: 'webcodecs-mp4',
            renderSeconds: Number(((performance.now() - startWall) / 1000).toFixed(2)),
            hasAudio: Boolean(audioEncoder),
          };
        }

        ctx.fillStyle = '#0A0A0B';
        ctx.fillRect(0, 0, width, height);
        if (prevDrawable && f < fadeFrames) {
          const t = (f + 1) / (fadeFrames + 1);
          drawAspectFitSlide(ctx, width, height, prevDrawable, 1 - t);
          drawAspectFitSlide(ctx, width, height, cur, t);
        } else {
          drawAspectFitSlide(ctx, width, height, cur, 1);
        }

        const timestampUs = globalFrameIdx * frameDurUs;
        const vf = new VideoFrame(canvas, { timestamp: timestampUs, duration: frameDurUs });
        const keyFrame = globalFrameIdx % keyframeInterval === 0 || (f === 0 && fadeFrames === 0);
        videoEncoder.encode(vf, { keyFrame });
        vf.close();
        globalFrameIdx += 1;

        while (videoEncoder.encodeQueueSize > 16 && !encodeError) {
          await new Promise((r) => window.setTimeout(r, 4));
        }
      }

      prevDrawable?.close();
      prevDrawable = cur;

      const done = i + 1;
      const elapsedSec = (performance.now() - startWall) / 1000;
      const rate = elapsedSec > 0.05 ? done / elapsedSec : 0;
      const eta = rate > 0 ? Math.max(0, Math.round((blobs.length - done) / rate)) : null;
      const pct = Math.min(audioEncoder ? 85 : 96, Math.round((done / blobs.length) * (audioEncoder ? 85 : 96)));
      options.onProgress?.(pct, done, blobs.length, eta);
    }

    await videoEncoder.flush();
    if (encodeError) throw encodeError;

    // Encode synced trimmed/looped music via AudioEncoder if present
    if (audioEncoder && decodedAudio && audioConfig) {
      const sr = audioConfig.sampleRate;
      const ch = audioConfig.numberOfChannels;
      const vol = Math.max(0, Math.min(1, options.musicVolume ?? 0.8));
      const startSample = Math.max(0, Math.min(decodedAudio.length - 1, Math.floor((options.musicStartSec ?? 0) * sr)));
      const endSample =
        options.musicEndSec && options.musicEndSec > (options.musicStartSec ?? 0)
          ? Math.min(decodedAudio.length, Math.floor(options.musicEndSec * sr))
          : decodedAudio.length;
      const segLen = Math.max(1, endSample - startSample);
      const totalSamples = Math.max(1, Math.round(totalDuration * sr));
      const srcChannels = Array.from({ length: ch }, (_, c) =>
        decodedAudio!.getChannelData(Math.min(c, decodedAudio!.numberOfChannels - 1))
      );

      const chunkSize = 1024;
      for (let off = 0; off < totalSamples; off += chunkSize) {
        if (encodeError) throw encodeError;
        if (options.shouldCancel?.()) break;
        const n = Math.min(chunkSize, totalSamples - off);
        const planar = new Float32Array(n * ch);
        for (let c = 0; c < ch; c++) {
          const src = srcChannels[c];
          const dstOff = c * n;
          for (let s = 0; s < n; s++) {
            const idx = startSample + ((off + s) % segLen);
            planar[dstOff + s] = src[idx] * vol;
          }
        }
        const ad = new AudioData({
          format: 'f32-planar',
          sampleRate: sr,
          numberOfFrames: n,
          numberOfChannels: ch,
          timestamp: Math.round((off / sr) * 1_000_000),
          data: planar,
        });
        audioEncoder.encode(ad);
        ad.close();
        while (audioEncoder.encodeQueueSize > 32 && !encodeError) {
          await new Promise((r) => window.setTimeout(r, 2));
        }
      }
      await audioEncoder.flush();
      if (encodeError) throw encodeError;
    }

    muxer.finalize();
    const buffer = target.buffer;
    if (!buffer || buffer.byteLength === 0) {
      throw new Error('Hardware MP4 encoder returned an empty file.');
    }
    const renderSeconds = Number(((performance.now() - startWall) / 1000).toFixed(2));
    options.onProgress?.(100, blobs.length, blobs.length, 0);

    return {
      blob: new Blob([buffer], { type: 'video/mp4' }),
      durationSeconds: totalDuration,
      mimeType: 'video/mp4',
      cancelled: false,
      encoder: 'webcodecs-mp4',
      renderSeconds,
      hasAudio: Boolean(audioEncoder),
    };
  } finally {
    prevDrawable?.close();
    canvas.width = 0;
    canvas.height = 0;
    try {
      if (videoEncoder.state !== 'closed') videoEncoder.close();
    } catch {
      // ignore
    }
    try {
      if (audioEncoder && audioEncoder.state !== 'closed') audioEncoder.close();
    } catch {
      // ignore
    }
  }
}
