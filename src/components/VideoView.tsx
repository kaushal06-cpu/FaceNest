import { useEffect, useRef, useState } from 'react';
import { Download, Film, Square, X } from 'lucide-react';
import { computeLaplacianVariance } from '../engine/facenestEngine';

interface ExtractedFrame {
  index: number;
  timeSec: number;
  dataUrl: string;
  blurScore: number;
}

type VideoMode = 'extract-only' | 'both' | 'classify-people';

export function VideoView() {
  const fileRef = useRef<HTMLInputElement>(null);
  const cancelRef = useRef(false);

  const [videoName, setVideoName] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [durationSec, setDurationSec] = useState(0);
  const [dimensions, setDimensions] = useState<{ w: number; h: number } | null>(null);
  const [fpsChoice, setFpsChoice] = useState<number>(2);
  const [videoMode, setVideoMode] = useState<VideoMode>('both');
  const [maxFramesCap, setMaxFramesCap] = useState<number>(120);

  const [isExtracting, setIsExtracting] = useState(false);
  const [doneCount, setDoneCount] = useState(0);
  const [targetCount, setTargetCount] = useState(0);
  const [frames, setFrames] = useState<ExtractedFrame[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      cancelRef.current = true;
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleSelectVideo = async (file: File) => {
    setError(null);
    setFrames([]);
    setDoneCount(0);
    setTargetCount(0);
    if (videoUrl) URL.revokeObjectURL(videoUrl);

    const url = URL.createObjectURL(file);
    setVideoName(file.name);
    setVideoUrl(url);

    const meta = await new Promise<{ ok: boolean; duration: number; w: number; h: number }>((resolve) => {
      const v = document.createElement('video');
      v.preload = 'metadata';
      v.muted = true;
      v.onloadedmetadata = () =>
        resolve({ ok: true, duration: v.duration || 0, w: v.videoWidth || 0, h: v.videoHeight || 0 });
      v.onerror = () => resolve({ ok: false, duration: 0, w: 0, h: 0 });
      v.src = url;
    });

    if (!meta.ok || meta.w === 0 || meta.duration <= 0) {
      setError('Could not read this video format in the browser. Use facenest_sort.py locally for full codec support (MKV/AVI/MOV/MP4).');
      setDurationSec(0);
      setDimensions(null);
      return;
    }

    setDurationSec(meta.duration);
    setDimensions({ w: meta.w, h: meta.h });
  };

  const handleExtract = async () => {
    if (!videoUrl || !dimensions || durationSec <= 0 || isExtracting) return;
    cancelRef.current = false;
    setError(null);
    setFrames([]);
    setIsExtracting(true);

    const stepSec = 1 / Math.max(0.5, fpsChoice);
    const estTotal = Math.min(maxFramesCap, Math.max(1, Math.floor(durationSec / stepSec) + 1));
    setTargetCount(estTotal);
    setDoneCount(0);

    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.src = videoUrl;

    await new Promise<void>((resolve, reject) => {
      video.onloadeddata = () => resolve();
      video.onerror = () => reject(new Error('Video failed to decode.'));
    }).catch((err: Error) => {
      setError(err.message);
      setIsExtracting(false);
    });

    if (!video.videoWidth) {
      setIsExtracting(false);
      return;
    }

    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    const cw = Math.max(1, Math.round(video.videoWidth * scale));
    const ch = Math.max(1, Math.round(video.videoHeight * scale));
    const canvas = document.createElement('canvas');
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      setError('Canvas unavailable.');
      setIsExtracting(false);
      return;
    }

    // Small buffer for real Laplacian sharpness scoring
    const sharpCanvas = document.createElement('canvas');
    const sw = Math.min(160, cw);
    const sh = Math.max(16, Math.round((ch / cw) * sw));
    sharpCanvas.width = sw;
    sharpCanvas.height = sh;
    const sCtx = sharpCanvas.getContext('2d');

    const extracted: ExtractedFrame[] = [];
    for (let i = 0; i < estTotal; i++) {
      if (cancelRef.current) break;
      const targetTime = Math.min(Math.max(0, durationSec - 0.05), i * stepSec);

      await new Promise<void>((resolve) => {
        const onSeeked = () => {
          video.removeEventListener('seeked', onSeeked);
          resolve();
        };
        video.addEventListener('seeked', onSeeked);
        video.currentTime = targetTime;
      });

      if (cancelRef.current) break;
      ctx.drawImage(video, 0, 0, cw, ch);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.88);
      let blurScore = 0;
      if (sCtx) {
        sCtx.drawImage(canvas, 0, 0, sw, sh);
        const px = sCtx.getImageData(0, 0, sw, sh).data;
        blurScore = computeLaplacianVariance(px, sw, sh);
      }

      const item: ExtractedFrame = {
        index: i + 1,
        timeSec: Math.round(targetTime * 100) / 100,
        dataUrl,
        blurScore,
      };
      extracted.push(item);
      setFrames([...extracted]);
      setDoneCount(i + 1);
    }

    setIsExtracting(false);
  };

  const downloadFrame = (frame: ExtractedFrame) => {
    const a = document.createElement('a');
    a.href = frame.dataUrl;
    a.download = `frame_${String(frame.index).padStart(6, '0')}.jpg`;
    a.click();
  };

  const pcCommand = videoName
    ? `python facenest_pc_engine/facenest_sort.py "${videoName}" --video-mode ${videoMode}`
    : `python facenest_pc_engine/facenest_sort.py "path/to/video.mp4" --video-mode ${videoMode}`;

  const progressPct = targetCount > 0 ? Math.round((doneCount / targetCount) * 100) : 0;

  return (
    <div className="space-y-8">
      <section className="space-y-5 max-w-2xl">
        <h1 className="text-3xl font-semibold tracking-tight text-[#F2EFE9]">
          Extract video frames
        </h1>
        <p className="text-[15px] leading-relaxed text-[#9A968F]">
          Select a video to pull clean, numbered frames smoothly right in your browser, or run the updated Python engine on your computer to extract every single frame and sort them by person.
        </p>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                handleSelectVideo(file);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            disabled={isExtracting}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium bg-[#D99B26] text-[#0A0A0B] hover:bg-[#E5A935] fn-transition cursor-pointer disabled:opacity-50"
          >
            <Film className="w-4 h-4" />
            Choose video
          </button>

          {videoUrl && dimensions && !isExtracting && (
            <button
              type="button"
              onClick={handleExtract}
              className="px-4 py-2.5 rounded-lg text-sm font-medium text-[#F2EFE9] bg-[#141416] hover:bg-[#1A1A1E] border border-[#26262A] fn-transition cursor-pointer"
            >
              Extract frames
            </button>
          )}

          {isExtracting && (
            <button
              type="button"
              onClick={() => {
                cancelRef.current = true;
              }}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium text-[#E07A76] bg-[#141416] border border-[#26262A] cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              Stop
            </button>
          )}
        </div>

        {error && (
          <p role="alert" className="text-sm text-[#E07A76]">
            {error}
          </p>
        )}
      </section>

      {/* Extraction & classification options */}
      <section className="fn-surface rounded-lg p-5 grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="space-y-2">
          <label htmlFor="video-fps" className="text-xs font-medium text-[#F2EFE9] block">
            Browser frame rate
          </label>
          <select
            id="video-fps"
            value={fpsChoice}
            onChange={(e) => setFpsChoice(Number(e.target.value))}
            disabled={isExtracting}
            className="w-full px-3 py-2 rounded-md text-xs bg-[#0A0A0B] border border-[#26262A] text-[#F2EFE9]"
          >
            <option value={1}>1 frame / sec</option>
            <option value={2}>2 frames / sec</option>
            <option value={5}>5 frames / sec</option>
            <option value={10}>10 frames / sec</option>
            <option value={24}>24 frames / sec</option>
            <option value={30}>30 frames / sec</option>
          </select>
        </div>

        <div className="space-y-2">
          <label htmlFor="video-cap" className="text-xs font-medium text-[#F2EFE9] block">
            Browser frame limit
          </label>
          <select
            id="video-cap"
            value={maxFramesCap}
            onChange={(e) => setMaxFramesCap(Number(e.target.value))}
            disabled={isExtracting}
            className="w-full px-3 py-2 rounded-md text-xs bg-[#0A0A0B] border border-[#26262A] text-[#F2EFE9]"
          >
            <option value={60}>Up to 60 frames</option>
            <option value={120}>Up to 120 frames</option>
            <option value={300}>Up to 300 frames</option>
            <option value={600}>Up to 600 frames</option>
          </select>
        </div>

        <div className="space-y-2">
          <label htmlFor="video-mode" className="text-xs font-medium text-[#F2EFE9] block">
            Local PC classification mode
          </label>
          <select
            id="video-mode"
            value={videoMode}
            onChange={(e) => setVideoMode(e.target.value as VideoMode)}
            className="w-full px-3 py-2 rounded-md text-xs bg-[#0A0A0B] border border-[#26262A] text-[#F2EFE9]"
          >
            <option value="both">All frames + classify by person</option>
            <option value="extract-only">Extract all frames only</option>
            <option value="classify-people">Classify frames by person</option>
          </select>
        </div>

        <div className="md:col-span-3 pt-2 border-t border-[#26262A] space-y-1">
          <p className="text-[11px] text-[#9A968F]">
            For uninterrupted full-speed extraction of every single frame plus offline face classification (Person 1, Person 2, Review, No Face), run:
          </p>
          <code className="block text-xs text-[#F2EFE9] bg-[#0A0A0B] border border-[#26262A] rounded-md px-3 py-2 break-all">
            {pcCommand}
          </code>
        </div>
      </section>

      {/* Progress & video info */}
      {videoName && (
        <section className="fn-surface rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between gap-4 text-xs tabular-nums">
            <span className="text-[#F2EFE9] truncate">
              {videoName}
              {dimensions ? ` · ${dimensions.w}×${dimensions.h} · ${durationSec.toFixed(1)}s` : ''}
            </span>
            <button
              type="button"
              onClick={() => {
                cancelRef.current = true;
                if (videoUrl) URL.revokeObjectURL(videoUrl);
                setVideoUrl(null);
                setVideoName(null);
                setDimensions(null);
                setDurationSec(0);
                setFrames([]);
                setDoneCount(0);
                setTargetCount(0);
              }}
              className="inline-flex items-center gap-1 text-[#9A968F] hover:text-[#F2EFE9] cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
              Clear
            </button>
          </div>
          {targetCount > 0 && (
            <>
              <div className="h-1.5 rounded-sm bg-[#26262A] overflow-hidden">
                <div
                  className="h-full bg-[#D99B26] origin-left fn-transition"
                  style={{ transform: `scaleX(${targetCount > 0 ? doneCount / targetCount : 0})` }}
                />
              </div>
              <p className="text-[11px] text-[#9A968F] tabular-nums">
                {isExtracting ? 'Extracting' : 'Extracted'} {doneCount} of {targetCount} frames ({progressPct}%)
              </p>
            </>
          )}
        </section>
      )}

      {/* Real extracted frames grid */}
      {frames.length > 0 && (
        <section className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-4">
          {frames.map((frame) => (
            <article key={frame.index} className="space-y-2">
              <div className="aspect-video rounded-lg overflow-hidden bg-[#141416] border border-[#26262A]">
                <img
                  src={frame.dataUrl}
                  alt={`Frame ${frame.index} at ${frame.timeSec}s`}
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="flex items-center justify-between gap-2 text-[11px] tabular-nums">
                <span className="text-[#9A968F] truncate">
                  #{frame.index} · {frame.timeSec}s · Sharp {Math.round(frame.blurScore)}
                </span>
                <button
                  type="button"
                  onClick={() => downloadFrame(frame)}
                  aria-label={`Download frame ${frame.index}`}
                  className="text-[#D99B26] hover:text-[#E5A935] cursor-pointer shrink-0 inline-flex items-center gap-1"
                >
                  <Download className="w-3 h-3" />
                  Save
                </button>
              </div>
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
