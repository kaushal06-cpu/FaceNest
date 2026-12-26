import { useEffect, useRef, useState } from 'react';
import { User } from 'lucide-react';
import type { FaceBox } from '../types/facenest';

interface FaceThumbnailProps {
  src: string;
  alt: string;
  box?: FaceBox;
  focusX?: number;
  focusY?: number;
  sizeClass?: string;
  roundedClass?: string;
  className?: string;
}

/**
 * Renders a razor-sharp square face avatar cropped directly from the source
 * image using normalized face bounding box coordinates (zero CSS origin drift).
 */
export function FaceThumbnail({
  src,
  alt,
  box,
  focusX = 50,
  focusY = 35,
  sizeClass = 'w-14 h-14',
  roundedClass = 'rounded-xl',
  className = '',
}: FaceThumbnailProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!src) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.referrerPolicy = 'no-referrer';
    img.onload = () => {
      if (cancelled || !canvasRef.current) return;
      const canvas = canvasRef.current;
      const outSize = 192;
      canvas.width = outSize;
      canvas.height = outSize;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const iw = img.naturalWidth;
      const ih = img.naturalHeight;

      let cx: number;
      let cy: number;
      let side: number;

      if (box) {
        cx = (box.x + box.w / 2) * iw;
        cy = (box.y + box.h / 2) * ih;
        const maxFaceDim = Math.max(box.w * iw, box.h * ih);
        // Include comfortable hairline & chin breathing room
        side = Math.min(Math.min(iw, ih), maxFaceDim * 1.48);
      } else {
        cx = (focusX / 100) * iw;
        cy = (focusY / 100) * ih;
        side = Math.min(iw, ih) * 0.48;
      }

      const sx = Math.max(0, Math.min(iw - side, cx - side / 2));
      const sy = Math.max(0, Math.min(ih - side, cy - side / 2));

      ctx.clearRect(0, 0, outSize, outSize);
      ctx.drawImage(img, sx, sy, side, side, 0, 0, outSize, outSize);
      setFailed(false);
    };
    img.onerror = () => {
      if (!cancelled) setFailed(true);
    };
    img.src = src;

    return () => {
      cancelled = true;
    };
  }, [src, box, focusX, focusY]);

  if (!src || failed) {
    return (
      <div
        className={`${sizeClass} ${roundedClass} flex items-center justify-center bg-slate-800/80 border border-slate-700/60 text-slate-400 shrink-0 ${className}`}
        aria-label={alt}
      >
        <User className="w-5 h-5" />
      </div>
    );
  }

  return (
    <div
      className={`${sizeClass} ${roundedClass} overflow-hidden relative bg-slate-900 border border-white/15 shrink-0 ${className}`}
    >
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={alt}
        className="w-full h-full block object-cover"
      />
    </div>
  );
}
