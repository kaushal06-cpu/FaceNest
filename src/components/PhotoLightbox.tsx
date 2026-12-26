import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type TouchEvent as ReactTouchEvent } from 'react';
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  ImageOff,
  Loader2,
  Maximize2,
  RotateCcw,
  Scissors,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  convertHeicBlobToJpeg,
  getUnpreviewableReason,
  isHeicFileOrName,
  releaseBlobUrl,
  retainBlobUrl,
} from '../utils/previewUtils';

export interface LightboxPhotoItem {
  id: string;
  name: string;
  /** Prefer original full-resolution Blob when picked in this session, else saved thumbnail Blob. */
  blob?: Blob | null;
  /** Optional direct URL / data URL fallback (e.g. backend media URL). */
  src?: string | null;
  mimeType?: string;
  isThumbnailOnly?: boolean;
  knownError?: string | null;
  badge?: string;
  subtitle?: string;
}

interface PhotoLightboxProps {
  items: LightboxPhotoItem[];
  initialIndex: number;
  collectionTitle: string;
  onClose: () => void;
  onSplitItem?: (item: LightboxPhotoItem) => void;
}

function getTouchDistance(t1: React.Touch, t2: React.Touch): number {
  const dx = t1.clientX - t2.clientX;
  const dy = t1.clientY - t2.clientY;
  return Math.hypot(dx, dy);
}

/**
 * Full-screen mobile-friendly photo viewer with:
 * - Prominent Back button
 * - Swipe left/right (plus Prev/Next & keyboard Arrow keys)
 * - Pinch-to-zoom, double-tap zoom, wheel zoom, +/− buttons, and pan when zoomed
 * - Automatic HEIC conversion fallback and readable format explanations (never blank)
 */
export function PhotoLightbox({
  items,
  initialIndex,
  collectionTitle,
  onClose,
  onSplitItem,
}: PhotoLightboxProps) {
  const [index, setIndex] = useState(() =>
    Math.max(0, Math.min(items.length - 1, initialIndex))
  );
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [swipeDx, setSwipeDx] = useState(0);
  const [resolvedUrl, setResolvedUrl] = useState('');
  const [converting, setConverting] = useState(false);
  const [errorReason, setErrorReason] = useState<string | null>(null);

  const triedHeicRef = useRef(false);
  const activeBlobRef = useRef<Blob | null>(null);
  const lastTapRef = useRef(0);
  const dragStartRef = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);
  const pinchStartRef = useRef<{ dist: number; scale: number } | null>(null);

  const item = items[index] ?? null;

  const resetTransform = () => {
    setScale(1);
    setOffset({ x: 0, y: 0 });
    setSwipeDx(0);
  };

  const goPrev = () => {
    if (index <= 0) return;
    resetTransform();
    setIndex((i) => Math.max(0, i - 1));
  };

  const goNext = () => {
    if (index >= items.length - 1) return;
    resetTransform();
    setIndex((i) => Math.min(items.length - 1, i + 1));
  };

  const clampScale = (next: number) => Math.max(1, Math.min(4, Number(next.toFixed(2))));

  const zoomBy = (delta: number) => {
    setScale((prev) => {
      const next = clampScale(prev + delta);
      if (next <= 1.01) setOffset({ x: 0, y: 0 });
      return next;
    });
  };

  // Lock body scroll while viewer is open & support hardware/keyboard shortcuts
  useEffect(() => {
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      else if (e.key === 'ArrowLeft') goPrev();
      else if (e.key === 'ArrowRight') goNext();
      else if (e.key === '+' || e.key === '=') zoomBy(0.5);
      else if (e.key === '-') zoomBy(-0.5);
      else if (e.key === '0') resetTransform();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index, items.length]);

  // Resolve active item's image URL cleanly
  useEffect(() => {
    triedHeicRef.current = false;
    setErrorReason(item?.knownError ?? null);
    setConverting(false);

    if (activeBlobRef.current) {
      releaseBlobUrl(activeBlobRef.current);
      activeBlobRef.current = null;
    }

    if (!item) {
      setResolvedUrl('');
      return;
    }
    if (item.knownError) {
      setResolvedUrl('');
      return;
    }
    if (item.src) {
      setResolvedUrl(item.src);
      return;
    }
    if (!item.blob || item.blob.size === 0) {
      setResolvedUrl('');
      setErrorReason('Preview not saved for this photo. Reselect the original file to view it.');
      return;
    }

    activeBlobRef.current = item.blob;
    setResolvedUrl(retainBlobUrl(item.blob));

    return () => {
      if (activeBlobRef.current) {
        releaseBlobUrl(activeBlobRef.current);
        activeBlobRef.current = null;
      }
    };
  }, [item?.id, item?.src, item?.blob, item?.knownError]);

  const handleImgError = () => {
    if (!item) return;
    if (
      item.blob &&
      item.blob.size > 0 &&
      !triedHeicRef.current &&
      isHeicFileOrName({ name: item.name, mimeType: item.blob.type || item.mimeType })
    ) {
      triedHeicRef.current = true;
      setConverting(true);
      void convertHeicBlobToJpeg(item.blob, 0.85).then((converted) => {
        setConverting(false);
        if (converted) {
          if (activeBlobRef.current) releaseBlobUrl(activeBlobRef.current);
          activeBlobRef.current = converted;
          setResolvedUrl(retainBlobUrl(converted));
          setErrorReason(null);
        } else {
          setResolvedUrl('');
          setErrorReason(getUnpreviewableReason(item.name, item.blob?.type || item.mimeType, true));
        }
      });
      return;
    }
    setResolvedUrl('');
    setErrorReason(getUnpreviewableReason(item.name, item.mimeType || item.blob?.type, triedHeicRef.current));
  };

  // Touch handlers: pinch zoom + swipe / pan
  const onTouchStart = (e: ReactTouchEvent<HTMLDivElement>) => {
    if (e.touches.length === 2) {
      pinchStartRef.current = {
        dist: getTouchDistance(e.touches[0], e.touches[1]),
        scale,
      };
      dragStartRef.current = null;
      return;
    }
    if (e.touches.length === 1) {
      const now = Date.now();
      if (now - lastTapRef.current < 280) {
        if (scale > 1.05) resetTransform();
        else setScale(2.5);
        lastTapRef.current = 0;
        return;
      }
      lastTapRef.current = now;
      dragStartRef.current = {
        x: e.touches[0].clientX,
        y: e.touches[0].clientY,
        ox: offset.x,
        oy: offset.y,
      };
    }
  };

  const onTouchMove = (e: ReactTouchEvent<HTMLDivElement>) => {
    if (e.touches.length === 2 && pinchStartRef.current) {
      const dist = getTouchDistance(e.touches[0], e.touches[1]);
      if (pinchStartRef.current.dist > 10) {
        const next = clampScale((dist / pinchStartRef.current.dist) * pinchStartRef.current.scale);
        setScale(next);
        if (next <= 1.01) setOffset({ x: 0, y: 0 });
      }
      return;
    }
    if (e.touches.length === 1 && dragStartRef.current) {
      const dx = e.touches[0].clientX - dragStartRef.current.x;
      const dy = e.touches[0].clientY - dragStartRef.current.y;
      if (scale > 1.05) {
        setOffset({
          x: dragStartRef.current.ox + dx,
          y: dragStartRef.current.oy + dy,
        });
      } else {
        setSwipeDx(dx);
      }
    }
  };

  const onTouchEnd = () => {
    pinchStartRef.current = null;
    if (dragStartRef.current && scale <= 1.05) {
      if (swipeDx < -60) goNext();
      else if (swipeDx > 60) goPrev();
      setSwipeDx(0);
    }
    dragStartRef.current = null;
  };

  // Pointer drag for desktop pan when zoomed
  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== 'mouse' || scale <= 1.05) return;
    dragStartRef.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== 'mouse' || !dragStartRef.current || scale <= 1.05) return;
    setOffset({
      x: dragStartRef.current.ox + (e.clientX - dragStartRef.current.x),
      y: dragStartRef.current.oy + (e.clientY - dragStartRef.current.y),
    });
  };
  const onPointerUp = () => {
    dragStartRef.current = null;
  };

  if (!item) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Photo viewer: ${item.name}`}
      className="fixed inset-0 z-50 bg-black/95 text-white flex flex-col select-none"
      style={{
        paddingTop: 'max(env(safe-area-inset-top), 0.5rem)',
        paddingBottom: 'max(env(safe-area-inset-bottom), 0.5rem)',
      }}
    >
      {/* Top bar with prominent Back button */}
      <div className="flex items-center justify-between gap-2 px-3 py-2 border-b border-white/15 shrink-0">
        <button
          type="button"
          onClick={onClose}
          className="min-h-[44px] px-3 bg-white/10 hover:bg-white/20 text-white text-sm font-medium inline-flex items-center gap-1.5 cursor-pointer shrink-0"
        >
          <ArrowLeft className="w-4 h-4" />
          Back
        </button>

        <div className="min-w-0 flex-1 text-center px-1">
          <p className="text-xs font-medium truncate">{collectionTitle}</p>
          <p className="text-[11px] text-white/70 tabular-nums">
            {index + 1} / {items.length}
          </p>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => zoomBy(-0.5)}
            disabled={scale <= 1}
            aria-label="Zoom out"
            className="min-w-[38px] min-h-[38px] bg-white/10 hover:bg-white/20 disabled:opacity-30 inline-flex items-center justify-center cursor-pointer"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => (scale > 1.05 ? resetTransform() : setScale(2))}
            aria-label={scale > 1.05 ? 'Reset zoom' : 'Zoom in'}
            className="min-w-[38px] min-h-[38px] bg-white/10 hover:bg-white/20 inline-flex items-center justify-center cursor-pointer text-[11px] tabular-nums px-1.5"
          >
            {scale > 1.05 ? <RotateCcw className="w-3.5 h-3.5" /> : <ZoomIn className="w-4 h-4" />}
          </button>
          <button
            type="button"
            onClick={() => zoomBy(0.5)}
            disabled={scale >= 4}
            aria-label="Zoom in more"
            className="min-w-[38px] min-h-[38px] bg-white/10 hover:bg-white/20 disabled:opacity-30 inline-flex items-center justify-center cursor-pointer hidden sm:inline-flex"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Main viewport with swipe & pinch zoom */}
      <div
        className="relative flex-1 min-h-0 overflow-hidden flex items-center justify-center touch-none"
        onTouchStart={onTouchStart}
        onTouchMove={onTouchMove}
        onTouchEnd={onTouchEnd}
        onTouchCancel={onTouchEnd}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onWheel={(e) => {
          if (e.deltaY < 0) zoomBy(0.25);
          else if (e.deltaY > 0) zoomBy(-0.25);
        }}
      >
        {converting ? (
          <div className="flex flex-col items-center gap-2 text-white/80 px-6 text-center">
            <Loader2 className="w-7 h-7 animate-spin" />
            <p className="text-sm">Converting HEIC photo for preview…</p>
          </div>
        ) : errorReason ? (
          <div className="max-w-sm mx-auto px-6 py-8 text-center space-y-3 bg-white/5 border border-white/15">
            <ImageOff className="w-8 h-8 mx-auto text-white/70" />
            <p className="text-sm font-medium break-all">{item.name}</p>
            <p className="text-xs text-white/75 leading-relaxed">{errorReason}</p>
          </div>
        ) : resolvedUrl ? (
          <img
            src={resolvedUrl}
            alt={item.name}
            draggable={false}
            onError={handleImgError}
            onDoubleClick={() => (scale > 1.05 ? resetTransform() : setScale(2.5))}
            className="max-w-full max-h-full object-contain transition-transform duration-100 ease-out"
            style={{
              transform: `translate3d(${scale > 1.05 ? offset.x : swipeDx}px, ${scale > 1.05 ? offset.y : 0}px, 0) scale(${scale})`,
            }}
          />
        ) : (
          <Loader2 className="w-6 h-6 animate-spin text-white/60" />
        )}

        {/* Prev / Next buttons for desktop & easy tapping */}
        {index > 0 && (
          <button
            type="button"
            onClick={goPrev}
            aria-label="Previous photo"
            className="hidden sm:inline-flex absolute left-3 top-1/2 -translate-y-1/2 w-11 h-11 bg-black/50 hover:bg-black/80 border border-white/20 items-center justify-center cursor-pointer"
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
        )}
        {index < items.length - 1 && (
          <button
            type="button"
            onClick={goNext}
            aria-label="Next photo"
            className="hidden sm:inline-flex absolute right-3 top-1/2 -translate-y-1/2 w-11 h-11 bg-black/50 hover:bg-black/80 border border-white/20 items-center justify-center cursor-pointer"
          >
            <ChevronRight className="w-5 h-5" />
          </button>
        )}
      </div>

      {/* Bottom caption + mobile prev/next + optional actions */}
      <div className="px-3 py-2.5 border-t border-white/15 shrink-0 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-xs font-medium truncate max-w-[70vw] sm:max-w-md">{item.name}</p>
            {item.badge && (
              <span className="text-[10px] uppercase tracking-wider bg-white/15 px-1.5 py-0.5">
                {item.badge}
              </span>
            )}
            {scale > 1.05 && (
              <span className="text-[10px] text-white/70 tabular-nums">{Math.round(scale * 100)}%</span>
            )}
          </div>
          {item.subtitle && <p className="text-[11px] text-white/75">{item.subtitle}</p>}
          {item.isThumbnailOnly && !errorReason && (
            <p className="text-[11px] text-white/60">
              Saved thumbnail preview · Reselect original photos to download full resolution.
            </p>
          )}
        </div>

        <div className="flex items-center justify-between sm:justify-end gap-2">
          <div className="flex sm:hidden items-center gap-1.5">
            <button
              type="button"
              onClick={goPrev}
              disabled={index <= 0}
              className="min-h-[40px] px-3 bg-white/10 disabled:opacity-30 text-xs inline-flex items-center gap-1 cursor-pointer"
            >
              <ChevronLeft className="w-4 h-4" /> Prev
            </button>
            <button
              type="button"
              onClick={goNext}
              disabled={index >= items.length - 1}
              className="min-h-[40px] px-3 bg-white/10 disabled:opacity-30 text-xs inline-flex items-center gap-1 cursor-pointer"
            >
              Next <ChevronRight className="w-4 h-4" />
            </button>
          </div>
          {onSplitItem && (
            <button
              type="button"
              onClick={() => onSplitItem(item)}
              className="min-h-[40px] px-3 bg-white/10 hover:bg-white/20 text-xs inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Scissors className="w-3.5 h-3.5" /> Split out
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
