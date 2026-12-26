import { useEffect, useRef, useState } from 'react';
import { ImageOff, Loader2 } from 'lucide-react';
import {
  convertHeicBlobToJpeg,
  getUnpreviewableReason,
  isHeicFileOrName,
  releaseBlobUrl,
  retainBlobUrl,
} from '../utils/previewUtils';

interface ProgressiveThumbProps {
  /** Direct URL or JPEG data URL (takes priority if provided and valid). */
  src?: string | null;
  /** Optional Blob to lazily turn into a bounded ObjectURL only when near viewport. */
  blob?: Blob | null;
  /** Original filename (used for HEIC detection and readable fallback captions). */
  name: string;
  /** Explicit MIME type if known. */
  mimeType?: string;
  /** If already known to be non-previewable, skip decoding and show explanation. */
  knownError?: string | null;
  /** Alt text for accessibility. */
  alt?: string;
  /** Tailwind classes for the <img>. */
  className?: string;
  /** Show compact message in tight squares vs full text in larger cards. */
  compact?: boolean;
  /** Load immediately without waiting for IntersectionObserver (e.g. above-the-fold cards). */
  eager?: boolean;
  /** Optional face crop focus point when displaying a full photo as a portrait. */
  objectPosition?: string;
  /** Extra label to show inside fallback (e.g. initials). */
  fallbackLabel?: string;
}

/**
 * Memory-safe, lazy-loading thumbnail for mobile & desktop browsers.
 * - Uses IntersectionObserver so hundreds of photos do not decode or freeze a phone.
 * - Uses a bounded LRU ObjectURL cache instead of creating all URLs upfront.
 * - Automatically attempts HEIC -> JPEG conversion if native decoding fails.
 * - Never renders a blank box: always explains why a file cannot be displayed.
 */
export function ProgressiveThumb({
  src,
  blob,
  name,
  mimeType,
  knownError,
  alt,
  className = 'w-full h-full object-cover',
  compact = false,
  eager = false,
  objectPosition,
  fallbackLabel,
}: ProgressiveThumbProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [inView, setInView] = useState(eager);
  const [resolvedUrl, setResolvedUrl] = useState<string>('');
  const [converting, setConverting] = useState(false);
  const [errorReason, setErrorReason] = useState<string | null>(knownError ?? null);
  const triedHeicRef = useRef(false);
  const activeBlobRef = useRef<Blob | null>(null);

  useEffect(() => {
    setErrorReason(knownError ?? null);
    triedHeicRef.current = false;
  }, [src, blob, knownError, name]);

  useEffect(() => {
    if (eager || inView) return;
    const node = hostRef.current;
    if (!node || typeof IntersectionObserver === 'undefined') {
      setInView(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setInView(true);
          observer.disconnect();
        }
      },
      { rootMargin: '260px 0px' }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [eager, inView]);

  useEffect(() => {
    if (!inView) return;
    if (knownError) {
      setResolvedUrl('');
      setErrorReason(knownError);
      return;
    }
    if (src) {
      setResolvedUrl(src);
      return;
    }
    if (!blob || blob.size === 0) {
      setResolvedUrl('');
      setErrorReason('Preview not saved for this item.');
      return;
    }

    let cancelled = false;
    const attachBlob = (b: Blob) => {
      if (activeBlobRef.current && activeBlobRef.current !== b) {
        releaseBlobUrl(activeBlobRef.current);
      }
      activeBlobRef.current = b;
      const u = retainBlobUrl(b);
      if (!cancelled) setResolvedUrl(u);
    };

    const mime = blob.type || mimeType || '';
    // On browsers that cannot natively decode HEIC, convert immediately once visible
    if (isHeicFileOrName({ name, mimeType: mime })) {
      // First try native URL quickly on Safari/iOS; if onError fires, handleImgError converts via heic2any.
      attachBlob(blob);
    } else {
      attachBlob(blob);
    }

    return () => {
      cancelled = true;
      if (activeBlobRef.current) {
        releaseBlobUrl(activeBlobRef.current);
        activeBlobRef.current = null;
      }
    };
  }, [inView, src, blob, name, mimeType, knownError]);

  const handleImgError = () => {
    const canConvertHeic =
      blob &&
      blob.size > 0 &&
      !triedHeicRef.current &&
      isHeicFileOrName({ name, mimeType: blob.type || mimeType });

    if (canConvertHeic && blob) {
      triedHeicRef.current = true;
      setConverting(true);
      void convertHeicBlobToJpeg(blob, 0.76).then((converted) => {
        setConverting(false);
        if (converted) {
          if (activeBlobRef.current) releaseBlobUrl(activeBlobRef.current);
          activeBlobRef.current = converted;
          setResolvedUrl(retainBlobUrl(converted));
          setErrorReason(null);
        } else {
          setResolvedUrl('');
          setErrorReason(getUnpreviewableReason(name, blob.type || mimeType, true));
        }
      });
      return;
    }

    setResolvedUrl('');
    setErrorReason(getUnpreviewableReason(name, mimeType || blob?.type, triedHeicRef.current));
  };

  if (errorReason) {
    return (
      <div
        ref={hostRef}
        title={errorReason}
        className="w-full h-full bg-[var(--fn-surface)] text-[var(--fn-muted)] flex flex-col items-center justify-center p-1.5 text-center gap-1 select-none"
      >
        {fallbackLabel && !isHeicFileOrName({ name, mimeType }) ? (
          <span className="fn-serif text-lg text-[var(--fn-muted)] leading-none">{fallbackLabel}</span>
        ) : (
          <ImageOff className={compact ? 'w-3.5 h-3.5 shrink-0' : 'w-5 h-5 shrink-0'} />
        )}
        {compact ? (
          <span className="text-[9px] leading-tight line-clamp-2 break-words">
            {isHeicFileOrName({ name, mimeType }) ? 'HEIC unavailable' : 'No preview'}
          </span>
        ) : (
          <>
            <span className="text-[10px] font-medium text-[var(--fn-ink)] line-clamp-1 break-all max-w-full">
              {name}
            </span>
            <span className="text-[9px] leading-snug line-clamp-3">
              {isHeicFileOrName({ name, mimeType })
                ? 'HEIC preview not supported here — convert to JPG.'
                : errorReason}
            </span>
          </>
        )}
      </div>
    );
  }

  return (
    <div ref={hostRef} className="w-full h-full bg-[var(--fn-surface)] flex items-center justify-center overflow-hidden">
      {converting ? (
        <div className="flex flex-col items-center gap-1 text-[var(--fn-muted)] p-1 text-center">
          <Loader2 className="w-4 h-4 animate-spin" />
          {!compact && <span className="text-[9px]">Converting HEIC…</span>}
        </div>
      ) : resolvedUrl ? (
        <img
          src={resolvedUrl}
          alt={alt ?? name}
          loading={eager ? 'eager' : 'lazy'}
          decoding="async"
          onError={handleImgError}
          className={className}
          style={objectPosition ? { objectPosition } : undefined}
        />
      ) : (
        <div className="w-full h-full bg-[var(--fn-surface)] animate-pulse" aria-hidden="true" />
      )}
    </div>
  );
}
