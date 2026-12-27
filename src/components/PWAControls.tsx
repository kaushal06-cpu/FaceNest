import { useEffect, useState } from 'react';
import { Check, Download, Smartphone, WifiOff, X } from 'lucide-react';
import { publicAssetUrl } from '../utils/assetUrl';
import { ROYALTY_FREE_TRACKS } from '../data/royaltyFreeTracks';
import {
  isValidAssetResponse,
  OFFLINE_ASSETS_CACHE_NAME,
} from '../utils/engineAssets';

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed'; platform: string }>;
}

const OFFLINE_CACHE_NAME = OFFLINE_ASSETS_CACHE_NAME;

export const OFFLINE_ASSET_PATHS = [
  'models/det_500m.onnx',
  'models/w600k_mbf.onnx',
  'ort/ort-wasm-simd-threaded.mjs',
  'ort/ort-wasm-simd-threaded.wasm',
  'ort/ort-wasm-simd-threaded.jsep.mjs',
  'ort/ort-wasm-simd-threaded.jsep.wasm',
  'pdfjs/pdf.worker.min.mjs',
  ...ROYALTY_FREE_TRACKS.map((t) => t.assetPath),
];

export function usePWAInstall() {
  const [deferredPrompt, setDeferredPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isInstalled, setIsInstalled] = useState(false);
  const [isIOS, setIsIOS] = useState(false);

  useEffect(() => {
    const isStandalone =
      window.matchMedia('(display-mode: standalone)').matches ||
      (window.navigator as unknown as { standalone?: boolean }).standalone === true;
    setIsInstalled(isStandalone);

    const ua = window.navigator.userAgent.toLowerCase();
    setIsIOS(/iphone|ipad|ipod/.test(ua));

    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setDeferredPrompt(e as BeforeInstallPromptEvent);
    };
    const onInstalled = () => {
      setIsInstalled(true);
      setDeferredPrompt(null);
    };

    window.addEventListener('beforeinstallprompt', onBeforeInstall);
    window.addEventListener('appinstalled', onInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onBeforeInstall);
      window.removeEventListener('appinstalled', onInstalled);
    };
  }, []);

  const install = async () => {
    if (!deferredPrompt) return false;
    await deferredPrompt.prompt();
    const { outcome } = await deferredPrompt.userChoice;
    if (outcome === 'accepted') {
      setIsInstalled(true);
      setDeferredPrompt(null);
      return true;
    }
    return false;
  };

  return { isInstallable: Boolean(deferredPrompt), isInstalled, isIOS, install };
}

export function useOnlineStatus(): boolean {
  const [isOnline, setIsOnline] = useState(
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  useEffect(() => {
    const up = () => setIsOnline(true);
    const down = () => setIsOnline(false);
    window.addEventListener('online', up);
    window.addEventListener('offline', down);
    return () => {
      window.removeEventListener('online', up);
      window.removeEventListener('offline', down);
    };
  }, []);
  return isOnline;
}

export async function checkOfflineReady(): Promise<{ cached: number; total: number }> {
  if (typeof caches === 'undefined') return { cached: 0, total: OFFLINE_ASSET_PATHS.length };
  let cached = 0;
  try {
    for (const rel of OFFLINE_ASSET_PATHS) {
      const url = publicAssetUrl(rel);
      const hit = await caches.match(url);
      if (hit) {
        const check = await isValidAssetResponse(url, hit);
        if (check.ok) cached += 1;
      }
    }
  } catch {
    // ignore private browsing restrictions
  }
  return { cached, total: OFFLINE_ASSET_PATHS.length };
}

export async function cacheAllOfflineAssets(
  onProgress: (done: number, total: number, etaSeconds: number | null, current: string) => void,
  shouldCancel?: () => boolean
): Promise<{ cached: number; total: number; cancelled: boolean }> {
  if (typeof caches === 'undefined') {
    throw new Error('Offline caching is not supported in this browsing mode.');
  }
  const cache = await caches.open(OFFLINE_CACHE_NAME);
  const startMs = performance.now();
  let cached = 0;
  let cancelled = false;
  const total = OFFLINE_ASSET_PATHS.length;

  for (let i = 0; i < total; i++) {
    if (shouldCancel?.()) {
      cancelled = true;
      break;
    }
    const rel = OFFLINE_ASSET_PATHS[i];
    const url = publicAssetUrl(rel);
    const label = rel.split('/').pop() ?? rel;
    const existing = await caches.match(url);
    const existingValid = existing ? (await isValidAssetResponse(url, existing)).ok : false;
    if (!existingValid) {
      if (existing) {
        try {
          await cache.delete(url, { ignoreSearch: true });
        } catch {
          // ignore
        }
      }
      const resp = await fetch(url, { cache: 'reload' });
      const check = await isValidAssetResponse(url, resp);
      if (!check.ok) {
        throw new Error(`Could not save ${label} for offline use (${check.reason || 'invalid file'}).`);
      }
      await cache.put(url, resp.clone());
    }
    cached += 1;
    const elapsedSec = (performance.now() - startMs) / 1000;
    const rate = elapsedSec > 0.05 ? cached / elapsedSec : 0;
    const eta = rate > 0 ? Math.max(0, (total - cached) / rate) : null;
    onProgress(cached, total, eta, label);
  }
  return { cached, total, cancelled };
}

export function PWAInstallButton() {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showIOSGuide, setShowIOSGuide] = useState(false);

  if (isInstalled) return null;

  if (isInstallable) {
    return (
      <button
        type="button"
        onClick={install}
        className="px-2.5 py-1.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-[11px] uppercase tracking-[0.1em] font-medium inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
      >
        <Download className="w-3 h-3" />
        Install
      </button>
    );
  }

  if (isIOS) {
    return (
      <>
        <button
          type="button"
          onClick={() => setShowIOSGuide(true)}
          className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-[11px] uppercase tracking-[0.1em] font-medium inline-flex items-center gap-1 cursor-pointer whitespace-nowrap"
        >
          <Smartphone className="w-3 h-3" />
          Install
        </button>
        {showIOSGuide && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
            <div className="w-full max-w-sm fn-card p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="fn-serif text-xl font-medium">Install FaceNest</h2>
                <button
                  type="button"
                  onClick={() => setShowIOSGuide(false)}
                  aria-label="Close install instructions"
                  className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <p className="text-sm text-[var(--fn-muted)] leading-relaxed">
                1. Tap the <strong>Share</strong> button in Safari.
                <br />
                2. Scroll down and tap <strong>Add to Home Screen</strong>.
                <br />
                3. Open FaceNest anytime — even without internet.
              </p>
              <button
                type="button"
                onClick={() => setShowIOSGuide(false)}
                className="w-full py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
              >
                Got it
              </button>
            </div>
          </div>
        )}
      </>
    );
  }

  return null;
}

export function OfflineIndicator() {
  const isOnline = useOnlineStatus();
  const [offlineStatus, setOfflineStatus] = useState<{ cached: number; total: number } | null>(null);

  useEffect(() => {
    void checkOfflineReady().then(setOfflineStatus);
  }, [isOnline]);

  if (isOnline) return null;

  return (
    <div className="fixed bottom-4 left-4 z-40 flex items-center gap-2 px-3 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium border border-[var(--fn-ink)]/15 shadow-sm">
      <WifiOff className="w-3.5 h-3.5" />
      <span>
        Offline mode
        {offlineStatus && offlineStatus.cached === offlineStatus.total
          ? ' · Ready on device'
          : ' · Using saved files'}
      </span>
    </div>
  );
}

export function OfflineReadyBadge({
  onClickPrepare,
  preparing,
  cached,
  total,
}: {
  onClickPrepare: () => void;
  preparing: boolean;
  cached: number;
  total: number;
}) {
  const ready = total > 0 && cached >= total;
  return (
    <div className="flex items-center gap-2 text-xs">
      {ready ? (
        <span className="inline-flex items-center gap-1.5 text-[#2E7D4F] font-medium">
          <Check className="w-3.5 h-3.5" />
          Ready offline ({cached}/{total})
        </span>
      ) : (
        <button
          type="button"
          disabled={preparing}
          onClick={onClickPrepare}
          className="px-2.5 py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[var(--fn-ink)] text-[11px] font-medium cursor-pointer disabled:opacity-50"
        >
          {preparing ? `Saving for offline (${cached}/${total})...` : `Save for offline (${cached}/${total})`}
        </button>
      )}
    </div>
  );
}
