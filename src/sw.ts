/// <reference lib="webworker" />
import { CacheableResponsePlugin } from 'workbox-cacheable-response';
import { ExpirationPlugin } from 'workbox-expiration';
import { cleanupOutdatedCaches, matchPrecache, precache } from 'workbox-precaching';
import { CacheFirst } from 'workbox-strategies';
import {
  isValidAssetResponse,
  scrubPoisonedEngineCaches,
  STALE_CACHE_NAMES,
  SW_FFMPEG_CACHE_NAME,
  SW_MODELS_CACHE_NAME,
  SW_RUNTIME_CACHE_NAME,
} from './utils/engineAssets';

declare let self: ServiceWorkerGlobalScope & {
  __WB_MANIFEST: Array<{ url: string; revision: string | null }>;
};

const COOP_HEADER = 'same-origin';
const COEP_HEADER = 'require-corp';
const CORP_HEADER = 'same-origin';

const NULL_BODY_STATUSES = new Set([101, 204, 205, 304]);

/**
 * Adds COOP / COEP (`require-corp`) / CORP headers so SharedArrayBuffer and
 * multi-threaded ONNX Runtime WASM work on GitHub Pages (including Safari 15.2+).
 * Safely leaves opaque/error responses untouched and clears `redirected` for
 * Safari navigation compatibility.
 */
function withIsolationHeaders(response: Response): Response {
  if (
    !response ||
    response.status === 0 ||
    response.type === 'opaque' ||
    response.type === 'opaqueredirect' ||
    response.type === 'error'
  ) {
    return response;
  }

  if (
    !response.redirected &&
    response.headers.get('Cross-Origin-Opener-Policy') === COOP_HEADER &&
    response.headers.get('Cross-Origin-Embedder-Policy') === COEP_HEADER &&
    response.headers.get('Cross-Origin-Resource-Policy') === CORP_HEADER
  ) {
    return response;
  }

  try {
    const headers = new Headers(response.headers);
    headers.set('Cross-Origin-Opener-Policy', COOP_HEADER);
    headers.set('Cross-Origin-Embedder-Policy', COEP_HEADER);
    headers.set('Cross-Origin-Resource-Policy', CORP_HEADER);

    const body = NULL_BODY_STATUSES.has(response.status) ? null : response.body;
    return new Response(body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  } catch {
    return response;
  }
}

const validateBinaryPlugin = {
  cacheWillUpdate: async ({ request, response }: { request: Request; response: Response }) => {
    const check = await isValidAssetResponse(request.url, response);
    return check.ok ? response : null;
  },
};

// Wait cleanly for the next navigation or explicit SKIP_WAITING message so active
// Sort / Find People scans are never interrupted or auto-refreshed.
self.addEventListener('activate', (event: ExtendableEvent) => {
  event.waitUntil(
    (async () => {
      for (const oldName of STALE_CACHE_NAMES) {
        try {
          await caches.delete(oldName);
        } catch {
          // ignore
        }
      }
      await scrubPoisonedEngineCaches();
      await self.clients.claim();
    })()
  );
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') {
    void self.skipWaiting();
  }
});

cleanupOutdatedCaches();
// Precache without attaching a competing Workbox fetch listener so EVERY response
// passes through our single isolation-header wrapper below.
precache(self.__WB_MANIFEST || []);

const ASSET_STRATEGIES: Array<{ pattern: RegExp; cacheName: string; strategy: CacheFirst }> = [
  {
    pattern: /\/models\/.*\.onnx$/i,
    cacheName: SW_MODELS_CACHE_NAME,
    strategy: new CacheFirst({
      cacheName: SW_MODELS_CACHE_NAME,
      plugins: [
        new ExpirationPlugin({ maxEntries: 6, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [200] }),
        validateBinaryPlugin,
      ],
    }),
  },
  {
    pattern: /\/models\/w600k_r50\/.*$/i,
    cacheName: 'facenest-offline-models-r50-v2',
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-models-r50-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 8, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [200] }),
        validateBinaryPlugin,
      ],
    }),
  },
  {
    pattern: /\/ort\/.*\.(wasm|mjs)$/i,
    cacheName: SW_RUNTIME_CACHE_NAME,
    strategy: new CacheFirst({
      cacheName: SW_RUNTIME_CACHE_NAME,
      plugins: [
        new ExpirationPlugin({ maxEntries: 10, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [200] }),
        validateBinaryPlugin,
      ],
    }),
  },
  {
    pattern: /\/ffmpeg\/.*\.(wasm|js)$/i,
    cacheName: SW_FFMPEG_CACHE_NAME,
    strategy: new CacheFirst({
      cacheName: SW_FFMPEG_CACHE_NAME,
      plugins: [
        new ExpirationPlugin({ maxEntries: 6, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [200] }),
        validateBinaryPlugin,
      ],
    }),
  },
  {
    pattern: /\/pdfjs\/.*\.mjs$/i,
    cacheName: 'facenest-offline-pdf-v2',
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-pdf-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 4, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [200] }),
        validateBinaryPlugin,
      ],
    }),
  },
  {
    pattern: /\/audio\/.*\.mp3$/i,
    cacheName: 'facenest-offline-audio-v2',
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-audio-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 60, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [200] }),
      ],
    }),
  },
];

// Single fetch handler ensures EVERY same-origin response (navigations, precached assets,
// workers, .mjs/.wasm/.onnx runtime-cached files, and live fetches) carries COOP/COEP/CORP
// headers on GitHub Pages and Safari 15.2+.
self.addEventListener('fetch', (event: FetchEvent) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  // Safari workaround: skip `only-if-cached` cross-origin requests.
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return;

  let url: URL;
  try {
    url = new URL(request.url);
  } catch {
    return;
  }
  if (url.origin !== self.location.origin) return;

  // 1. Runtime-cached heavy assets (models, ORT WASM/MJS, FFmpeg, PDF.js, audio).
  for (const entry of ASSET_STRATEGIES) {
    if (entry.pattern.test(url.pathname)) {
      const isBinaryValidated =
        entry.cacheName === SW_MODELS_CACHE_NAME ||
        entry.cacheName === SW_RUNTIME_CACHE_NAME ||
        entry.cacheName === SW_FFMPEG_CACHE_NAME ||
        entry.cacheName === 'facenest-offline-models-r50-v2';

      event.respondWith(
        (async () => {
          const resp = await entry.strategy.handle({ event, request });
          if (isBinaryValidated) {
            const check = await isValidAssetResponse(request.url, resp);
            if (!check.ok) {
              // Evict ONLY the bad cached entry and retry once from network bypassing cache.
              try {
                const c = await caches.open(entry.cacheName);
                await c.delete(request, { ignoreSearch: true });
              } catch {
                // ignore
              }
              try {
                const nonce = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
                const retryUrl = `${request.url}${request.url.includes('?') ? '&' : '?'}fnretry=${nonce}`;
                const fresh = await fetch(retryUrl, { cache: 'no-store' });
                const freshCheck = await isValidAssetResponse(request.url, fresh);
                if (freshCheck.ok) {
                  try {
                    const c = await caches.open(entry.cacheName);
                    await c.put(request, fresh.clone());
                  } catch {
                    // ignore
                  }
                }
                return withIsolationHeaders(fresh);
              } catch {
                return withIsolationHeaders(resp);
              }
            }
          }
          return withIsolationHeaders(resp);
        })()
      );
      return;
    }
  }

  // Never intercept API proxy routes.
  const scopePath = new URL(self.registration.scope).pathname.replace(/\/$/, '');
  const relPath =
    scopePath && url.pathname.startsWith(scopePath)
      ? url.pathname.slice(scopePath.length) || '/'
      : url.pathname;
  if (relPath.startsWith('/api/')) return;

  event.respondWith(
    (async () => {
      // 2. Precached app shell and static assets (instant offline load with isolation headers).
      const precached = await matchPrecache(request);
      if (precached) {
        return withIsolationHeaders(precached);
      }

      // 3. Navigation requests: fetch from network, falling back to precached index.html offline.
      if (request.mode === 'navigate') {
        try {
          const resp = await fetch(request);
          return withIsolationHeaders(resp);
        } catch {
          const fallback = await matchPrecache('index.html');
          if (fallback) return withIsolationHeaders(fallback);
          return new Response('Offline', { status: 503, statusText: 'Offline' });
        }
      }

      // 4. All other same-origin subresources (workers, scripts, chunks, fonts, etc.).
      const netResp = await fetch(request);
      return withIsolationHeaders(netResp);
    })()
  );
});
