/// <reference lib="webworker" />
import { clientsClaim } from 'workbox-core';
import { CacheableResponsePlugin } from 'workbox-cacheable-response';
import { ExpirationPlugin } from 'workbox-expiration';
import { cleanupOutdatedCaches, matchPrecache, precache } from 'workbox-precaching';
import { CacheFirst } from 'workbox-strategies';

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

const rejectHtmlPlugin = {
  cacheWillUpdate: async ({ response }: { response: Response }) => {
    const ct = (response.headers.get('content-type') || '').toLowerCase();
    return ct.includes('text/html') ? null : response;
  },
};

// Activate immediately so cross-origin isolation takes effect on the very next reload.
self.skipWaiting();
clientsClaim();

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'SKIP_WAITING') {
    void self.skipWaiting();
  }
});

cleanupOutdatedCaches();
// Precache without attaching a competing Workbox fetch listener so EVERY response
// passes through our single isolation-header wrapper below.
precache(self.__WB_MANIFEST || []);

const ASSET_STRATEGIES: Array<{ pattern: RegExp; strategy: CacheFirst }> = [
  {
    pattern: /\/models\/.*\.onnx$/i,
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-models-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 6, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [0, 200] }),
        rejectHtmlPlugin,
      ],
    }),
  },
  {
    pattern: /\/models\/w600k_r50\/.*$/i,
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-models-r50-v1',
      plugins: [
        new ExpirationPlugin({ maxEntries: 8, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [0, 200] }),
        rejectHtmlPlugin,
      ],
    }),
  },
  {
    pattern: /\/ort\/.*\.(wasm|mjs)$/i,
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-runtime-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 10, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [0, 200] }),
        rejectHtmlPlugin,
      ],
    }),
  },
  {
    pattern: /\/ffmpeg\/.*\.(wasm|js)$/i,
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-ffmpeg-v1',
      plugins: [
        new ExpirationPlugin({ maxEntries: 6, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [0, 200] }),
        rejectHtmlPlugin,
      ],
    }),
  },
  {
    pattern: /\/pdfjs\/.*\.mjs$/i,
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-pdf-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 4, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [0, 200] }),
      ],
    }),
  },
  {
    pattern: /\/audio\/.*\.mp3$/i,
    strategy: new CacheFirst({
      cacheName: 'facenest-offline-audio-v2',
      plugins: [
        new ExpirationPlugin({ maxEntries: 10, maxAgeSeconds: 60 * 60 * 24 * 365 }),
        new CacheableResponsePlugin({ statuses: [0, 200] }),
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
      event.respondWith(
        entry.strategy.handle({ event, request }).then((resp) => withIsolationHeaders(resp))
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
