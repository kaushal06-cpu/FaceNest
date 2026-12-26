import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import http from 'http';
import path from 'path';
import {defineConfig} from 'vite';
import {VitePWA} from 'vite-plugin-pwa';

const BACKEND_HOST = '127.0.0.1';
const BACKEND_PORT = 8765;
const DEFAULT_PROXY_TIMEOUT_MS = 1500;

function isInteractiveOrLongRoute(pathname: string): boolean {
  return (
    pathname.startsWith('/pick-') ||
    pathname === '/save-file' ||
    pathname.startsWith('/system/pick-') ||
    pathname === '/system/save-file' ||
    pathname === '/uploads' ||
    pathname.endsWith('/download-zip') ||
    pathname === '/make-video' ||
    pathname === '/contact-sheet-pdf' ||
    pathname.endsWith('/export-video')
  );
}

export default defineConfig(() => {
  const basePath = process.env.VITE_BASE_PATH || (process.env.GITHUB_ACTIONS ? '/FaceNest/' : '/');
  return {
    base: basePath,
    plugins: [
      react(),
      tailwindcss(),
      VitePWA({
        registerType: 'prompt',
        includeAssets: [
          'icon.svg',
          'apple-touch-icon.png',
          'pwa-192x192.png',
          'pwa-512x512.png',
          'pwa-maskable-512x512.png',
        ],
        manifest: {
          id: basePath,
          name: 'FaceNest — Offline Photo Archive',
          short_name: 'FaceNest',
          description:
            'Sort photos, PDF pages, and video frames by person privately on your device — works online or offline.',
          theme_color: '#FBF9F5',
          background_color: '#FBF9F5',
          display: 'standalone',
          start_url: basePath,
          scope: basePath,
          icons: [
            {
              src: `${basePath}pwa-192x192.png`,
              sizes: '192x192',
              type: 'image/png',
              purpose: 'any',
            },
            {
              src: `${basePath}pwa-512x512.png`,
              sizes: '512x512',
              type: 'image/png',
              purpose: 'any',
            },
            {
              src: `${basePath}pwa-maskable-512x512.png`,
              sizes: '512x512',
              type: 'image/png',
              purpose: 'maskable',
            },
          ],
        },
        workbox: {
          maximumFileSizeToCacheInBytes: 40 * 1024 * 1024,
          navigateFallbackDenylist: [/^\/models\//, /^\/ort\//, /^\/ffmpeg\//, /^\/pdfjs\//, /^\/audio\//, /^\/api\//],
          globPatterns: ['**/*.{js,css,html,ico,png,svg,woff,woff2,mjs,mp3}'],
          globIgnores: ['**/ort/*.wasm', '**/models/*.onnx', '**/models/w600k_r50/**', '**/ffmpeg/*.wasm', '**/ffmpeg/*.js'],
          runtimeCaching: [
            {
              urlPattern: /\/models\/.*\.onnx$/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'facenest-offline-models-v2',
                expiration: {
                  maxEntries: 6,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {statuses: [0, 200]},
                plugins: [
                  {
                    cacheWillUpdate: async ({response}) => {
                      const ct = (response.headers.get('content-type') || '').toLowerCase();
                      return ct.includes('text/html') ? null : response;
                    },
                  },
                ],
              },
            },
            {
              urlPattern: /\/models\/w600k_r50\/.*$/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'facenest-offline-models-r50-v1',
                expiration: {
                  maxEntries: 8,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {statuses: [0, 200]},
                plugins: [
                  {
                    cacheWillUpdate: async ({response}) => {
                      const ct = (response.headers.get('content-type') || '').toLowerCase();
                      return ct.includes('text/html') ? null : response;
                    },
                  },
                ],
              },
            },
            {
              urlPattern: /\/ort\/.*\.(wasm|mjs)$/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'facenest-offline-runtime-v2',
                expiration: {
                  maxEntries: 10,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {statuses: [0, 200]},
                plugins: [
                  {
                    cacheWillUpdate: async ({response}) => {
                      const ct = (response.headers.get('content-type') || '').toLowerCase();
                      return ct.includes('text/html') ? null : response;
                    },
                  },
                ],
              },
            },
            {
              urlPattern: /\/ffmpeg\/.*\.(wasm|js)$/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'facenest-offline-ffmpeg-v1',
                expiration: {
                  maxEntries: 6,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {statuses: [0, 200]},
                plugins: [
                  {
                    cacheWillUpdate: async ({response}) => {
                      const ct = (response.headers.get('content-type') || '').toLowerCase();
                      return ct.includes('text/html') ? null : response;
                    },
                  },
                ],
              },
            },
            {
              urlPattern: /\/pdfjs\/.*\.mjs$/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'facenest-offline-pdf-v2',
                expiration: {
                  maxEntries: 4,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {statuses: [0, 200]},
              },
            },
            {
              urlPattern: /\/audio\/.*\.mp3$/i,
              handler: 'CacheFirst',
              options: {
                cacheName: 'facenest-offline-audio-v2',
                expiration: {
                  maxEntries: 10,
                  maxAgeSeconds: 60 * 60 * 24 * 365,
                },
                cacheableResponse: {statuses: [0, 200]},
              },
            },
          ],
        },
        devOptions: {
          enabled: true,
          type: 'module',
        },
      }),
      // Serve local onnxruntime-web worker scripts (.mjs/.wasm) and ONNX models directly in dev
      // with explicit binary MIME types and real 404s (never SPA index.html fallback).
      {
        name: 'facenest-serve-ort-assets',
        apply: 'serve',
        configureServer(server) {
          server.middlewares.use('/ort', (req, res, next) => {
            const clean = (req.url ?? '').split('?')[0];
            if (!/^\/[a-zA-Z0-9._-]+\.(mjs|wasm)$/.test(clean)) return next();
            const filePath = path.resolve(__dirname, 'public', 'ort', clean.slice(1));
            if (!fs.existsSync(filePath)) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'text/plain; charset=utf-8');
              res.end(`Missing ORT asset: /ort${clean}`);
              return;
            }
            res.setHeader(
              'Content-Type',
              clean.endsWith('.wasm') ? 'application/wasm' : 'text/javascript; charset=utf-8'
            );
            res.setHeader('Cache-Control', 'public, max-age=3600');
            fs.createReadStream(filePath).pipe(res);
          });
          server.middlewares.use('/models', (req, res, next) => {
            const clean = (req.url ?? '').split('?')[0];
            if (!/^\/[a-zA-Z0-9._/-]+$/.test(clean) || clean.includes('..')) return next();
            if (!/\.(onnx|json|part\d+)$/i.test(clean)) return next();
            const filePath = path.resolve(__dirname, 'public', 'models', clean.slice(1));
            const modelsRoot = path.resolve(__dirname, 'public', 'models');
            if (!filePath.startsWith(modelsRoot + path.sep) || !fs.existsSync(filePath)) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'text/plain; charset=utf-8');
              res.end(`Missing model asset: /models${clean}`);
              return;
            }
            const stat = fs.statSync(filePath);
            res.setHeader(
              'Content-Type',
              clean.endsWith('.json') ? 'application/json; charset=utf-8' : 'application/octet-stream'
            );
            res.setHeader('Content-Length', String(stat.size));
            res.setHeader('Cache-Control', 'public, max-age=3600');
            fs.createReadStream(filePath).pipe(res);
          });
          server.middlewares.use('/ffmpeg', (req, res, next) => {
            const clean = (req.url ?? '').split('?')[0];
            if (!/^\/[a-zA-Z0-9._-]+\.(js|wasm)$/.test(clean)) return next();
            const filePath = path.resolve(__dirname, 'public', 'ffmpeg', clean.slice(1));
            if (!fs.existsSync(filePath)) {
              res.statusCode = 404;
              res.setHeader('Content-Type', 'text/plain; charset=utf-8');
              res.end(`Missing FFmpeg asset: /ffmpeg${clean}`);
              return;
            }
            const stat = fs.statSync(filePath);
            res.setHeader(
              'Content-Type',
              clean.endsWith('.wasm') ? 'application/wasm' : 'text/javascript; charset=utf-8'
            );
            res.setHeader('Content-Length', String(stat.size));
            res.setHeader('Cache-Control', 'public, max-age=3600');
            fs.createReadStream(filePath).pipe(res);
          });
        },
      },
      // Quietly proxies /api/* to the optional local accelerator when running on 127.0.0.1:8765,
      // and returns a clean fallback JSON when not running (no ECONNREFUSED noise).
      // Interactive picker / long upload routes intentionally have NO short timeout.
      {
        name: 'facenest-local-api-proxy',
        apply: 'serve',
        configureServer(server) {
          server.middlewares.use('/api', (req, res) => {
            const rawReqUrl = req.url ?? '';
            const pathname = rawReqUrl.split('?')[0];
            const urlPath = `/api${rawReqUrl}`;
            const isHealth = pathname === '/health';
            const isPicker = isInteractiveOrLongRoute(pathname);
            let timedOut = false;

            const proxyReq = http.request(
              {
                hostname: BACKEND_HOST,
                port: BACKEND_PORT,
                path: urlPath,
                method: req.method,
                headers: {
                  ...req.headers,
                  host: `${BACKEND_HOST}:${BACKEND_PORT}`,
                },
                ...(isPicker ? {} : {timeout: DEFAULT_PROXY_TIMEOUT_MS}),
              },
              (proxyRes) => {
                res.writeHead(proxyRes.statusCode ?? 502, proxyRes.headers);
                proxyRes.pipe(res, {end: true});
              }
            );

            if (isPicker) {
              // Ensure Node HTTP socket has no implicit idle timeout while user interacts with native dialog.
              proxyReq.setTimeout(0);
              req.setTimeout?.(0);
              res.setTimeout?.(0);
            } else {
              proxyReq.on('timeout', () => {
                timedOut = true;
                proxyReq.destroy(new Error(`Backend request timed out after ${DEFAULT_PROXY_TIMEOUT_MS} ms.`));
              });
            }

            proxyReq.on('error', (err: NodeJS.ErrnoException) => {
              if (res.headersSent) {
                res.end();
                return;
              }
              res.setHeader('Content-Type', 'application/json');
              const isConnRefused = err?.code === 'ECONNREFUSED';

              if (isHealth && (isConnRefused || timedOut)) {
                res.writeHead(200);
                res.end(
                  JSON.stringify({
                    ok: false,
                    offline: true,
                    engine_ready: false,
                    insightface_installed: false,
                    providers: [],
                    active_provider: 'browser',
                    ffmpeg_installed: false,
                    ffprobe_installed: false,
                    missing: [],
                    cache: {cached_files: 0},
                    runs_count: 0,
                    resolutions: ['720p', '1080p', '1440p', '4k', 'vertical'],
                  })
                );
              } else if (isConnRefused) {
                res.writeHead(503);
                res.end(
                  JSON.stringify({
                    detail: 'Optional local accelerator is unavailable.',
                  })
                );
              } else if (timedOut) {
                res.writeHead(504);
                res.end(
                  JSON.stringify({
                    detail: `Local backend did not respond within ${DEFAULT_PROXY_TIMEOUT_MS} ms on /api${pathname}.`,
                  })
                );
              } else {
                res.writeHead(502);
                res.end(
                  JSON.stringify({
                    detail: `Proxy error calling /api${pathname}: ${err?.message || 'unknown error'}`,
                  })
                );
              }
            });

            req.pipe(proxyReq, {end: true});
          });
        },
      },
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
    ],
    // Pre-bundle pre-installed React hook libraries at boot so lazy discovery
    // with HMR disabled cannot split React across mismatched .vite/deps hashes.
    worker: {
      format: 'es',
    },
    optimizeDeps: {
      include: ['react', 'react-dom', 'react-dom/client', 'lucide-react'],
      exclude: ['onnxruntime-web', '@ffmpeg/ffmpeg', '@ffmpeg/core'],
    },
    resolve: {
      dedupe: ['react', 'react-dom'],
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      host: '0.0.0.0',
      port: 3000,
      allowedHosts: true,
      ...(process.env.VITE_COOP_COEP === '1'
        ? {
            headers: {
              'Cross-Origin-Opener-Policy': 'same-origin',
              'Cross-Origin-Embedder-Policy': 'require-corp',
              'Cross-Origin-Resource-Policy': 'same-origin',
            },
          }
        : {}),
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
    preview: {
      host: '0.0.0.0',
      port: 4173,
      ...(process.env.VITE_COOP_COEP === '1'
        ? {
            headers: {
              'Cross-Origin-Opener-Policy': 'same-origin',
              'Cross-Origin-Embedder-Policy': 'require-corp',
              'Cross-Origin-Resource-Policy': 'same-origin',
            },
          }
        : {}),
    },
  };
});
