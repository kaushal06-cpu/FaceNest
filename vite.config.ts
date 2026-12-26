import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import http from 'http';
import path from 'path';
import {defineConfig} from 'vite';

const BACKEND_HOST = '127.0.0.1';
const BACKEND_PORT = 8765;

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Quietly proxies /api/* to the local FastAPI backend when running on 127.0.0.1:8765,
      // and returns a clean offline JSON response when the backend is not started (no ECONNREFUSED noise).
      {
        name: 'facenest-local-api-proxy',
        apply: 'serve',
        configureServer(server) {
          server.middlewares.use('/api', (req, res) => {
            const urlPath = `/api${req.url ?? ''}`;
            const isHealth = (req.url ?? '').split('?')[0] === '/health';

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
                timeout: 1500,
              },
              (proxyRes) => {
                res.writeHead(proxyRes.statusCode ?? 502, proxyRes.headers);
                proxyRes.pipe(res, {end: true});
              }
            );

            proxyReq.on('timeout', () => {
              proxyReq.destroy(new Error('timeout'));
            });

            proxyReq.on('error', () => {
              if (res.headersSent) {
                res.end();
                return;
              }
              res.setHeader('Content-Type', 'application/json');
              if (isHealth) {
                res.writeHead(200);
                res.end(
                  JSON.stringify({
                    ok: false,
                    offline: true,
                    engine_ready: false,
                    insightface_installed: false,
                    providers: [],
                    active_provider: 'not running',
                    ffmpeg_installed: false,
                    ffprobe_installed: false,
                    missing: [
                      'FastAPI backend not running (run: python3 start_facenest.py)',
                      'insightface / onnxruntime (installed by startup script)',
                      'opencv-python / pillow / numpy (installed by startup script)',
                      'FFmpeg + ffprobe (required for video & MP4 export)',
                    ],
                    cache: {cached_files: 0},
                    runs_count: 0,
                    resolutions: ['720p', '1080p', '1440p', '4k', 'vertical'],
                  })
                );
              } else {
                res.writeHead(503);
                res.end(
                  JSON.stringify({
                    detail:
                      'Local Python backend is not running. Start it with: python3 start_facenest.py',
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
    optimizeDeps: {
      include: ['react', 'react-dom', 'react-dom/client', 'lucide-react'],
    },
    resolve: {
      dedupe: ['react', 'react-dom'],
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
