import 'dotenv/config';
import express, { type Request, type Response, type NextFunction } from 'express';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getApps, initializeApp, type App as AdminApp } from 'firebase-admin/app';
import { getAuth } from 'firebase-admin/auth';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';
const IS_PROD = process.env.NODE_ENV === 'production';
const OWNER_EMAIL = (process.env.OWNER_EMAIL || 'kaushaldabhi2005@gmail.com').trim().toLowerCase();

const LOCAL_ACCEL_HOST = '127.0.0.1';
const LOCAL_ACCEL_PORT = 8765;
const HEALTH_TIMEOUT_MS = 800;

function readProjectId(): string {
  if (process.env.FIREBASE_PROJECT_ID) return process.env.FIREBASE_PROJECT_ID.trim();
  const cfgPath = path.resolve(__dirname, 'firebase-applet-config.json');
  try {
    if (fs.existsSync(cfgPath)) {
      const parsed = JSON.parse(fs.readFileSync(cfgPath, 'utf8')) as { projectId?: string };
      if (parsed.projectId) return parsed.projectId.trim();
    }
  } catch {
    // ignore malformed config
  }
  return '';
}

const FIREBASE_PROJECT_ID = readProjectId();

let adminApp: AdminApp | null = null;
function getAdminApp(): AdminApp | null {
  if (adminApp) return adminApp;
  if (!FIREBASE_PROJECT_ID) return null;
  const existing = getApps();
  adminApp =
    existing.length > 0
      ? existing[0]
      : initializeApp({ projectId: FIREBASE_PROJECT_ID });
  return adminApp;
}

function normalizeIp(raw: string): string {
  let candidate = raw.trim();
  if (candidate.startsWith('::ffff:') && net.isIPv4(candidate.slice(7))) {
    candidate = candidate.slice(7);
  }
  return net.isIP(candidate) ? candidate : '';
}

function extractClientIp(req: Request): string {
  const xff = req.headers['x-forwarded-for'];
  if (typeof xff === 'string' && xff.trim().length > 0) {
    const first = normalizeIp(xff.split(',')[0] || '');
    if (first) return first;
  } else if (Array.isArray(xff) && xff.length > 0) {
    const first = normalizeIp((xff[0] || '').split(',')[0] || '');
    if (first) return first;
  }
  const xReal = req.headers['x-real-ip'];
  if (typeof xReal === 'string') {
    const real = normalizeIp(xReal);
    if (real) return real;
  }
  const socketIp = normalizeIp(req.socket.remoteAddress || '');
  return socketIp;
}

function createStaticBinaryHandler(
  baseRoot: string,
  folder: 'ort' | 'models' | 'ffmpeg',
  allowRe: RegExp
) {
  return (req: Request, res: Response, next: NextFunction) => {
    const clean = (req.path || '').split('?')[0];
    if (!allowRe.test(clean) || clean.includes('..') || clean.includes('\0')) {
      return next();
    }
    const baseDir = path.resolve(baseRoot, folder);
    const relative = clean.replace(/^\/+/, '');
    const filePath = path.resolve(baseDir, relative);
    if (!filePath.startsWith(baseDir + path.sep) || !fs.existsSync(filePath)) {
      res.status(404).type('text/plain; charset=utf-8').send(`Missing ${folder} asset: /${folder}${clean}`);
      return;
    }
    let stat: fs.Stats;
    try {
      stat = fs.statSync(filePath);
    } catch {
      res.status(404).type('text/plain; charset=utf-8').send(`Unreadable ${folder} asset: /${folder}${clean}`);
      return;
    }
    if (!stat.isFile()) {
      return next();
    }
    const ct = clean.endsWith('.wasm')
      ? 'application/wasm'
      : clean.endsWith('.mjs') || clean.endsWith('.js')
        ? 'text/javascript; charset=utf-8'
        : clean.endsWith('.json')
          ? 'application/json; charset=utf-8'
          : 'application/octet-stream';
    res.setHeader('Content-Type', ct);
    res.setHeader('Content-Length', String(stat.size));
    res.setHeader('Cache-Control', 'public, max-age=3600');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    fs.createReadStream(filePath).pipe(res);
  };
}

function sendOfflineHealth(res: Response): void {
  res.setHeader('Cache-Control', 'no-store');
  res.status(200).json({
    ok: false,
    offline: true,
    engine_ready: false,
    insightface_installed: false,
    providers: [],
    active_provider: 'browser',
    ffmpeg_installed: false,
    ffprobe_installed: false,
    missing: [],
    cache: { cached_files: 0 },
    runs_count: 0,
    resolutions: ['720p', '1080p', '1440p', '4k', 'vertical'],
  });
}

async function startServer(): Promise<void> {
  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  // Security + Cross-Origin Isolation headers (matches vite.config.ts)
  app.use((req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    if (process.env.VITE_COOP_COEP !== '0') {
      res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
      res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
      res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    }
    next();
  });

  // ---------------------------------------------------------------------------
  // Built-in API routes (never cached)
  // ---------------------------------------------------------------------------

  app.get('/api/health', (_req, res) => {
    const proxyReq = http.request(
      {
        hostname: LOCAL_ACCEL_HOST,
        port: LOCAL_ACCEL_PORT,
        path: '/api/health',
        method: 'GET',
        timeout: HEALTH_TIMEOUT_MS,
      },
      (proxyRes) => {
        res.setHeader('Cache-Control', 'no-store');
        res.status(proxyRes.statusCode ?? 200);
        if (proxyRes.headers['content-type']) {
          res.setHeader('Content-Type', String(proxyRes.headers['content-type']));
        }
        proxyRes.pipe(res, { end: true });
      }
    );
    proxyReq.on('timeout', () => {
      proxyReq.destroy();
    });
    proxyReq.on('error', () => {
      if (!res.headersSent) sendOfflineHealth(res);
    });
    proxyReq.end();
  });

  app.get('/api/client-ip', (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    if (req.headers['x-analytics-consent'] !== 'granted') {
      res.status(403).json({
        error: 'Analytics consent is required before reading the client IP address.',
      });
      return;
    }
    const ip = extractClientIp(req);
    res.status(200).json({ ip });
  });

  app.post('/api/owner/verify', async (req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    const authHeader = req.headers.authorization || '';
    const match = /^Bearer\s+(.+)$/i.exec(authHeader);
    if (!match) {
      res.status(401).json({ ok: false, error: 'Missing Authorization Bearer token.' });
      return;
    }
    const token = match[1].trim();
    if (!token || token.length > 8192) {
      res.status(401).json({ ok: false, error: 'Invalid Bearer token.' });
      return;
    }
    const fbAdmin = getAdminApp();
    if (!fbAdmin) {
      res.status(503).json({ ok: false, error: 'Server auth verification is not configured.' });
      return;
    }
    try {
      const decoded = await getAuth(fbAdmin).verifyIdToken(token);
      const email = typeof decoded.email === 'string' ? decoded.email.trim().toLowerCase() : '';
      const verified = decoded.email_verified === true;
      if (!verified) {
        res.status(403).json({
          ok: false,
          isOwner: false,
          error: 'Your account email must be verified to open the Owner Dashboard.',
        });
        return;
      }
      if (!email || email !== OWNER_EMAIL) {
        res.status(403).json({
          ok: false,
          isOwner: false,
          error: 'Access denied. This account is not the authorized app owner.',
        });
        return;
      }
      res.status(200).json({
        ok: true,
        isOwner: true,
        email: decoded.email,
        uid: decoded.uid,
      });
    } catch {
      res.status(401).json({
        ok: false,
        isOwner: false,
        error: 'Invalid or expired sign-in token. Please sign in again.',
      });
    }
  });

  // Explicit binary serving with real 404s (never SPA fallback)
  const assetRoot = IS_PROD ? path.resolve(__dirname, 'dist') : path.resolve(__dirname, 'public');
  app.use('/ort', createStaticBinaryHandler(assetRoot, 'ort', /^\/[a-zA-Z0-9._-]+\.(mjs|wasm)$/));
  app.use('/models', createStaticBinaryHandler(assetRoot, 'models', /\.(onnx|json|part\d+)$/i));
  app.use('/ffmpeg', createStaticBinaryHandler(assetRoot, 'ffmpeg', /^\/[a-zA-Z0-9._-]+\.(js|wasm)$/));

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR !== 'true',
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir, { index: false }));

    // Any remaining unknown /api/* route returns clean 404 JSON in production
    app.use('/api', (_req, res) => {
      res.setHeader('Cache-Control', 'no-store');
      res.status(404).json({ error: 'API endpoint not found.' });
    });

    // SPA fallback for client routes only (skip binary asset prefixes)
    app.get('*', (req, res) => {
      if (/^\/(ort|models|ffmpeg)\//.test(req.path)) {
        res.status(404).type('text/plain; charset=utf-8').send(`Missing asset: ${req.path}`);
        return;
      }
      const indexFile = path.resolve(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(503).send('Application build missing. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`FaceNest server listening on http://${HOST}:${PORT} (${IS_PROD ? 'production' : 'development'})`);
  });
}

void startServer().catch((err) => {
  console.error('Failed to start FaceNest server:', err);
  process.exit(1);
});
