/**
 * Shared validation and targeted cache-recovery helpers for FaceNest's
 * bundled WebAssembly runtimes (.wasm), ONNX models (.onnx), and worker scripts (.mjs/.js).
 *
 * Guarantees that HTML fallbacks, "Missing ..." text 404 replies, opaque responses,
 * or truncated downloads are never cached or executed as WebAssembly/models, and
 * clears ONLY invalid engine/model cache entries (never user results or history).
 */

export const ENGINE_MODEL_CACHE_NAME = 'facenest-onnx-models-v3';
export const SW_MODELS_CACHE_NAME = 'facenest-offline-models-v3';
export const SW_RUNTIME_CACHE_NAME = 'facenest-offline-runtime-v3';
export const SW_FFMPEG_CACHE_NAME = 'facenest-offline-ffmpeg-v2';
export const OFFLINE_ASSETS_CACHE_NAME = 'facenest-offline-assets-v3';

export const STALE_CACHE_NAMES = [
  'facenest-onnx-models-v1',
  'facenest-onnx-models-v2',
  'facenest-offline-models-v1',
  'facenest-offline-models-v2',
  'facenest-offline-runtime-v1',
  'facenest-offline-runtime-v2',
  'facenest-offline-assets-v1',
  'facenest-offline-assets-v2',
  'facenest-offline-ffmpeg-v1',
];

export const ACTIVE_ENGINE_CACHE_NAMES = [
  ENGINE_MODEL_CACHE_NAME,
  SW_MODELS_CACHE_NAME,
  SW_RUNTIME_CACHE_NAME,
  SW_FFMPEG_CACHE_NAME,
  OFFLINE_ASSETS_CACHE_NAME,
];

export type EngineAssetKind = 'wasm' | 'onnx' | 'script' | 'other';

export function getExpectedAssetKind(urlOrPath: string): EngineAssetKind {
  const clean = urlOrPath.split('?')[0].split('#')[0].toLowerCase();
  if (clean.endsWith('.wasm')) return 'wasm';
  if (clean.endsWith('.onnx') || /\.part\d+$/.test(clean)) return 'onnx';
  if (clean.endsWith('.mjs') || clean.endsWith('.js')) return 'script';
  return 'other';
}

export function hasWasmMagic(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x00 &&
    bytes[1] === 0x61 &&
    bytes[2] === 0x73 &&
    bytes[3] === 0x6d
  );
}

export function isPoisonedTextHead(bytes: Uint8Array): boolean {
  if (bytes.byteLength === 0) return true;
  const len = Math.min(64, bytes.byteLength);
  let text = '';
  for (let i = 0; i < len; i++) {
    text += String.fromCharCode(bytes[i]);
  }
  const lower = text.trimStart().toLowerCase();
  return (
    lower.startsWith('<!doctype') ||
    lower.startsWith('<html') ||
    lower.startsWith('missing ') ||
    lower.startsWith('not found') ||
    lower.startsWith('error:') ||
    lower.startsWith('404')
  );
}

export function isValidAssetHead(
  urlOrPath: string,
  headBytes: Uint8Array,
  totalLength?: number
): { ok: boolean; reason?: string } {
  const kind = getExpectedAssetKind(urlOrPath);
  if (headBytes.byteLength === 0) {
    return { ok: false, reason: 'Empty file received.' };
  }
  if (kind === 'wasm') {
    if (totalLength !== undefined && totalLength < 1024) {
      return { ok: false, reason: `WebAssembly file is too small (${totalLength} bytes).` };
    }
    if (!hasWasmMagic(headBytes)) {
      const found = Array.from(headBytes.subarray(0, 4))
        .map((b) => b.toString(16).padStart(2, '0'))
        .join(' ');
      return {
        ok: false,
        reason: `Expected WebAssembly binary (00 61 73 6d), found ${found}.`,
      };
    }
    return { ok: true };
  }
  if (kind === 'onnx') {
    if (totalLength !== undefined && totalLength < 10_000) {
      return { ok: false, reason: `Model file is too small (${totalLength} bytes).` };
    }
    if (isPoisonedTextHead(headBytes)) {
      return { ok: false, reason: 'Received a text/HTML error page instead of model data.' };
    }
    return { ok: true };
  }
  if (kind === 'script') {
    if (totalLength !== undefined && totalLength < 64) {
      return { ok: false, reason: `Engine script is too small (${totalLength} bytes).` };
    }
    if (isPoisonedTextHead(headBytes)) {
      return { ok: false, reason: 'Received an HTML/error reply instead of engine script.' };
    }
    return { ok: true };
  }
  return { ok: true };
}

export function isValidAssetBuffer(
  urlOrPath: string,
  buf: ArrayBuffer
): { ok: boolean; reason?: string } {
  return isValidAssetHead(
    urlOrPath,
    new Uint8Array(buf, 0, Math.min(64, buf.byteLength)),
    buf.byteLength
  );
}

/**
 * Reads only the first ~64 bytes from a cloned Response without buffering
 * 30+ MB WebAssembly/ONNX files into phone RAM.
 */
async function readHeadBytes(resp: Response, maxBytes = 64): Promise<Uint8Array> {
  const clone = resp.clone();
  const body = clone.body;
  if (body && typeof body.getReader === 'function') {
    const reader = body.getReader();
    const out = new Uint8Array(maxBytes);
    let offset = 0;
    try {
      while (offset < maxBytes) {
        const { value, done } = await reader.read();
        if (done || !value) break;
        const take = Math.min(value.byteLength, maxBytes - offset);
        out.set(value.subarray(0, take), offset);
        offset += take;
      }
    } finally {
      try {
        await reader.cancel();
      } catch {
        // ignore cancel error
      }
    }
    return out.subarray(0, offset);
  }
  const buf = await clone.arrayBuffer();
  return new Uint8Array(buf, 0, Math.min(maxBytes, buf.byteLength));
}

export async function isValidAssetResponse(
  urlOrPath: string,
  resp: Response
): Promise<{ ok: boolean; reason?: string }> {
  if (!resp || resp.status !== 200 || resp.type === 'opaque' || resp.type === 'error') {
    return {
      ok: false,
      reason: `Unexpected HTTP status ${resp?.status ?? 'none'} (${resp?.type ?? 'unknown'}).`,
    };
  }
  const kind = getExpectedAssetKind(urlOrPath);
  const ct = (resp.headers.get('content-type') || '').toLowerCase();
  if (kind === 'wasm' || kind === 'onnx') {
    if (ct.includes('text/html') || ct.includes('text/plain') || ct.includes('application/json')) {
      return { ok: false, reason: `Unexpected content-type "${ct}" for ${kind} file.` };
    }
  } else if (kind === 'script') {
    if (ct.includes('text/html') || ct.includes('text/plain')) {
      return { ok: false, reason: `Unexpected content-type "${ct}" for script file.` };
    }
  }

  const lenHeader = resp.headers.get('content-length');
  const parsedLen = lenHeader ? Number(lenHeader) : undefined;
  const totalLength = parsedLen && Number.isFinite(parsedLen) && parsedLen > 0 ? parsedLen : undefined;

  try {
    const head = await readHeadBytes(resp, 64);
    return isValidAssetHead(urlOrPath, head, totalLength);
  } catch {
    return { ok: false, reason: 'Could not read engine file header.' };
  }
}

/**
 * Deletes ONLY invalid/corrupt cached engine or model files from Cache API.
 * Never touches IndexedDB (`facenest_browser_db`), saved results, or history.
 */
export async function scrubPoisonedEngineCaches(targetUrls?: string[]): Promise<number> {
  if (typeof caches === 'undefined') return 0;
  let removed = 0;
  const cacheNames = [...STALE_CACHE_NAMES, ...ACTIVE_ENGINE_CACHE_NAMES];
  const filterSet = targetUrls ? new Set(targetUrls.map((u) => u.split('?')[0])) : null;

  for (const name of cacheNames) {
    try {
      const has = await caches.has(name);
      if (!has) continue;
      if (STALE_CACHE_NAMES.includes(name)) {
        await caches.delete(name);
        removed += 1;
        continue;
      }
      const cache = await caches.open(name);
      const keys = await cache.keys();
      for (const req of keys) {
        const cleanUrl = req.url.split('?')[0];
        if (filterSet && !filterSet.has(cleanUrl)) continue;
        const kind = getExpectedAssetKind(cleanUrl);
        if (kind === 'other') continue;
        const hit = await cache.match(req);
        if (!hit) continue;
        const check = await isValidAssetResponse(cleanUrl, hit);
        if (!check.ok) {
          await cache.delete(req);
          removed += 1;
        }
      }
    } catch {
      // ignore private browsing restrictions
    }
  }
  return removed;
}

/**
 * Deletes specific URLs across active engine caches (used for targeted single retry).
 */
export async function deleteCachedEngineUrls(urls: string[]): Promise<number> {
  if (typeof caches === 'undefined' || urls.length === 0) return 0;
  let removed = 0;
  for (const name of [...ACTIVE_ENGINE_CACHE_NAMES, ...STALE_CACHE_NAMES]) {
    try {
      if (!(await caches.has(name))) continue;
      const cache = await caches.open(name);
      for (const u of urls) {
        const ok = await cache.delete(u, { ignoreSearch: true });
        if (ok) removed += 1;
      }
    } catch {
      // ignore
    }
  }
  return removed;
}

export interface EngineAssetFailure {
  url: string;
  status?: number;
  contentType?: string;
  reason: string;
}

/**
 * Lightweight preflight check verifying the required engine/model files serve
 * valid binary bytes (not HTML/text 404 replies). Uses streaming header reads
 * so phones don't download multi-MB files twice.
 */
export async function preflightVerifyEngineAssets(
  urls: string[],
  options?: { bypassCache?: boolean }
): Promise<{
  ok: boolean;
  failed: EngineAssetFailure[];
  clearedCount: number;
}> {
  const clearedCount = await scrubPoisonedEngineCaches(urls);
  const failed: EngineAssetFailure[] = [];

  for (const url of urls) {
    try {
      const nonce = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const fetchUrl = options?.bypassCache
        ? `${url}${url.includes('?') ? '&' : '?'}fncheck=${nonce}`
        : url;
      const resp = await fetch(fetchUrl, {
        cache: options?.bypassCache ? 'no-store' : 'default',
      });
      const contentType = resp.headers.get('content-type') || undefined;
      const check = await isValidAssetResponse(url, resp);
      // Immediately cancel body stream after header check to avoid buffering 30+ MB.
      try {
        await resp.body?.cancel();
      } catch {
        // ignore
      }
      if (!check.ok) {
        failed.push({
          url: resp.url || url,
          status: resp.status,
          contentType,
          reason: check.reason || 'Invalid engine file.',
        });
      }
    } catch (err) {
      failed.push({
        url,
        status: undefined,
        reason: err instanceof Error ? err.message : 'Network error loading engine file.',
      });
    }
  }

  return { ok: failed.length === 0, failed, clearedCount };
}

export function formatAssetFailureDetail(f: EngineAssetFailure): string {
  const statusPart = typeof f.status === 'number' ? `HTTP ${f.status}` : 'network/no status';
  const typePart = f.contentType ? `, content-type: ${f.contentType}` : '';
  return `${f.url} [${statusPart}${typePart}] — ${f.reason}`;
}

export function formatFriendlyEngineError(
  rawMessage: string,
  failedAssets?: EngineAssetFailure[]
): string {
  const lower = (rawMessage || '').toLowerCase();
  if (failedAssets && failedAssets.length > 0) {
    const details = failedAssets.slice(0, 3).map(formatAssetFailureDetail).join(' | ');
    const names = failedAssets
      .map((f) => f.url.split('?')[0].split('/').pop() || f.url)
      .slice(0, 3)
      .join(', ');
    return `Could not load face engine file(s) (${names}). Details: ${details}. Failed responses were not cached. Your saved results are safe — check your connection and tap Retry.`;
  }
  if (
    lower.includes('magic word') ||
    lower.includes('4d 69 73 73') ||
    lower.includes('missing ort') ||
    (lower.includes('wasm') && lower.includes('expected'))
  ) {
    return `${rawMessage}. The face engine files did not load properly (invalid or incomplete reply; failed responses were not cached). Your saved results are safe — tap Retry.`;
  }
  if (lower.includes('failed to fetch') || lower.includes('network')) {
    return `Could not download the on-device face engine (${rawMessage}). Failed responses were not cached. Your saved results are safe — check your connection and tap Retry.`;
  }
  return `${rawMessage} Your saved results are safe — tap Retry to try again.`;
}

