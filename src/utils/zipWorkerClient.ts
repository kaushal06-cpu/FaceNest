import {
  extractSafeZipBuffer,
  ZIP_LIMITS,
  type ZipAllowedCategory,
} from './zipSecurity';
import type { ZipWorkerMessage } from '../workers/zipWorker';

export interface UnzipResult {
  files: File[];
  skippedUnsupported: number;
  skippedUnsafe: number;
  skippedSystem: number;
  unsafeReasons: string[];
  unsupportedSample: string[];
}

export function isZipFile(file: File): boolean {
  const name = file.name.toLowerCase();
  const type = (file.type || '').toLowerCase();
  return name.endsWith('.zip') || type === 'application/zip' || type === 'application/x-zip-compressed';
}

function attachRelPath(file: File, relPath: string): File {
  try {
    Object.defineProperty(file, 'webkitRelativePath', {
      value: relPath,
      configurable: true,
    });
  } catch {
    // non-fatal
  }
  return file;
}

/**
 * Unzips a single .zip File inside a dedicated Web Worker (with direct fallback if Worker unavailable).
 * Preserves subfolder paths, reports progress, skips unsupported files, and blocks unsafe paths/archives.
 */
export async function unzipFileInWorker(
  zipFile: File,
  allowedCategories: ZipAllowedCategory[],
  onProgress?: (info: { done: number; total: number; currentName: string; zipName: string }) => void
): Promise<UnzipResult> {
  if (zipFile.size > ZIP_LIMITS.maxArchiveBytes) {
    const mb = Math.round(ZIP_LIMITS.maxArchiveBytes / (1024 * 1024));
    throw new Error(`"${zipFile.name}" is too large (${mb} MB limit). Split it into smaller ZIPs or choose the folder directly.`);
  }
  const buffer = await zipFile.arrayBuffer();

  if (typeof Worker === 'undefined') {
    const res = await extractSafeZipBuffer(buffer, allowedCategories, {
      onProgress: (p) => onProgress?.({ ...p, zipName: zipFile.name }),
    });
    return {
      files: res.files.map((f) => attachRelPath(new File([f.data.slice()], f.name, { type: f.mimeType }), f.relPath)),
      skippedUnsupported: res.skippedUnsupported,
      skippedUnsafe: res.skippedUnsafe,
      skippedSystem: res.skippedSystem,
      unsafeReasons: res.unsafeReasons,
      unsupportedSample: res.unsupportedSample,
    };
  }

  return new Promise<UnzipResult>((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('../workers/zipWorker.ts', import.meta.url), { type: 'module' });
    } catch {
      extractSafeZipBuffer(buffer, allowedCategories, {
        onProgress: (p) => onProgress?.({ ...p, zipName: zipFile.name }),
      })
        .then((res) =>
          resolve({
            files: res.files.map((f) => attachRelPath(new File([f.data.slice()], f.name, { type: f.mimeType }), f.relPath)),
            skippedUnsupported: res.skippedUnsupported,
            skippedUnsafe: res.skippedUnsafe,
            skippedSystem: res.skippedSystem,
            unsafeReasons: res.unsafeReasons,
            unsupportedSample: res.unsupportedSample,
          })
        )
        .catch(reject);
      return;
    }

    const id = `zip_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    const cleanup = () => {
      try {
        worker.terminate();
      } catch {
        // ignore
      }
    };

    worker.onmessage = (event: MessageEvent<ZipWorkerMessage>) => {
      const msg = event.data;
      if (msg.id !== id) return;
      if (msg.type === 'progress') {
        onProgress?.({ done: msg.done, total: msg.total, currentName: msg.currentName, zipName: zipFile.name });
      } else if (msg.type === 'done') {
        cleanup();
        resolve({
          files: msg.files.map((f) =>
            attachRelPath(new File([f.buffer], f.name, { type: f.mimeType }), f.relPath)
          ),
          skippedUnsupported: msg.skippedUnsupported,
          skippedUnsafe: msg.skippedUnsafe,
          skippedSystem: msg.skippedSystem,
          unsafeReasons: msg.unsafeReasons,
          unsupportedSample: msg.unsupportedSample,
        });
      } else if (msg.type === 'error') {
        cleanup();
        reject(new Error(msg.message));
      }
    };

    worker.onerror = () => {
      cleanup();
      reject(new Error(`Could not unpack "${zipFile.name}".`));
    };

    worker.postMessage({ id, buffer, allowedCategories }, [buffer]);
  });
}

/**
 * Expands any .zip files in a mixed File[] list in-place while passing normal files through untouched.
 */
export async function expandZipFiles(
  inputFiles: File[],
  allowedCategories: ZipAllowedCategory[],
  onProgress?: (info: { done: number; total: number; currentName: string; zipName: string }) => void
): Promise<{
  files: File[];
  zipCount: number;
  skippedUnsupported: number;
  skippedUnsafe: number;
  unsafeReasons: string[];
}> {
  const out: File[] = [];
  let zipCount = 0;
  let skippedUnsupported = 0;
  let skippedUnsafe = 0;
  const unsafeReasons: string[] = [];

  for (const file of inputFiles) {
    if (!isZipFile(file)) {
      out.push(file);
      continue;
    }
    zipCount += 1;
    const res = await unzipFileInWorker(file, allowedCategories, onProgress);
    out.push(...res.files);
    skippedUnsupported += res.skippedUnsupported;
    skippedUnsafe += res.skippedUnsafe;
    for (const r of res.unsafeReasons) {
      if (unsafeReasons.length < 5) unsafeReasons.push(r);
    }
  }

  return { files: out, zipCount, skippedUnsupported, skippedUnsafe, unsafeReasons };
}

export function formatZipExpandSummary(res: {
  zipCount: number;
  skippedUnsupported: number;
  skippedUnsafe: number;
  unsafeReasons: string[];
}): string | null {
  if (res.zipCount === 0) return null;
  const parts: string[] = [];
  if (res.skippedUnsupported > 0) {
    parts.push(`${res.skippedUnsupported} unsupported file(s) skipped`);
  }
  if (res.skippedUnsafe > 0) {
    parts.push(`${res.skippedUnsafe} unsafe path(s) blocked`);
  }
  return parts.length > 0 ? `Unpacked ${res.zipCount} ZIP (${parts.join(', ')}).` : `Unpacked ${res.zipCount} ZIP.`;
}
