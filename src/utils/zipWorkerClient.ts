import {
  estimateAvailableStorageBytes,
  extractSafeZipFromBlob,
  type ZipAllowedCategory,
} from './zipSecurity';
import type { ZipWorkerMessage } from '../workers/zipWorker';

export interface UnzipResult {
  files: File[];
  skippedUnsupported: number;
  skippedUnsafe: number;
  truncated?: boolean;
  skippedSystem: number;
  unsafeReasons: string[];
  unsupportedSample: string[];
  isZip64: boolean;
  totalUncompressedBytes: number;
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
 * Unzips a .zip / ZIP64 File (up to 100 GB) via streaming Blob.slice() inside a Web Worker.
 * Checks free browser storage first, yields extracted files progressively, skips unsupported files,
 * and blocks unsafe paths / symlinks / zip bombs.
 */
export async function unzipFileInWorker(
  zipFile: File,
  allowedCategories: ZipAllowedCategory[],
  onProgress?: (info: { done: number; total: number; currentName: string; zipName: string }) => void,
  onFileStream?: (file: File) => Promise<void> | void
): Promise<UnzipResult> {
  const availableStorageBytes = await estimateAvailableStorageBytes();
  let maxDone = 0;

  const reportProgress = (info: { done: number; total: number; currentName: string }) => {
    // Keep progress monotonic even if worker emits rapid boundary updates.
    maxDone = Math.max(maxDone, info.done);
    onProgress?.({ done: maxDone, total: info.total, currentName: info.currentName, zipName: zipFile.name });
  };

  if (typeof Worker === 'undefined') {
    const collected: File[] = [];
    const res = await extractSafeZipFromBlob(zipFile, allowedCategories, {
      availableStorageBytes,
      onProgress: reportProgress,
      onFile: async (f) => {
        const fileObj = attachRelPath(new File([f.data.slice()], f.name, { type: f.mimeType }), f.relPath);
        if (onFileStream) await onFileStream(fileObj);
        else collected.push(fileObj);
      },
    });
    return {
      files: collected,
      skippedUnsupported: res.skippedUnsupported,
      skippedUnsafe: res.skippedUnsafe,
      truncated: res.truncated,
      skippedSystem: res.skippedSystem,
      unsafeReasons: res.unsafeReasons,
      unsupportedSample: res.unsupportedSample,
      isZip64: res.isZip64,
      totalUncompressedBytes: res.totalUncompressedBytes,
    };
  }

  return new Promise<UnzipResult>((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('../workers/zipWorker.ts', import.meta.url), { type: 'module' });
    } catch {
      const collected: File[] = [];
      extractSafeZipFromBlob(zipFile, allowedCategories, {
        availableStorageBytes,
        onProgress: reportProgress,
        onFile: async (f) => {
          const fileObj = attachRelPath(new File([f.data.slice()], f.name, { type: f.mimeType }), f.relPath);
          if (onFileStream) await onFileStream(fileObj);
          else collected.push(fileObj);
        },
      })
        .then((res) =>
          resolve({
            files: collected,
            skippedUnsupported: res.skippedUnsupported,
            skippedUnsafe: res.skippedUnsafe,
            truncated: res.truncated,
            skippedSystem: res.skippedSystem,
            unsafeReasons: res.unsafeReasons,
            unsupportedSample: res.unsupportedSample,
            isZip64: res.isZip64,
            totalUncompressedBytes: res.totalUncompressedBytes,
          })
        )
        .catch(reject);
      return;
    }

    const id = `zip_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    const collected: File[] = [];
    const pendingCallbacks: Array<Promise<void>> = [];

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
        reportProgress({ done: msg.done, total: msg.total, currentName: msg.currentName });
      } else if (msg.type === 'file') {
        const fileObj = attachRelPath(
          new File([msg.buffer], msg.name, { type: msg.mimeType }),
          msg.relPath
        );
        if (onFileStream) {
          const p = Promise.resolve(onFileStream(fileObj));
          pendingCallbacks.push(p);
        } else {
          collected.push(fileObj);
        }
      } else if (msg.type === 'done') {
        void Promise.all(pendingCallbacks).then(() => {
          cleanup();
          resolve({
            files: collected,
            skippedUnsupported: msg.skippedUnsupported,
            skippedUnsafe: msg.skippedUnsafe,
            truncated: msg.truncated,
            skippedSystem: msg.skippedSystem,
            unsafeReasons: msg.unsafeReasons,
            unsupportedSample: msg.unsupportedSample,
            isZip64: msg.isZip64,
            totalUncompressedBytes: msg.totalUncompressedBytes,
          });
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

    // Pass File/Blob directly via structured clone (zero full-file RAM allocation).
    worker.postMessage({ id, file: zipFile, allowedCategories, availableStorageBytes });
  });
}

/**
 * Expands any .zip / ZIP64 files in a mixed File[] list in-place while passing normal files through untouched.
 */
export async function expandZipFiles(
  inputFiles: File[],
  allowedCategories: ZipAllowedCategory[],
  onProgress?: (info: { done: number; total: number; currentName: string; zipName: string }) => void,
  onFileStream?: (file: File) => Promise<void> | void
): Promise<{
  files: File[];
  zipCount: number;
  skippedUnsupported: number;
  skippedUnsafe: number;
  truncated?: boolean;
  unsafeReasons: string[];
  isZip64Count: number;
}> {
  const out: File[] = [];
  let zipCount = 0;
  let skippedUnsupported = 0;
  let skippedUnsafe = 0;
  let truncated = false;
  let isZip64Count = 0;
  const unsafeReasons: string[] = [];

  for (const file of inputFiles) {
    if (!isZipFile(file)) {
      if (onFileStream) await onFileStream(file);
      else out.push(file);
      continue;
    }
    zipCount += 1;
    const res = await unzipFileInWorker(file, allowedCategories, onProgress, onFileStream);
    if (!onFileStream) out.push(...res.files);
    skippedUnsupported += res.skippedUnsupported;
    skippedUnsafe += res.skippedUnsafe;
    truncated = truncated || Boolean(res.truncated);
    if (res.isZip64) isZip64Count += 1;
    for (const r of res.unsafeReasons) {
      if (unsafeReasons.length < 5) unsafeReasons.push(r);
    }
  }

  return { files: out, zipCount, skippedUnsupported, skippedUnsafe, truncated, unsafeReasons, isZip64Count };
}

export function formatZipExpandSummary(res: {
  zipCount: number;
  skippedUnsupported: number;
  skippedUnsafe: number;
  truncated?: boolean;
  unsafeReasons: string[];
  isZip64Count?: number;
}): string | null {
  if (res.zipCount === 0) return null;
  const parts: string[] = [];
  if (res.isZip64Count && res.isZip64Count > 0) {
    parts.push('ZIP64 streamed');
  }
  if (res.truncated) {
    parts.push('this ZIP is incomplete, so only its complete files were recovered');
  }
  if (res.skippedUnsupported > 0) {
    parts.push(`${res.skippedUnsupported} unsupported file(s) skipped`);
  }
  if (res.skippedUnsafe > 0) {
    parts.push(`${res.skippedUnsafe} unsafe path(s) blocked`);
  }
  return parts.length > 0 ? `Unpacked ${res.zipCount} ZIP (${parts.join(', ')}).` : `Unpacked ${res.zipCount} ZIP.`;
}
