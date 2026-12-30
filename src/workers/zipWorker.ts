/// <reference lib="webworker" />
import {
  extractSafeZipFromBlob,
  type ZipAllowedCategory,
} from '../utils/zipSecurity';

export interface ZipWorkerRequest {
  id: string;
  file: Blob;
  allowedCategories: ZipAllowedCategory[];
  availableStorageBytes?: number | null;
}

export type ZipWorkerMessage =
  | { id: string; type: 'progress'; done: number; total: number; currentName: string; bytesDone?: number; bytesTotal?: number }
  | {
      id: string;
      type: 'file';
      name: string;
      relPath: string;
      mimeType: string;
      buffer: ArrayBuffer;
    }
  | {
      id: string;
      type: 'done';
      totalEntries: number;
      supportedCount: number;
      skippedUnsupported: number;
      skippedUnsafe: number;
      truncated?: boolean;
      skippedSystem: number;
      unsafeReasons: string[];
      unsupportedSample: string[];
      isZip64: boolean;
      totalUncompressedBytes: number;
      archiveBytes: number;
    }
  | { id: string; type: 'error'; message: string };

self.onmessage = async (event: MessageEvent<ZipWorkerRequest>) => {
  const { id, file, allowedCategories, availableStorageBytes } = event.data;
  try {
    const summary = await extractSafeZipFromBlob(file, allowedCategories, {
      availableStorageBytes,
      onProgress: (info) => {
        self.postMessage({
          id,
          type: 'progress',
          done: info.done,
          total: info.total,
          currentName: info.currentName,
          bytesDone: info.bytesDone,
          bytesTotal: info.bytesTotal,
        } satisfies ZipWorkerMessage);
      },
      onFile: (extracted) => {
        const ab =
          extracted.data.byteOffset === 0 && extracted.data.byteLength === extracted.data.buffer.byteLength
            ? (extracted.data.buffer as ArrayBuffer)
            : extracted.data.slice().buffer;
        const msg: ZipWorkerMessage = {
          id,
          type: 'file',
          name: extracted.name,
          relPath: extracted.relPath,
          mimeType: extracted.mimeType,
          buffer: ab,
        };
        (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, [ab]);
      },
    });
    const doneMsg: ZipWorkerMessage = {
      id,
      type: 'done',
      totalEntries: summary.totalEntries,
      supportedCount: summary.supportedCount,
      skippedUnsupported: summary.skippedUnsupported,
      skippedUnsafe: summary.skippedUnsafe,
      truncated: summary.truncated,
      skippedSystem: summary.skippedSystem,
      unsafeReasons: summary.unsafeReasons,
      unsupportedSample: summary.unsupportedSample,
      isZip64: summary.isZip64,
      totalUncompressedBytes: summary.totalUncompressedBytes,
      archiveBytes: summary.archiveBytes,
    };
    self.postMessage(doneMsg);
  } catch (err) {
    self.postMessage({
      id,
      type: 'error',
      message: err instanceof Error ? err.message : 'Could not unpack ZIP file.',
    } satisfies ZipWorkerMessage);
  }
};
