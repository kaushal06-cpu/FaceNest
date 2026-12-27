/// <reference lib="webworker" />
import { extractSafeZipBuffer, type ZipAllowedCategory } from '../utils/zipSecurity';

export interface ZipWorkerRequest {
  id: string;
  buffer: ArrayBuffer;
  allowedCategories: ZipAllowedCategory[];
}

export type ZipWorkerMessage =
  | { id: string; type: 'progress'; done: number; total: number; currentName: string }
  | {
      id: string;
      type: 'done';
      files: Array<{ name: string; relPath: string; mimeType: string; buffer: ArrayBuffer }>;
      totalEntries: number;
      supportedCount: number;
      skippedUnsupported: number;
      skippedUnsafe: number;
      skippedSystem: number;
      unsafeReasons: string[];
      unsupportedSample: string[];
    }
  | { id: string; type: 'error'; message: string };

self.onmessage = async (event: MessageEvent<ZipWorkerRequest>) => {
  const { id, buffer, allowedCategories } = event.data;
  try {
    const summary = await extractSafeZipBuffer(buffer, allowedCategories, {
      onProgress: (info) => {
        self.postMessage({
          id,
          type: 'progress',
          done: info.done,
          total: info.total,
          currentName: info.currentName,
        } satisfies ZipWorkerMessage);
      },
    });
    const transfers: Transferable[] = [];
    const outFiles = summary.files.map((f) => {
      const ab =
        f.data.byteOffset === 0 && f.data.byteLength === f.data.buffer.byteLength
          ? (f.data.buffer as ArrayBuffer)
          : f.data.slice().buffer;
      transfers.push(ab);
      return {
        name: f.name,
        relPath: f.relPath,
        mimeType: f.mimeType,
        buffer: ab,
      };
    });
    const msg: ZipWorkerMessage = {
      id,
      type: 'done',
      files: outFiles,
      totalEntries: summary.totalEntries,
      supportedCount: summary.supportedCount,
      skippedUnsupported: summary.skippedUnsupported,
      skippedUnsafe: summary.skippedUnsafe,
      skippedSystem: summary.skippedSystem,
      unsafeReasons: summary.unsafeReasons,
      unsupportedSample: summary.unsupportedSample,
    };
    (self as unknown as DedicatedWorkerGlobalScope).postMessage(msg, transfers);
  } catch (err) {
    self.postMessage({
      id,
      type: 'error',
      message: err instanceof Error ? err.message : 'Could not unpack ZIP file.',
    } satisfies ZipWorkerMessage);
  }
};
