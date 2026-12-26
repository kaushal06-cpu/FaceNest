/**
 * Origin Private File System (OPFS) helper for storing large videos in chunks
 * so reloading or reopening from History resumes cleanly from the last second
 * without "could not read" errors or exhausting RAM.
 */

const OPFS_VIDEO_DIR = 'facenest_videos';
const COPY_CHUNK_BYTES = 4 * 1024 * 1024; // 4 MB chunks keep phone RAM flat

export function isOpfsSupported(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.storage?.getDirectory === 'function'
  );
}

function safeKey(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 96) || 'video';
}

async function getVideoDir(): Promise<FileSystemDirectoryHandle> {
  const root = await navigator.storage.getDirectory();
  return await root.getDirectoryHandle(OPFS_VIDEO_DIR, { create: true });
}

export async function getAvailableStorageBytes(): Promise<{
  usageBytes: number;
  quotaBytes: number;
  freeBytes: number;
} | null> {
  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) return null;
  try {
    const est = await navigator.storage.estimate();
    const usageBytes = est.usage ?? 0;
    const quotaBytes = est.quota ?? 0;
    const freeBytes = Math.max(0, quotaBytes - usageBytes);
    return { usageBytes, quotaBytes, freeBytes };
  } catch {
    return null;
  }
}

/**
 * Copies a File into OPFS in 4 MB chunks so even multi-GB videos never spike RAM.
 * Returns the stored OPFS file key, or throws with a plain-language reason.
 */
export async function copyFileToOpfsChunked(
  videoRunId: string,
  file: File,
  onProgress?: (copiedBytes: number, totalBytes: number) => void,
  shouldCancel?: () => boolean
): Promise<string> {
  if (!isOpfsSupported()) {
    throw new Error('Private device storage (OPFS) is unavailable in this browser.');
  }
  const key = `${safeKey(videoRunId)}_${safeKey(file.name)}`;
  const dir = await getVideoDir();
  const handle = await dir.getFileHandle(key, { create: true });
  const writable = await handle.createWritable();

  try {
    const total = file.size;
    let offset = 0;
    while (offset < total) {
      if (shouldCancel?.()) {
        await writable.abort().catch(() => {});
        await dir.removeEntry(key).catch(() => {});
        throw new Error('Video copy cancelled.');
      }
      const end = Math.min(total, offset + COPY_CHUNK_BYTES);
      const chunk = await file.slice(offset, end).arrayBuffer();
      await writable.write(chunk);
      offset = end;
      onProgress?.(offset, total);
    }
    await writable.close();
    return key;
  } catch (err) {
    await writable.abort().catch(() => {});
    throw err;
  }
}

export async function readFileFromOpfs(
  opfsKey: string,
  fallbackName: string,
  fallbackMime: string
): Promise<File | null> {
  if (!isOpfsSupported() || !opfsKey) return null;
  try {
    const dir = await getVideoDir();
    const handle = await dir.getFileHandle(opfsKey, { create: false });
    const stored = await handle.getFile();
    if (!stored || stored.size === 0) return null;
    return new File([stored], fallbackName || stored.name, {
      type: fallbackMime || stored.type || 'video/mp4',
    });
  } catch {
    return null;
  }
}

export async function deleteOpfsFile(opfsKey: string | null | undefined): Promise<void> {
  if (!isOpfsSupported() || !opfsKey) return;
  try {
    const dir = await getVideoDir();
    await dir.removeEntry(opfsKey);
  } catch {
    // ignore missing file
  }
}

export async function getOpfsVideosTotalBytes(): Promise<{ count: number; totalBytes: number }> {
  if (!isOpfsSupported()) return { count: 0, totalBytes: 0 };
  try {
    const dir = await getVideoDir();
    let count = 0;
    let totalBytes = 0;
    const iter = (dir as unknown as {
      values: () => AsyncIterable<FileSystemHandle>;
    }).values();
    for await (const entry of iter) {
      if (entry.kind === 'file') {
        const f = await (entry as FileSystemFileHandle).getFile();
        count += 1;
        totalBytes += f.size;
      }
    }
    return { count, totalBytes };
  } catch {
    return { count: 0, totalBytes: 0 };
  }
}

export async function clearAllOpfsVideos(): Promise<void> {
  if (!isOpfsSupported()) return;
  try {
    const root = await navigator.storage.getDirectory();
    await root.removeEntry(OPFS_VIDEO_DIR, { recursive: true });
  } catch {
    // ignore missing dir
  }
}
