/**
 * Safe ZIP archive parser and validator for client-side uploads.
 * Works inside Web Workers, browsers, and Node (tests) with zero external dependencies.
 *
 * Security limits:
 * - Blocks path traversal (`..`), leading `/`, Windows drive letters (`C:`), null bytes, and symlinks.
 * - Skips macOS resource metadata (`__MACOSX/`, `.DS_Store`).
 * - Blocks oversized archives, too many files, oversized single entries, and extreme compression ratios (zip bombs).
 */

export const ZIP_LIMITS = {
  maxArchiveBytes: 500 * 1024 * 1024, // 500 MB archive
  maxTotalUncompressedBytes: 1536 * 1024 * 1024, // 1.5 GB total extracted
  maxSingleEntryBytes: 500 * 1024 * 1024, // 500 MB single file
  maxEntries: 5000,
  maxCompressionRatio: 100, // reject > 100:1 ratio for entries > 64 KB
  ratioCheckMinBytes: 64 * 1024,
} as const;

export interface SafePathCheck {
  ok: boolean;
  cleanPath: string;
  reason?: string;
}

/**
 * Validates and normalizes an archive entry path. Rejects traversal, absolute paths,
 * drive letters, null bytes, and macOS junk entries.
 */
export function validateZipEntryPath(rawPath: string): SafePathCheck {
  if (!rawPath || typeof rawPath !== 'string') {
    return { ok: false, cleanPath: '', reason: 'empty path' };
  }
  if (rawPath.includes('\0')) {
    return { ok: false, cleanPath: '', reason: 'null byte in path' };
  }
  // Reject Windows drive letters like "C:/" or "C:\"
  if (/^[a-zA-Z]:/.test(rawPath)) {
    return { ok: false, cleanPath: '', reason: 'drive letter not allowed' };
  }
  // Normalize backslashes for traversal checking, but reject leading slash
  const slashNorm = rawPath.replace(/\\/g, '/');
  if (slashNorm.startsWith('/')) {
    return { ok: false, cleanPath: '', reason: 'absolute path not allowed' };
  }
  const parts = slashNorm.split('/');
  const cleanParts: string[] = [];
  for (const part of parts) {
    if (!part || part === '.') continue;
    if (part === '..') {
      return { ok: false, cleanPath: '', reason: 'parent directory traversal (..) blocked' };
    }
    if (/[\x00-\x1f\x7f]/.test(part)) {
      return { ok: false, cleanPath: '', reason: 'control character in path' };
    }
    cleanParts.push(part);
  }
  if (cleanParts.length === 0) {
    return { ok: false, cleanPath: '', reason: 'empty normalized path' };
  }
  const cleanPath = cleanParts.join('/');
  const baseName = cleanParts[cleanParts.length - 1];
  if (cleanParts[0] === '__MACOSX' || baseName === '.DS_Store' || baseName.startsWith('._')) {
    return { ok: false, cleanPath, reason: 'system metadata skipped' };
  }
  return { ok: true, cleanPath };
}

export interface ZipEntryMeta {
  rawName: string;
  cleanPath: string;
  fileName: string;
  method: number;
  compressedSize: number;
  uncompressedSize: number;
  localHeaderOffset: number;
  isSymlink: boolean;
}

export interface ZipExtractedFile {
  name: string;
  relPath: string;
  mimeType: string;
  data: Uint8Array;
}

export interface ZipExtractSummary {
  files: ZipExtractedFile[];
  totalEntries: number;
  supportedCount: number;
  skippedUnsupported: number;
  skippedUnsafe: number;
  skippedSystem: number;
  unsafeReasons: string[];
  unsupportedSample: string[];
}

export function guessMimeType(fileName: string): string {
  const ext = fileName.split('.').pop()?.toLowerCase() ?? '';
  switch (ext) {
    case 'jpg':
    case 'jpeg':
      return 'image/jpeg';
    case 'png':
      return 'image/png';
    case 'webp':
      return 'image/webp';
    case 'gif':
      return 'image/gif';
    case 'bmp':
      return 'image/bmp';
    case 'heic':
      return 'image/heic';
    case 'heif':
      return 'image/heif';
    case 'avif':
      return 'image/avif';
    case 'pdf':
      return 'application/pdf';
    case 'mp4':
    case 'm4v':
      return 'video/mp4';
    case 'mov':
      return 'video/quicktime';
    case 'webm':
      return 'video/webm';
    case '3gp':
      return 'video/3gpp';
    case 'mkv':
      return 'video/x-matroska';
    case 'mp3':
      return 'audio/mpeg';
    case 'wav':
      return 'audio/wav';
    case 'm4a':
    case 'aac':
      return 'audio/mp4';
    case 'ogg':
      return 'audio/ogg';
    case 'flac':
      return 'audio/flac';
    default:
      return 'application/octet-stream';
  }
}

export type ZipAllowedCategory = 'images' | 'pdfs' | 'videos' | 'audio';

export function isExtensionAllowed(fileName: string, allowed: ReadonlySet<ZipAllowedCategory>): boolean {
  const ext = fileName.split('.').pop()?.toLowerCase() ?? '';
  if (allowed.has('images') && /^(jpe?g|png|webp|gif|bmp|heic|heif|avif)$/.test(ext)) return true;
  if (allowed.has('pdfs') && ext === 'pdf') return true;
  if (allowed.has('videos') && /^(mp4|m4v|mov|webm|3gp|mkv)$/.test(ext)) return true;
  if (allowed.has('audio') && /^(mp3|wav|m4a|aac|ogg|flac)$/.test(ext)) return true;
  return false;
}

const EOCD_SIG = 0x06054b50;
const CD_SIG = 0x02014b50;
const LOCAL_SIG = 0x04034b50;

function readUint16LE(view: DataView, off: number): number {
  return view.getUint16(off, true);
}
function readUint32LE(view: DataView, off: number): number {
  return view.getUint32(off, true);
}

const utf8Decoder = new TextDecoder('utf-8', { fatal: false });

async function inflateRawBytes(compressed: Uint8Array, maxBytes: number): Promise<Uint8Array> {
  if (typeof DecompressionStream !== 'function') {
    throw new Error('This browser does not support compressed ZIP files yet. Try an uncompressed ZIP or pick the folder directly.');
  }
  const ds = new DecompressionStream('deflate-raw');
  const writer = ds.writable.getWriter();
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);
  void writer.write(copy).then(() => writer.close()).catch(() => {});
  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!value) continue;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel().catch(() => {});
      throw new Error('A file inside the ZIP expanded beyond the safe size limit.');
    }
    chunks.push(value);
  }
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

/**
 * Safely parses and extracts supported entries from a ZIP buffer.
 * Blocks unsafe paths, symlinks, oversized archives, and compression bombs.
 */
export async function extractSafeZipBuffer(
  buffer: ArrayBuffer,
  allowedCategories: ReadonlyArray<ZipAllowedCategory>,
  options?: {
    limits?: Partial<Record<keyof typeof ZIP_LIMITS, number>>;
    onProgress?: (info: { done: number; total: number; currentName: string }) => void;
    isCancelled?: () => boolean;
  }
): Promise<ZipExtractSummary> {
  const limits = { ...ZIP_LIMITS, ...(options?.limits ?? {}) };
  if (buffer.byteLength > limits.maxArchiveBytes) {
    const mb = Math.round(limits.maxArchiveBytes / (1024 * 1024));
    throw new Error(`This ZIP file is too large (limit ${mb} MB). Split it into smaller ZIPs or choose the folder directly.`);
  }
  if (buffer.byteLength < 22) {
    throw new Error('This file does not look like a valid ZIP archive.');
  }

  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);

  // Locate End of Central Directory (last 65 KB + 22 bytes)
  const searchStart = Math.max(0, bytes.length - 65557);
  let eocdOff = -1;
  for (let i = bytes.length - 22; i >= searchStart; i--) {
    if (readUint32LE(view, i) === EOCD_SIG) {
      eocdOff = i;
      break;
    }
  }
  if (eocdOff < 0) {
    throw new Error('Could not read the ZIP directory. Make sure the file is a valid .zip archive.');
  }

  const entryCount = readUint16LE(view, eocdOff + 10);
  const cdSize = readUint32LE(view, eocdOff + 12);
  const cdOffset = readUint32LE(view, eocdOff + 16);

  if (entryCount === 0xffff || cdOffset === 0xffffffff) {
    throw new Error('Very large ZIP64 archives are not supported in the browser yet. Split the ZIP or pick the folder directly.');
  }
  if (entryCount > limits.maxEntries) {
    throw new Error(`This ZIP contains too many files (${entryCount}, limit ${limits.maxEntries}).`);
  }
  if (cdOffset + cdSize > bytes.length) {
    throw new Error('ZIP directory is incomplete or damaged.');
  }

  const allowedSet = new Set<ZipAllowedCategory>(allowedCategories);
  const entries: ZipEntryMeta[] = [];
  let pos = cdOffset;
  let totalUncompressed = 0;
  let skippedUnsafe = 0;
  let skippedSystem = 0;
  const unsafeReasons: string[] = [];

  for (let i = 0; i < entryCount; i++) {
    if (pos + 46 > bytes.length) break;
    if (readUint32LE(view, pos) !== CD_SIG) {
      throw new Error('ZIP directory entry is damaged.');
    }
    const method = readUint16LE(view, pos + 10);
    const compressedSize = readUint32LE(view, pos + 20);
    const uncompressedSize = readUint32LE(view, pos + 24);
    const nameLen = readUint16LE(view, pos + 28);
    const extraLen = readUint16LE(view, pos + 30);
    const commentLen = readUint16LE(view, pos + 32);
    const externalAttrs = readUint32LE(view, pos + 38);
    const localHeaderOffset = readUint32LE(view, pos + 42);
    const nameStart = pos + 46;
    const rawName = utf8Decoder.decode(bytes.subarray(nameStart, nameStart + nameLen));
    pos = nameStart + nameLen + extraLen + commentLen;

    // Skip directories
    if (rawName.endsWith('/') || rawName.endsWith('\\')) continue;

    // Detect POSIX symlink (0o120000 in top 16 bits)
    const unixMode = (externalAttrs >>> 16) & 0o170000;
    const isSymlink = unixMode === 0o120000;
    if (isSymlink) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${rawName} (link blocked)`);
      continue;
    }

    const pathCheck = validateZipEntryPath(rawName);
    if (!pathCheck.ok) {
      if (pathCheck.reason === 'system metadata skipped') {
        skippedSystem += 1;
      } else {
        skippedUnsafe += 1;
        if (unsafeReasons.length < 5) unsafeReasons.push(`${rawName} (${pathCheck.reason})`);
      }
      continue;
    }

    if (uncompressedSize > limits.maxSingleEntryBytes) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${pathCheck.cleanPath} (file too large)`);
      continue;
    }

    if (
      method !== 0 &&
      uncompressedSize > limits.ratioCheckMinBytes &&
      uncompressedSize > Math.max(1, compressedSize) * limits.maxCompressionRatio
    ) {
      throw new Error(`Blocked unsafe ZIP entry "${pathCheck.cleanPath}" (compression ratio is too high).`);
    }

    totalUncompressed += uncompressedSize;
    if (totalUncompressed > limits.maxTotalUncompressedBytes) {
      const gb = (limits.maxTotalUncompressedBytes / (1024 * 1024 * 1024)).toFixed(1);
      throw new Error(`The files inside this ZIP are too large when unpacked (limit ${gb} GB).`);
    }

    const parts = pathCheck.cleanPath.split('/');
    entries.push({
      rawName,
      cleanPath: pathCheck.cleanPath,
      fileName: parts[parts.length - 1],
      method,
      compressedSize,
      uncompressedSize,
      localHeaderOffset,
      isSymlink,
    });
  }

  const files: ZipExtractedFile[] = [];
  let skippedUnsupported = 0;
  const unsupportedSample: string[] = [];

  for (let i = 0; i < entries.length; i++) {
    if (options?.isCancelled?.()) {
      throw new Error('ZIP extraction cancelled.');
    }
    const entry = entries[i];
    options?.onProgress?.({ done: i, total: entries.length, currentName: entry.fileName });

    if (!isExtensionAllowed(entry.fileName, allowedSet)) {
      skippedUnsupported += 1;
      if (unsupportedSample.length < 8) unsupportedSample.push(entry.cleanPath);
      continue;
    }

    const lOff = entry.localHeaderOffset;
    if (lOff + 30 > bytes.length || readUint32LE(view, lOff) !== LOCAL_SIG) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${entry.cleanPath} (damaged header)`);
      continue;
    }
    const localNameLen = readUint16LE(view, lOff + 26);
    const localExtraLen = readUint16LE(view, lOff + 28);
    const dataStart = lOff + 30 + localNameLen + localExtraLen;
    const dataEnd = dataStart + entry.compressedSize;
    if (dataEnd > bytes.length) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${entry.cleanPath} (truncated entry)`);
      continue;
    }

    const rawData = bytes.subarray(dataStart, dataEnd);
    let outBytes: Uint8Array;
    if (entry.method === 0) {
      outBytes = rawData.slice();
    } else if (entry.method === 8) {
      const cap = Math.min(
        limits.maxSingleEntryBytes,
        Math.max(entry.uncompressedSize + 1024, Math.max(limits.ratioCheckMinBytes, entry.compressedSize * limits.maxCompressionRatio))
      );
      outBytes = await inflateRawBytes(rawData, cap);
    } else {
      skippedUnsupported += 1;
      if (unsupportedSample.length < 8) unsupportedSample.push(`${entry.cleanPath} (unsupported ZIP method)`);
      continue;
    }

    files.push({
      name: entry.fileName,
      relPath: entry.cleanPath,
      mimeType: guessMimeType(entry.fileName),
      data: outBytes,
    });
  }

  options?.onProgress?.({ done: entries.length, total: entries.length, currentName: '' });

  return {
    files,
    totalEntries: entryCount,
    supportedCount: files.length,
    skippedUnsupported,
    skippedUnsafe,
    skippedSystem,
    unsafeReasons,
    unsupportedSample,
  };
}
