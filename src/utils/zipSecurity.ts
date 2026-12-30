/**
 * Safe streaming ZIP & ZIP64 archive parser and validator for client-side uploads.
 * Works inside Web Workers, browsers, and Node (tests) with zero external dependencies.
 *
 * Key capabilities:
 * - Reads archives up to 100 GB via Blob.slice() streaming (never loads the whole ZIP into RAM).
 * - Full ZIP64 support (ZIP64 EOCD Locator, ZIP64 EOCD Record, ZIP64 Extra Field 0x0001).
 * - Checks free device storage (via navigator.storage.estimate or caller-supplied estimate).
 * - Keeps strict security checks: blocks path traversal (`..`), leading `/`, Windows drive letters (`C:`),
 *   null bytes, control chars, POSIX symlinks, oversized single entries, and zip bombs during streaming.
 * - Skips macOS resource metadata (`__MACOSX/`, `.DS_Store`, `._*`).
 */

export const ZIP_LIMITS = {
  maxArchiveBytes: 100 * 1024 * 1024 * 1024, // 100 GB archive (streamed via slice)
  maxTotalUncompressedBytes: 100 * 1024 * 1024 * 1024, // 100 GB total unpacked
  maxSingleEntryBytes: 2 * 1024 * 1024 * 1024, // 2 GB single file in browser
  maxEntries: 100000,
  maxCompressionRatio: 100, // reject > 100:1 ratio for entries > 64 KB
  ratioCheckMinBytes: 64 * 1024,
  maxCentralDirectoryBytes: 256 * 1024 * 1024, // 256 MB CD safety cap
} as const;

export interface SafePathCheck {
  ok: boolean;
  cleanPath: string;
  reason?: string;
}

export function validateZipEntryPath(rawPath: string): SafePathCheck {
  if (!rawPath || typeof rawPath !== 'string') {
    return { ok: false, cleanPath: '', reason: 'empty path' };
  }
  if (rawPath.includes('\0')) {
    return { ok: false, cleanPath: '', reason: 'null byte in path' };
  }
  if (/^[a-zA-Z]:/.test(rawPath)) {
    return { ok: false, cleanPath: '', reason: 'drive letter not allowed' };
  }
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
  flags: number;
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
  isZip64: boolean;
  totalUncompressedBytes: number;
  archiveBytes: number;
  /** True when the archive was cut off and only its complete entries were recovered. */
  truncated?: boolean;
}

export interface ZipBlobSource {
  size: number;
  slice(start: number, end: number): { arrayBuffer(): Promise<ArrayBuffer>; stream?: () => ReadableStream<Uint8Array> };
}

export function guessMimeType(fileName: string): string {
  const ext = fileName.split('.').pop()?.toLowerCase() ?? '';
  switch (ext) {
    case 'jpg':
    case 'jpeg':
    case 'jpe':
    case 'jfif':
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
    case 'heif':
      return ext === 'heic' ? 'image/heic' : 'image/heif';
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
  if (allowed.has('images') && /^(jpe?g|jpe|jfif|png|webp|gif|bmp|heic|heif|avif)$/.test(ext)) return true;
  if (allowed.has('pdfs') && ext === 'pdf') return true;
  if (allowed.has('videos') && /^(mp4|m4v|mov|webm|3gp|mkv)$/.test(ext)) return true;
  if (allowed.has('audio') && /^(mp3|wav|m4a|aac|ogg|flac)$/.test(ext)) return true;
  return false;
}

const EOCD_SIG = 0x06054b50;
const ZIP64_EOCD_LOCATOR_SIG = 0x07064b50;
const ZIP64_EOCD_SIG = 0x06064b50;
const CD_SIG = 0x02014b50;
const LOCAL_SIG = 0x04034b50;
const ZIP64_EXTRA_ID = 0x0001;

const utf8Decoder = new TextDecoder('utf-8', { fatal: false });

function readUint16LE(view: DataView, off: number): number {
  return view.getUint16(off, true);
}
function readUint32LE(view: DataView, off: number): number {
  return view.getUint32(off, true);
}
function readUint64LE(view: DataView, off: number): number {
  const lo = view.getUint32(off, true);
  const hi = view.getUint32(off + 4, true);
  if (hi > 0x001fffff) {
    throw new Error('ZIP64 offset/size exceeds safe browser integer limit (9 PB).');
  }
  return hi * 0x100000000 + lo;
}

export async function estimateAvailableStorageBytes(): Promise<number | null> {
  if (typeof navigator === 'undefined' || !navigator.storage?.estimate) {
    return null;
  }
  try {
    const est = await navigator.storage.estimate();
    if (typeof est.quota === 'number' && typeof est.usage === 'number' && Number.isFinite(est.quota)) {
      return Math.max(0, est.quota - est.usage);
    }
  } catch {
    // ignore storage estimate errors in restricted contexts
  }
  return null;
}

function formatBytesHuman(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function parseZip64ExtraField(
  bytes: Uint8Array,
  extraStart: number,
  extraLen: number,
  needsUncomp: boolean,
  needsComp: boolean,
  needsOffset: boolean
): { uncompressedSize?: number; compressedSize?: number; localHeaderOffset?: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = extraStart;
  const end = Math.min(bytes.length, extraStart + extraLen);
  while (pos + 4 <= end) {
    const id = readUint16LE(view, pos);
    const sz = readUint16LE(view, pos + 2);
    pos += 4;
    if (id === ZIP64_EXTRA_ID && pos + sz <= end) {
      let cur = pos;
      const out: { uncompressedSize?: number; compressedSize?: number; localHeaderOffset?: number } = {};
      if (needsUncomp && cur + 8 <= pos + sz) {
        out.uncompressedSize = readUint64LE(view, cur);
        cur += 8;
      }
      if (needsComp && cur + 8 <= pos + sz) {
        out.compressedSize = readUint64LE(view, cur);
        cur += 8;
      }
      if (needsOffset && cur + 8 <= pos + sz) {
        out.localHeaderOffset = readUint64LE(view, cur);
      }
      return out;
    }
    pos += sz;
  }
  return {};
}

async function inflateRawBytesStreaming(
  compressedSource: Blob | Uint8Array,
  maxBytes: number,
  compressedSize: number,
  maxRatio: number,
  ratioCheckMinBytes: number
): Promise<Uint8Array> {
  if (typeof DecompressionStream !== 'function') {
    throw new Error('This browser does not support compressed ZIP files yet. Try an uncompressed ZIP or pick the folder directly.');
  }
  const ds = new DecompressionStream('deflate-raw');

  // Stream in 256 KB chunks so memory stays flat during large entry decompression.
  const writePromise = (async () => {
    const writer = ds.writable.getWriter();
    try {
      if (compressedSource instanceof Uint8Array) {
        const CHUNK = 256 * 1024;
        for (let off = 0; off < compressedSource.byteLength; off += CHUNK) {
          const slice = compressedSource.subarray(off, Math.min(compressedSource.byteLength, off + CHUNK));
          const copy = new Uint8Array(slice.byteLength);
          copy.set(slice);
          await writer.write(copy);
        }
      } else if (typeof compressedSource.stream === 'function') {
        const srcReader = compressedSource.stream().getReader();
        while (true) {
          const { done, value } = await srcReader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            await writer.write(value);
          }
        }
      } else {
        const ab = await compressedSource.arrayBuffer();
        await writer.write(new Uint8Array(ab));
      }
      await writer.close();
    } catch {
      await writer.abort().catch(() => {});
    }
  })();

  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        throw new Error('A file inside the ZIP expanded beyond the safe size limit.');
      }
      if (
        total > ratioCheckMinBytes &&
        total > Math.max(1, compressedSize) * maxRatio
      ) {
        await reader.cancel().catch(() => {});
        throw new Error('Blocked unsafe ZIP entry (compression ratio expanded beyond safe limit).');
      }
      chunks.push(value);
    }
  } finally {
    await writePromise;
  }

  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

export interface ExtractZipOptions {
  limits?: Partial<Record<keyof typeof ZIP_LIMITS, number>>;
  /** Optional free-space override (bytes) for testing or caller-cached storage estimates. */
  availableStorageBytes?: number | null;
  /** Skip checking navigator.storage.estimate when caller streams straight to memory without storing. */
  skipStorageCheck?: boolean;
  onProgress?: (info: { done: number; total: number; currentName: string; bytesDone?: number; bytesTotal?: number }) => void;
  /** Streaming callback invoked per extracted file; when set, `summary.files` stays empty to cap RAM. */
  onFile?: (file: ZipExtractedFile) => Promise<void> | void;
  isCancelled?: () => boolean;
}

/**
 * A ZIP cut off by an interrupted download or upload has no directory at its end.
 * Rebuild one from the local headers of the entries that are fully present, so the
 * normal parser (with all of its safety checks) can read them. Returns null when
 * nothing complete can be recovered.
 */
export async function rebuildTruncatedZip(source: Blob): Promise<Blob | null> {
  const CHUNK = 4 * 1024 * 1024;
  const MAX_OFFSET = 0xfffffffe; // classic ZIP offsets only
  const read = async (start: number, end: number) =>
    new Uint8Array(await source.slice(start, Math.min(end, source.size)).arrayBuffer());

  // Data descriptor (PK\x07\x08) whose stored compressed size matches its distance from the data.
  const findDescriptor = async (dataStart: number) => {
    for (let base = dataStart; base < source.size; base += CHUNK) {
      const buf = await read(base, base + CHUNK + 16);
      const view = new DataView(buf.buffer);
      for (let i = 0; i < CHUNK && i + 16 <= buf.length; i++) {
        if (buf[i] !== 0x50 || buf[i + 1] !== 0x4b || buf[i + 2] !== 7 || buf[i + 3] !== 8) continue;
        const compressed = view.getUint32(i + 8, true);
        if (compressed === base + i - dataStart) {
          return { crc: view.getUint32(i + 4, true), compressed, size: view.getUint32(i + 12, true), end: base + i + 16 };
        }
      }
    }
    return null;
  };

  const records: Uint8Array[] = [];
  let offset = 0;
  let completeEnd = 0;
  while (offset + 30 <= source.size && offset < MAX_OFFSET && records.length < ZIP_LIMITS.maxEntries) {
    const head = await read(offset, offset + 30);
    const view = new DataView(head.buffer);
    if (view.getUint32(0, true) !== LOCAL_SIG) break;
    const flags = view.getUint16(6, true);
    const method = view.getUint16(8, true);
    let crc = view.getUint32(14, true);
    let compressed = view.getUint32(18, true);
    let size = view.getUint32(22, true);
    const nameLen = view.getUint16(26, true);
    const extraLen = view.getUint16(28, true);
    const name = await read(offset + 30, offset + 30 + nameLen);
    const dataStart = offset + 30 + nameLen + extraLen;
    let end: number;
    const isFolder = name[name.length - 1] === 0x2f;
    if (flags & 0x08 && compressed === 0 && !isFolder) {
      const found = await findDescriptor(dataStart);
      if (!found) break;
      ({ crc, compressed, size, end } = found);
    } else {
      end = dataStart + compressed;
      if (compressed === 0xffffffff || end > source.size) break;
    }

    const record = new Uint8Array(46 + name.length);
    const out = new DataView(record.buffer);
    out.setUint32(0, CD_SIG, true);
    out.setUint16(4, 20, true);
    out.setUint16(6, 20, true);
    out.setUint16(8, flags, true);
    out.setUint16(10, method, true);
    out.setUint32(16, crc, true);
    out.setUint32(20, compressed, true);
    out.setUint32(24, size, true);
    out.setUint16(28, name.length, true);
    out.setUint32(42, offset, true);
    record.set(name, 46);
    if (!isFolder) records.push(record);
    offset = end;
    completeEnd = end;
  }
  if (records.length === 0 || records.length >= 0xffff) return null;

  const directorySize = records.reduce((sum, r) => sum + r.length, 0);
  const tail = new Uint8Array(22);
  const tv = new DataView(tail.buffer);
  tv.setUint32(0, EOCD_SIG, true);
  tv.setUint16(8, records.length, true);
  tv.setUint16(10, records.length, true);
  tv.setUint32(12, directorySize, true);
  tv.setUint32(16, completeEnd, true);
  return new Blob([source.slice(0, completeEnd), ...(records as BlobPart[]), tail as BlobPart]);
}

/**
 * Safely parses and streams supported entries from a Blob/File ZIP or ZIP64 archive (up to 100 GB).
 * Only the trailing directory tail and Central Directory are read into memory upfront.
 */
export async function extractSafeZipFromBlob(
  source: ZipBlobSource,
  allowedCategories: ReadonlyArray<ZipAllowedCategory>,
  options?: ExtractZipOptions
): Promise<ZipExtractSummary> {
  const limits = { ...ZIP_LIMITS, ...(options?.limits ?? {}) };
  if (source.size > limits.maxArchiveBytes) {
    throw new Error(
      `This ZIP file is too large (${formatBytesHuman(source.size)}, limit ${formatBytesHuman(limits.maxArchiveBytes)}).`
    );
  }
  if (source.size < 22) {
    throw new Error('This file does not look like a valid ZIP archive.');
  }

  // Read only the trailing 65557 + 20 bytes to locate EOCD (and optional ZIP64 EOCD Locator).
  const tailLen = Math.min(source.size, 65557 + 20);
  const tailStart = source.size - tailLen;
  const tailBuf = await source.slice(tailStart, source.size).arrayBuffer();
  const tailBytes = new Uint8Array(tailBuf);
  const tailView = new DataView(tailBuf);

  let eocdLocalOff = -1;
  for (let i = tailBytes.length - 22; i >= 0; i--) {
    if (readUint32LE(tailView, i) === EOCD_SIG) {
      eocdLocalOff = i;
      break;
    }
  }
  if (eocdLocalOff < 0) {
    const rebuilt =
      typeof Blob !== 'undefined' && source instanceof Blob ? await rebuildTruncatedZip(source) : null;
    if (rebuilt) {
      const recovered = await extractSafeZipFromBlob(rebuilt, allowedCategories, options);
      return { ...recovered, truncated: true, archiveBytes: source.size };
    }
    throw new Error('Could not read the ZIP directory. Make sure the file is a valid .zip archive.');
  }

  let entryCount = readUint16LE(tailView, eocdLocalOff + 10);
  let cdSize = readUint32LE(tailView, eocdLocalOff + 12);
  let cdOffset = readUint32LE(tailView, eocdLocalOff + 16);
  let isZip64 = false;

  // Check for ZIP64 EOCD Locator immediately preceding EOCD (20 bytes).
  if (
    entryCount === 0xffff ||
    cdSize === 0xffffffff ||
    cdOffset === 0xffffffff ||
    (eocdLocalOff >= 20 && readUint32LE(tailView, eocdLocalOff - 20) === ZIP64_EOCD_LOCATOR_SIG)
  ) {
    const locOff = eocdLocalOff - 20;
    if (locOff >= 0 && readUint32LE(tailView, locOff) === ZIP64_EOCD_LOCATOR_SIG) {
      const z64EocdOffset = readUint64LE(tailView, locOff + 8);
      if (z64EocdOffset + 56 > source.size) {
        throw new Error('ZIP64 directory locator points past end of file.');
      }
      const z64Buf = await source.slice(z64EocdOffset, Math.min(source.size, z64EocdOffset + 56)).arrayBuffer();
      const z64View = new DataView(z64Buf);
      if (readUint32LE(z64View, 0) !== ZIP64_EOCD_SIG) {
        throw new Error('ZIP64 directory header is damaged.');
      }
      entryCount = readUint64LE(z64View, 32);
      cdSize = readUint64LE(z64View, 40);
      cdOffset = readUint64LE(z64View, 48);
      isZip64 = true;
    } else if (entryCount === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) {
      throw new Error('This ZIP64 archive is missing its directory locator or is incomplete.');
    }
  }

  if (entryCount > limits.maxEntries) {
    throw new Error(`This ZIP contains too many files (${entryCount.toLocaleString()}, limit ${limits.maxEntries.toLocaleString()}).`);
  }
  if (cdSize > limits.maxCentralDirectoryBytes) {
    throw new Error('ZIP directory metadata is too large to open safely.');
  }
  if (cdOffset + cdSize > source.size) {
    throw new Error('ZIP directory is incomplete or damaged.');
  }

  // Read only the Central Directory slice.
  const cdBuf = await source.slice(cdOffset, cdOffset + cdSize).arrayBuffer();
  const cdBytes = new Uint8Array(cdBuf);
  const cdView = new DataView(cdBuf);

  const allowedSet = new Set<ZipAllowedCategory>(allowedCategories);
  const entries: ZipEntryMeta[] = [];
  let pos = 0;
  let totalUncompressed = 0;
  let totalSupportedUncompressed = 0;
  let skippedUnsafe = 0;
  let skippedSystem = 0;
  let skippedUnsupported = 0;
  const unsafeReasons: string[] = [];
  const unsupportedSample: string[] = [];

  for (let i = 0; i < entryCount; i++) {
    if (pos + 46 > cdBytes.length) break;
    if (readUint32LE(cdView, pos) !== CD_SIG) {
      throw new Error('ZIP directory entry is damaged.');
    }
    const flags = readUint16LE(cdView, pos + 8);
    const method = readUint16LE(cdView, pos + 10);
    let compressedSize = readUint32LE(cdView, pos + 20);
    let uncompressedSize = readUint32LE(cdView, pos + 24);
    const nameLen = readUint16LE(cdView, pos + 28);
    const extraLen = readUint16LE(cdView, pos + 30);
    const commentLen = readUint16LE(cdView, pos + 32);
    const externalAttrs = readUint32LE(cdView, pos + 38);
    let localHeaderOffset = readUint32LE(cdView, pos + 42);
    const nameStart = pos + 46;
    const extraStart = nameStart + nameLen;
    if (extraStart + extraLen + commentLen > cdBytes.length) {
      throw new Error('ZIP directory entry is truncated.');
    }
    const rawName = utf8Decoder.decode(cdBytes.subarray(nameStart, extraStart));

    if (uncompressedSize === 0xffffffff || compressedSize === 0xffffffff || localHeaderOffset === 0xffffffff) {
      const z64 = parseZip64ExtraField(
        cdBytes,
        extraStart,
        extraLen,
        uncompressedSize === 0xffffffff,
        compressedSize === 0xffffffff,
        localHeaderOffset === 0xffffffff
      );
      if (z64.uncompressedSize !== undefined) uncompressedSize = z64.uncompressedSize;
      if (z64.compressedSize !== undefined) compressedSize = z64.compressedSize;
      if (z64.localHeaderOffset !== undefined) localHeaderOffset = z64.localHeaderOffset;
      isZip64 = true;
    }

    pos = extraStart + extraLen + commentLen;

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
      if (unsafeReasons.length < 5) {
        unsafeReasons.push(`${pathCheck.cleanPath} (single file exceeds ${formatBytesHuman(limits.maxSingleEntryBytes)})`);
      }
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
      throw new Error(
        `The files inside this ZIP are too large when unpacked (limit ${formatBytesHuman(limits.maxTotalUncompressedBytes)}).`
      );
    }

    const parts = pathCheck.cleanPath.split('/');
    const fileName = parts[parts.length - 1];
    if (!isExtensionAllowed(fileName, allowedSet)) {
      skippedUnsupported += 1;
      if (unsupportedSample.length < 8) unsupportedSample.push(pathCheck.cleanPath);
      continue;
    }

    totalSupportedUncompressed += uncompressedSize;
    entries.push({
      rawName,
      cleanPath: pathCheck.cleanPath,
      fileName,
      method,
      flags,
      compressedSize,
      uncompressedSize,
      localHeaderOffset,
      isSymlink,
    });
  }

  // Check free storage before unpacking larger archives (> 50 MB of supported files).
  if (!options?.skipStorageCheck && totalSupportedUncompressed > 50 * 1024 * 1024) {
    const avail =
      options?.availableStorageBytes !== undefined
        ? options.availableStorageBytes
        : await estimateAvailableStorageBytes();
    if (avail !== null && totalSupportedUncompressed > avail * 0.9) {
      throw new Error(
        `Not enough free browser storage to unpack this ZIP (needs ~${formatBytesHuman(totalSupportedUncompressed)}, ~${formatBytesHuman(avail)} free).`
      );
    }
  }

  const files: ZipExtractedFile[] = [];
  let supportedCount = 0;
  let bytesDone = 0;

  for (let i = 0; i < entries.length; i++) {
    if (options?.isCancelled?.()) {
      throw new Error('ZIP extraction cancelled.');
    }
    const entry = entries[i];
    options?.onProgress?.({
      done: i,
      total: entries.length,
      currentName: entry.fileName,
      bytesDone,
      bytesTotal: totalSupportedUncompressed,
    });

    const lOff = entry.localHeaderOffset;
    if (lOff + 30 > source.size) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${entry.cleanPath} (damaged header offset)`);
      continue;
    }
    const lhBuf = await source.slice(lOff, lOff + 30).arrayBuffer();
    const lhView = new DataView(lhBuf);
    if (readUint32LE(lhView, 0) !== LOCAL_SIG) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${entry.cleanPath} (damaged header)`);
      continue;
    }
    const localNameLen = readUint16LE(lhView, 26);
    const localExtraLen = readUint16LE(lhView, 28);
    const dataStart = lOff + 30 + localNameLen + localExtraLen;
    const dataEnd = dataStart + entry.compressedSize;
    if (dataEnd > source.size) {
      skippedUnsafe += 1;
      if (unsafeReasons.length < 5) unsafeReasons.push(`${entry.cleanPath} (truncated entry)`);
      continue;
    }

    const entrySlice = source.slice(dataStart, dataEnd);
    let outBytes: Uint8Array;
    if (entry.method === 0) {
      const ab = await entrySlice.arrayBuffer();
      outBytes = new Uint8Array(ab);
    } else if (entry.method === 8) {
      const cap = Math.min(
        limits.maxSingleEntryBytes,
        Math.max(
          entry.uncompressedSize + 1024,
          Math.max(limits.ratioCheckMinBytes, Math.max(1, entry.compressedSize) * limits.maxCompressionRatio)
        )
      );
      const rawInput =
        typeof Blob !== 'undefined' && entrySlice instanceof Blob
          ? entrySlice
          : new Uint8Array(await entrySlice.arrayBuffer());
      outBytes = await inflateRawBytesStreaming(
        rawInput,
        cap,
        entry.compressedSize,
        limits.maxCompressionRatio,
        limits.ratioCheckMinBytes
      );
    } else {
      skippedUnsupported += 1;
      if (unsupportedSample.length < 8) unsupportedSample.push(`${entry.cleanPath} (unsupported ZIP method)`);
      continue;
    }

    bytesDone += outBytes.byteLength;
    supportedCount += 1;
    const extracted: ZipExtractedFile = {
      name: entry.fileName,
      relPath: entry.cleanPath,
      mimeType: guessMimeType(entry.fileName),
      data: outBytes,
    };
    if (options?.onFile) {
      await options.onFile(extracted);
    } else {
      files.push(extracted);
    }
  }

  options?.onProgress?.({
    done: entries.length,
    total: entries.length,
    currentName: '',
    bytesDone: totalSupportedUncompressed,
    bytesTotal: totalSupportedUncompressed,
  });

  return {
    files,
    totalEntries: entryCount,
    supportedCount,
    skippedUnsupported,
    skippedUnsafe,
    skippedSystem,
    unsafeReasons,
    unsupportedSample,
    isZip64,
    totalUncompressedBytes: totalSupportedUncompressed,
    archiveBytes: source.size,
  };
}

/**
 * Convenience wrapper for ArrayBuffer callers (tests & small in-memory archives).
 */
export async function extractSafeZipBuffer(
  buffer: ArrayBuffer,
  allowedCategories: ReadonlyArray<ZipAllowedCategory>,
  options?: ExtractZipOptions
): Promise<ZipExtractSummary> {
  const bytes = new Uint8Array(buffer);
  const blobLike: ZipBlobSource = {
    size: bytes.byteLength,
    slice(start: number, end: number) {
      const sub = bytes.slice(Math.max(0, start), Math.min(bytes.byteLength, end));
      return {
        arrayBuffer: async () => sub.buffer as ArrayBuffer,
      };
    },
  };
  return extractSafeZipFromBlob(blobLike, allowedCategories, {
    skipStorageCheck: true,
    ...options,
  });
}
