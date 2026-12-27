/**
 * Shared Find People export engine (ZIP + CSV + Safe Reselection + Part Splitting).
 *
 * Works identically for:
 * - Right after scanning in Find People (using live in-memory Blobs)
 * - After page reload in Find People (using saved IndexedDB originals or safe reselection)
 * - From History (using saved IndexedDB originals or safe reselection)
 *
 * Guarantees:
 * - Never changes matching logic.
 * - Never includes rejected matches in ZIP or CSV.
 * - Places Possible matches in `<Person>/Possible/` only when explicitly enabled.
 * - Never silently skips missing images or outputs a CSV-only ZIP.
 * - Never substitutes a tiny preview thumbnail in place of an original file.
 * - Splits large exports into phone-safe ZIP parts using streaming CRC32 + Blob references
 *   (flat JS heap, UTF-8 filenames, progress callback, instant Cancel).
 */
import { formatTimecode, type FindMatchEntry, type FindPerson } from './findPeopleEngine';
import type { FindPeopleHistoryPayload, StoredFindSourceRecord } from './facenestDb';

export const PHONE_MAX_ZIP_PART_BYTES = 80 * 1024 * 1024; // 80 MB per part on phones
export const PHONE_MAX_ZIP_PART_FILES = 150;
export const DESKTOP_MAX_ZIP_PART_BYTES = 250 * 1024 * 1024; // 250 MB per part on desktop
export const DESKTOP_MAX_ZIP_PART_FILES = 400;
const CRC_CHUNK_BYTES = 1024 * 1024; // 1 MB chunk for flat-RAM CRC32

export interface FindExportSourceMeta {
  sourceId: string;
  sourceKind: 'image' | 'pdf-page' | 'video-frame';
  fileName: string;
  relPath: string;
  pageNumber?: number;
  totalPages?: number;
  timestampSeconds?: number;
  durationSeconds?: number;
  videoId?: string;
  videoFileName?: string;
  sourceSizeBytes?: number;
  sourceSha256?: string;
  sourceLastModified?: number;
  containerFileName?: string;
  containerSizeBytes?: number;
  containerSha256?: string;
  containerLastModified?: number;
  mimeType?: string;
}

export interface FindExportMatchItem {
  matchId: string;
  personId: string;
  personName: string;
  status: 'confident' | 'possible' | 'confirmed' | 'rejected';
  score: number;
  source: FindExportSourceMeta;
}

export interface FindExportPlannedEntry {
  key: string; // unique entry key (`folder/zipFileName`)
  matchId: string;
  personId: string;
  personName: string;
  status: 'confident' | 'possible' | 'confirmed';
  score: number;
  folder: string; // `<Person>` or `<Person>/Possible`
  zipFileName: string;
  zipPath: string; // `<folder>/<zipFileName>`
  source: FindExportSourceMeta;
  available: boolean;
  sizeBytes: number;
  origin?: 'memory' | 'saved' | 'reselected';
}

export interface FindExportMissingSource {
  source: FindExportSourceMeta;
  affectedPeople: string[];
  matchCount: number;
}

export interface FindExportManifest {
  includedEntries: FindExportPlannedEntry[];
  availableEntries: FindExportPlannedEntry[];
  missingEntries: FindExportPlannedEntry[];
  missingSources: FindExportMissingSource[];
  peopleCount: number;
  photosCount: number;
  pdfPagesCount: number;
  videoFramesCount: number;
  uniqueSourcesCount: number;
  estimatedBytes: number;
  possibleIncludedCount: number;
  possibleExcludedCount: number;
  rejectedExcludedCount: number;
}

export interface FindZipPart {
  partIndex: number; // 1-based
  totalParts: number;
  entries: FindExportPlannedEntry[];
  estimatedBytes: number;
  filename: string;
}

export interface ReselectMismatch {
  fileName: string;
  reason: string;
}

export interface ReselectMatchResult {
  matchedBlobs: Map<string, Blob>;
  matchedSourceIds: string[];
  stillMissingCount: number;
  rejectedMismatches: ReselectMismatch[];
  errors: string[];
}

export type SourceMetaRecord = Omit<StoredFindSourceRecord, 'blob'> & { blobSize: number };

export function detectPhoneLikeDevice(): boolean {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  if (/iPhone|iPad|iPod|Android|Mobile/i.test(ua)) return true;
  if (typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches) {
    return window.innerWidth < 1024;
  }
  return false;
}

export function getDefaultZipLimits(): { maxPartBytes: number; maxFilesPerPart: number; isPhone: boolean } {
  const isPhone = detectPhoneLikeDevice();
  return isPhone
    ? { maxPartBytes: PHONE_MAX_ZIP_PART_BYTES, maxFilesPerPart: PHONE_MAX_ZIP_PART_FILES, isPhone }
    : { maxPartBytes: DESKTOP_MAX_ZIP_PART_BYTES, maxFilesPerPart: DESKTOP_MAX_ZIP_PART_FILES, isPhone };
}

function sanitizeZipFolderName(raw: string, fallback = 'Unnamed Person'): string {
  const cleaned = raw
    .replace(/[\x00-\x1f\x7f<>:"/\\|?*]+/g, '_')
    .replace(/\.{2,}/g, '')
    .replace(/\s+/g, ' ')
    .replace(/_+/g, '_')
    .replace(/^[._\s]+|[._\s]+$/g, '');
  if (!cleaned || cleaned === '.' || cleaned === '..') return fallback;
  return cleaned;
}

function sanitizeZipFileName(raw: string, fallback = 'image.jpg'): string {
  const base = raw.split(/[\\/]/).pop() ?? raw;
  const cleaned = base
    .replace(/[\x00-\x1f\x7f<>:"/\\|?*]+/g, '_')
    .replace(/^\.+/, '')
    .trim();
  if (!cleaned || cleaned === '.' || cleaned === '..') return fallback;
  return cleaned;
}

function makeUniqueName(desired: string, usedLower: Set<string>): string {
  let candidate = sanitizeZipFileName(desired);
  if (!usedLower.has(candidate.toLowerCase())) {
    usedLower.add(candidate.toLowerCase());
    return candidate;
  }
  const dot = candidate.lastIndexOf('.');
  const stem = dot > 0 ? candidate.slice(0, dot) : candidate;
  const ext = dot > 0 ? candidate.slice(dot) : '';
  let n = 1;
  while (usedLower.has(`${stem}_${n}${ext}`.toLowerCase())) {
    n += 1;
  }
  candidate = `${stem}_${n}${ext}`;
  usedLower.add(candidate.toLowerCase());
  return candidate;
}

function getContainerBaseName(relPath: string | undefined, fallback: string): string {
  if (!relPath) return fallback;
  const parts = relPath.split(/[\\/]/);
  return parts[parts.length - 1] || fallback;
}

export function buildExportItemsFromLive(
  matches: FindMatchEntry[],
  people: FindPerson[],
  sourceMetasById?: Map<string, Partial<FindExportSourceMeta>>
): FindExportMatchItem[] {
  const personName = new Map(people.map((p) => [p.id, p.name]));
  return matches.map((m) => {
    const extra = sourceMetasById?.get(m.sourceItem.id);
    const kind = m.sourceItem.sourceKind;
    const containerFallback =
      kind === 'pdf-page'
        ? getContainerBaseName(m.sourceItem.relPath, m.sourceItem.fileName)
        : kind === 'video-frame'
          ? m.sourceItem.videoFileName ?? getContainerBaseName(m.sourceItem.relPath, m.sourceItem.fileName)
          : undefined;
    return {
      matchId: m.id,
      personId: m.personId,
      personName: personName.get(m.personId) ?? m.personId,
      status: m.status,
      score: m.score,
      source: {
        sourceId: m.sourceItem.id,
        sourceKind: kind,
        fileName: m.sourceItem.fileName,
        relPath: m.sourceItem.relPath || m.sourceItem.fileName,
        pageNumber: m.sourceItem.pageNumber,
        totalPages: m.sourceItem.totalPages,
        timestampSeconds: m.sourceItem.timestampSeconds,
        durationSeconds: m.sourceItem.durationSeconds,
        videoId: m.sourceItem.videoId,
        videoFileName: m.sourceItem.videoFileName,
        sourceSizeBytes: extra?.sourceSizeBytes,
        sourceSha256: extra?.sourceSha256,
        sourceLastModified: extra?.sourceLastModified,
        containerFileName: extra?.containerFileName ?? containerFallback,
        containerSizeBytes: extra?.containerSizeBytes,
        containerSha256: extra?.containerSha256,
        containerLastModified: extra?.containerLastModified,
        mimeType: extra?.mimeType,
      },
    };
  });
}

export function buildExportItemsFromHistory(payload: FindPeopleHistoryPayload): FindExportMatchItem[] {
  const personName = new Map(payload.people.map((p) => [p.id, p.name]));
  return payload.matches.map((hm, idx) => {
    const sourceKind: 'image' | 'pdf-page' | 'video-frame' =
      hm.kind === 'pdf' ? 'pdf-page' : hm.kind === 'video' ? 'video-frame' : 'image';
    const status: 'confident' | 'possible' | 'confirmed' | 'rejected' =
      hm.decision === 'confirmed'
        ? 'confirmed'
        : hm.decision === 'rejected'
          ? 'rejected'
          : hm.tier === 'possible'
            ? 'possible'
            : 'confident';
    const pageNumber =
      hm.pageNumber ??
      (sourceKind === 'pdf-page'
        ? parsePageNumberFromName(hm.fileName)
        : undefined);
    const timestampSeconds =
      hm.timestampSeconds ??
      (sourceKind === 'video-frame'
        ? parseTimestampFromName(hm.fileName)
        : undefined);
    const containerFallback =
      sourceKind === 'pdf-page'
        ? hm.containerFileName ?? getContainerBaseName(hm.relPath || hm.label, hm.fileName)
        : sourceKind === 'video-frame'
          ? hm.containerFileName ?? hm.videoFileName ?? getContainerBaseName(hm.relPath || hm.label, hm.fileName)
          : undefined;
    return {
      matchId: hm.matchId ?? `${hm.personId}::${hm.sourceId}::${hm.faceIndex ?? idx}`,
      personId: hm.personId,
      personName: hm.personName || personName.get(hm.personId) || hm.personId,
      status,
      score: hm.score,
      source: {
        sourceId: hm.sourceId,
        sourceKind,
        fileName: hm.fileName,
        relPath: hm.relPath || hm.label || hm.fileName,
        pageNumber,
        totalPages: hm.totalPages,
        timestampSeconds,
        durationSeconds: hm.durationSeconds,
        videoId: hm.videoId,
        videoFileName: hm.videoFileName ?? (sourceKind === 'video-frame' ? containerFallback : undefined),
        sourceSizeBytes: hm.sourceSizeBytes,
        sourceSha256: hm.sourceSha256,
        sourceLastModified: hm.sourceLastModified,
        containerFileName: containerFallback,
        containerSizeBytes: hm.containerSizeBytes,
        containerSha256: hm.containerSha256,
        containerLastModified: hm.containerLastModified,
        mimeType: hm.mimeType,
      },
    };
  });
}

function parsePageNumberFromName(name: string): number | undefined {
  const m = /_page_(\d+)/i.exec(name);
  if (!m) return undefined;
  const n = Number(m[1]);
  return Number.isFinite(n) && n >= 1 ? n : undefined;
}

function parseTimestampFromName(name: string): number | undefined {
  const m = /_(\d+)-(\d+)(?:-(\d+))?\.[a-z0-9]+$/i.exec(name);
  if (!m) return undefined;
  if (m[3] !== undefined) {
    return Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]);
  }
  return Number(m[1]) * 60 + Number(m[2]);
}

export function buildFindExportManifest(
  items: FindExportMatchItem[],
  options: {
    includePossible: boolean;
    memoryBlobs?: Map<string, Blob>;
    reselectedBlobs?: Map<string, Blob>;
    savedMetas?: Map<string, SourceMetaRecord>;
  }
): FindExportManifest {
  let rejectedExcludedCount = 0;
  let possibleExcludedCount = 0;
  let possibleIncludedCount = 0;

  const eligible: Array<Exclude<FindExportMatchItem, { status: 'rejected' }>> = [];
  for (const item of items) {
    if (item.status === 'rejected') {
      rejectedExcludedCount += 1;
      continue;
    }
    if (item.status === 'possible' && !options.includePossible) {
      possibleExcludedCount += 1;
      continue;
    }
    if (item.status === 'possible') possibleIncludedCount += 1;
    eligible.push(item as Exclude<FindExportMatchItem, { status: 'rejected' }>);
  }

  // Deterministic order: person name A-Z, confident/confirmed before possible, highest score first
  eligible.sort((a, b) => {
    const pn = a.personName.localeCompare(b.personName);
    if (pn !== 0) return pn;
    const ta = a.status === 'possible' ? 1 : 0;
    const tb = b.status === 'possible' ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (b.score !== a.score) return b.score - a.score;
    return a.source.fileName.localeCompare(b.source.fileName);
  });

  const usedPerFolder = new Map<string, Set<string>>();
  const includedEntries: FindExportPlannedEntry[] = [];
  const availableEntries: FindExportPlannedEntry[] = [];
  const missingEntries: FindExportPlannedEntry[] = [];
  const missingBySourceId = new Map<string, { source: FindExportSourceMeta; people: Set<string>; count: number }>();
  const seenPeople = new Set<string>();
  const seenUniqueSources = new Set<string>();
  let photosCount = 0;
  let pdfPagesCount = 0;
  let videoFramesCount = 0;
  let estimatedBytes = 0;

  for (const item of eligible) {
    const baseFolder = sanitizeZipFolderName(item.personName);
    const folder = item.status === 'possible' ? `${baseFolder}/Possible` : baseFolder;
    const used = usedPerFolder.get(folder) ?? new Set<string>();
    usedPerFolder.set(folder, used);

    const zipFileName = makeUniqueName(item.source.fileName, used);
    const zipPath = `${folder}/${zipFileName}`;

    const memBlob = options.memoryBlobs?.get(item.source.sourceId);
    const reselBlob = options.reselectedBlobs?.get(item.source.sourceId);
    const savedMeta = options.savedMetas?.get(item.source.sourceId);

    let available = false;
    let sizeBytes = 0;
    let origin: 'memory' | 'saved' | 'reselected' | undefined;

    if (memBlob && memBlob.size > 0) {
      available = true;
      sizeBytes = memBlob.size;
      origin = 'memory';
    } else if (reselBlob && reselBlob.size > 0) {
      available = true;
      sizeBytes = reselBlob.size;
      origin = 'reselected';
    } else if (savedMeta && savedMeta.isOriginal && savedMeta.blobSize > 0) {
      available = true;
      sizeBytes = savedMeta.blobSize;
      origin = 'saved';
    } else {
      sizeBytes = item.source.sourceSizeBytes ?? 0;
    }

    const entry: FindExportPlannedEntry = {
      key: zipPath,
      matchId: item.matchId,
      personId: item.personId,
      personName: item.personName,
      status: item.status as 'confident' | 'possible' | 'confirmed',
      score: item.score,
      folder,
      zipFileName,
      zipPath,
      source: item.source,
      available,
      sizeBytes,
      origin,
    };

    includedEntries.push(entry);
    seenPeople.add(item.personId);
    seenUniqueSources.add(item.source.sourceId);
    if (item.source.sourceKind === 'pdf-page') pdfPagesCount += 1;
    else if (item.source.sourceKind === 'video-frame') videoFramesCount += 1;
    else photosCount += 1;

    if (available) {
      availableEntries.push(entry);
      estimatedBytes += sizeBytes;
    } else {
      missingEntries.push(entry);
      const prev = missingBySourceId.get(item.source.sourceId) ?? {
        source: item.source,
        people: new Set<string>(),
        count: 0,
      };
      prev.people.add(item.personName);
      prev.count += 1;
      missingBySourceId.set(item.source.sourceId, prev);
    }
  }

  const missingSources: FindExportMissingSource[] = Array.from(missingBySourceId.values()).map((v) => ({
    source: v.source,
    affectedPeople: Array.from(v.people),
    matchCount: v.count,
  }));

  return {
    includedEntries,
    availableEntries,
    missingEntries,
    missingSources,
    peopleCount: seenPeople.size,
    photosCount,
    pdfPagesCount,
    videoFramesCount,
    uniqueSourcesCount: seenUniqueSources.size,
    estimatedBytes,
    possibleIncludedCount,
    possibleExcludedCount,
    rejectedExcludedCount,
  };
}

function csvEscape(val: string): string {
  if (/[",\n\r]/.test(val)) {
    return `"${val.replace(/"/g, '""')}"`;
  }
  return val;
}

export function buildFindExportCsv(
  entries: FindExportPlannedEntry[],
  options?: { partByEntryKey?: Map<string, string> }
): string {
  const includePart = Boolean(options?.partByEntryKey && options.partByEntryKey.size > 0);
  const header = includePart
    ? 'person,status,source_type,file,page_or_time,score_percent,zip_path,included_in_zip,zip_part'
    : 'person,status,source_type,file,page_or_time,score_percent,zip_path,included_in_zip';
  const rows: string[] = [header];

  for (const e of entries) {
    const fileLabel =
      e.source.sourceKind === 'video-frame'
        ? e.source.videoFileName ?? e.source.containerFileName ?? e.source.fileName
        : e.source.relPath || e.source.fileName;
    const pageOrTime =
      e.source.sourceKind === 'pdf-page'
        ? `Page ${e.source.pageNumber ?? 1}`
        : e.source.sourceKind === 'video-frame'
          ? formatTimecode(e.source.timestampSeconds ?? 0)
          : '';
    const cols = [
      csvEscape(e.personName),
      csvEscape(e.status),
      csvEscape(e.source.sourceKind),
      csvEscape(fileLabel),
      csvEscape(pageOrTime),
      (e.score * 100).toFixed(1),
      csvEscape(e.zipPath),
      e.available ? 'yes' : 'missing',
    ];
    if (includePart) {
      cols.push(csvEscape(options?.partByEntryKey?.get(e.key) ?? ''));
    }
    rows.push(cols.join(','));
  }
  return rows.join('\n') + '\n';
}

export function buildStandaloneCsvFromItems(
  items: FindExportMatchItem[],
  includePossible: boolean
): string {
  const manifest = buildFindExportManifest(items, { includePossible });
  const header = 'person,status,source_type,file,page_or_time,score_percent,zip_folder,zip_file';
  const rows: string[] = [header];
  for (const e of manifest.includedEntries) {
    const fileLabel =
      e.source.sourceKind === 'video-frame'
        ? e.source.videoFileName ?? e.source.containerFileName ?? e.source.fileName
        : e.source.relPath || e.source.fileName;
    const pageOrTime =
      e.source.sourceKind === 'pdf-page'
        ? `Page ${e.source.pageNumber ?? 1}`
        : e.source.sourceKind === 'video-frame'
          ? formatTimecode(e.source.timestampSeconds ?? 0)
          : '';
    rows.push(
      [
        csvEscape(e.personName),
        csvEscape(e.status),
        csvEscape(e.source.sourceKind),
        csvEscape(fileLabel),
        csvEscape(pageOrTime),
        (e.score * 100).toFixed(1),
        csvEscape(e.folder),
        csvEscape(e.zipFileName),
      ].join(',')
    );
  }
  return rows.join('\n') + '\n';
}

export function computeZipPartPlan(
  availableEntries: FindExportPlannedEntry[],
  baseFilename: string,
  limits?: { maxPartBytes?: number; maxFilesPerPart?: number }
): FindZipPart[] {
  if (availableEntries.length === 0) return [];
  const defaults = getDefaultZipLimits();
  const maxBytes = Math.max(1024 * 1024, limits?.maxPartBytes ?? defaults.maxPartBytes);
  const maxFiles = Math.max(1, limits?.maxFilesPerPart ?? defaults.maxFilesPerPart);

  const buckets: Array<{ entries: FindExportPlannedEntry[]; bytes: number }> = [];
  let cur: FindExportPlannedEntry[] = [];
  let curBytes = 0;

  for (const entry of availableEntries) {
    const sz = Math.max(0, entry.sizeBytes);
    const wouldExceedBytes = cur.length > 0 && curBytes + sz > maxBytes;
    const wouldExceedCount = cur.length >= maxFiles;
    if (wouldExceedBytes || wouldExceedCount) {
      buckets.push({ entries: cur, bytes: curBytes });
      cur = [];
      curBytes = 0;
    }
    cur.push(entry);
    curBytes += sz;
  }
  if (cur.length > 0) {
    buckets.push({ entries: cur, bytes: curBytes });
  }

  const totalParts = buckets.length;
  const cleanBase = baseFilename.replace(/\.zip$/i, '') || 'FaceNest_Find_People';
  return buckets.map((b, i) => {
    const partIndex = i + 1;
    const filename =
      totalParts === 1
        ? `${cleanBase}.zip`
        : `${cleanBase}_part${partIndex}of${totalParts}.zip`;
    return {
      partIndex,
      totalParts,
      entries: b.entries,
      estimatedBytes: b.bytes,
      filename,
    };
  });
}

// ---------------------------------------------------------------------------
// Incremental CRC32 + Flat-RAM Streaming PKZIP (STORE, UTF-8 bit 11) Builder
// ---------------------------------------------------------------------------
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32Update(crc: number, bytes: Uint8Array): number {
  let c = crc >>> 0;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return c >>> 0;
}

export async function computeBlobCrc32(
  blob: Blob,
  shouldCancel?: () => boolean
): Promise<number> {
  let crc = 0xffffffff;
  let offset = 0;
  const total = blob.size;
  while (offset < total) {
    if (shouldCancel?.()) throw new Error('ZIP export cancelled.');
    const end = Math.min(total, offset + CRC_CHUNK_BYTES);
    const buf = await blob.slice(offset, end).arrayBuffer();
    crc = crc32Update(crc, new Uint8Array(buf));
    offset = end;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

const UTF8_FLAG = 0x0800;

export async function buildSingleZipPartBlob(
  part: FindZipPart,
  csvText: string,
  resolveBlob: (entry: FindExportPlannedEntry) => Promise<Blob | null>,
  options?: {
    onProgress?: (info: {
      partIndex: number;
      totalParts: number;
      doneInPart: number;
      totalInPart: number;
      currentName: string;
    }) => void;
    shouldCancel?: () => boolean;
  }
): Promise<{ blob: Blob; addedCount: number; skippedMissingCount: number }> {
  const encoder = new TextEncoder();
  const bodyParts: BlobPart[] = [];
  const centralParts: Uint8Array<ArrayBuffer>[] = [];
  let offset = 0;
  let entryCount = 0;
  let addedCount = 0;
  let skippedMissingCount = 0;

  const appendEntry = (zipPath: string, payloadBlob: Blob, size: number, crc: number) => {
    const safePath = zipPath.replace(/\\/g, '/').replace(/^\/+/, '');
    const nameBytes = encoder.encode(safePath);

    const localHeader = new Uint8Array(new ArrayBuffer(30 + nameBytes.length));
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true); // signature
    lv.setUint16(4, 20, true); // version needed
    lv.setUint16(6, UTF8_FLAG, true); // UTF-8 filename flag
    lv.setUint16(8, 0, true); // method = STORE
    lv.setUint16(10, 0, true); // mod time
    lv.setUint16(12, 0, true); // mod date
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    localHeader.set(nameBytes, 30);

    const centralHeader = new Uint8Array(new ArrayBuffer(46 + nameBytes.length));
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true); // signature
    cv.setUint16(4, 20, true); // version made by
    cv.setUint16(6, 20, true); // version needed
    cv.setUint16(8, UTF8_FLAG, true); // UTF-8 filename flag
    cv.setUint16(10, 0, true); // method = STORE
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    centralHeader.set(nameBytes, 46);

    // Push Blob directly so we NEVER hold all image bytes simultaneously in JS heap.
    bodyParts.push(localHeader, payloadBlob);
    centralParts.push(centralHeader);
    offset += localHeader.length + size;
    entryCount += 1;
  };

  for (let i = 0; i < part.entries.length; i++) {
    if (options?.shouldCancel?.()) {
      throw new Error('ZIP export cancelled.');
    }
    const entry = part.entries[i];
    const blob = await resolveBlob(entry);
    if (!blob || blob.size === 0) {
      skippedMissingCount += 1;
    } else {
      const crc = await computeBlobCrc32(blob, options?.shouldCancel);
      appendEntry(entry.zipPath, blob, blob.size, crc);
      addedCount += 1;
    }

    options?.onProgress?.({
      partIndex: part.partIndex,
      totalParts: part.totalParts,
      doneInPart: i + 1,
      totalInPart: part.entries.length,
      currentName: entry.zipFileName,
    });

    // Yield regularly to keep phone UI responsive and Cancel button instant.
    if (i % 4 === 3 || i === part.entries.length - 1) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  // Always include matches.csv inside every ZIP part.
  const csvBytes = encoder.encode(csvText);
  const csvCrc = (crc32Update(0xffffffff, csvBytes) ^ 0xffffffff) >>> 0;
  appendEntry('matches.csv', new Blob([csvBytes], { type: 'text/csv;charset=utf-8' }), csvBytes.length, csvCrc);

  let centralSize = 0;
  for (const cp of centralParts) centralSize += cp.length;

  const endRecord = new Uint8Array(new ArrayBuffer(22));
  const ev = new DataView(endRecord.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entryCount, true);
  ev.setUint16(10, entryCount, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  return {
    blob: new Blob([...bodyParts, ...centralParts, endRecord], { type: 'application/zip' }),
    addedCount,
    skippedMissingCount,
  };
}

// ---------------------------------------------------------------------------
// Safe Reselection Matcher (images by SHA-256 or name+size; PDFs/videos by
// SHA-256 or name+size, re-rendering/extracting ONLY the matched pages/times)
// ---------------------------------------------------------------------------
export interface SafeReselectDeps {
  sha256File: (file: Blob) => Promise<string>;
  renderPdfPages?: (
    file: File,
    pageNumbers: number[],
    onProgress?: (done: number, total: number) => void,
    shouldCancel?: () => boolean
  ) => Promise<Map<number, Blob>>;
  extractVideoFrames?: (
    file: File,
    timestampsSeconds: number[],
    onProgress?: (done: number, total: number) => void,
    shouldCancel?: () => boolean
  ) => Promise<Map<number, Blob>>;
  isPdfFile?: (file: File) => boolean;
  isVideoFile?: (file: File) => boolean;
  isImageFile?: (file: File) => boolean;
  onStatus?: (message: string) => void;
  shouldCancel?: () => boolean;
}

function getRelPath(f: File): string {
  return (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name;
}

function defaultIsPdf(f: File): boolean {
  return f.type === 'application/pdf' || /\.pdf$/i.test(f.name);
}

function defaultIsVideo(f: File): boolean {
  return f.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|webm|m4v|3gp)$/i.test(f.name);
}

function defaultIsImage(f: File): boolean {
  return f.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp|gif|heic|heif)$/i.test(f.name);
}

export async function matchReselectedFilesSafely(
  missingSources: FindExportMissingSource[],
  pickedFiles: File[],
  deps: SafeReselectDeps
): Promise<ReselectMatchResult> {
  const matchedBlobs = new Map<string, Blob>();
  const matchedSourceIds: string[] = [];
  const rejectedMismatches: ReselectMismatch[] = [];
  const errors: string[] = [];

  if (missingSources.length === 0 || pickedFiles.length === 0) {
    return {
      matchedBlobs,
      matchedSourceIds,
      stillMissingCount: missingSources.length,
      rejectedMismatches,
      errors,
    };
  }

  const isPdf = deps.isPdfFile ?? defaultIsPdf;
  const isVideo = deps.isVideoFile ?? defaultIsVideo;
  const isImg = deps.isImageFile ?? defaultIsImage;

  const pickedImages = pickedFiles.filter((f) => isImg(f));
  const pickedPdfs = pickedFiles.filter((f) => isPdf(f));
  const pickedVideos = pickedFiles.filter((f) => isVideo(f));

  const missingImages = missingSources.filter((ms) => ms.source.sourceKind === 'image');
  const missingPdfPages = missingSources.filter((ms) => ms.source.sourceKind === 'pdf-page');
  const missingVideoFrames = missingSources.filter((ms) => ms.source.sourceKind === 'video-frame');

  // 1. Match IMAGES safely (exact SHA-256 first, or exact name+size; reject mismatches!)
  if (missingImages.length > 0 && pickedImages.length > 0) {
    deps.onStatus?.(`Matching ${missingImages.length} photo(s)...`);
    const needsHash = missingImages.some((m) => Boolean(m.source.sourceSha256));
    const hashCache = new Map<File, string>();
    const byHash = new Map<string, File[]>();
    const byName = new Map<string, File[]>();

    for (const f of pickedImages) {
      const nl = f.name.toLowerCase();
      const arr = byName.get(nl) ?? [];
      arr.push(f);
      byName.set(nl, arr);
    }

    if (needsHash) {
      for (let i = 0; i < pickedImages.length; i++) {
        if (deps.shouldCancel?.()) break;
        const f = pickedImages[i];
        try {
          const h = await deps.sha256File(f);
          hashCache.set(f, h);
          const list = byHash.get(h) ?? [];
          list.push(f);
          byHash.set(h, list);
        } catch {
          // ignore unreadable file
        }
      }
    }

    for (const ms of missingImages) {
      if (deps.shouldCancel?.()) break;
      const s = ms.source;
      let chosen: File | null = null;

      if (s.sourceSha256) {
        const hashHits = byHash.get(s.sourceSha256) ?? [];
        if (hashHits.length === 1) {
          chosen = hashHits[0];
        } else if (hashHits.length > 1) {
          chosen =
            hashHits.find((f) => getRelPath(f) === s.relPath) ??
            hashHits.find((f) => f.name.toLowerCase() === s.fileName.toLowerCase()) ??
            hashHits[0];
        } else {
          // Name existed, check if user picked a different file with the same name!
          const sameName = byName.get(s.fileName.toLowerCase()) ?? [];
          if (sameName.length > 0) {
            rejectedMismatches.push({
              fileName: s.fileName,
              reason: 'Same filename found, but file contents (hash) do not match the scanned photo.',
            });
          }
        }
      } else if (typeof s.sourceSizeBytes === 'number' && s.sourceSizeBytes > 0) {
        const sameName = byName.get(s.fileName.toLowerCase()) ?? [];
        const sizeMatches = sameName.filter((f) => f.size === s.sourceSizeBytes);
        if (sizeMatches.length === 1) {
          chosen = sizeMatches[0];
        } else if (sizeMatches.length > 1) {
          chosen =
            sizeMatches.find((f) => getRelPath(f) === s.relPath) ??
            (s.sourceLastModified ? sizeMatches.find((f) => f.lastModified === s.sourceLastModified) : undefined) ??
            null;
          if (!chosen) {
            rejectedMismatches.push({
              fileName: s.fileName,
              reason: 'Multiple files have the same name and size — select the exact folder to match safely.',
            });
          }
        } else if (sameName.length > 0) {
          rejectedMismatches.push({
            fileName: s.fileName,
            reason: `Same filename found, but size differs (expected ${s.sourceSizeBytes} B, got ${sameName[0].size} B).`,
          });
        }
      } else {
        // Legacy entry saved without hash or size: allow ONLY unambiguous exact filename match.
        const sameName = byName.get(s.fileName.toLowerCase()) ?? [];
        if (sameName.length === 1) {
          chosen = sameName[0];
        } else if (sameName.length > 1) {
          rejectedMismatches.push({
            fileName: s.fileName,
            reason: 'Multiple files share this name and no hash/size was saved for this older scan.',
          });
        }
      }

      if (chosen) {
        matchedBlobs.set(s.sourceId, chosen);
        matchedSourceIds.push(s.sourceId);
      }
    }
  }

  // 2. Match PDFs safely and render ONLY the matched page numbers!
  if (missingPdfPages.length > 0 && pickedPdfs.length > 0 && deps.renderPdfPages) {
    const groups = new Map<string, FindExportMissingSource[]>();
    for (const ms of missingPdfPages) {
      const key = (ms.source.containerFileName || getContainerBaseName(ms.source.relPath, ms.source.fileName)).toLowerCase();
      const arr = groups.get(key) ?? [];
      arr.push(ms);
      groups.set(key, arr);
    }

    const pdfHashes = new Map<File, string>();
    const needsPdfHash = missingPdfPages.some((m) => Boolean(m.source.containerSha256));
    if (needsPdfHash) {
      for (const pdf of pickedPdfs) {
        if (deps.shouldCancel?.()) break;
        if (pdf.size <= 150 * 1024 * 1024) {
          try {
            pdfHashes.set(pdf, await deps.sha256File(pdf));
          } catch {
            // ignore
          }
        }
      }
    }

    for (const [, pages] of groups.entries()) {
      if (deps.shouldCancel?.()) break;
      const sample = pages[0].source;
      const expectedName = sample.containerFileName || getContainerBaseName(sample.relPath, sample.fileName);
      let chosenPdf: File | null = null;

      if (sample.containerSha256) {
        for (const [f, h] of pdfHashes.entries()) {
          if (h === sample.containerSha256) {
            chosenPdf = f;
            break;
          }
        }
        if (!chosenPdf && pickedPdfs.some((f) => f.name.toLowerCase() === expectedName.toLowerCase())) {
          rejectedMismatches.push({
            fileName: expectedName,
            reason: 'PDF filename matches, but its contents (hash) do not match the scanned PDF.',
          });
        }
      } else if (typeof sample.containerSizeBytes === 'number' && sample.containerSizeBytes > 0) {
        const sameName = pickedPdfs.filter((f) => f.name.toLowerCase() === expectedName.toLowerCase());
        const exact = sameName.filter((f) => f.size === sample.containerSizeBytes);
        if (exact.length === 1) chosenPdf = exact[0];
        else if (sameName.length > 0 && exact.length === 0) {
          rejectedMismatches.push({
            fileName: expectedName,
            reason: `PDF size differs from scanned file (expected ${sample.containerSizeBytes} B).`,
          });
        }
      } else {
        const sameName = pickedPdfs.filter((f) => f.name.toLowerCase() === expectedName.toLowerCase());
        if (sameName.length === 1) chosenPdf = sameName[0];
      }

      if (!chosenPdf) continue;

      const wantedPageNums = Array.from(
        new Set(
          pages
            .map((p) => p.source.pageNumber)
            .filter((n): n is number => typeof n === 'number' && n >= 1)
        )
      ).sort((a, b) => a - b);

      if (wantedPageNums.length === 0) continue;
      deps.onStatus?.(`Rendering ${wantedPageNums.length} matched page(s) from ${chosenPdf.name}...`);
      try {
        const rendered = await deps.renderPdfPages(
          chosenPdf,
          wantedPageNums,
          (done, total) => deps.onStatus?.(`Rendering ${chosenPdf!.name}: page ${done}/${total}`),
          deps.shouldCancel
        );
        for (const p of pages) {
          const num = p.source.pageNumber;
          const blob = typeof num === 'number' ? rendered.get(num) : undefined;
          if (blob && blob.size > 0) {
            matchedBlobs.set(p.source.sourceId, blob);
            matchedSourceIds.push(p.source.sourceId);
          }
        }
      } catch (err) {
        errors.push(`Could not read PDF "${chosenPdf.name}": ${err instanceof Error ? err.message : 'unknown error'}`);
      }
    }
  }

  // 3. Match VIDEOS safely and extract ONLY the matched timestamps!
  if (missingVideoFrames.length > 0 && pickedVideos.length > 0 && deps.extractVideoFrames) {
    const groups = new Map<string, FindExportMissingSource[]>();
    for (const ms of missingVideoFrames) {
      const key = (
        ms.source.videoFileName ||
        ms.source.containerFileName ||
        getContainerBaseName(ms.source.relPath, ms.source.fileName)
      ).toLowerCase();
      const arr = groups.get(key) ?? [];
      arr.push(ms);
      groups.set(key, arr);
    }

    for (const [, frames] of groups.entries()) {
      if (deps.shouldCancel?.()) break;
      const sample = frames[0].source;
      const expectedName =
        sample.videoFileName ||
        sample.containerFileName ||
        getContainerBaseName(sample.relPath, sample.fileName);
      let chosenVid: File | null = null;

      if (sample.containerSha256) {
        for (const v of pickedVideos) {
          if (v.size <= 150 * 1024 * 1024) {
            try {
              const h = await deps.sha256File(v);
              if (h === sample.containerSha256) {
                chosenVid = v;
                break;
              }
            } catch {
              // ignore
            }
          }
        }
        if (!chosenVid && pickedVideos.some((f) => f.name.toLowerCase() === expectedName.toLowerCase())) {
          rejectedMismatches.push({
            fileName: expectedName,
            reason: 'Video filename matches, but its contents (hash) do not match the scanned video.',
          });
        }
      } else if (typeof sample.containerSizeBytes === 'number' && sample.containerSizeBytes > 0) {
        const sameName = pickedVideos.filter((f) => f.name.toLowerCase() === expectedName.toLowerCase());
        const exact = sameName.filter((f) => f.size === sample.containerSizeBytes);
        if (exact.length === 1) chosenVid = exact[0];
        else if (sameName.length > 0 && exact.length === 0) {
          rejectedMismatches.push({
            fileName: expectedName,
            reason: `Video size differs from scanned file (expected ${sample.containerSizeBytes} B).`,
          });
        }
      } else {
        const sameName = pickedVideos.filter((f) => f.name.toLowerCase() === expectedName.toLowerCase());
        if (sameName.length === 1) chosenVid = sameName[0];
      }

      if (!chosenVid) continue;

      const wantedTimes = Array.from(
        new Set(
          frames
            .map((fr) => (typeof fr.source.timestampSeconds === 'number' ? Number(fr.source.timestampSeconds.toFixed(2)) : undefined))
            .filter((t): t is number => typeof t === 'number' && t >= 0)
        )
      ).sort((a, b) => a - b);

      if (wantedTimes.length === 0) continue;
      deps.onStatus?.(`Extracting ${wantedTimes.length} matched frame(s) from ${chosenVid.name}...`);
      try {
        const extracted = await deps.extractVideoFrames(
          chosenVid,
          wantedTimes,
          (done, total) => deps.onStatus?.(`Extracting ${chosenVid!.name}: frame ${done}/${total}`),
          deps.shouldCancel
        );
        for (const fr of frames) {
          const t =
            typeof fr.source.timestampSeconds === 'number'
              ? Number(fr.source.timestampSeconds.toFixed(2))
              : undefined;
          const blob = typeof t === 'number' ? extracted.get(t) : undefined;
          if (blob && blob.size > 0) {
            matchedBlobs.set(fr.source.sourceId, blob);
            matchedSourceIds.push(fr.source.sourceId);
          }
        }
      } catch (err) {
        errors.push(`Could not read video "${chosenVid.name}": ${err instanceof Error ? err.message : 'unknown error'}`);
      }
    }
  }

  return {
    matchedBlobs,
    matchedSourceIds,
    stillMissingCount: Math.max(0, missingSources.length - matchedSourceIds.length),
    rejectedMismatches,
    errors,
  };
}
