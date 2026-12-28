import test from 'node:test';
import assert from 'node:assert/strict';
import { deflateRawSync } from 'node:zlib';
import {
  extractSafeZipBuffer,
  extractSafeZipFromBlob,
  guessMimeType,
  isExtensionAllowed,
  validateZipEntryPath,
  ZIP_LIMITS,
} from './zipSecurity';

function u64LE(val: number): Uint8Array {
  const b = new Uint8Array(8);
  const dv = new DataView(b.buffer);
  dv.setUint32(0, val >>> 0, true);
  dv.setUint32(4, Math.floor(val / 0x100000000) >>> 0, true);
  return b;
}

function buildTestZip64(
  entries: Array<{ name: string; data: Uint8Array; method?: 0 | 8 }>
): ArrayBuffer {
  const u16 = (v: number) => {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, v, true);
    return b;
  };
  const u32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    return b;
  };
  const enc = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  let offset = 0;

  for (const e of entries) {
    const nameBytes = enc.encode(e.name);
    const method = e.method ?? 0;
    const comp = method === 8 ? new Uint8Array(deflateRawSync(e.data)) : e.data;
    const localHeader = Buffer.concat([
      u32(0x04034b50),
      u16(45),
      u16(0),
      u16(method),
      u16(0),
      u16(0),
      u32(0),
      u32(comp.length),
      u32(e.data.length),
      u16(nameBytes.length),
      u16(0),
      nameBytes,
      comp,
    ]);
    localParts.push(new Uint8Array(localHeader));

    // ZIP64 extra field with uncompressed, compressed, local offset (3 x 8 = 24 bytes)
    const extraZ64 = Buffer.concat([
      u16(0x0001),
      u16(24),
      u64LE(e.data.length),
      u64LE(comp.length),
      u64LE(offset),
    ]);
    const cdHeader = Buffer.concat([
      u32(0x02014b50),
      u16(45),
      u16(45),
      u16(0),
      u16(method),
      u16(0),
      u16(0),
      u32(0),
      u32(0xffffffff),
      u32(0xffffffff),
      u16(nameBytes.length),
      u16(extraZ64.length),
      u16(0),
      u16(0),
      u16(0),
      u32(0),
      u32(0xffffffff),
      nameBytes,
      extraZ64,
    ]);
    cdParts.push(new Uint8Array(cdHeader));
    offset += localHeader.length;
  }

  const cdBytes = Buffer.concat(cdParts);
  const z64EocdOffset = offset + cdBytes.length;
  const z64Eocd = Buffer.concat([
    u32(0x06064b50),
    u64LE(44), // size of remaining record
    u16(45),
    u16(45),
    u32(0),
    u32(0),
    u64LE(entries.length),
    u64LE(entries.length),
    u64LE(cdBytes.length),
    u64LE(offset),
  ]);
  const z64Locator = Buffer.concat([
    u32(0x07064b50),
    u32(0),
    u64LE(z64EocdOffset),
    u32(1),
  ]);
  const eocd = Buffer.concat([
    u32(0x06054b50),
    u16(0),
    u16(0),
    u16(0xffff),
    u16(0xffff),
    u32(0xffffffff),
    u32(0xffffffff),
    u16(0),
  ]);
  const full = Buffer.concat([...localParts, cdBytes, z64Eocd, z64Locator, eocd]);
  return full.buffer.slice(full.byteOffset, full.byteOffset + full.byteLength);
}

function buildTestZip(
  entries: Array<{ name: string; data: Uint8Array; method?: 0 | 8; externalAttrs?: number }>
): ArrayBuffer {
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  let offset = 0;

  const u16 = (v: number) => {
    const b = new Uint8Array(2);
    new DataView(b.buffer).setUint16(0, v, true);
    return b;
  };
  const u32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    return b;
  };
  const enc = new TextEncoder();

  for (const e of entries) {
    const nameBytes = enc.encode(e.name);
    const method = e.method ?? 0;
    const comp = method === 8 ? new Uint8Array(deflateRawSync(e.data)) : e.data;
    const localHeader = Buffer.concat([
      u32(0x04034b50),
      u16(20),
      u16(0),
      u16(method),
      u16(0),
      u16(0),
      u32(0),
      u32(comp.length),
      u32(e.data.length),
      u16(nameBytes.length),
      u16(0),
      nameBytes,
      comp,
    ]);
    localParts.push(new Uint8Array(localHeader));

    const cdHeader = Buffer.concat([
      u32(0x02014b50),
      u16(20),
      u16(20),
      u16(0),
      u16(method),
      u16(0),
      u16(0),
      u32(0),
      u32(comp.length),
      u32(e.data.length),
      u16(nameBytes.length),
      u16(0),
      u16(0),
      u16(0),
      u16(0),
      u32(e.externalAttrs ?? 0),
      u32(offset),
      nameBytes,
    ]);
    cdParts.push(new Uint8Array(cdHeader));
    offset += localHeader.length;
  }

  const cdBytes = Buffer.concat(cdParts);
  const eocd = Buffer.concat([
    u32(0x06054b50),
    u16(0),
    u16(0),
    u16(entries.length),
    u16(entries.length),
    u32(cdBytes.length),
    u32(offset),
    u16(0),
  ]);
  const full = Buffer.concat([...localParts, cdBytes, eocd]);
  return full.buffer.slice(full.byteOffset, full.byteOffset + full.byteLength);
}

test('validateZipEntryPath blocks traversal, absolute paths, drive letters, null bytes, and skips macOS junk', () => {
  assert.equal(validateZipEntryPath('vacation/day1/img.jpg').ok, true);
  assert.equal(validateZipEntryPath('../secret.jpg').ok, false);
  assert.equal(validateZipEntryPath('sub/../../evil.jpg').ok, false);
  assert.equal(validateZipEntryPath('/etc/passwd').ok, false);
  assert.equal(validateZipEntryPath('C:\\Windows\\system.ini').ok, false);
  assert.equal(validateZipEntryPath('photo\0.jpg').ok, false);
  assert.equal(validateZipEntryPath('__MACOSX/._img.jpg').ok, false);
});

test('extractSafeZipBuffer extracts subfolders (stored and deflated), skips unsupported, and blocks unsafe entries', async () => {
  const imgBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4]);
  const pdfBytes = new Uint8Array(Buffer.from('%PDF-1.4 sample content for deflate test ' + 'x'.repeat(200)));
  const zipBuf = buildTestZip([
    { name: 'trip/day1/a.jpg', data: imgBytes, method: 0 },
    { name: 'trip/docs/b.pdf', data: pdfBytes, method: 8 },
    { name: 'trip/notes.txt', data: new Uint8Array([65, 66]), method: 0 },
    { name: '../evil.jpg', data: imgBytes, method: 0 },
    { name: '/abs.png', data: imgBytes, method: 0 },
    { name: 'link.jpg', data: imgBytes, method: 0, externalAttrs: (0o120777 << 16) >>> 0 },
    { name: '__MACOSX/._a.jpg', data: imgBytes, method: 0 },
  ]);

  const progressEvents: number[] = [];
  const res = await extractSafeZipBuffer(zipBuf, ['images', 'pdfs'], {
    onProgress: (p) => progressEvents.push(p.done),
  });
  assert.equal(res.supportedCount, 2);
  assert.deepEqual(
    res.files.map((f) => f.relPath).sort(),
    ['trip/day1/a.jpg', 'trip/docs/b.pdf']
  );
  assert.equal(res.skippedUnsupported, 1);
  assert.equal(res.skippedUnsafe, 3);
  assert.equal(res.skippedSystem, 1);
  assert.ok(progressEvents.length >= 2);
});

test('extractSafeZipBuffer blocks oversized archives and zip bombs and allows 100GB ZIP limit', async () => {
  const huge = new Uint8Array(1024 * 1024).fill(65);
  const bombZip = buildTestZip([{ name: 'bomb.jpg', data: huge, method: 8 }]);
  await assert.rejects(
    () => extractSafeZipBuffer(bombZip, ['images'], { limits: { maxCompressionRatio: 20 } }),
    /compression ratio/i
  );

  const smallZip = buildTestZip([{ name: 'a.jpg', data: new Uint8Array([1, 2, 3]), method: 0 }]);
  await assert.rejects(
    () => extractSafeZipBuffer(smallZip, ['images'], { limits: { maxArchiveBytes: 10 } }),
    /too large/i
  );
  assert.equal(ZIP_LIMITS.maxArchiveBytes, 100 * 1024 * 1024 * 1024);
});

test('extractSafeZipFromBlob streams ZIP64 entries and enforces free-storage check', async () => {
  const photo = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 9, 8, 7, 6]);
  const big = new Uint8Array(52 * 1024 * 1024);
  big.set(photo, 0);
  const z64Buf = buildTestZip64([
    { name: 'album/p1.jpg', data: photo, method: 0 },
    { name: 'album/p2.jpg', data: new Uint8Array(Buffer.from('streamed jpeg payload '.repeat(40))), method: 8 },
  ]);

  const streamed: string[] = [];
  const res = await extractSafeZipFromBlob(new Blob([z64Buf]), ['images'], {
    onFile: (f) => {
      streamed.push(f.relPath);
    },
  });
  assert.equal(res.isZip64, true);
  assert.equal(res.supportedCount, 2);
  assert.equal(res.files.length, 0, 'onFile streaming should keep summary.files empty to limit RAM');
  assert.deepEqual(streamed, ['album/p1.jpg', 'album/p2.jpg']);

  // Free storage guard blocks > 50 MB archive when available storage is too low.
  const largeZipBuf = buildTestZip([{ name: 'large.jpg', data: big, method: 0 }]);
  await assert.rejects(
    () =>
      extractSafeZipFromBlob(new Blob([largeZipBuf]), ['images'], {
        availableStorageBytes: 10 * 1024 * 1024,
      }),
    /Not enough free browser storage/i
  );
});

test('zipSecurity allows .jfif and .jpe images and maps them to image/jpeg', () => {
  assert.equal(isExtensionAllowed('family/photo.jfif', new Set(['images'])), true);
  assert.equal(isExtensionAllowed('family/photo.JPE', new Set(['images'])), true);
  assert.equal(guessMimeType('family/photo.jfif'), 'image/jpeg');
  assert.equal(guessMimeType('family/photo.jpe'), 'image/jpeg');
});

