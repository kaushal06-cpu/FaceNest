import test from 'node:test';
import assert from 'node:assert/strict';
import { deflateRawSync } from 'node:zlib';
import {
  extractSafeZipBuffer,
  validateZipEntryPath,
  ZIP_LIMITS,
} from './zipSecurity';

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

test('extractSafeZipBuffer blocks oversized archives and zip bombs', async () => {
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
  assert.ok(ZIP_LIMITS.maxArchiveBytes > 0);
});
