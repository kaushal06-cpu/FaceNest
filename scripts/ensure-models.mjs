/**
 * Ensures public/models/w600k_mbf.onnx is present before dev/build.
 * Snapshot restores or shallow clones can omit files >10 MB; if missing or
 * truncated, downloads InsightFace buffalo_sc.zip (v0.7) and extracts
 * w600k_mbf.onnx using only Node built-ins.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const targetPath = path.join(root, 'public', 'models', 'w600k_mbf.onnx');
const MIN_BYTES = 10_000_000;
const MODEL_ZIP_URL =
  'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip';

function extractZipEntry(zipBuf, suffix) {
  let offset = 0;
  while (offset + 30 <= zipBuf.length) {
    const sig = zipBuf.readUInt32LE(offset);
    if (sig !== 0x04034b50) break;
    const flags = zipBuf.readUInt16LE(offset + 6);
    const method = zipBuf.readUInt16LE(offset + 8);
    const compSize = zipBuf.readUInt32LE(offset + 18);
    const nameLen = zipBuf.readUInt16LE(offset + 26);
    const extraLen = zipBuf.readUInt16LE(offset + 28);
    const nameStart = offset + 30;
    const dataStart = nameStart + nameLen + extraLen;
    const name = zipBuf.toString('utf8', nameStart, nameStart + nameLen);

    // If data descriptor bit is set and compSize is 0, fall back to central directory.
    if ((flags & 0x08) !== 0 && compSize === 0) break;

    const dataEnd = dataStart + compSize;
    if (dataEnd > zipBuf.length) break;

    if (name.endsWith(suffix)) {
      const payload = zipBuf.subarray(dataStart, dataEnd);
      if (method === 0) return Buffer.from(payload);
      if (method === 8) return zlib.inflateRawSync(payload);
      throw new Error(`Unsupported ZIP compression method ${method} for ${name}`);
    }
    offset = dataEnd;
  }

  // Central directory fallback (handles streaming ZIPs with data descriptors).
  let eocd = zipBuf.length - 22;
  while (eocd >= 0 && zipBuf.readUInt32LE(eocd) !== 0x06054b50) eocd -= 1;
  if (eocd < 0) throw new Error('Invalid ZIP: end of central directory not found.');
  const cdCount = zipBuf.readUInt16LE(eocd + 10);
  let cdOffset = zipBuf.readUInt32LE(eocd + 16);
  for (let i = 0; i < cdCount && cdOffset + 46 <= zipBuf.length; i += 1) {
    if (zipBuf.readUInt32LE(cdOffset) !== 0x02014b50) break;
    const method = zipBuf.readUInt16LE(cdOffset + 10);
    const compSize = zipBuf.readUInt32LE(cdOffset + 20);
    const nameLen = zipBuf.readUInt16LE(cdOffset + 28);
    const extraLen = zipBuf.readUInt16LE(cdOffset + 30);
    const commentLen = zipBuf.readUInt16LE(cdOffset + 32);
    const localOffset = zipBuf.readUInt32LE(cdOffset + 42);
    const name = zipBuf.toString('utf8', cdOffset + 46, cdOffset + 46 + nameLen);
    cdOffset += 46 + nameLen + extraLen + commentLen;
    if (!name.endsWith(suffix)) continue;
    const lNameLen = zipBuf.readUInt16LE(localOffset + 26);
    const lExtraLen = zipBuf.readUInt16LE(localOffset + 28);
    const dataStart = localOffset + 30 + lNameLen + lExtraLen;
    const payload = zipBuf.subarray(dataStart, dataStart + compSize);
    if (method === 0) return Buffer.from(payload);
    if (method === 8) return zlib.inflateRawSync(payload);
    throw new Error(`Unsupported ZIP compression method ${method} for ${name}`);
  }
  throw new Error(`Entry ending with "${suffix}" not found in ZIP archive.`);
}

async function main() {
  if (fs.existsSync(targetPath) && fs.statSync(targetPath).size >= MIN_BYTES) {
    return;
  }
  console.log('[ensure-models] public/models/w600k_mbf.onnx missing; downloading...');
  const resp = await fetch(MODEL_ZIP_URL, {
    headers: { 'User-Agent': 'FaceNest/1.0' },
  });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} downloading ${MODEL_ZIP_URL}`);
  }
  const zipBuf = Buffer.from(await resp.arrayBuffer());
  const modelBuf = extractZipEntry(zipBuf, 'w600k_mbf.onnx');
  if (modelBuf.length < MIN_BYTES) {
    throw new Error(`Extracted model too small (${modelBuf.length} bytes).`);
  }
  fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  const tmpPath = `${targetPath}.tmp`;
  fs.writeFileSync(tmpPath, modelBuf);
  fs.renameSync(tmpPath, targetPath);
  console.log(
    `[ensure-models] Restored public/models/w600k_mbf.onnx (${(modelBuf.length / (1024 * 1024)).toFixed(2)} MB)`
  );
}

main().catch((err) => {
  console.warn(
    `[ensure-models] Could not restore public/models/w600k_mbf.onnx: ${err instanceof Error ? err.message : String(err)}`
  );
});
