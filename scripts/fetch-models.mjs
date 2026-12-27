/**
 * Ensures bundled ONNX models (det_500m.onnx and w600k_mbf.onnx) are present
 * as real binaries in public/models/. Uses the official InsightFace release
 * asset (buffalo_sc.zip -> w600k_mbf.onnx) referenced by flutter_app/scripts/fetch_models.sh.
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import os from 'node:os';

const MODELS_DIR = path.resolve(process.cwd(), 'public', 'models');
const MBF_PATH = path.join(MODELS_DIR, 'w600k_mbf.onnx');
const DET_PATH = path.join(MODELS_DIR, 'det_500m.onnx');
const BUFFALO_SC_URL = 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip';

function isValidOnnxFile(filePath, minBytes) {
  if (!fs.existsSync(filePath)) return false;
  const stat = fs.statSync(filePath);
  if (stat.size < minBytes) return false;
  const fd = fs.openSync(filePath, 'r');
  const head = Buffer.alloc(64);
  try {
    fs.readSync(fd, head, 0, 64, 0);
  } finally {
    fs.closeSync(fd);
  }
  const lower = head.toString('utf8').trimStart().toLowerCase();
  if (lower.startsWith('<!doctype') || lower.startsWith('<html') || lower.startsWith('missing ')) {
    return false;
  }
  return true;
}

fs.mkdirSync(MODELS_DIR, { recursive: true });

if (isValidOnnxFile(MBF_PATH, 10_000_000)) {
  const size = fs.statSync(MBF_PATH).size;
  console.log(`[fetch-models] w600k_mbf.onnx OK (${(size / (1024 * 1024)).toFixed(1)} MB)`);
} else {
  console.log('[fetch-models] Downloading w600k_mbf.onnx from InsightFace buffalo_sc.zip...');
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'facenest-models-'));
  const zipPath = path.join(tmpDir, 'buffalo_sc.zip');
  try {
    const resp = await fetch(BUFFALO_SC_URL, { redirect: 'follow' });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} ${resp.statusText} fetching ${BUFFALO_SC_URL}`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    fs.writeFileSync(zipPath, buf);
    execFileSync('python3', [
      '-c',
      `import zipfile; z=zipfile.ZipFile(${JSON.stringify(zipPath)}); matches=[n for n in z.namelist() if n.endswith('w600k_mbf.onnx')]; assert matches, 'w600k_mbf.onnx not found in archive'; open(${JSON.stringify(MBF_PATH)}, 'wb').write(z.read(matches[0]))`,
    ]);
    if (!isValidOnnxFile(MBF_PATH, 10_000_000)) {
      throw new Error('Extracted w600k_mbf.onnx failed binary integrity check.');
    }
    console.log(`[fetch-models] Installed w600k_mbf.onnx (${(fs.statSync(MBF_PATH).size / (1024 * 1024)).toFixed(1)} MB)`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

if (isValidOnnxFile(DET_PATH, 1_000_000)) {
  console.log(`[fetch-models] det_500m.onnx OK (${(fs.statSync(DET_PATH).size / (1024 * 1024)).toFixed(1)} MB)`);
} else {
  console.warn('[fetch-models] WARNING: public/models/det_500m.onnx is missing or invalid.');
}
