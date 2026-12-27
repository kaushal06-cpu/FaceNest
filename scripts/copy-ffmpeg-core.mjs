/**
 * Copies the self-hosted single-thread ffmpeg.wasm core files from
 * node_modules/@ffmpeg/core into public/ffmpeg before every build.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function verifyWasmMagic(filePath, name) {
  const fd = fs.openSync(filePath, 'r');
  const head = Buffer.alloc(4);
  try {
    fs.readSync(fd, head, 0, 4, 0);
  } finally {
    fs.closeSync(fd);
  }
  if (head[0] !== 0x00 || head[1] !== 0x61 || head[2] !== 0x73 || head[3] !== 0x6d) {
    console.error(`[prebuild] Invalid WASM magic bytes in ${name}: ${head.toString('hex')}`);
    process.exit(1);
  }
}

function copyAssets(label, srcDir, dstDir, files) {
  fs.mkdirSync(dstDir, { recursive: true });
  for (const name of files) {
    const src = path.join(srcDir, name);
    const dst = path.join(dstDir, name);
    if (!fs.existsSync(src)) {
      console.error(`[prebuild] Missing ${src}. Run npm install first.`);
      process.exit(1);
    }
    const srcStat = fs.statSync(src);
    if (srcStat.size === 0) {
      console.error(`[prebuild] Source file is empty: ${src}`);
      process.exit(1);
    }
    if (!fs.existsSync(dst) || fs.statSync(dst).size !== srcStat.size) {
      fs.copyFileSync(src, dst);
      console.log(`[prebuild] Copied ${name} (${(srcStat.size / (1024 * 1024)).toFixed(2)} MB) -> ${label}`);
    }
    if (name.endsWith('.wasm')) {
      verifyWasmMagic(dst, `${label}${name}`);
    }
  }
}

copyAssets(
  'public/ffmpeg/',
  path.join(root, 'node_modules', '@ffmpeg', 'core', 'dist', 'esm'),
  path.join(root, 'public', 'ffmpeg'),
  ['ffmpeg-core.js', 'ffmpeg-core.wasm']
);

copyAssets(
  'public/ort/',
  path.join(root, 'node_modules', 'onnxruntime-web', 'dist'),
  path.join(root, 'public', 'ort'),
  [
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
    'ort-wasm-simd-threaded.jsep.mjs',
    'ort-wasm-simd-threaded.jsep.wasm',
  ]
);
