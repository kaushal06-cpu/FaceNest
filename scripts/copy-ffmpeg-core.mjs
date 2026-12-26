/**
 * Copies the self-hosted single-thread ffmpeg.wasm core files from
 * node_modules/@ffmpeg/core into public/ffmpeg before every build.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = path.join(root, 'node_modules', '@ffmpeg', 'core', 'dist', 'esm');
const dstDir = path.join(root, 'public', 'ffmpeg');
const files = ['ffmpeg-core.js', 'ffmpeg-core.wasm'];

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
  // Skip copy if identical size already in place
  if (fs.existsSync(dst) && fs.statSync(dst).size === srcStat.size) {
    continue;
  }
  fs.copyFileSync(src, dst);
  console.log(`[prebuild] Copied ${name} (${(srcStat.size / (1024 * 1024)).toFixed(2)} MB) -> public/ffmpeg/`);
}
