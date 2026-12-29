#!/usr/bin/env tsx
/**
 * Stage 1 Real-Photo Benchmark for FaceNest's Browser Face Engine.
 *
 * Reads a folder-per-person directory (<dir>/<PersonName>/*.jpg|png|webp|heic)
 * directly into memory via ffmpeg without copying or uploading any photos.
 * Mirrors src/workers/faceWorker.ts + src/engine/facenestEngine.ts byte-for-byte.
 *
 * Usage (run on the machine that holds the private test photos):
 *   npx tsx scripts/benchmark_real_photos.ts --dir "C:\Users\Admin\FaceNest-test-photos"
 *
 * Optional flags:
 *   --det-model <path>     Default: public/models/det_500m.onnx
 *   --rec-model <path>     Default: public/models/w600k_mbf.onnx (or dir with manifest.json for w600k_r50)
 *   --det-size <px>        Default: 640
 *   --score <0..1>         Default: 0.48 (matches responsive app default)
 *   --threshold <0..1>     Default: 0.34 (matches app default)
 *   --max-side <px>        Default: 960 (matches app default decode cap)
 *   --no-quick-pass        Disable the 320px adaptive first pass
 *   --crowd-tile           Force tiled crowd detection
 *   --no-retry-closeup     Disable close-up pad / 90°/270° rotation fallback
 *   --no-flip              Disable horizontal-flip embedding averaging (ON by default)
 *   --limit <n>            Max photos to scan (0 = all)
 *   --json-out <path>      Save summary metrics JSON (no embeddings or image bytes)
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  autoMergeConfidentSplits,
  clusterByAverageLink,
  computeLaplacianVariance,
  isSupportedImage,
  separateOthersFromClusters,
} from '../src/engine/facenestEngine';
import {
  computeVectorL2Norm,
  decodeScrfdStrides,
  generateCrowdTiles,
  isPlausibleHumanFaceDetection,
  isPlausibleHumanFaceEmbedding,
  l2NormalizeFloat32,
  mergeTiledDetections,
  remapDetectionToImage,
  remapRotatedDetectionToOriginal,
  rotateRgbaQuarterTurn,
  shouldRunDetailedPass,
  warpAlignedFace112,
  type QuarterTurnDegrees,
  type ScrfdDetection,
  type ScrfdStrideOutput,
} from '../src/utils/scrfdMath';
import type { EngineFaceObservation } from '../src/types/facenest';

const INV_128 = 1 / 128.0;
const INV_1275 = 1 / 127.5;
const DET_PAD_VAL = -127.5 * INV_128;

interface CliOptions {
  dir: string;
  detModel: string;
  recModel: string;
  detSize: number;
  scoreThresh: number;
  clusterThreshold: number;
  maxSide: number;
  quickPass: boolean;
  crowdTile: boolean;
  retryCloseup: boolean;
  flipAverage: boolean;
  limit: number;
  jsonOut: string | null;
}

function parseArgs(argv: string[]): CliOptions {
  const get = (flag: string): string | undefined => {
    const idx = argv.indexOf(flag);
    return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : undefined;
  };
  const dir = get('--dir');
  if (!dir) {
    console.error('Usage: npx tsx scripts/benchmark_real_photos.ts --dir <folder-per-person-path>');
    process.exit(1);
  }
  return {
    dir,
    detModel: get('--det-model') ?? path.resolve('public/models/det_500m.onnx'),
    recModel: get('--rec-model') ?? path.resolve('public/models/w600k_mbf.onnx'),
    detSize: Number(get('--det-size') ?? 640),
    scoreThresh: Number(get('--score') ?? 0.48),
    clusterThreshold: Number(get('--threshold') ?? 0.34),
    maxSide: Number(get('--max-side') ?? 960),
    quickPass: !argv.includes('--no-quick-pass'),
    crowdTile: argv.includes('--crowd-tile'),
    retryCloseup: !argv.includes('--no-retry-closeup'),
    flipAverage: !argv.includes('--no-flip'),
    limit: Number(get('--limit') ?? 0),
    jsonOut: get('--json-out') ?? null,
  };
}

interface PhotoEntry {
  person: string;
  absPath: string;
  relKey: string;
}

function scanFolderPerPerson(rootDir: string, limit: number): PhotoEntry[] {
  if (!fs.existsSync(rootDir)) {
    console.error(`ERROR: Test photo folder not found: ${rootDir}`);
    process.exit(1);
  }
  const entries: PhotoEntry[] = [];
  const peopleDirs = fs
    .readdirSync(rootDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .sort((a, b) => a.name.localeCompare(b.name));

  for (const d of peopleDirs) {
    const personPath = path.join(rootDir, d.name);
    const walk = (cur: string) => {
      for (const item of fs.readdirSync(cur, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
        const full = path.join(cur, item.name);
        if (item.isDirectory()) walk(full);
        else if (item.isFile() && isSupportedImage(item.name)) {
          entries.push({
            person: d.name,
            absPath: full,
            relKey: path.relative(rootDir, full).replace(/\\/g, '/'),
          });
        }
      }
    };
    walk(personPath);
  }
  return limit > 0 ? entries.slice(0, limit) : entries;
}

function probeImageSize(filePath: string): { width: number; height: number } {
  const out = execFileSync(
    'ffprobe',
    ['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=s=x:p=0', filePath],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }
  ).trim();
  const [wStr, hStr] = out.split('x');
  const width = Number(wStr);
  const height = Number(hStr);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    throw new Error(`Invalid dimensions from ffprobe: "${out}"`);
  }
  return { width, height };
}

function decodeImageRgba(filePath: string, maxSide: number): { rgba: Uint8ClampedArray; width: number; height: number } {
  const src = probeImageSize(filePath);
  const scale = Math.min(1, maxSide / Math.max(src.width, src.height));
  const width = Math.max(1, Math.round(src.width * scale));
  const height = Math.max(1, Math.round(src.height * scale));
  const buf = execFileSync(
    'ffmpeg',
    [
      '-v',
      'error',
      '-i',
      filePath,
      '-frames:v',
      '1',
      '-vf',
      `scale=${width}:${height}`,
      '-f',
      'rawvideo',
      '-pix_fmt',
      'rgba',
      '-',
    ],
    { maxBuffer: width * height * 4 + 1024 * 1024, stdio: ['ignore', 'pipe', 'pipe'] }
  );
  const expected = width * height * 4;
  if (buf.byteLength < expected) {
    throw new Error(`Decoded RGBA too short (${buf.byteLength} < ${expected})`);
  }
  return {
    rgba: new Uint8ClampedArray(buf.buffer, buf.byteOffset, expected),
    width,
    height,
  };
}

function loadModelBytes(modelPath: string): Uint8Array {
  if (!fs.existsSync(modelPath)) {
    throw new Error(`Missing model file: ${modelPath}`);
  }
  const stat = fs.statSync(modelPath);
  if (stat.isDirectory()) {
    const manifestPath = path.join(modelPath, 'manifest.json');
    if (!fs.existsSync(manifestPath)) {
      throw new Error(`Missing manifest.json in model directory: ${modelPath}`);
    }
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as { parts: string[] };
    const chunks = manifest.parts.map((p) => fs.readFileSync(path.join(modelPath, p)));
    return Buffer.concat(chunks);
  }
  return fs.readFileSync(modelPath);
}

function buildDetTensor(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  inputSize: number,
  dst: Float32Array
): { scale: number; padX: number; padY: number } {
  const scale = Math.min(inputSize / Math.max(1, srcW), inputSize / Math.max(1, srcH));
  const newW = Math.max(1, Math.round(srcW * scale));
  const newH = Math.max(1, Math.round(srcH * scale));
  const padX = Math.floor((inputSize - newW) / 2);
  const padY = Math.floor((inputSize - newH) / 2);
  const plane = inputSize * inputSize;
  dst.fill(DET_PAD_VAL);
  const maxX = Math.max(0, srcW - 1);
  const maxY = Math.max(0, srcH - 1);
  for (let dy = 0; dy < newH; dy++) {
    const syRaw = (dy + 0.5) / scale - 0.5;
    const sy = syRaw < 0 ? 0 : syRaw > maxY ? maxY : syRaw;
    const y0 = Math.floor(sy);
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const invFy = 1 - fy;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const outRow = (dy + padY) * inputSize + padX;
    for (let dx = 0; dx < newW; dx++) {
      const sxRaw = (dx + 0.5) / scale - 0.5;
      const sx = sxRaw < 0 ? 0 : sxRaw > maxX ? maxX : sxRaw;
      const x0 = Math.floor(sx);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const fx = sx - x0;
      const invFx = 1 - fx;
      const w00 = invFx * invFy;
      const w10 = fx * invFy;
      const w01 = invFx * fy;
      const w11 = fx * fy;
      const i00 = (row0 + x0) << 2;
      const i10 = (row0 + x1) << 2;
      const i01 = (row1 + x0) << 2;
      const i11 = (row1 + x1) << 2;
      const p = outRow + dx;
      dst[p] = (rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11 - 127.5) * INV_128;
      dst[plane + p] =
        (rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11 - 127.5) * INV_128;
      dst[2 * plane + p] =
        (rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11 - 127.5) * INV_128;
    }
  }
  return { scale, padX, padY };
}

function buildRecTensorData(alignedRgba112: Uint8ClampedArray, dst: Float32Array, flipX = false): void {
  const plane = 112 * 112;
  for (let y = 0; y < 112; y++) {
    for (let x = 0; x < 112; x++) {
      const sx = flipX ? 111 - x : x;
      const s = (y * 112 + sx) << 2;
      const p = y * 112 + x;
      dst[p] = (alignedRgba112[s] - 127.5) * INV_1275;
      dst[plane + p] = (alignedRgba112[s + 1] - 127.5) * INV_1275;
      dst[2 * plane + p] = (alignedRgba112[s + 2] - 127.5) * INV_1275;
    }
  }
}

function padRgbaImage(rgba: Uint8ClampedArray, srcW: number, srcH: number, padRatio = 0.5) {
  const offX = Math.round(srcW * padRatio);
  const offY = Math.round(srcH * padRatio);
  const width = srcW + offX * 2;
  const height = srcH + offY * 2;
  const padded = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < padded.length; i += 4) {
    padded[i] = 127;
    padded[i + 1] = 127;
    padded[i + 2] = 127;
    padded[i + 3] = 255;
  }
  for (let y = 0; y < srcH; y++) {
    padded.set(rgba.subarray(y * srcW * 4, (y + 1) * srcW * 4), ((y + offY) * width + offX) * 4);
  }
  return { padded, width, height, offX, offY };
}

function cropRgbaTile(src: Uint8ClampedArray, srcW: number, tx: number, ty: number, tw: number, th: number) {
  const out = new Uint8ClampedArray(tw * th * 4);
  const rowBytes = tw * 4;
  for (let y = 0; y < th; y++) {
    out.set(src.subarray(((ty + y) * srcW + tx) * 4, ((ty + y) * srcW + tx) * 4 + rowBytes), y * rowBytes);
  }
  return out;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const photos = scanFolderPerPerson(opts.dir, opts.limit);
  const truePeopleSet = new Set(photos.map((p) => p.person));
  console.log(`=== FaceNest Stage 1 Real-Photo Benchmark ===`);
  console.log(`Photos found: ${photos.length} across ${truePeopleSet.size} person folder(s)`);
  console.log(`Config: det=${path.basename(opts.detModel)}@${opts.detSize}, rec=${path.basename(opts.recModel)}, quickPass=${opts.quickPass}, flip=${opts.flipAverage}, crowdTile=${opts.crowdTile}, clusterThr=${opts.clusterThreshold}`);

  if (photos.length === 0) {
    console.error('No supported images found under --dir.');
    process.exit(1);
  }

  // Verify ffmpeg/ffprobe availability
  try {
    execFileSync('ffmpeg', ['-version'], { stdio: 'ignore' });
    execFileSync('ffprobe', ['-version'], { stdio: 'ignore' });
  } catch {
    console.error('ERROR: ffmpeg and ffprobe must be installed on PATH to decode real photos.');
    process.exit(1);
  }

  const ort = await import('onnxruntime-web');
  ort.env.wasm.proxy = false;

  const tLoad0 = performance.now();
  const detBytes = loadModelBytes(opts.detModel);
  const recBytes = loadModelBytes(opts.recModel);
  const detSession = await ort.InferenceSession.create(detBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3,
  });
  const recSession = await ort.InferenceSession.create(recBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3,
  });
  const modelLoadSec = (performance.now() - tLoad0) / 1000;
  console.log(`Loaded models in ${modelLoadSec.toFixed(2)}s`);

  const detScratch = new Float32Array(3 * opts.detSize * opts.detSize);
  const detScratch320 = new Float32Array(3 * 320 * 320);
  const recScratch = new Float32Array(3 * 112 * 112);

  const detectOnRgba = async (
    rgba: Uint8ClampedArray,
    srcW: number,
    srcH: number,
    inputSize: number,
    thresh: number
  ): Promise<ScrfdDetection[]> => {
    const scratch = inputSize === 320 ? detScratch320 : detScratch;
    const { scale, padX, padY } = buildDetTensor(rgba, srcW, srcH, inputSize, scratch);
    const tensor = new ort.Tensor('float32', scratch, [1, 3, inputSize, inputSize]);
    const outputs = await detSession.run({ [detSession.inputNames[0]]: tensor });
    const names = detSession.outputNames;
    const strides: ScrfdStrideOutput[] = [8, 16, 32].map((stride, idx) => ({
      stride,
      scores: outputs[names[idx]].data as Float32Array,
      bboxes: outputs[names[idx + 3]].data as Float32Array,
      kps: outputs[names[idx + 6]].data as Float32Array,
    }));
    return decodeScrfdStrides(strides, inputSize, scale, thresh, 0.4, padX, padY, 2);
  };

  let decodeMs = 0;
  let detectMs = 0;
  let alignBlurMs = 0;
  let embedMs = 0;
  let decodeErrors = 0;
  let missedPhotos = 0;
  let multiFacePhotos = 0;

  const allFaces: EngineFaceObservation[] = [];
  // Primary face per photo (largest * det_score) carries the folder ground-truth label.
  const truth = new Map<string, string>();
  const tRun0 = performance.now();

  for (let idx = 0; idx < photos.length; idx++) {
    const p = photos[idx];
    let img: { rgba: Uint8ClampedArray; width: number; height: number };
    const td0 = performance.now();
    try {
      img = decodeImageRgba(p.absPath, opts.maxSide);
    } catch (err) {
      decodeErrors += 1;
      console.warn(`[decode error] ${p.relKey}: ${err instanceof Error ? err.message : String(err)}`);
      continue;
    }
    decodeMs += performance.now() - td0;

    const tdet0 = performance.now();
    let workRgba = img.rgba;
    let workW = img.width;
    let workH = img.height;
    let padOffX = 0;
    let padOffY = 0;
    let appliedRotation: QuarterTurnDegrees | 0 = 0;
    let dets: ScrfdDetection[];

    if (opts.quickPass && opts.detSize >= 640 && !opts.crowdTile) {
      const quickDets = await detectOnRgba(workRgba, workW, workH, 320, Math.max(0.35, opts.scoreThresh - 0.12));
      if (shouldRunDetailedPass(quickDets, workW, workH)) {
        dets = await detectOnRgba(workRgba, workW, workH, opts.detSize, opts.scoreThresh);
      } else {
        dets = quickDets.filter((d) => d.score >= opts.scoreThresh);
      }
    } else {
      dets = await detectOnRgba(workRgba, workW, workH, opts.detSize, opts.scoreThresh);
    }

    const shouldTile =
      Math.max(img.width, img.height) >= 700 &&
      (opts.crowdTile || (Math.max(img.width, img.height) >= 900 && dets.length >= 4));
    if (shouldTile) {
      const maxGrid = Math.max(img.width, img.height) >= 1900 ? 4 : 3;
      const tiles = generateCrowdTiles(img.width, img.height, { maxGrid, overlapRatio: 0.25, includeFullFrame: false });
      const collected: ScrfdDetection[] = [...dets];
      for (const tile of tiles) {
        if (tile.scale === 'full') continue;
        const crop = cropRgbaTile(img.rgba, img.width, tile.x, tile.y, tile.width, tile.height);
        const tileDets = await detectOnRgba(crop, tile.width, tile.height, opts.detSize, Math.max(0.32, opts.scoreThresh - 0.08));
        for (const d of tileDets) collected.push(remapDetectionToImage(d, tile.x, tile.y, img.width, img.height));
      }
      dets = mergeTiledDetections(collected, 0.4, 2000);
    }

    if (dets.length === 0 && opts.retryCloseup) {
      const padded = padRgbaImage(img.rgba, img.width, img.height, 0.5);
      const retryDets = await detectOnRgba(padded.padded, padded.width, padded.height, opts.detSize, opts.scoreThresh);
      if (retryDets.length > 0) {
        workRgba = padded.padded;
        workW = padded.width;
        workH = padded.height;
        padOffX = padded.offX;
        padOffY = padded.offY;
        dets = retryDets;
      } else {
        const minHuman = Math.max(0.45, Math.min(opts.scoreThresh, 0.5));
        const rot270 = rotateRgbaQuarterTurn(img.rgba, img.width, img.height, 270);
        const dets270 = (await detectOnRgba(rot270.rgba, rot270.width, rot270.height, opts.detSize, opts.scoreThresh))
          .filter((d) => isPlausibleHumanFaceDetection(d, minHuman));
        const rot90 = dets270.length > 0 && dets270.every((d) => d.score >= 0.72)
          ? null
          : rotateRgbaQuarterTurn(img.rgba, img.width, img.height, 90);
        const dets90 = rot90
          ? (await detectOnRgba(rot90.rgba, rot90.width, rot90.height, opts.detSize, opts.scoreThresh))
              .filter((d) => isPlausibleHumanFaceDetection(d, minHuman))
          : [];
        if (dets270.length >= dets90.length && dets270.length > 0) {
          workRgba = rot270.rgba;
          workW = rot270.width;
          workH = rot270.height;
          appliedRotation = 270;
          dets = dets270;
        } else if (rot90 && dets90.length > 0) {
          workRgba = rot90.rgba;
          workW = rot90.width;
          workH = rot90.height;
          appliedRotation = 90;
          dets = dets90;
        }
      }
    }

    const minHumanScore = opts.crowdTile
      ? Math.max(0.32, Math.min(opts.scoreThresh, 0.4))
      : Math.max(0.42, Math.min(opts.scoreThresh, 0.48));
    dets = dets.filter((d) => isPlausibleHumanFaceDetection(d, minHumanScore));
    detectMs += performance.now() - tdet0;

    if (dets.length === 0) {
      missedPhotos += 1;
      continue;
    }
    if (dets.length > 1) multiFacePhotos += 1;

    const photoFaces: EngineFaceObservation[] = [];
    let bestAreaScore = -1;
    let primaryFaceId = '';

    for (let fIdx = 0; fIdx < dets.length; fIdx++) {
      const det = dets[fIdx];
      const ta0 = performance.now();
      const aligned = warpAlignedFace112(workRgba, workW, workH, det.landmarks5);
      const blurScore = computeLaplacianVariance(aligned, 112, 112);
      alignBlurMs += performance.now() - ta0;

      const te0 = performance.now();
      buildRecTensorData(aligned, recScratch, false);
      const recOut = await recSession.run({
        [recSession.inputNames[0]]: new ort.Tensor('float32', recScratch, [1, 3, 112, 112]),
      });
      const embRawData = recOut[recSession.outputNames[0]].data as Float32Array;
      const rawEmbNorm = computeVectorL2Norm(embRawData);
      const faceSizePx = Math.min(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]);
      if (
        !isPlausibleHumanFaceEmbedding({
          detScore: det.score,
          rawEmbNorm,
          faceSizePx,
          blurScore,
        })
      ) {
        continue;
      }
      const embOrig = l2NormalizeFloat32(embRawData);
      let emb = embOrig;
      if (opts.flipAverage) {
        buildRecTensorData(aligned, recScratch, true);
        const recFlip = await recSession.run({
          [recSession.inputNames[0]]: new ort.Tensor('float32', recScratch, [1, 3, 112, 112]),
        });
        const embFlip = l2NormalizeFloat32(recFlip[recSession.outputNames[0]].data as Float32Array);
        const avg = new Float32Array(embOrig.length);
        for (let k = 0; k < embOrig.length; k++) avg[k] = embOrig[k] + embFlip[k];
        emb = l2NormalizeFloat32(avg);
      }
      embedMs += performance.now() - te0;

      const mapped = appliedRotation
        ? remapRotatedDetectionToOriginal(det, img.width, img.height, appliedRotation)
        : det;
      const x1 = Math.max(0, Math.min(img.width, mapped.bbox[0] - padOffX));
      const y1 = Math.max(0, Math.min(img.height, mapped.bbox[1] - padOffY));
      const x2 = Math.max(0, Math.min(img.width, mapped.bbox[2] - padOffX));
      const y2 = Math.max(0, Math.min(img.height, mapped.bbox[3] - padOffY));
      const w = Math.max(0, x2 - x1);
      const h = Math.max(0, y2 - y1);
      const fid = `${idx}_${fIdx}`;
      const obs: EngineFaceObservation = {
        face_id: fid,
        photo_path: p.relKey,
        bbox: [x1, y1, x2, y2],
        landmarks_5: mapped.landmarks5.map(([x, y]) => [x - padOffX, y - padOffY]),
        det_score: Number(det.score.toFixed(4)),
        blur_score: Number(blurScore.toFixed(1)),
        face_size_px: Number(Math.max(w, h).toFixed(1)),
        embedding: emb,
      };
      photoFaces.push(obs);
      const rank = w * h * det.score;
      if (rank > bestAreaScore) {
        bestAreaScore = rank;
        primaryFaceId = fid;
      }
    }

    for (const pf of photoFaces) allFaces.push(pf);
    if (primaryFaceId) truth.set(primaryFaceId, p.person);

    if ((idx + 1) % 25 === 0 || idx + 1 === photos.length) {
      process.stdout.write(`  processed ${idx + 1}/${photos.length} photos...\r`);
    }
  }
  console.log('');

  const tc0 = performance.now();
  const stage1 = clusterByAverageLink(allFaces, opts.clusterThreshold, 0.52, 15, 36);
  const mergedRes = autoMergeConfidentSplits(stage1.clusters, allFaces, opts.clusterThreshold);
  const { clusters, others } = separateOthersFromClusters(mergedRes.clusters, allFaces);
  const clusterMs = performance.now() - tc0;
  const totalRunSec = (performance.now() - tRun0) / 1000;

  // Evaluate on ground-truth labeled primary faces (1 per detected photo)
  const facePhoto = new Map<string, string>();
  for (const f of allFaces) facePhoto.set(f.face_id, f.photo_path);

  const clusterOf = new Map<string, string>();
  let samePhotoViolations = 0;
  let mixedFolders = 0;
  const clustersPerPerson = new Map<string, Set<string>>();

  for (const c of clusters) {
    const photosInCluster = new Set<string>();
    const peopleInCluster = new Set<string>();
    for (const fid of c.face_ids) {
      clusterOf.set(fid, c.cluster_id);
      const pp = facePhoto.get(fid);
      if (pp) {
        if (photosInCluster.has(pp)) samePhotoViolations += 1;
        photosInCluster.add(pp);
      }
      const gt = truth.get(fid);
      if (gt) {
        peopleInCluster.add(gt);
        let s = clustersPerPerson.get(gt);
        if (!s) {
          s = new Set<string>();
          clustersPerPerson.set(gt, s);
        }
        s.add(c.cluster_id);
      }
    }
    if (peopleInCluster.size > 1) mixedFolders += 1;
  }

  let splitPeople = 0;
  for (const pid of truePeopleSet) {
    const count = clustersPerPerson.get(pid)?.size ?? 0;
    if (count > 1) splitPeople += 1;
  }

  const labeledIds = Array.from(truth.keys());
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (let i = 0; i < labeledIds.length; i++) {
    const a = labeledIds[i];
    const ta = truth.get(a)!;
    const ca = clusterOf.get(a);
    for (let j = i + 1; j < labeledIds.length; j++) {
      const b = labeledIds[j];
      const tb = truth.get(b)!;
      const cb = clusterOf.get(b);
      const sameTruth = ta === tb;
      const samePred = ca !== undefined && cb !== undefined && ca === cb;
      if (sameTruth && samePred) tp += 1;
      else if (!sameTruth && samePred) fp += 1;
      else if (sameTruth && !samePred) fn += 1;
    }
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const reviewLabeled = labeledIds.filter((fid) => stage1.review.some((r) => r.face_id === fid)).length;
  const othersLabeled = labeledIds.filter((fid) => others.some((o) => o.face_id === fid)).length;

  const summary = {
    photos: photos.length,
    truePeople: truePeopleSet.size,
    decodeErrors,
    totalFacesDetected: allFaces.length,
    multiFacePhotos,
    missedPhotos,
    clusters: clusters.length,
    reviewFaces: stage1.review.length,
    othersFaces: others.length,
    reviewLabeled,
    othersLabeled,
    mixedFolders,
    splitPeople,
    samePhotoViolations,
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    seconds: {
      modelLoad: Number(modelLoadSec.toFixed(2)),
      decode: Number((decodeMs / 1000).toFixed(2)),
      detect: Number((detectMs / 1000).toFixed(2)),
      alignBlur: Number((alignBlurMs / 1000).toFixed(2)),
      embed: Number((embedMs / 1000).toFixed(2)),
      cluster: Number((clusterMs / 1000).toFixed(2)),
      total: Number(totalRunSec.toFixed(2)),
    },
  };

  console.log('\n=== RESULTS ===');
  console.log(`Precision:            ${(summary.precision * 100).toFixed(2)}%`);
  console.log(`Recall:               ${(summary.recall * 100).toFixed(2)}%`);
  console.log(`F1:                   ${(summary.f1 * 100).toFixed(2)}%`);
  console.log(`People folders:       ${summary.clusters} (ground truth: ${summary.truePeople})`);
  console.log(`Mixed folders:        ${summary.mixedFolders}`);
  console.log(`Split people:         ${summary.splitPeople}`);
  console.log(`Missed photos (0 det):${summary.missedPhotos} (decode errors: ${summary.decodeErrors})`);
  console.log(`Review / Others:      ${summary.reviewFaces} / ${summary.othersFaces} (labeled sent there: ${summary.reviewLabeled} / ${summary.othersLabeled})`);
  console.log(`Same-photo violations:${summary.samePhotoViolations}`);
  console.log(`Multi-face photos:    ${summary.multiFacePhotos} (primary face used for folder truth)`);
  console.log(`Elapsed (run):        ${summary.seconds.total}s (modelLoad=${summary.seconds.modelLoad}s, decode=${summary.seconds.decode}s, detect=${summary.seconds.detect}s, align+blur=${summary.seconds.alignBlur}s, embed=${summary.seconds.embed}s, cluster=${summary.seconds.cluster}s)`);

  if (opts.jsonOut) {
    fs.writeFileSync(opts.jsonOut, JSON.stringify({ opts: { ...opts, dir: '[redacted]' }, summary }, null, 2));
    console.log(`Saved JSON summary to ${opts.jsonOut}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
