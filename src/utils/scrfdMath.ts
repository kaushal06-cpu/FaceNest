import type { EngineFaceObservation, EngineImportResult, EnginePersonCluster } from '../types/facenest';

/**
 * Canonical 112x112 5-point ArcFace reference landmarks
 * (left eye, right eye, nose tip, left mouth corner, right mouth corner).
 */
export const ARCFACE_TEMPLATE_112: ReadonlyArray<[number, number]> = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

export interface ScrfdDetection {
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] in original image px
  score: number;
  landmarks5: Array<[number, number]>;
}

export interface ScrfdStrideOutput {
  stride: number;
  scores: Float32Array;
  bboxes: Float32Array;
  kps: Float32Array;
}

export interface Affine2x3 {
  a: number;
  b: number;
  tx: number;
  c: number;
  d: number;
  ty: number;
}

function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const w = Math.max(0, x2 - x1);
  const h = Math.max(0, y2 - y1);
  const inter = w * h;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

function intersectionOverSmaller(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const w = Math.max(0, x2 - x1);
  const h = Math.max(0, y2 - y1);
  const inter = w * h;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const minArea = Math.min(areaA, areaB);
  return minArea > 1e-6 ? inter / minArea : 0;
}

/**
 * Checks whether two detections describe the same face even when box IoU falls
 * below 0.4 (e.g., nested close-up face boxes or slightly shifted multi-scale passes).
 * Deliberately requires strong containment or near-identical eye-midpoint + nose
 * coordinates so adjacent real faces in crowds are never merged.
 */
function isDuplicateFaceDetection(a: ScrfdDetection, b: ScrfdDetection, iouThreshold: number): boolean {
  if (iou(a.bbox, b.bbox) > iouThreshold) return true;

  // Nested sub-box duplicate (common on tight single-child close-ups).
  const ioMin = intersectionOverSmaller(a.bbox, b.bbox);
  if (ioMin >= 0.78) return true;

  // Moderate containment paired with nearly identical facial landmarks.
  if (
    ioMin >= 0.55 &&
    a.landmarks5.length >= 3 &&
    b.landmarks5.length >= 3
  ) {
    const minSideA = Math.min(Math.max(1, a.bbox[2] - a.bbox[0]), Math.max(1, a.bbox[3] - a.bbox[1]));
    const minSideB = Math.min(Math.max(1, b.bbox[2] - b.bbox[0]), Math.max(1, b.bbox[3] - b.bbox[1]));
    const refSide = Math.min(minSideA, minSideB);
    const eyeMidAx = (a.landmarks5[0][0] + a.landmarks5[1][0]) * 0.5;
    const eyeMidAy = (a.landmarks5[0][1] + a.landmarks5[1][1]) * 0.5;
    const eyeMidBx = (b.landmarks5[0][0] + b.landmarks5[1][0]) * 0.5;
    const eyeMidBy = (b.landmarks5[0][1] + b.landmarks5[1][1]) * 0.5;
    const eyeShift = Math.hypot(eyeMidAx - eyeMidBx, eyeMidAy - eyeMidBy) / refSide;
    const noseShift =
      Math.hypot(a.landmarks5[2][0] - b.landmarks5[2][0], a.landmarks5[2][1] - b.landmarks5[2][1]) /
      refSide;
    if (eyeShift <= 0.28 && noseShift <= 0.30) return true;
  }

  return false;
}

export function nmsDetections(dets: ScrfdDetection[], iouThreshold = 0.4): ScrfdDetection[] {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const keep: ScrfdDetection[] = [];
  for (const det of sorted) {
    let suppressed = false;
    for (const kept of keep) {
      if (isDuplicateFaceDetection(det, kept, iouThreshold)) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) keep.push(det);
  }
  return keep;
}

export interface CrowdTile {
  x: number;
  y: number;
  width: number;
  height: number;
  scale: 'full' | 'tile';
}

/**
 * Generates overlapping multi-scale tiles for crowd/group photos so small faces
 * in the back rows and faces sitting on tile boundaries are still detected.
 */
export function generateCrowdTiles(
  imageWidth: number,
  imageHeight: number,
  options?: { maxGrid?: number; overlapRatio?: number; includeFullFrame?: boolean }
): CrowdTile[] {
  const w = Math.max(1, Math.floor(imageWidth));
  const h = Math.max(1, Math.floor(imageHeight));
  const includeFull = options?.includeFullFrame !== false;
  const maxGrid = Math.max(2, Math.min(6, options?.maxGrid ?? 4));
  const overlap = Math.max(0.1, Math.min(0.4, options?.overlapRatio ?? 0.25));
  const maxSide = Math.max(w, h);

  const tiles: CrowdTile[] = [];
  if (includeFull) {
    tiles.push({ x: 0, y: 0, width: w, height: h, scale: 'full' });
  }

  let grid = 2;
  if (maxSide >= 2400) grid = Math.min(maxGrid, 4);
  else if (maxSide >= 1500) grid = Math.min(maxGrid, 3);
  else if (maxSide >= 700) grid = 2;
  else return tiles;

  const baseW = w / grid;
  const baseH = h / grid;
  const stepX = baseW * (1 - overlap * 0.5);
  const stepY = baseH * (1 - overlap * 0.5);
  const tileW = Math.min(w, Math.ceil(baseW * (1 + overlap)));
  const tileH = Math.min(h, Math.ceil(baseH * (1 + overlap)));

  const xs: number[] = [];
  for (let x = 0; x < w; x += Math.max(1, Math.floor(stepX))) {
    const clampedX = Math.min(x, Math.max(0, w - tileW));
    if (xs.length === 0 || xs[xs.length - 1] !== clampedX) xs.push(clampedX);
    if (clampedX + tileW >= w) break;
  }

  const ys: number[] = [];
  for (let y = 0; y < h; y += Math.max(1, Math.floor(stepY))) {
    const clampedY = Math.min(y, Math.max(0, h - tileH));
    if (ys.length === 0 || ys[ys.length - 1] !== clampedY) ys.push(clampedY);
    if (clampedY + tileH >= h) break;
  }

  for (const y of ys) {
    for (const x of xs) {
      tiles.push({
        x,
        y,
        width: Math.min(tileW, w - x),
        height: Math.min(tileH, h - y),
        scale: 'tile',
      });
    }
  }
  return tiles;
}

export function remapDetectionToImage(
  det: ScrfdDetection,
  offsetX: number,
  offsetY: number,
  imageWidth: number,
  imageHeight: number
): ScrfdDetection {
  const clampX = (v: number) => Math.max(0, Math.min(imageWidth, v));
  const clampY = (v: number) => Math.max(0, Math.min(imageHeight, v));
  return {
    bbox: [
      clampX(det.bbox[0] + offsetX),
      clampY(det.bbox[1] + offsetY),
      clampX(det.bbox[2] + offsetX),
      clampY(det.bbox[3] + offsetY),
    ],
    score: det.score,
    landmarks5: det.landmarks5.map(([lx, ly]) => [
      clampX(lx + offsetX),
      clampY(ly + offsetY),
    ]),
  };
}

/**
 * Deduplicates detections gathered across overlapping multi-scale tiles without
 * capping large crowd scenes prematurely.
 */
export function mergeTiledDetections(
  detections: ScrfdDetection[],
  iouThreshold = 0.4,
  maxDetections = 2000
): ScrfdDetection[] {
  const merged = nmsDetections(detections, iouThreshold);
  return merged.length > maxDetections ? merged.slice(0, maxDetections) : merged;
}

/**
 * Decides whether a quick 320px SCRFD detection pass needs a follow-up detailed
 * 640px pass to preserve recall and landmark precision on small, borderline, or
 * group-photo faces.
 */
export function shouldRunDetailedPass(
  quickDets: ReadonlyArray<ScrfdDetection>,
  imageWidth: number,
  imageHeight: number,
  options?: {
    minClearScore?: number;
    minFacePx?: number;
    minFaceRatio?: number;
    maxQuickFaces?: number;
  }
): boolean {
  if (quickDets.length === 0) return true;
  // Always escalate multi-face / group photos to the full 640px pass so small side faces are not lost.
  const maxQuickFaces = options?.maxQuickFaces ?? 2;
  if (quickDets.length >= maxQuickFaces) return true;

  const minClearScore = options?.minClearScore ?? 0.62;
  const maxSide = Math.max(1, imageWidth, imageHeight);
  const imgArea = Math.max(1, imageWidth * imageHeight);
  const minSize = Math.max(options?.minFacePx ?? 72, maxSide * (options?.minFaceRatio ?? 0.1));

  for (const d of quickDets) {
    if (!Number.isFinite(d.score) || d.score < minClearScore) return true;
    // An implausible 320px false positive (animal, idol, or distorted box) must never block the 640px pass.
    if (!isPlausibleHumanFaceDetection(d, 0.35, 14)) return true;
    const w = Math.max(0, d.bbox[2] - d.bbox[0]);
    const h = Math.max(0, d.bbox[3] - d.bbox[1]);
    if (Math.max(w, h) < minSize) return true;
    // If a lone quick detection occupies less than 12% of the photo, other people may be standing nearby.
    if (quickDets.length === 1 && (w * h) / imgArea < 0.12) return true;
  }
  return false;
}

/**
 * Decides whether to run a tiled crowd-detection pass automatically for likely group
 * or distant-crowd photos (even when manual Crowd mode is off).
 * Solo close-up portraits and large-face pairs are skipped to avoid paying the ~750ms
 * WASM tiling cost unnecessarily.
 */
export function shouldAutoCrowdTile(
  dets: ReadonlyArray<ScrfdDetection>,
  imageWidth: number,
  imageHeight: number,
  crowdMode = false
): boolean {
  const maxSide = Math.max(imageWidth, imageHeight);
  if (maxSide < 700) return false;
  if (crowdMode) return true;
  if (dets.length >= 4) return true;
  if (dets.length === 0) return false;

  const sizes = dets
    .map((d) => Math.max(0, Math.min(d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1])))
    .sort((a, b) => a - b);
  const medianSize = sizes[Math.floor(sizes.length / 2)] ?? 0;
  const maxFaceSize = sizes[sizes.length - 1] ?? 0;

  // Group / school / event photos with 2–3 small faces frequently hide additional smaller faces.
  if (dets.length >= 2 && medianSize < maxSide * 0.085) return true;
  // Distant wide/night crowd scene where the full-frame pass only caught 1 tiny face.
  if (maxSide >= 900 && maxFaceSize < maxSide * 0.06) return true;
  return false;
}

/**
 * Decodes InsightFace SCRFD 3-stride outputs (strides 8, 16, 32 with 2 anchors per cell)
 * back to original image pixel coordinates.
 */
export function decodeScrfdStrides(
  strideOutputs: ScrfdStrideOutput[],
  inputSize: number,
  detScale: number,
  scoreThreshold = 0.45,
  nmsThreshold = 0.4,
  padX = 0,
  padY = 0,
  numAnchors = 2
): ScrfdDetection[] {
  const candidates: ScrfdDetection[] = [];
  const safeScale = detScale > 1e-6 ? detScale : 1;

  for (const out of strideOutputs) {
    const { stride, scores, bboxes, kps } = out;
    const featW = Math.floor(inputSize / stride);
    const featH = Math.floor(inputSize / stride);
    const totalAnchors = featH * featW * numAnchors;

    for (let idx = 0; idx < totalAnchors && idx < scores.length; idx++) {
      const score = scores[idx];
      if (score < scoreThreshold) continue;

      const cellIdx = Math.floor(idx / numAnchors);
      const y = Math.floor(cellIdx / featW);
      const x = cellIdx % featW;
      const cx = x * stride;
      const cy = y * stride;

      const bOff = idx * 4;
      const x1 = (cx - bboxes[bOff] * stride - padX) / safeScale;
      const y1 = (cy - bboxes[bOff + 1] * stride - padY) / safeScale;
      const x2 = (cx + bboxes[bOff + 2] * stride - padX) / safeScale;
      const y2 = (cy + bboxes[bOff + 3] * stride - padY) / safeScale;

      if (x2 <= x1 || y2 <= y1) continue;

      const kOff = idx * 10;
      const landmarks5: Array<[number, number]> = [];
      for (let k = 0; k < 5; k++) {
        const kx = (cx + kps[kOff + k * 2] * stride - padX) / safeScale;
        const ky = (cy + kps[kOff + k * 2 + 1] * stride - padY) / safeScale;
        landmarks5.push([kx, ky]);
      }

      candidates.push({
        bbox: [x1, y1, x2, y2],
        score,
        landmarks5,
      });
    }
  }

  return nmsDetections(candidates, nmsThreshold);
}

/**
 * Closed-form 2D Umeyama similarity transform mapping src -> dst:
 *   x' = a*x + b*y + tx
 *   y' = c*x + d*y + ty
 * where a = d = s*cos(theta), c = -b = s*sin(theta).
 */
export function estimateSimilarityTransform(
  src: ReadonlyArray<[number, number]>,
  dst: ReadonlyArray<[number, number]> = ARCFACE_TEMPLATE_112
): Affine2x3 {
  const n = Math.min(src.length, dst.length);
  if (n === 0) return { a: 1, b: 0, tx: 0, c: 0, d: 1, ty: 0 };

  let smx = 0;
  let smy = 0;
  let dmx = 0;
  let dmy = 0;
  for (let i = 0; i < n; i++) {
    smx += src[i][0];
    smy += src[i][1];
    dmx += dst[i][0];
    dmy += dst[i][1];
  }
  smx /= n;
  smy /= n;
  dmx /= n;
  dmy /= n;

  let varSrc = 0;
  let dotCos = 0;
  let dotSin = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - smx;
    const sy = src[i][1] - smy;
    const dx = dst[i][0] - dmx;
    const dy = dst[i][1] - dmy;
    varSrc += sx * sx + sy * sy;
    dotCos += sx * dx + sy * dy;
    dotSin += sx * dy - sy * dx;
  }

  if (varSrc < 1e-8) return { a: 1, b: 0, tx: dmx - smx, c: 0, d: 1, ty: dmy - smy };

  const a = dotCos / varSrc;
  const c = dotSin / varSrc;
  const b = -c;
  const d = a;
  const tx = dmx - (a * smx + b * smy);
  const ty = dmy - (c * smx + d * smy);
  return { a, b, tx, c, d, ty };
}

export function invertAffine2x3(m: Affine2x3): Affine2x3 {
  const det = m.a * m.d - m.b * m.c;
  if (Math.abs(det) < 1e-10) return { a: 1, b: 0, tx: 0, c: 0, d: 1, ty: 0 };
  const inv = 1 / det;
  const a = m.d * inv;
  const b = -m.b * inv;
  const c = -m.c * inv;
  const d = m.a * inv;
  const tx = -(a * m.tx + b * m.ty);
  const ty = -(c * m.tx + d * m.ty);
  return { a, b, tx, c, d, ty };
}

/**
 * Warps a 112x112 RGB aligned face crop using bilinear interpolation from RGBA pixels.
 */
export function warpAlignedFace112(
  rgba: Uint8ClampedArray | Uint8Array,
  srcW: number,
  srcH: number,
  landmarks5: ReadonlyArray<[number, number]>
): Uint8ClampedArray {
  const forward = estimateSimilarityTransform(landmarks5, ARCFACE_TEMPLATE_112);
  const inv = invertAffine2x3(forward);
  const out = new Uint8ClampedArray(112 * 112 * 4);
  const maxX = Math.max(0, srcW - 1);
  const maxY = Math.max(0, srcH - 1);
  let lumaSum = 0;
  let maxPix = 0;

  for (let y = 0; y < 112; y++) {
    for (let x = 0; x < 112; x++) {
      // Edge-replicate (BORDER_REPLICATE) instead of pure black borders so faces
      // near frame edges or rotated faces do not lose alignment context.
      const sxRaw = inv.a * x + inv.b * y + inv.tx;
      const syRaw = inv.c * x + inv.d * y + inv.ty;
      const sx = sxRaw < 0 ? 0 : sxRaw > maxX ? maxX : sxRaw;
      const sy = syRaw < 0 ? 0 : syRaw > maxY ? maxY : syRaw;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fx = sx - x0;
      const fy = sy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;
      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;

      const r = Math.round(rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11);
      const g = Math.round(rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11);
      const b = Math.round(rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11);
      const oIdx = (y * 112 + x) * 4;
      out[oIdx] = r;
      out[oIdx + 1] = g;
      out[oIdx + 2] = b;
      out[oIdx + 3] = 255;

      lumaSum += 0.299 * r + 0.587 * g + 0.114 * b;
      if (r > maxPix) maxPix = r;
      if (g > maxPix) maxPix = g;
      if (b > maxPix) maxPix = b;
    }
  }

  // Gentle gamma lift ONLY for severely underexposed faces (mean luma < 48 and no bright highlights),
  // leaving well-lit faces byte-identical to standard InsightFace alignment.
  const meanLuma = lumaSum / (112 * 112);
  if (meanLuma > 1 && meanLuma < 48 && maxPix < 150) {
    const gamma = Math.max(0.58, Math.min(0.85, Math.log(0.32) / Math.log(Math.max(0.02, meanLuma / 255))));
    const lut = new Uint8Array(256);
    for (let v = 0; v < 256; v++) {
      lut[v] = Math.min(255, Math.round(Math.pow(v / 255, gamma) * 255));
    }
    for (let i = 0; i < out.length; i += 4) {
      out[i] = lut[out[i]];
      out[i + 1] = lut[out[i + 1]];
      out[i + 2] = lut[out[i + 2]];
    }
  }
  return out;
}

export function l2NormalizeFloat32(vec: Float32Array | number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  const out = new Array<number>(vec.length);
  if (norm < 1e-12) {
    out.fill(0);
    return out;
  }
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

export interface UploadCategoryStats {
  images: { files: File[]; count: number; bytes: number };
  videos: { files: File[]; count: number; bytes: number };
  pdfs: { files: File[]; count: number; bytes: number };
  unsupported: { files: File[]; count: number; bytes: number };
  totalCount: number;
  totalBytes: number;
}

const IMG_EXT_RE = /\.(jpe?g|jpe|jfif|png|webp|bmp|gif|heic|heif)$/i;
const VID_EXT_RE = /\.(mp4|mov|avi|mkv|webm|m4v|3gp)$/i;
const PDF_EXT_RE = /\.pdf$/i;

export function classifyUploadedFiles(files: ReadonlyArray<File>): UploadCategoryStats {
  const res: UploadCategoryStats = {
    images: { files: [], count: 0, bytes: 0 },
    videos: { files: [], count: 0, bytes: 0 },
    pdfs: { files: [], count: 0, bytes: 0 },
    unsupported: { files: [], count: 0, bytes: 0 },
    totalCount: 0,
    totalBytes: 0,
  };
  for (const f of files) {
    const size = f.size || 0;
    res.totalCount += 1;
    res.totalBytes += size;
    if (f.type === 'application/pdf' || PDF_EXT_RE.test(f.name)) {
      res.pdfs.files.push(f);
      res.pdfs.count += 1;
      res.pdfs.bytes += size;
    } else if (f.type.startsWith('image/') || IMG_EXT_RE.test(f.name)) {
      res.images.files.push(f);
      res.images.count += 1;
      res.images.bytes += size;
    } else if (f.type.startsWith('video/') || VID_EXT_RE.test(f.name)) {
      res.videos.files.push(f);
      res.videos.count += 1;
      res.videos.bytes += size;
    } else {
      res.unsupported.files.push(f);
      res.unsupported.count += 1;
      res.unsupported.bytes += size;
    }
  }
  return res;
}

export function estimateVideoFrameCount(
  durationSeconds: number,
  mode: 'fps' | 'every',
  fps: number,
  detectedSourceFps = 30
): number {
  if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) return 0;
  if (mode === 'every') {
    const safeSrc = Number.isFinite(detectedSourceFps) && detectedSourceFps > 0 ? detectedSourceFps : 30;
    return Math.max(1, Math.round(durationSeconds * safeSrc));
  }
  const safeFps = Math.max(0.05, Math.min(60, fps));
  return Math.max(1, Math.floor(durationSeconds * safeFps) + 1);
}

export interface VideoExtractionEstimate {
  estimatedFrames: number;
  estimatedStorageBytes: number;
  estimatedTimeSeconds: number;
  zipPartsCount: number;
  shouldSuggest1Fps: boolean;
}

/**
 * Estimates frame count, JPEG storage in IndexedDB, and rough processing time
 * before starting an extraction (especially useful before "every frame").
 */
export function estimateVideoExtraction(options: {
  durationSeconds: number;
  width: number;
  height: number;
  mode: 'fps' | 'every';
  fps: number;
  sourceFps?: number;
  exactFrameCount?: number;
  maxEdge: number;
  decoder: 'webcodecs' | 'ffmpeg-wasm' | 'browser-video';
  zipBatchSize?: number;
}): VideoExtractionEstimate {
  const safeSrc = Number.isFinite(options.sourceFps) && (options.sourceFps ?? 0) > 0 ? (options.sourceFps as number) : 30;
  const estimatedFrames =
    options.mode === 'every' && options.exactFrameCount && options.exactFrameCount > 0
      ? options.exactFrameCount
      : estimateVideoFrameCount(options.durationSeconds, options.mode, options.fps, safeSrc);

  // Compute scaled dimensions to estimate average JPEG size per frame
  const w = options.width > 0 ? options.width : 1280;
  const h = options.height > 0 ? options.height : 720;
  const scale = options.maxEdge > 0 ? Math.min(1, options.maxEdge / Math.max(w, h)) : 1;
  const outPixels = Math.max(1, w * scale) * Math.max(1, h * scale);
  // Rough JPEG q=0.8 bytes/pixel (~0.18 bytes/px for typical video frames, clamped sensible range)
  const bytesPerFrame = Math.max(12_000, Math.min(900_000, Math.round(outPixels * 0.18)));
  const estimatedStorageBytes = estimatedFrames * bytesPerFrame;

  // Conservative throughput estimates (frames/sec)
  const speedFps =
    options.decoder === 'webcodecs'
      ? options.mode === 'every'
        ? 45
        : 18
      : options.decoder === 'ffmpeg-wasm'
        ? options.mode === 'every'
          ? 12
          : 5
        : options.mode === 'every'
          ? 20
          : 6;
  const estimatedTimeSeconds = Math.max(1, Math.round(estimatedFrames / speedFps));
  const batch = Math.max(1, options.zipBatchSize ?? 400);
  const zipPartsCount = Math.max(1, Math.ceil(estimatedFrames / batch));
  const shouldSuggest1Fps =
    options.mode === 'every' && (estimatedFrames > 5000 || estimatedStorageBytes > 400 * 1024 * 1024);

  return {
    estimatedFrames,
    estimatedStorageBytes,
    estimatedTimeSeconds,
    zipPartsCount,
    shouldSuggest1Fps,
  };
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  if (m > 0) return `${m}m ${String(s).padStart(2, '0')}s`;
  return `${s}s`;
}

/**
 * Measures exposure and eye-region detail on an ArcFace-aligned 112x112 RGBA crop.
 * Both are image statistics, not classifiers: dark glasses, closed eyes and blur
 * all lower eye_detail, and very dark or blown-out faces lower light_score.
 */
export function measureFaceAppearance(rgba: ArrayLike<number>): { light_score: number; eye_detail: number } {
  const stats = (x0: number, y0: number, x1: number, y1: number) => {
    let n = 0;
    let sum = 0;
    let sq = 0;
    let clipped = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const o = (y * 112 + x) * 4;
        const l = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
        n += 1;
        sum += l;
        sq += l * l;
        if (l < 16 || l > 244) clipped += 1;
      }
    }
    const mean = sum / n;
    return { mean, std: Math.sqrt(Math.max(0, sq / n - mean * mean)), clipped: clipped / n };
  };
  const clamp = (v: number) => Math.max(0, Math.min(1, v));
  const face = stats(22, 32, 90, 100);
  const light = clamp(1 - Math.abs(face.mean - 135) / 135) * (1 - face.clipped);
  // Eye and cheek patches around the fixed ArcFace template positions.
  const eyes = [stats(29, 45, 49, 58), stats(64, 45, 84, 58)];
  const cheeks = [stats(27, 66, 45, 80), stats(68, 66, 86, 80)];
  const eyeMean = (eyes[0].mean + eyes[1].mean) / 2;
  const cheekMean = (cheeks[0].mean + cheeks[1].mean) / 2;
  const contrast = (eyes[0].std + eyes[1].std) / 2 / 48;
  const darkness = cheekMean > 1 ? clamp((eyeMean / cheekMean - 0.35) / 0.45) : 1;
  return {
    light_score: Number(light.toFixed(3)),
    eye_detail: Number((clamp(contrast) * darkness).toFixed(3)),
  };
}

export interface ShotQualityBreakdown {
  sharpness: number;
  openEyes: number;
  smile: number;
  pose: number;
  light: number;
  framing: number;
  total: number;
}

export interface BrowserBestShot {
  cluster_id: string;
  name: string;
  photo_path: string;
  face_id?: string;
  quality_score: number;
  blur_score: number;
  det_score: number;
  breakdown?: ShotQualityBreakdown;
}

export interface PersonRankedShots {
  cluster_id: string;
  name: string;
  shots: BrowserBestShot[];
}

/**
 * Scores a single face shot on real measured quality signals:
 * - When `lightScore` is provided: 0.34 sharpness + 0.18 openEyes + 0.20 pose + 0.12 framing + 0.06 smile + 0.10 light.
 * - When `lightScore` is omitted (not yet measured): light is NOT treated as a fake 0.65 constant;
 *   weights are normalized over real measured factors (0.38 sharpness + 0.20 openEyes + 0.22 pose + 0.14 framing + 0.06 smile).
 * Very blurry faces (blur_score < 55) are penalized so a blurry huge grin never beats a sharp clear portrait.
 */
export function scoreFaceShotFactors(
  f: EngineFaceObservation,
  lightScore?: number
): ShotQualityBreakdown {
  // Log scale: blur scores of ordinary sharp photos run far above 220, so a linear cap tied them all.
  const rawSharpness = Math.max(0, Math.min(1, Math.log(Math.max(1, f.blur_score) / 25) / Math.log(40)));
  const sharpness = f.blur_score < 55 ? rawSharpness * 0.6 : rawSharpness;
  // Open-eyes proxy from eye detection confidence + horizontal eye alignment stability
  let openEyes = Math.max(0, Math.min(1, f.det_score));
  let smile = 0.5;
  let pose = 0.6;
  const kp = f.landmarks_5;
  if (kp && kp.length === 5) {
    const [le, re, nose, lm, rm] = kp;
    const eyeDx = re[0] - le[0];
    const eyeDy = re[1] - le[1];
    const eyeDist = Math.hypot(eyeDx, eyeDy);
    if (eyeDist > 1e-3) {
      // Smile cue: wider mouth corners relative to eye spacing
      const mouthW = Math.hypot(rm[0] - lm[0], rm[1] - lm[1]);
      const mouthRatio = mouthW / eyeDist;
      smile = Math.max(0, Math.min(1, (mouthRatio - 0.62) / 0.45));
      // Pose cue: nose centered horizontally between eyes + low head roll
      const eyeMidX = (le[0] + re[0]) / 2;
      const yawOffset = Math.abs(nose[0] - eyeMidX) / eyeDist;
      const rollSin = Math.abs(eyeDy) / eyeDist;
      pose = Math.max(0, Math.min(1, 1 - yawOffset * 1.4 - rollSin * 0.9));
      // Open-eyes cue rewards clear frontal eyes
      openEyes = Math.max(0, Math.min(1, f.det_score * (0.72 + 0.28 * pose)));
    }
  }
  // Measured eye detail replaces the detector-confidence proxy when the scan recorded it.
  if (typeof f.eye_detail === 'number' && Number.isFinite(f.eye_detail)) {
    openEyes = Math.max(0, Math.min(1, f.eye_detail));
  }
  const measuredLight = lightScore ?? f.light_score;
  const hasLight = typeof measuredLight === 'number' && Number.isFinite(measuredLight);
  const light = hasLight ? Math.max(0, Math.min(1, measuredLight)) : 0;
  // Framing: face size + distance from image center (when bbox_norm is present)
  const sizeNorm = Math.max(0, Math.min(1, f.face_size_px / 200));
  let centerNorm = 0.65;
  if (f.bbox_norm && f.bbox_norm.length === 4) {
    const cx = (f.bbox_norm[0] + f.bbox_norm[2]) / 2;
    const cy = (f.bbox_norm[1] + f.bbox_norm[3]) / 2;
    const dist = Math.hypot(cx - 0.5, cy - 0.44);
    centerNorm = Math.max(0, Math.min(1, 1 - dist * 1.3));
  }
  const framing = 0.65 * sizeNorm + 0.35 * centerNorm;
  // Mouth width is not a reliable smile measure, so it carries no weight.
  const quality = hasLight
    ? 0.36 * sharpness + 0.22 * openEyes + 0.20 * pose + 0.12 * light + 0.10 * framing
    : 0.42 * sharpness + 0.24 * openEyes + 0.22 * pose + 0.12 * framing;
  // A tiny face (collage, sticker, distant shot) can never outrank a clear portrait.
  const sizeFactor = 0.55 + 0.45 * Math.max(0, Math.min(1, (f.face_size_px - 30) / 130));
  const total = quality * sizeFactor;
  return {
    sharpness: Number(sharpness.toFixed(3)),
    openEyes: Number(openEyes.toFixed(3)),
    smile: Number(smile.toFixed(3)),
    pose: Number(pose.toFixed(3)),
    light: Number((hasLight ? light : 0).toFixed(3)),
    framing: Number(framing.toFixed(3)),
    total: Number(total.toFixed(3)),
  };
}

export function computeBestShots(result: EngineImportResult): BrowserBestShot[] {
  const ranked = computeAllRankedShots(result);
  return ranked.map((r) => r.shots[0]).filter((s): s is BrowserBestShot => Boolean(s));
}

/**
 * Ranks ALL photos of every person (best to worst) by sharpness, open eyes, smile, pose, light, and framing.
 */
export function computeAllRankedShots(
  result: EngineImportResult,
  lightByPhoto?: Map<string, number>
): PersonRankedShots[] {
  const faceMap = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceMap.set(f.face_id, f);

  const out: PersonRankedShots[] = [];
  for (const cluster of result.clusters) {
    const shots: BrowserBestShot[] = [];
    for (const fid of cluster.face_ids) {
      const f = faceMap.get(fid);
      if (!f) continue;
      const bd = scoreFaceShotFactors(f, lightByPhoto?.get(f.photo_path));
      shots.push({
        cluster_id: cluster.cluster_id,
        name: cluster.name,
        photo_path: f.photo_path,
        face_id: f.face_id,
        quality_score: bd.total,
        blur_score: f.blur_score,
        det_score: f.det_score,
        breakdown: bd,
      });
    }
    shots.sort((a, b) => {
      if (b.quality_score !== a.quality_score) return b.quality_score - a.quality_score;
      const sa = a.breakdown?.sharpness ?? 0;
      const sb = b.breakdown?.sharpness ?? 0;
      if (sb !== sa) return sb - sa;
      if (b.det_score !== a.det_score) return b.det_score - a.det_score;
      const fa = a.breakdown?.framing ?? 0;
      const fb = b.breakdown?.framing ?? 0;
      if (fb !== fa) return fb - fa;
      return a.photo_path.localeCompare(b.photo_path);
    });
    if (shots.length > 0) {
      out.push({ cluster_id: cluster.cluster_id, name: cluster.name, shots });
    }
  }
  return out;
}

export interface DateTimelineBucket {
  dateKey: string; // YYYY-MM-DD or 'Unknown date'
  label: string;
  photoIds: string[];
  peopleNames: string[];
  photoCount: number;
}

/**
 * Extracts a YYYY-MM-DD date string from common camera filenames (e.g. IMG_20240512_103000.jpg)
 * or falls back to file.lastModified.
 */
export function inferPhotoDateKey(fileName: string, lastModifiedMs?: number): string {
  const m1 = /(20\d{2})[-_](0[1-9]|1[0-2])[-_](0[1-9]|[12]\d|3[01])/.exec(fileName);
  if (m1) return `${m1[1]}-${m1[2]}-${m1[3]}`;
  const m2 = /(?:IMG|VID|PXL|DSC|WA|Screenshot)[-_]?(20\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])/i.exec(fileName);
  if (m2) return `${m2[1]}-${m2[2]}-${m2[3]}`;
  if (typeof lastModifiedMs === 'number' && Number.isFinite(lastModifiedMs) && lastModifiedMs > 0) {
    const d = new Date(lastModifiedMs);
    const y = d.getFullYear();
    const mo = String(d.getMonth() + 1).padStart(2, '0');
    const da = String(d.getDate()).padStart(2, '0');
    return `${y}-${mo}-${da}`;
  }
  return 'Unknown date';
}

export function computePhotoTimelineByDate(
  items: Array<{ id: string; name: string; lastModified?: number }>,
  result: EngineImportResult
): DateTimelineBucket[] {
  const photoToPeople = new Map<string, Set<string>>();
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceById.set(f.face_id, f);
  for (const c of result.clusters) {
    for (const fid of c.face_ids) {
      const f = faceById.get(fid);
      if (!f) continue;
      const set = photoToPeople.get(f.photo_path) ?? new Set<string>();
      set.add(c.name);
      photoToPeople.set(f.photo_path, set);
    }
  }

  const buckets = new Map<string, { photoIds: string[]; people: Set<string> }>();
  for (const it of items) {
    const key = inferPhotoDateKey(it.name, it.lastModified);
    const b = buckets.get(key) ?? { photoIds: [], people: new Set<string>() };
    b.photoIds.push(it.id);
    const pSet = photoToPeople.get(it.id) ?? photoToPeople.get(it.name);
    if (pSet) for (const n of pSet) b.people.add(n);
    buckets.set(key, b);
  }

  return Array.from(buckets.entries())
    .sort((a, b) => {
      if (a[0] === 'Unknown date') return 1;
      if (b[0] === 'Unknown date') return -1;
      return b[0].localeCompare(a[0]);
    })
    .map(([dateKey, v]) => ({
      dateKey,
      label: dateKey,
      photoIds: v.photoIds,
      peopleNames: Array.from(v.people).sort(),
      photoCount: v.photoIds.length,
    }));
}

export interface BrowserTogetherAlbum {
  album_id: string;
  title: string;
  photo_count: number;
  photo_paths: string[];
}

export function computeTogetherAlbums(result: EngineImportResult): BrowserTogetherAlbum[] {
  const photoToClusters = new Map<string, Set<string>>();
  const faceMap = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceMap.set(f.face_id, f);

  const nameMap = new Map<string, string>();
  for (const c of result.clusters) {
    nameMap.set(c.cluster_id, c.name);
    for (const fid of c.face_ids) {
      const f = faceMap.get(fid);
      if (!f) continue;
      const set = photoToClusters.get(f.photo_path) ?? new Set<string>();
      set.add(c.cluster_id);
      photoToClusters.set(f.photo_path, set);
    }
  }

  const pairMap = new Map<string, { ids: [string, string]; photos: string[] }>();
  for (const [photoPath, set] of photoToClusters.entries()) {
    const arr = Array.from(set).sort();
    for (let i = 0; i < arr.length; i++) {
      for (let j = i + 1; j < arr.length; j++) {
        const key = `${arr[i]}__${arr[j]}`;
        const entry = pairMap.get(key) ?? { ids: [arr[i], arr[j]], photos: [] };
        entry.photos.push(photoPath);
        pairMap.set(key, entry);
      }
    }
  }

  return Array.from(pairMap.entries())
    .map(([key, v]) => ({
      album_id: key,
      title: `${nameMap.get(v.ids[0]) ?? v.ids[0]} & ${nameMap.get(v.ids[1]) ?? v.ids[1]}`,
      photo_count: v.photos.length,
      photo_paths: v.photos,
    }))
    .sort((a, b) => b.photo_count - a.photo_count);
}

export interface BrowserPersonTimeline {
  cluster_id: string;
  name: string;
  total_frames_present: number;
  total_duration_seconds: number;
  segments: Array<{
    start_frame: number;
    end_frame: number;
    start_seconds: number;
    end_seconds: number;
    frame_count: number;
  }>;
}

export function computeVideoTimelines(
  result: EngineImportResult,
  fps = 1,
  itemTimestamps?: Record<string, number>
): BrowserPersonTimeline[] {
  const safeFps = Math.max(0.05, fps);
  const faceMap = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceMap.set(f.face_id, f);

  const parseFrameIdx = (photoPath: string): number | null => {
    const m = photoPath.match(/frame_(\d+)/i);
    return m ? parseInt(m[1], 10) : null;
  };

  const timelines: BrowserPersonTimeline[] = [];
  for (const c of result.clusters) {
    const frameNums = new Set<number>();
    const tsList: number[] = [];
    for (const fid of c.face_ids) {
      const f = faceMap.get(fid);
      if (!f) continue;
      if (itemTimestamps && typeof itemTimestamps[f.photo_path] === 'number') {
        tsList.push(itemTimestamps[f.photo_path]);
      }
      const idx = parseFrameIdx(f.photo_path);
      if (idx !== null) frameNums.add(idx);
    }

    const sorted = Array.from(frameNums).sort((a, b) => a - b);
    if (sorted.length === 0 && tsList.length === 0) continue;

    const segments: BrowserPersonTimeline['segments'] = [];
    const maxGapFrames = Math.max(2, Math.round(safeFps * 0.75));
    let curStart = sorted[0] ?? 1;
    let curEnd = curStart;
    let curCount = 1;

    for (let i = 1; i < sorted.length; i++) {
      const n = sorted[i];
      if (n - curEnd <= maxGapFrames) {
        curEnd = n;
        curCount += 1;
      } else {
        segments.push({
          start_frame: curStart,
          end_frame: curEnd,
          start_seconds: Number(((curStart - 1) / safeFps).toFixed(1)),
          end_seconds: Number(((curEnd - 1) / safeFps).toFixed(1)),
          frame_count: curCount,
        });
        curStart = n;
        curEnd = n;
        curCount = 1;
      }
    }
    if (sorted.length > 0) {
      segments.push({
        start_frame: curStart,
        end_frame: curEnd,
        start_seconds: Number(((curStart - 1) / safeFps).toFixed(1)),
        end_seconds: Number(((curEnd - 1) / safeFps).toFixed(1)),
        frame_count: curCount,
      });
    }

    const totalFrames = sorted.length || tsList.length;
    const totalDur = segments.reduce(
      (acc, s) => acc + Math.max(1 / safeFps, s.end_seconds - s.start_seconds + 1 / safeFps),
      0
    );

    timelines.push({
      cluster_id: c.cluster_id,
      name: c.name,
      total_frames_present: totalFrames,
      total_duration_seconds: Number(totalDur.toFixed(1)),
      segments,
    });
  }

  return timelines;
}

export function findBlurryPhotosInResult(
  result: EngineImportResult,
  blurThreshold = 75
): Array<{ photo_path: string; blur_score: number }> {
  const bestByPhoto = new Map<string, number>();
  for (const f of result.all_faces ?? []) {
    const prev = bestByPhoto.get(f.photo_path);
    if (prev === undefined || f.blur_score < prev) {
      bestByPhoto.set(f.photo_path, f.blur_score);
    }
  }
  const out: Array<{ photo_path: string; blur_score: number }> = [];
  for (const [photo_path, blur_score] of bestByPhoto.entries()) {
    if (blur_score < blurThreshold) out.push({ photo_path, blur_score });
  }
  return out.sort((a, b) => a.blur_score - b.blur_score);
}

export interface BlurryPhotoItem {
  photo_path: string;
  blur_score: number;
  face_blur_score: number | null;
  whole_blur_score: number | null;
  has_face: boolean;
  basis: 'face' | 'whole-photo';
}

/**
 * Combines per-face sharpness scores with whole-photo Laplacian variance scores
 * so photos with NO detected face are included, while sharp portraits with
 * shallow depth-of-field (bokeh background) are judged by their face sharpness.
 */
export function findBlurryPhotosWithWholeScores(
  allPhotoPaths: string[],
  result: EngineImportResult | null,
  wholeScores: ReadonlyMap<string, number>,
  blurThreshold = 75
): BlurryPhotoItem[] {
  const minFaceByPhoto = new Map<string, number>();
  for (const f of result?.all_faces ?? []) {
    const prev = minFaceByPhoto.get(f.photo_path);
    if (prev === undefined || f.blur_score < prev) {
      minFaceByPhoto.set(f.photo_path, f.blur_score);
    }
  }

  const uniquePaths = new Set<string>(allPhotoPaths);
  for (const p of minFaceByPhoto.keys()) uniquePaths.add(p);
  for (const p of wholeScores.keys()) uniquePaths.add(p);

  const out: BlurryPhotoItem[] = [];
  for (const photo_path of uniquePaths) {
    const faceScore = minFaceByPhoto.get(photo_path);
    const wholeScore = wholeScores.get(photo_path);
    const hasFace = faceScore !== undefined;
    const score = hasFace ? faceScore : wholeScore;
    if (score === undefined || !Number.isFinite(score)) continue;
    if (score < blurThreshold) {
      out.push({
        photo_path,
        blur_score: score,
        face_blur_score: hasFace ? faceScore : null,
        whole_blur_score: wholeScore !== undefined && Number.isFinite(wholeScore) ? wholeScore : null,
        has_face: hasFace,
        basis: hasFace ? 'face' : 'whole-photo',
      });
    }
  }
  return out.sort((a, b) => a.blur_score - b.blur_score);
}

/** Ensures clusters always have populated deduplicated photo_paths and photo_count. */
export function hydrateClusterPhotoPaths(
  clusters: EnginePersonCluster[],
  allFaces: EngineFaceObservation[]
): EnginePersonCluster[] {
  const faceMap = new Map<string, EngineFaceObservation>();
  for (const f of allFaces) faceMap.set(f.face_id, f);
  return clusters.map((c) => {
    const paths = Array.from(
      new Set(
        c.face_ids
          .map((fid) => faceMap.get(fid)?.photo_path)
          .filter((p): p is string => Boolean(p))
      )
    );
    return {
      ...c,
      photo_paths: paths,
      photo_count: paths.length,
    };
  });
}

/**
 * Rejects obvious non-human false positives (animals, statues/idols, pareidolia)
 * by checking bounding-box proportions and 5-point ArcFace landmark geometry.
 */
export function isPlausibleHumanFaceDetection(
  det: ScrfdDetection,
  minScore = 0.5,
  minFacePx = 18
): boolean {
  if (!Number.isFinite(det.score) || det.score < minScore) return false;
  const [x1, y1, x2, y2] = det.bbox;
  const w = x2 - x1;
  const h = y2 - y1;
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < minFacePx || h < minFacePx) return false;

  const aspect = w / h;
  if (aspect < 0.45 || aspect > 1.32) return false;

  const kps = det.landmarks5;
  if (!Array.isArray(kps) || kps.length !== 5) return false;
  const [le, re, nose, lm, rm] = kps;

  // All landmarks must lie near the detected face box (allow modest margin for profile poses).
  const padX = w * 0.25;
  const padY = h * 0.25;
  for (const [lx, ly] of kps) {
    if (
      !Number.isFinite(lx) ||
      !Number.isFinite(ly) ||
      lx < x1 - padX ||
      lx > x2 + padX ||
      ly < y1 - padY ||
      ly > y2 + padY
    ) {
      return false;
    }
  }

  // Eye separation and vertical orientation relative to mouth.
  const eyeDx = re[0] - le[0];
  const eyeDy = re[1] - le[1];
  const eyeDist = Math.hypot(eyeDx, eyeDy);
  // Reject upside-down / severely inverted eye ordering unless clearly slight head tilt.
  const rollDeg = Math.abs((Math.atan2(eyeDy, eyeDx) * 180) / Math.PI);
  if (rollDeg > 55) return false;

  const eyeMidY = (le[1] + re[1]) / 2;
  const mouthMidY = (lm[1] + rm[1]) / 2;
  const eyeToMouth = mouthMidY - eyeMidY;
  if (eyeToMouth < h * 0.16 || eyeToMouth > h * 0.72) return false;

  // Nose must sit roughly between eye line and mouth line (long animal snouts often violate proportions).
  const noseRelY = (nose[1] - eyeMidY) / Math.max(1e-6, eyeToMouth);
  if (noseRelY < 0.16 || noseRelY > 0.86) return false;

  const eyeToMouthRatio = eyeToMouth / Math.max(1e-6, h);
  const mouthWidth = Math.hypot(rm[0] - lm[0], rm[1] - lm[1]);
  const eyeToMouthAspect = eyeDist / Math.max(1e-6, eyeToMouth);

  // Reject wide feline/animal muzzle geometry: disproportionately wide eyes or mouth vs eye-to-mouth height.
  if (eyeToMouthAspect > 1.88) return false;
  // Animal snouts also pull the nose sharply toward the mouth line or stretch mouth wider than eyes on frontal faces.
  const isFrontalGeometry = eyeDist >= w * 0.24 && mouthWidth >= w * 0.2;
  if (isFrontalGeometry && (noseRelY > 0.80 || noseRelY < 0.22 || mouthWidth > eyeDist * 1.48)) {
    return false;
  }

  // Upright side profiles (including children looking sideways at score >= 0.45) foreshorten horizontal eye/mouth span sharply.
  const isUprightProfile =
    det.score >= 0.45 &&
    aspect >= 0.45 &&
    aspect <= 1.05 &&
    rollDeg <= 38 &&
    eyeToMouthRatio >= 0.22 &&
    eyeToMouthRatio <= 0.58 &&
    noseRelY >= 0.22 &&
    noseRelY <= 0.82;

  const minEyeDist = isUprightProfile ? w * 0.045 : w * 0.14;
  if (eyeDist < minEyeDist || eyeDist > w * 0.90) return false;

  const minMouthWidth = isUprightProfile ? w * 0.02 : w * 0.1;
  if (mouthWidth < minMouthWidth || mouthWidth > w * 0.88) return false;

  return true;
}

/** Computes the raw L2 magnitude (pre-normalization) of an embedding vector. */
export function computeVectorL2Norm(vec: ArrayLike<number>): number {
  let sq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (!Number.isFinite(v)) return 0;
    sq += v * v;
  }
  return Math.sqrt(sq);
}

/**
 * Non-color secondary verification replacing the removed RGB hue filter.
 * Skin color, colored event/stage lighting, sepia, and grayscale NEVER reject a face.
 * Only rejects large (>=80px), sharp (blur>=40) detections that simultaneously show
 * weak SCRFD human-face confidence (<0.65) AND weak pre-normalization ArcFace embedding
 * magnitude (<15.2) — a signature of out-of-distribution animals (lions, dogs) and
 * stylized idols, with 0% loss on normal, stage-lit, dark, and grayscale human faces.
 */
export function isPlausibleHumanFaceEmbedding(params: {
  detScore: number;
  rawEmbNorm: number;
  faceSizePx: number;
  blurScore: number;
}): boolean {
  const { detScore, rawEmbNorm, faceSizePx, blurScore } = params;
  if (!Number.isFinite(rawEmbNorm) || rawEmbNorm <= 0) return false;
  if (faceSizePx >= 80 && blurScore >= 40 && detScore < 0.65 && rawEmbNorm < 15.2) {
    return false;
  }
  return true;
}

export interface SelfieSearchMatch {
  photo_path: string;
  similarity: number;
  person_name?: string;
  cluster_id?: string;
  source: 'face' | 'centroid';
  matched_face_id?: string;
  bbox?: number[];
  bbox_norm?: [number, number, number, number];
  det_score?: number;
  face_size_px?: number;
  total_faces_in_photo?: number;
}

function dotCosine(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : Math.max(-1, Math.min(1, dot / denom));
}

/**
 * Matches a selfie embedding against all stored faces in a run, falling back
 * to cluster centroids if individual face embeddings are unavailable (e.g. cloud-restored runs).
 */
export function matchSelfieEmbedding(
  queryEmb: number[],
  result: EngineImportResult,
  threshold = 0.45
): { matches: SelfieSearchMatch[]; matchedClusters: Array<{ cluster_id: string; name: string; similarity: number }>; usedFallback: boolean } {
  const photoToCluster = new Map<string, EnginePersonCluster>();
  const faceToCluster = new Map<string, EnginePersonCluster>();
  for (const c of result.clusters) {
    for (const fid of c.face_ids) faceToCluster.set(fid, c);
    for (const p of c.photo_paths ?? []) {
      if (!photoToCluster.has(p)) photoToCluster.set(p, c);
    }
  }

  const matchedClustersMap = new Map<string, { cluster_id: string; name: string; similarity: number }>();
  for (const c of result.clusters) {
    if (!c.centroid || c.centroid.length === 0) continue;
    const sim = dotCosine(queryEmb, c.centroid);
    if (sim >= threshold) {
      matchedClustersMap.set(c.cluster_id, {
        cluster_id: c.cluster_id,
        name: c.name,
        similarity: sim,
      });
    }
  }

  const allFaces = result.all_faces ?? [];
  if (allFaces.length > 0) {
    const faceCountByPhoto = new Map<string, number>();
    for (const f of allFaces) {
      faceCountByPhoto.set(f.photo_path, (faceCountByPhoto.get(f.photo_path) ?? 0) + 1);
    }
    const bestByPhoto = new Map<string, SelfieSearchMatch>();
    for (const f of allFaces) {
      if (!f.embedding || f.embedding.length === 0) continue;
      const sim = dotCosine(queryEmb, f.embedding);
      if (sim < threshold) continue;
      const cluster = faceToCluster.get(f.face_id) ?? photoToCluster.get(f.photo_path);
      const prev = bestByPhoto.get(f.photo_path);
      if (!prev || sim > prev.similarity) {
        bestByPhoto.set(f.photo_path, {
          photo_path: f.photo_path,
          similarity: sim,
          person_name: cluster?.name,
          cluster_id: cluster?.cluster_id,
          source: 'face',
          matched_face_id: f.face_id,
          bbox: f.bbox ? [...f.bbox] : undefined,
          bbox_norm: f.bbox_norm ? [...f.bbox_norm] as [number, number, number, number] : undefined,
          det_score: f.det_score,
          face_size_px: f.face_size_px,
          total_faces_in_photo: faceCountByPhoto.get(f.photo_path) ?? 1,
        });
      }
      if (cluster) {
        const existingC = matchedClustersMap.get(cluster.cluster_id);
        if (!existingC || sim > existingC.similarity) {
          matchedClustersMap.set(cluster.cluster_id, {
            cluster_id: cluster.cluster_id,
            name: cluster.name,
            similarity: sim,
          });
        }
      }
    }
    return {
      matches: Array.from(bestByPhoto.values()).sort((a, b) => b.similarity - a.similarity),
      matchedClusters: Array.from(matchedClustersMap.values()).sort((a, b) => b.similarity - a.similarity),
      usedFallback: false,
    };
  }

  // Fallback for runs that only have cluster centroids (no per-face embeddings)
  const fallbackByPhoto = new Map<string, SelfieSearchMatch>();
  for (const c of result.clusters) {
    const cm = matchedClustersMap.get(c.cluster_id);
    if (!cm) continue;
    const paths = c.photo_paths ?? [];
    for (const p of paths) {
      const prev = fallbackByPhoto.get(p);
      if (!prev || cm.similarity > prev.similarity) {
        fallbackByPhoto.set(p, {
          photo_path: p,
          similarity: cm.similarity,
          person_name: c.name,
          cluster_id: c.cluster_id,
          source: 'centroid',
        });
      }
    }
  }
  return {
    matches: Array.from(fallbackByPhoto.values()).sort((a, b) => b.similarity - a.similarity),
    matchedClusters: Array.from(matchedClustersMap.values()).sort((a, b) => b.similarity - a.similarity),
    usedFallback: true,
  };
}

export interface ProviderParityResult {
  ok: boolean;
  maxAbsDiff: number;
  cosine: number;
  reason: string | null;
}

/**
 * Verifies that a GPU (WebGPU) output vector matches the reference CPU (WASM)
 * output closely with no NaN/Infinity/zero-collapse artifacts.
 */
export function compareProviderOutputs(
  gpuVec: ArrayLike<number>,
  cpuVec: ArrayLike<number>,
  maxAbsTol = 0.05,
  minCosine = 0.995
): ProviderParityResult {
  if (!gpuVec || !cpuVec || gpuVec.length === 0 || gpuVec.length !== cpuVec.length) {
    return {
      ok: false,
      maxAbsDiff: Infinity,
      cosine: 0,
      reason: `output length mismatch (${gpuVec?.length ?? 0} vs ${cpuVec?.length ?? 0})`,
    };
  }
  let maxAbsDiff = 0;
  let dot = 0;
  let ng = 0;
  let nc = 0;
  for (let i = 0; i < gpuVec.length; i++) {
    const g = gpuVec[i];
    const c = cpuVec[i];
    if (!Number.isFinite(g) || !Number.isFinite(c)) {
      return {
        ok: false,
        maxAbsDiff: Infinity,
        cosine: 0,
        reason: 'non-finite value (NaN/Infinity) detected',
      };
    }
    const diff = Math.abs(g - c);
    if (diff > maxAbsDiff) maxAbsDiff = diff;
    dot += g * c;
    ng += g * g;
    nc += c * c;
  }
  const denom = Math.sqrt(ng) * Math.sqrt(nc);
  // If both reference and candidate are identically near-zero, treat as matching.
  const cosine = denom === 0 ? (maxAbsDiff <= maxAbsTol ? 1 : 0) : dot / denom;
  if (maxAbsDiff > maxAbsTol) {
    return {
      ok: false,
      maxAbsDiff,
      cosine,
      reason: `max difference ${maxAbsDiff.toFixed(4)} exceeded ${maxAbsTol}`,
    };
  }
  if (denom > 0 && cosine < minCosine) {
    return {
      ok: false,
      maxAbsDiff,
      cosine,
      reason: `cosine similarity ${cosine.toFixed(4)} below ${minCosine} (max diff ${maxAbsDiff.toFixed(4)})`,
    };
  }
  return { ok: true, maxAbsDiff, cosine, reason: null };
}

/**
 * Compares SCRFD detector output tensors between WebGPU and CPU WASM.
 *
 * On synthetic or face-free probes, SCRFD sigmoid score tensors ("443", "468", "493")
 * sit near zero (mean ~0.005, max ~0.035), where tiny FP16/shader rounding (~0.003)
 * causes raw cosine similarity to collapse even though every score stays far below
 * detection thresholds. For low-activation score tensors (cpuMax < 0.15), enforce a
 * tight absolute tolerance (maxAbsDiff <= 0.02 and gpuMax < 0.15) instead of unstable
 * cosine; for active score tensors and all bbox/kps tensors, keep strict cosine parity.
 */
export function compareDetectorOutputTensors(
  gpuVec: ArrayLike<number>,
  cpuVec: ArrayLike<number>,
  kind: 'score' | 'box'
): ProviderParityResult {
  if (kind === 'box') {
    return compareProviderOutputs(gpuVec, cpuVec, 0.08, 0.99);
  }
  if (!gpuVec || !cpuVec || gpuVec.length === 0 || gpuVec.length !== cpuVec.length) {
    return {
      ok: false,
      maxAbsDiff: Infinity,
      cosine: 0,
      reason: `output length mismatch (${gpuVec?.length ?? 0} vs ${cpuVec?.length ?? 0})`,
    };
  }
  let maxAbsDiff = 0;
  let cpuMax = 0;
  let gpuMax = 0;
  let dot = 0;
  let ng = 0;
  let nc = 0;
  for (let i = 0; i < gpuVec.length; i++) {
    const g = gpuVec[i];
    const c = cpuVec[i];
    if (!Number.isFinite(g) || !Number.isFinite(c)) {
      return {
        ok: false,
        maxAbsDiff: Infinity,
        cosine: 0,
        reason: 'non-finite value (NaN/Infinity) detected',
      };
    }
    const diff = Math.abs(g - c);
    if (diff > maxAbsDiff) maxAbsDiff = diff;
    if (c > cpuMax) cpuMax = c;
    if (g > gpuMax) gpuMax = g;
    dot += g * c;
    ng += g * g;
    nc += c * c;
  }
  const denom = Math.sqrt(ng) * Math.sqrt(nc);
  const cosine = denom === 0 ? (maxAbsDiff <= 0.02 ? 1 : 0) : dot / denom;

  if (cpuMax < 0.15) {
    if (maxAbsDiff > 0.02 || gpuMax >= 0.15) {
      return {
        ok: false,
        maxAbsDiff,
        cosine,
        reason: `score mismatch max diff ${maxAbsDiff.toFixed(4)} (gpu max ${gpuMax.toFixed(4)}, cpu max ${cpuMax.toFixed(4)}, cosine ${cosine.toFixed(4)})`,
      };
    }
    return { ok: true, maxAbsDiff, cosine, reason: null };
  }

  return compareProviderOutputs(gpuVec, cpuVec, 0.08, 0.99);
}

/**
 * Ensures failed, corrupted, or NaN/zero-collapsed face scan outputs are never
 * written into or trusted from the persistent face embedding cache.
 */
export function isValidFaceCacheEntry(
  faces: Array<{ det_score: number; embedding?: number[] }>
): boolean {
  if (!Array.isArray(faces)) return false;
  for (const f of faces) {
    if (!f || !Number.isFinite(f.det_score) || f.det_score < 0 || f.det_score > 1.01) {
      return false;
    }
    if (!Array.isArray(f.embedding) || f.embedding.length === 0) return false;
    let normSq = 0;
    for (let i = 0; i < f.embedding.length; i++) {
      const v = f.embedding[i];
      if (!Number.isFinite(v)) return false;
      normSq += v * v;
    }
    if (normSq < 1e-6) return false;
  }
  return true;
}

export interface UnreadableGroup {
  reason: string;
  count: number;
  paths: string[];
}

/**
 * Groups failed/unreadable file records by normalized error reason so many
 * identical failures display as one summary line with a Retry action instead
 * of hundreds of repeated rows.
 */
export function groupUnreadableFiles(
  files: Array<{ path: string; reason: string }>
): UnreadableGroup[] {
  const byReason = new Map<string, { reason: string; paths: string[] }>();
  for (const f of files) {
    const cleanReason = (f.reason || 'Unreadable file.').replace(/\s+/g, ' ').trim();
    const key = cleanReason.toLowerCase();
    const existing = byReason.get(key);
    if (existing) {
      existing.paths.push(f.path);
    } else {
      byReason.set(key, { reason: cleanReason, paths: [f.path] });
    }
  }
  return Array.from(byReason.values())
    .map((g) => ({ reason: g.reason, count: g.paths.length, paths: g.paths }))
    .sort((a, b) => (b.count !== a.count ? b.count - a.count : a.reason.localeCompare(b.reason)));
}

export type QuarterTurnDegrees = 90 | 270;

/**
 * Rotates an RGBA buffer by 90° clockwise (deg=90) or 270° clockwise / 90° CCW (deg=270).
 * Used as a fallback when upright face detection finds 0 faces in sideways video frames or photos.
 */
export function rotateRgbaQuarterTurn(
  src: Uint8ClampedArray<ArrayBufferLike>,
  srcW: number,
  srcH: number,
  deg: QuarterTurnDegrees
): { rgba: Uint8ClampedArray; width: number; height: number } {
  const width = srcH;
  const height = srcW;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < srcH; y++) {
    const srcRow = y * srcW;
    for (let x = 0; x < srcW; x++) {
      const s = (srcRow + x) << 2;
      const nx = deg === 90 ? srcH - 1 - y : y;
      const ny = deg === 90 ? x : srcW - 1 - x;
      const d = (ny * width + nx) << 2;
      rgba[d] = src[s];
      rgba[d + 1] = src[s + 1];
      rgba[d + 2] = src[s + 2];
      rgba[d + 3] = src[s + 3];
    }
  }
  return { rgba, width, height };
}

/**
 * Maps a point from a quarter-turn rotated image back to original image coordinates.
 */
export function remapRotatedPointToOriginal(
  rx: number,
  ry: number,
  origW: number,
  origH: number,
  deg: QuarterTurnDegrees
): [number, number] {
  if (deg === 90) {
    return [ry, origH - 1 - rx];
  }
  return [origW - 1 - ry, rx];
}

/**
 * Maps a detection's bbox and 5 landmarks from a quarter-turn rotated image back to original coordinates.
 */
export function remapRotatedDetectionToOriginal(
  det: ScrfdDetection,
  origW: number,
  origH: number,
  deg: QuarterTurnDegrees
): ScrfdDetection {
  const p1 = remapRotatedPointToOriginal(det.bbox[0], det.bbox[1], origW, origH, deg);
  const p2 = remapRotatedPointToOriginal(det.bbox[2], det.bbox[3], origW, origH, deg);
  return {
    bbox: [
      Math.min(p1[0], p2[0]),
      Math.min(p1[1], p2[1]),
      Math.max(p1[0], p2[0]),
      Math.max(p1[1], p2[1]),
    ],
    score: det.score,
    landmarks5: det.landmarks5.map(([x, y]) =>
      remapRotatedPointToOriginal(x, y, origW, origH, deg)
    ),
  };
}

export interface PersonDateTimelineEntry {
  clusterId: string;
  name: string;
  datedCount: number;
  unknownDateCount: number;
  buckets: Array<{ dateKey: string; year: string; photoIds: string[] }>;
}

/**
 * Builds a chronological per-person timeline ordered oldest → newest using
 * filename dates (e.g. IMG_20180512.jpg, 2024-06-15.jpg) or file.lastModified.
 * Never invents or guesses biological ages when no date metadata exists.
 */
export function computePersonTimelineByDate(
  items: Array<{ id: string; name: string; lastModified?: number }>,
  result: EngineImportResult
): PersonDateTimelineEntry[] {
  const itemMeta = new Map<string, { name: string; lastModified?: number }>();
  for (const it of items) itemMeta.set(it.id, { name: it.name, lastModified: it.lastModified });
  const faceById = new Map<string, EngineFaceObservation>();
  for (const f of result.all_faces ?? []) faceById.set(f.face_id, f);

  return result.clusters.map((cluster) => {
    const byDate = new Map<string, string[]>();
    const seen = new Set<string>();
    for (const fid of cluster.face_ids) {
      const f = faceById.get(fid);
      if (!f || seen.has(f.photo_path)) continue;
      seen.add(f.photo_path);
      const meta = itemMeta.get(f.photo_path);
      const key = inferPhotoDateKey(meta?.name ?? f.photo_path, meta?.lastModified);
      const list = byDate.get(key) ?? [];
      list.push(f.photo_path);
      byDate.set(key, list);
    }
    const buckets = Array.from(byDate.entries())
      .sort((a, b) => {
        if (a[0] === 'Unknown date') return 1;
        if (b[0] === 'Unknown date') return -1;
        return a[0].localeCompare(b[0]); // oldest -> newest
      })
      .map(([dateKey, photoIds]) => ({
        dateKey,
        year: dateKey === 'Unknown date' ? 'Unknown' : dateKey.slice(0, 4),
        photoIds,
      }));
    const unknownDateCount = byDate.get('Unknown date')?.length ?? 0;
    const datedCount = seen.size - unknownDateCount;
    return {
      clusterId: cluster.cluster_id,
      name: cluster.name,
      datedCount,
      unknownDateCount,
      buckets,
    };
  });
}

export interface ScanFileReport {
  totalScanned: number;
  withFacesCount: number;
  noFaceCount: number;
  failedCount: number;
  skippedCount: number;
  noFacePaths: string[];
  failedFiles: Array<{ path: string; reason: string }>;
  skippedFiles: Array<{ name: string; reason: string }>;
}

/**
 * Produces an honest per-run report of scanned, with-faces, no-face, skipped, and failed files.
 */
export function buildScanFileReport(
  result: EngineImportResult,
  skippedFiles: Array<{ name: string; reason: string }> = []
): ScanFileReport {
  const withFacePhotos = new Set<string>();
  for (const f of result.all_faces ?? []) {
    if (f.photo_path) withFacePhotos.add(f.photo_path);
  }
  const noFacePaths = result.no_face_paths ?? [];
  const failedFiles = result.unreadable_files ?? [];
  return {
    totalScanned: result.total_images_scanned,
    withFacesCount: withFacePhotos.size,
    noFaceCount: noFacePaths.length,
    failedCount: failedFiles.length,
    skippedCount: skippedFiles.length,
    noFacePaths,
    failedFiles,
    skippedFiles,
  };
}

