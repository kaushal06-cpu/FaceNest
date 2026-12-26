import type {
  EngineCopyAction,
  EngineFaceObservation,
  EngineImportResult,
  EnginePersonCluster,
  SupportedExt,
} from '../types/facenest';

export const SUPPORTED_EXTENSIONS = new Set<SupportedExt>([
  'jpg',
  'jpeg',
  'png',
  'webp',
  'heic',
  'heif',
]);

export function getExtension(filename: string): string {
  const idx = filename.lastIndexOf('.');
  return idx >= 0 ? filename.slice(idx + 1).toLowerCase() : '';
}

export function isSupportedImage(filename: string): filename is `${string}.${SupportedExt}` {
  return SUPPORTED_EXTENSIONS.has(getExtension(filename) as SupportedExt);
}

/** Excludes any file residing inside the output folder (e.g. FaceNest_Sorted/). */
export function isInsideOutputFolder(relativePath: string, outputFolderName = 'FaceNest_Sorted'): boolean {
  const segments = relativePath.replace(/\\/g, '/').split('/').filter(Boolean);
  const target = outputFolderName.toLowerCase();
  return segments.slice(0, -1).some((seg) => seg.toLowerCase() === target);
}

/**
 * Resolves unique destination filename inside a folder so duplicates are NEVER skipped.
 * Example: photo.jpg -> photo.jpg, photo (1).jpg, photo (2).jpg
 */
export function resolveUniqueFilename(filename: string, usedNames: Set<string>): { name: string; isDuplicate: boolean } {
  const key = filename.toLowerCase();
  if (!usedNames.has(key)) {
    usedNames.add(key);
    return { name: filename, isDuplicate: false };
  }
  const dot = filename.lastIndexOf('.');
  const stem = dot >= 0 ? filename.slice(0, dot) : filename;
  const ext = dot >= 0 ? filename.slice(dot) : '';
  let n = 1;
  while (true) {
    const candidate = `${stem} (${n})${ext}`;
    if (!usedNames.has(candidate.toLowerCase())) {
      usedNames.add(candidate.toLowerCase());
      return { name: candidate, isDuplicate: true };
    }
    n++;
  }
}

export function sanitizeFolderName(name: string): string {
  const cleaned = name.replace(/[<>:"/\\|?*]+/g, '').replace(/\s+/g, ' ').trim();
  return cleaned || 'Unnamed Person';
}

/**
 * Reads real JPEG EXIF Orientation tag (1..8) directly from raw bytes.
 * Returns 1 when not a JPEG or when no orientation tag is present.
 */
export function readJpegExifOrientation(buffer: ArrayBuffer): number {
  const view = new DataView(buffer);
  if (view.byteLength < 4 || view.getUint16(0, false) !== 0xffd8) {
    return 1;
  }
  let offset = 2;
  while (offset + 4 < view.byteLength) {
    const marker = view.getUint16(offset, false);
    offset += 2;
    if (marker === 0xffe1) {
      // APP1 Exif header
      if (offset + 10 > view.byteLength) return 1;
      const length = view.getUint16(offset, false);
      const exifStart = offset + 2;
      if (
        view.getUint32(exifStart, false) !== 0x45786966 ||
        view.getUint16(exifStart + 4, false) !== 0x0000
      ) {
        offset += length;
        continue;
      }
      const tiff = exifStart + 6;
      const little = view.getUint16(tiff, false) === 0x4949;
      const ifdOffset = view.getUint32(tiff + 4, little);
      const ifd = tiff + ifdOffset;
      if (ifd + 2 > view.byteLength) return 1;
      const count = view.getUint16(ifd, little);
      for (let i = 0; i < count; i++) {
        const entry = ifd + 2 + i * 12;
        if (entry + 12 > view.byteLength) break;
        const tag = view.getUint16(entry, little);
        if (tag === 0x0112) {
          const val = view.getUint16(entry + 8, little);
          return val >= 1 && val <= 8 ? val : 1;
        }
      }
      return 1;
    }
    if ((marker & 0xff00) !== 0xff00) break;
    if (marker === 0xffda) break; // SOS reached
    offset += view.getUint16(offset, false);
  }
  return 1;
}

/** Real discrete 2D Laplacian variance blur estimator (OpenCV cv2.Laplacian.var() equivalent). */
export function computeLaplacianVariance(
  rgba: Uint8ClampedArray | number[],
  width: number,
  height: number
): number {
  if (width < 3 || height < 3) return 0;
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const idx = i * 4;
    gray[i] = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const c = y * width + x;
      const lap = gray[c - width] + gray[c + width] + gray[c - 1] + gray[c + 1] - 4 * gray[c];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return Math.round(Math.max(0, sumSq / count - mean * mean) * 10) / 10;
}

export function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  return norm === 0 ? vec.map(() => 0) : vec.map((v) => v / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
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

export function meanEmbedding(vectors: number[][]): number[] {
  if (vectors.length === 0) return [];
  const dim = vectors[0].length;
  const acc = new Array<number>(dim).fill(0);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) acc[i] += v[i] ?? 0;
  }
  return l2Normalize(acc);
}

/**
 * Cosine-similarity clustering matching the Python and Dart engines exactly.
 * A person seen only once still receives their own folder.
 */
export function clusterByCosine(
  faces: EngineFaceObservation[],
  similarityThreshold = 0.45,
  minDetScore = 0.60,
  minBlurScore = 75.0,
  minFaceSizePx = 56.0
): { clusters: EnginePersonCluster[]; review: EngineFaceObservation[] } {
  const good: EngineFaceObservation[] = [];
  const review: EngineFaceObservation[] = [];

  for (const f of faces) {
    if (f.det_score < minDetScore || f.blur_score < minBlurScore || f.face_size_px < minFaceSizePx) {
      review.push(f);
    } else {
      good.push(f);
    }
  }

  good.sort((a, b) => b.det_score - a.det_score || b.blur_score - a.blur_score);

  const buckets: EngineFaceObservation[][] = [];
  const centroids: number[][] = [];

  for (const face of good) {
    const vec = l2Normalize(face.embedding);
    let bestIdx = -1;
    let bestSim = -1;
    for (let i = 0; i < centroids.length; i++) {
      const sim = cosineSimilarity(vec, centroids[i]);
      if (sim > bestSim) {
        bestSim = sim;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestSim >= similarityThreshold) {
      buckets[bestIdx].push(face);
      centroids[bestIdx] = meanEmbedding(buckets[bestIdx].map((x) => x.embedding));
    } else {
      buckets.push([face]);
      centroids.push(vec);
    }
  }

  const paired = buckets
    .map((bucket, idx) => ({ bucket, centroid: centroids[idx] }))
    .sort((a, b) => b.bucket.length - a.bucket.length);

  const clusters: EnginePersonCluster[] = paired.map((pair, i) => ({
    cluster_id: `person-${i + 1}`,
    name: `Person ${i + 1}`,
    is_named: false,
    face_ids: pair.bucket.map((f) => f.face_id),
    centroid: pair.centroid,
  }));

  // Blurry or small faces may still join an existing person on a close match.
  const unsure = review.filter((f) => {
    if (f.det_score < 0.5) return true;
    const vec = l2Normalize(f.embedding);
    let best: EnginePersonCluster | null = null;
    let bestSim = similarityThreshold - 0.05;
    for (const c of clusters) {
      const sim = cosineSimilarity(vec, c.centroid);
      if (sim >= bestSim) {
        best = c;
        bestSim = sim;
      }
    }
    best?.face_ids.push(f.face_id);
    return !best;
  });

  return { clusters, review: unsure };
}

export function renameEngineCluster(
  result: EngineImportResult,
  clusterId: string,
  newName: string
): EngineImportResult {
  const clean = sanitizeFolderName(newName);
  const old = result.clusters.find((c) => c.cluster_id === clusterId);
  if (!old) return result;
  const oldFolder = sanitizeFolderName(old.name);
  const clusters = result.clusters.map((c) =>
    c.cluster_id === clusterId ? { ...c, name: clean, is_named: true } : c
  );
  const copy_actions = result.copy_actions.map((a) =>
    a.destination_folder === oldFolder
      ? {
          ...a,
          destination_folder: clean,
          destination_path: a.destination_path.replace(oldFolder, clean),
        }
      : a
  );
  return { ...result, clusters, copy_actions };
}

export function mergeEngineClusters(
  result: EngineImportResult,
  targetId: string,
  sourceId: string
): EngineImportResult {
  if (targetId === sourceId) return result;
  const target = result.clusters.find((c) => c.cluster_id === targetId);
  const source = result.clusters.find((c) => c.cluster_id === sourceId);
  if (!target || !source) return result;

  const faceIds = Array.from(new Set([...target.face_ids, ...source.face_ids]));
  const centroid = meanEmbedding([target.centroid, source.centroid]);
  const targetFolder = sanitizeFolderName(target.name);
  const sourceFolder = sanitizeFolderName(source.name);

  const clusters = result.clusters
    .filter((c) => c.cluster_id !== sourceId)
    .map((c) => (c.cluster_id === targetId ? { ...c, face_ids: faceIds, centroid } : c));

  const seenInTarget = new Set<string>();
  const copy_actions: EngineCopyAction[] = [];
  for (const a of result.copy_actions) {
    if (a.destination_folder === targetFolder || a.destination_folder === sourceFolder) {
      if (seenInTarget.has(a.source_path)) continue;
      seenInTarget.add(a.source_path);
      const filePart = a.destination_path.split(/[/\\]/).pop() ?? 'copy';
      copy_actions.push({
        ...a,
        destination_folder: targetFolder,
        destination_path: `${result.output_dir}/${targetFolder}/${filePart}`,
      });
    } else {
      copy_actions.push(a);
    }
  }
  return { ...result, clusters, copy_actions };
}

export function splitFaceToNewCluster(
  result: EngineImportResult,
  clusterId: string,
  faceId: string
): EngineImportResult {
  const cluster = result.clusters.find((c) => c.cluster_id === clusterId);
  if (!cluster || !cluster.face_ids.includes(faceId)) return result;

  const remaining = cluster.face_ids.filter((id) => id !== faceId);
  const nextNumber = result.clusters.length + 1;
  const newName = `Person ${nextNumber}`;

  const updatedClusters =
    remaining.length > 0
      ? result.clusters.map((c) => (c.cluster_id === clusterId ? { ...c, face_ids: remaining } : c))
      : result.clusters.filter((c) => c.cluster_id !== clusterId);

  const newCluster: EnginePersonCluster = {
    cluster_id: `person-split-${Date.now().toString(36)}`,
    name: newName,
    is_named: false,
    face_ids: [faceId],
    centroid: cluster.centroid,
  };
  return { ...result, clusters: [...updatedClusters, newCluster] };
}
