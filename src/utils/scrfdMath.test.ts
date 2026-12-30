import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import {
  ARCFACE_TEMPLATE_112,
  buildScanFileReport,
  classifyUploadedFiles,
  compareDetectorOutputTensors,
  compareProviderOutputs,
  computeAllRankedShots,
  computeBestShots,
  computePersonTimelineByDate,
  computeTogetherAlbums,
  computeVideoTimelines,
  computeVectorL2Norm,
  decodeScrfdStrides,
  estimateSimilarityTransform,
  estimateVideoExtraction,
  estimateVideoFrameCount,
  findBlurryPhotosInResult,
  findBlurryPhotosWithWholeScores,
  formatDuration,
  generateCrowdTiles,
  groupUnreadableFiles,
  hydrateClusterPhotoPaths,
  invertAffine2x3,
  isPlausibleHumanFaceDetection,
  isPlausibleHumanFaceEmbedding,
  isValidFaceCacheEntry,
  matchSelfieEmbedding,
  mergeTiledDetections,
  nmsDetections,
  remapDetectionToImage,
  scoreFaceShotFactors,
  measureFaceAppearance,
  shouldAutoCrowdTile,
  type ScrfdDetection,
} from './scrfdMath';
import { findSuspiciousMatches, moveAllFlaggedFaces } from './suspiciousMatches';
import {
  clusterByAverageLink,
  mergeEngineClusters,
  renameEngineCluster,
  splitFaceToNewCluster,
} from '../engine/facenestEngine';
import {
  getUnpreviewableReason,
  isHeicFileOrName,
  isRawOrTiffName,
  normalizeBbox,
} from './previewUtils';
import type { EngineImportResult } from '../types/facenest';

test('estimateSimilarityTransform recovers exact translation and scale', () => {
  const s = 2.0;
  const tx = 15;
  const ty = -8;
  const src: Array<[number, number]> = ARCFACE_TEMPLATE_112.map(([x, y]) => [
    (x - tx) / s,
    (y - ty) / s,
  ]);
  const m = estimateSimilarityTransform(src, ARCFACE_TEMPLATE_112);
  for (let i = 0; i < src.length; i++) {
    const px = m.a * src[i][0] + m.b * src[i][1] + m.tx;
    const py = m.c * src[i][0] + m.d * src[i][1] + m.ty;
    assert.ok(Math.abs(px - ARCFACE_TEMPLATE_112[i][0]) < 1e-4);
    assert.ok(Math.abs(py - ARCFACE_TEMPLATE_112[i][1]) < 1e-4);
  }
  const inv = invertAffine2x3(m);
  const rx = inv.a * ARCFACE_TEMPLATE_112[0][0] + inv.b * ARCFACE_TEMPLATE_112[0][1] + inv.tx;
  assert.ok(Math.abs(rx - src[0][0]) < 1e-4);
});

test('decodeScrfdStrides decodes anchor and suppresses duplicate overlapping boxes', () => {
  const scores = new Float32Array(800);
  const bboxes = new Float32Array(800 * 4);
  const kps = new Float32Array(800 * 10);
  // Put two overlapping detections at stride 32 cell (2, 3) => center (64, 96)
  const cell = 3 * 20 + 2;
  const a0 = cell * 2;
  const a1 = a0 + 1;
  scores[a0] = 0.92;
  bboxes[a0 * 4] = 1;
  bboxes[a0 * 4 + 1] = 1;
  bboxes[a0 * 4 + 2] = 1;
  bboxes[a0 * 4 + 3] = 1;
  kps[a0 * 10] = -0.3;
  kps[a0 * 10 + 1] = -0.2;

  scores[a1] = 0.7;
  bboxes[a1 * 4] = 1;
  bboxes[a1 * 4 + 1] = 1;
  bboxes[a1 * 4 + 2] = 1;
  bboxes[a1 * 4 + 3] = 1;

  const dets = decodeScrfdStrides(
    [{ stride: 32, scores, bboxes, kps }],
    640,
    1.0,
    0.45,
    0.4,
    0,
    0,
    2
  );
  assert.equal(dets.length, 1);
  assert.ok(Math.abs(dets[0].bbox[0] - 32) < 1e-3);
  assert.ok(Math.abs(dets[0].bbox[2] - 96) < 1e-3);
  assert.ok(Math.abs(dets[0].landmarks5[0][0] - (64 - 0.3 * 32)) < 1e-3);
});

test('classifyUploadedFiles reports counts and byte sizes for images, videos, PDFs, unsupported', () => {
  const mk = (name: string, type: string, size: number) =>
    new File([new Uint8Array(size)], name, { type });
  const stats = classifyUploadedFiles([
    mk('a.jpg', 'image/jpeg', 100),
    mk('b.png', 'image/png', 200),
    mk('clip.mp4', 'video/mp4', 500),
    mk('doc.pdf', 'application/pdf', 300),
    mk('notes.txt', 'text/plain', 50),
  ]);
  assert.equal(stats.images.count, 2);
  assert.equal(stats.images.bytes, 300);
  assert.equal(stats.videos.count, 1);
  assert.equal(stats.videos.bytes, 500);
  assert.equal(stats.pdfs.count, 1);
  assert.equal(stats.pdfs.bytes, 300);
  assert.equal(stats.unsupported.count, 1);
  assert.equal(stats.unsupported.bytes, 50);
  assert.equal(stats.totalCount, 5);
  assert.equal(stats.totalBytes, 1150);
});

test('estimateVideoFrameCount handles 10-minute video in both modes', () => {
  assert.equal(estimateVideoFrameCount(600, 'fps', 0.5), 301);
  assert.equal(estimateVideoFrameCount(600, 'fps', 1), 601);
  assert.equal(estimateVideoFrameCount(600, 'every', 1, 24), 14400);
  assert.equal(formatDuration(600), '10m 00s');
});

test('estimateVideoExtraction estimates frames, storage, time, ZIP parts, and suggests 1fps on 90-min video', () => {
  const ninetyMin = 90 * 60;
  const every = estimateVideoExtraction({
    durationSeconds: ninetyMin,
    width: 1920,
    height: 1080,
    mode: 'every',
    fps: 1,
    sourceFps: 30,
    maxEdge: 640,
    decoder: 'ffmpeg-wasm',
    zipBatchSize: 400,
  });
  assert.equal(every.estimatedFrames, 162000);
  assert.equal(every.shouldSuggest1Fps, true);
  assert.ok(every.estimatedStorageBytes > 1024 * 1024 * 1024);
  assert.ok(every.zipPartsCount > 400);

  const oneFps = estimateVideoExtraction({
    durationSeconds: ninetyMin,
    width: 1920,
    height: 1080,
    mode: 'fps',
    fps: 1,
    sourceFps: 30,
    maxEdge: 640,
    decoder: 'ffmpeg-wasm',
    zipBatchSize: 400,
  });
  assert.equal(oneFps.estimatedFrames, 5401);
  assert.equal(oneFps.shouldSuggest1Fps, false);
  assert.ok(oneFps.estimatedStorageBytes < every.estimatedStorageBytes / 20);
});

test('extras analytics compute best shots, together albums, blur, and timelines', () => {
  const result: EngineImportResult = {
    run_id: 'r1',
    input_dir: 'test',
    output_dir: 'out',
    similarity_threshold: 0.45,
    total_images_scanned: 4,
    clusters: [
      { cluster_id: 'p1', name: 'Alice', is_named: true, face_ids: ['f1', 'f2'], centroid: [1, 0] },
      { cluster_id: 'p2', name: 'Bob', is_named: true, face_ids: ['f3'], centroid: [0, 1] },
    ],
    all_faces: [
      { face_id: 'f1', photo_path: 'frame_00001.jpg', det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: [1, 0] },
      { face_id: 'f2', photo_path: 'frame_00002.jpg', det_score: 0.85, blur_score: 30, face_size_px: 90, embedding: [1, 0] },
      { face_id: 'f3', photo_path: 'frame_00001.jpg', det_score: 0.91, blur_score: 140, face_size_px: 100, embedding: [0, 1] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  const best = computeBestShots(result);
  assert.equal(best.length, 2);
  assert.equal(best[0].photo_path, 'frame_00001.jpg');

  const together = computeTogetherAlbums(result);
  assert.equal(together.length, 1);
  assert.equal(together[0].title, 'Alice & Bob');
  assert.equal(together[0].photo_count, 1);

  const blurry = findBlurryPhotosInResult(result, 75);
  assert.equal(blurry.length, 1);
  assert.equal(blurry[0].photo_path, 'frame_00002.jpg');

  const timelines = computeVideoTimelines(result, 1);
  assert.equal(timelines.length, 2);
  assert.equal(timelines[0].total_frames_present, 2);
});

test('crowd tiled detection remaps and deduplicates 100, 500, and 1200 synthetic faces', () => {
  const cases = [
    { actual: 100, cols: 10, rows: 10, imgW: 2000, imgH: 1600, faceW: 40, faceH: 48 },
    { actual: 500, cols: 25, rows: 20, imgW: 4000, imgH: 3000, faceW: 36, faceH: 44 },
    { actual: 1200, cols: 40, rows: 30, imgW: 6000, imgH: 4000, faceW: 32, faceH: 40 },
  ];

  for (const c of cases) {
    const tiles = generateCrowdTiles(c.imgW, c.imgH, { maxGrid: 4, overlapRatio: 0.22, includeFullFrame: true });
    assert.ok(tiles.length >= 5, `expected tiled grid for ${c.actual} faces`);

    // Build ground-truth grid of non-overlapping synthetic face boxes
    const truth: ScrfdDetection[] = [];
    const cellW = c.imgW / c.cols;
    const cellH = c.imgH / c.rows;
    for (let r = 0; r < c.rows; r++) {
      for (let col = 0; col < c.cols; col++) {
        const cx = (col + 0.5) * cellW;
        const cy = (r + 0.5) * cellH;
        truth.push({
          bbox: [cx - c.faceW / 2, cy - c.faceH / 2, cx + c.faceW / 2, cy + c.faceH / 2],
          score: 0.85 + ((r * c.cols + col) % 10) * 0.01,
          landmarks5: [[cx - 6, cy - 6], [cx + 6, cy - 6], [cx, cy], [cx - 5, cy + 8], [cx + 5, cy + 8]],
        });
      }
    }
    assert.equal(truth.length, c.actual);

    // Simulate each overlapping tile detecting every face fully inside it (creating seam duplicates!)
    const rawFromTiles: ScrfdDetection[] = [];
    for (const tile of tiles) {
      for (let i = 0; i < truth.length; i++) {
        const f = truth[i];
        const inside =
          f.bbox[0] >= tile.x &&
          f.bbox[1] >= tile.y &&
          f.bbox[2] <= tile.x + tile.width &&
          f.bbox[3] <= tile.y + tile.height;
        if (!inside) continue;
        // Full-frame skips faces smaller than 36px to simulate small back-row misses without tiling
        if (tile.scale === 'full' && f.bbox[2] - f.bbox[0] < 38) continue;
        const jitter = tile.scale === 'tile' ? 0.5 : 0;
        const local: ScrfdDetection = {
          bbox: [
            f.bbox[0] - tile.x + jitter,
            f.bbox[1] - tile.y + jitter,
            f.bbox[2] - tile.x + jitter,
            f.bbox[3] - tile.y + jitter,
          ],
          score: tile.scale === 'tile' ? f.score : f.score - 0.05,
          landmarks5: f.landmarks5.map(([lx, ly]) => [lx - tile.x + jitter, ly - tile.y + jitter]),
        };
        rawFromTiles.push(remapDetectionToImage(local, tile.x, tile.y, c.imgW, c.imgH));
      }
    }

    const merged = mergeTiledDetections(rawFromTiles, 0.4, 2000);
    console.log(
      `[crowd-tiling] actual=${c.actual} tiles=${tiles.length} raw_dets=${rawFromTiles.length} merged_found=${merged.length}`
    );
    assert.equal(merged.length, c.actual, `expected exact deduplicated count ${c.actual}, got ${merged.length}`);
  }
});

test('royaltyFreeTracks provides 40 CC0 tracks backed by real MP3 files on disk', async () => {
  const { ROYALTY_FREE_TRACKS, filterRoyaltyFreeTracks } = await import('../data/royaltyFreeTracks');
  assert.equal(ROYALTY_FREE_TRACKS.length, 40);
  const ids = new Set<string>();
  for (const t of ROYALTY_FREE_TRACKS) {
    assert.ok(!ids.has(t.id), `duplicate track id ${t.id}`);
    ids.add(t.id);
    assert.ok(t.licenseName.includes('CC0'), `missing CC0 license on ${t.id}`);
    assert.ok(t.licenseUrl.startsWith('https://'), `missing license URL on ${t.id}`);
    assert.ok(t.assetPath.startsWith('audio/') && t.assetPath.endsWith('.mp3'));
    assert.ok(t.durationSeconds > 0);
    const diskPath = join(process.cwd(), 'public', t.assetPath);
    assert.ok(existsSync(diskPath), `missing audio file on disk: ${diskPath}`);
    assert.ok(statSync(diskPath).size > 10_000, `audio file too small: ${diskPath}`);
  }
  assert.equal(filterRoyaltyFreeTracks('', 'All').length, 40);
  assert.ok(filterRoyaltyFreeTracks('piano', 'All').some((t) => t.id === 'candlelight_piano'));
  assert.ok(filterRoyaltyFreeTracks('harp', 'All').some((t) => t.id === 'still_water_harp'));
  assert.ok(filterRoyaltyFreeTracks('', 'Calm').every((t) => t.category === 'Calm'));
  assert.equal(filterRoyaltyFreeTracks('nonexistent-xyz-query', 'All').length, 0);
});

test('isPlausibleHumanFaceDetection accepts valid human faces and rejects animals/idols/bad geometry', () => {
  const validFace: ScrfdDetection = {
    bbox: [100, 100, 200, 225],
    score: 0.92,
    landmarks5: [
      [130, 145], // left eye
      [170, 145], // right eye
      [150, 175], // nose
      [134, 200], // left mouth
      [166, 200], // right mouth
    ],
  };
  assert.equal(isPlausibleHumanFaceDetection(validFace, 0.5), true);

  // Too low score
  assert.equal(isPlausibleHumanFaceDetection({ ...validFace, score: 0.35 }, 0.5), false);

  // Extreme aspect ratio (wide snout/statue box)
  assert.equal(
    isPlausibleHumanFaceDetection({ ...validFace, bbox: [100, 100, 320, 160] }, 0.5),
    false
  );

  // Upside-down / wildly tilted eyes (>55 deg)
  assert.equal(
    isPlausibleHumanFaceDetection(
      {
        ...validFace,
        landmarks5: [
          [150, 120],
          [150, 180],
          [165, 150],
          [130, 130],
          [130, 170],
        ],
      },
      0.5
    ),
    false
  );

  // Animal-like elongated nose / snout outside mouth bounds
  assert.equal(
    isPlausibleHumanFaceDetection(
      {
        ...validFace,
        landmarks5: [
          [130, 135],
          [170, 135],
          [150, 198],
          [138, 200],
          [162, 200],
        ],
      },
      0.5
    ),
    false
  );

  // Tiny face box (<18px) rejected by default, accepted in crowd mode (minFacePx=12)
  const smallCrowdFace: ScrfdDetection = {
    bbox: [10, 10, 24, 26],
    score: 0.34,
    landmarks5: [
      [14, 15],
      [20, 15],
      [17, 19],
      [14.5, 22],
      [19.5, 22],
    ],
  };
  assert.equal(isPlausibleHumanFaceDetection(smallCrowdFace, 0.5), false);
  assert.equal(isPlausibleHumanFaceDetection(smallCrowdFace, 0.32, 12), true);
  assert.equal(isPlausibleHumanFaceDetection(smallCrowdFace, 0.32, 18), false);

  // High-confidence upright side-profile face (foreshortened eye/mouth span, clean proportions)
  const uprightSideProfile: ScrfdDetection = {
    bbox: [50, 40, 140, 190], // 90x150, aspect 0.60
    score: 0.72,
    landmarks5: [
      [110, 96],
      [119, 98], // eyeDist=9.2px (0.10*w)
      [126, 122], // nose cleanly mid-way
      [108, 146],
      [114, 147], // mouthWidth=6.1px (0.068*w)
    ],
  };
  assert.equal(isPlausibleHumanFaceDetection(uprightSideProfile, 0.35), true);
  // Same narrow foreshortened landmarks with low score must still be rejected
  assert.equal(isPlausibleHumanFaceDetection({ ...uprightSideProfile, score: 0.42 }, 0.35), false);
});

test('matchSelfieEmbedding matches all_faces and falls back to cluster centroids when all_faces is empty', () => {
  const withFaces: EngineImportResult = {
    run_id: 'r1',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.45,
    total_images_scanned: 2,
    clusters: [
      { cluster_id: 'c1', name: 'Aarav', is_named: true, face_ids: ['f1'], photo_paths: ['a.jpg'], centroid: [1, 0, 0] },
      { cluster_id: 'c2', name: 'Meera', is_named: true, face_ids: ['f2'], photo_paths: ['b.jpg'], centroid: [0, 1, 0] },
    ],
    all_faces: [
      { face_id: 'f1', photo_path: 'a.jpg', det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [1, 0, 0] },
      { face_id: 'f2', photo_path: 'b.jpg', det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [0, 1, 0] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  const direct = matchSelfieEmbedding([0.99, 0.05, 0], withFaces, 0.5);
  assert.equal(direct.usedFallback, false);
  assert.equal(direct.matches.length, 1);
  assert.equal(direct.matches[0].person_name, 'Aarav');
  assert.equal(direct.matchedClusters.length, 1);

  const centroidOnly: EngineImportResult = { ...withFaces, all_faces: [] };
  const fb = matchSelfieEmbedding([0.04, 0.99, 0], centroidOnly, 0.5);
  assert.equal(fb.usedFallback, true);
  assert.equal(fb.matches.length, 1);
  assert.equal(fb.matches[0].person_name, 'Meera');
  assert.equal(fb.matchedClusters[0].cluster_id, 'c2');
});

test('rename, merge, split and clusterByAverageLink behave accurately and keep order independence', () => {
  const mkRes = (): EngineImportResult => ({
    run_id: 'r2',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.45,
    total_images_scanned: 3,
    clusters: [
      { cluster_id: 'p1', name: 'Person 1', is_named: false, face_ids: ['f1', 'f2'], centroid: [1, 0] },
      { cluster_id: 'p2', name: 'Person 2', is_named: false, face_ids: ['f3'], centroid: [0.95, 0.31] },
    ],
    all_faces: [
      { face_id: 'f1', photo_path: 'p1.jpg', det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [1, 0] },
      { face_id: 'f2', photo_path: 'p2.jpg', det_score: 0.9, blur_score: 110, face_size_px: 95, embedding: [0.99, 0.14] },
      { face_id: 'f3', photo_path: 'p3.jpg', det_score: 0.9, blur_score: 130, face_size_px: 100, embedding: [0.95, 0.31] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  });

  const renamed = renameEngineCluster(mkRes(), 'p1', 'Riya');
  assert.equal(renamed.clusters.find((c) => c.cluster_id === 'p1')?.name, 'Riya');
  assert.equal(renamed.clusters.find((c) => c.cluster_id === 'p1')?.is_named, true);

  const merged = mergeEngineClusters(renamed, 'p1', 'p2');
  assert.equal(merged.clusters.length, 1);
  assert.equal(merged.clusters[0].face_ids.length, 3);

  const split = splitFaceToNewCluster(merged, 'p1', 'f3');
  assert.equal(split.clusters.length, 2);
  assert.equal(split.clusters.find((c) => c.face_ids.includes('f3'))?.face_ids.length, 1);

  // Average-link clustering fast path check across 60 embeddings (3 separated groups of 20)
  const items = Array.from({ length: 60 }, (_, i) => {
    const group = Math.floor(i / 20);
    const base = group === 0 ? [1, 0, 0] : group === 1 ? [0, 1, 0] : [0, 0, 1];
    const jitter = ((i % 20) - 10) * 0.005;
    const raw = [base[0] + jitter, base[1] - jitter * 0.5, base[2] + jitter * 0.3];
    const norm = Math.hypot(raw[0], raw[1], raw[2]) || 1;
    return {
      face_id: `f_${i}`,
      photo_path: `img_${i}.jpg`,
      det_score: 0.9,
      blur_score: 120,
      face_size_px: 96,
      embedding: [raw[0] / norm, raw[1] / norm, raw[2] / norm],
    };
  });
  const clustersFwd = clusterByAverageLink(items, 0.55);
  const clustersRev = clusterByAverageLink([...items].reverse(), 0.55);
  assert.equal(clustersFwd.clusters.length, 3);
  assert.equal(clustersRev.clusters.length, 3);
  assert.equal(clustersFwd.review.length, 0);
  assert.equal(clustersRev.review.length, 0);
});

test('compareProviderOutputs verifies GPU parity against CPU and catches NaN/mismatch', () => {
  const cpu = new Float32Array([0.5, -0.4, 0.3, 0.7]);
  const gpuExact = new Float32Array([0.5, -0.4, 0.3, 0.7]);
  const gpuDriftOk = new Float32Array([0.505, -0.398, 0.304, 0.695]);
  const gpuNaN = new Float32Array([0.5, Number.NaN, 0.3, 0.7]);
  const gpuWrong = new Float32Array([-0.5, 0.4, -0.3, -0.7]);
  const gpuShort = new Float32Array([0.5, -0.4]);

  assert.equal(compareProviderOutputs(gpuExact, cpu).ok, true);
  assert.equal(compareProviderOutputs(gpuDriftOk, cpu).ok, true);
  assert.equal(compareProviderOutputs(gpuNaN, cpu).ok, false);
  assert.equal(compareProviderOutputs(gpuWrong, cpu).ok, false);
  assert.equal(compareProviderOutputs(gpuShort, cpu).ok, false);
});

test('compareDetectorOutputTensors tolerates tiny background score rounding drift but catches real mismatches', () => {
  // Low-activation background score vector (mimics det_500m output "443" on a face-free probe: mean ~0.005)
  const cpuBg = [0.004, 0.006, 0.002, 0.009, 0.003, 0.005, 0.001, 0.007];
  const gpuBgTinyDrift = [0.006, 0.002, 0.005, 0.004, 0.006, 0.001, 0.004, 0.003];
  const bgCheck = compareDetectorOutputTensors(gpuBgTinyDrift, cpuBg, 'score');
  assert.equal(bgCheck.ok, true, 'Tiny rounding drift on near-zero background scores should pass');

  // Corrupt background score (large shift / bogus detection) must still FAIL
  const gpuBgBroken = [0.004, 0.006, 0.045, 0.009, 0.003, 0.005, 0.001, 0.007];
  assert.equal(compareDetectorOutputTensors(gpuBgBroken, cpuBg, 'score').ok, false);
  const gpuBgFakeFace = [0.004, 0.006, 0.25, 0.009, 0.003, 0.005, 0.001, 0.007];
  assert.equal(compareDetectorOutputTensors(gpuBgFakeFace, cpuBg, 'score').ok, false);

  // Active score vector (real face present, cpuMax >= 0.15) keeps strict cosine >= 0.99
  const cpuActive = [0.005, 0.85, 0.01, 0.65];
  const gpuActiveOk = [0.006, 0.84, 0.012, 0.66];
  const gpuActiveShifted = [0.85, 0.005, 0.01, 0.65];
  assert.equal(compareDetectorOutputTensors(gpuActiveOk, cpuActive, 'score').ok, true);
  assert.equal(compareDetectorOutputTensors(gpuActiveShifted, cpuActive, 'score').ok, false);

  // Bbox/kps tensors keep strict cosine >= 0.99 and maxAbsDiff <= 0.08
  const cpuBox = [1.2, 2.5, 0.8, 1.9];
  const gpuBoxShifted = [2.5, 1.2, 1.9, 0.8];
  assert.equal(compareDetectorOutputTensors(gpuBoxShifted, cpuBox, 'box').ok, false);
  assert.equal(compareDetectorOutputTensors([NaN, 2.5, 0.8, 1.9], cpuBox, 'box').ok, false);
});

test('isValidFaceCacheEntry rejects failed/corrupt/zero-norm scans and accepts valid embeddings', () => {
  assert.equal(isValidFaceCacheEntry([]), true);
  assert.equal(isValidFaceCacheEntry([{ det_score: 0.91, embedding: [0.6, 0.8] }]), true);
  assert.equal(isValidFaceCacheEntry([{ det_score: 0.91, embedding: [0, 0, 0] }]), false);
  assert.equal(isValidFaceCacheEntry([{ det_score: 0.91, embedding: [0.5, Number.NaN] }]), false);
  assert.equal(isValidFaceCacheEntry([{ det_score: 0.91, embedding: [] }]), false);
  assert.equal(isValidFaceCacheEntry([{ det_score: -0.2, embedding: [1, 0] }]), false);
});

test('bundled ONNX models (det_500m.onnx and w600k_mbf.onnx) exist as real binaries on disk', () => {
  const models = [
    { rel: ['public', 'models', 'det_500m.onnx'], minBytes: 1_000_000 },
    { rel: ['public', 'models', 'w600k_mbf.onnx'], minBytes: 10_000_000 },
  ];
  for (const m of models) {
    const abs = join(process.cwd(), ...m.rel);
    const label = m.rel.join('/');
    assert.equal(existsSync(abs), true, `Missing bundled model: ${label}`);
    const stat = statSync(abs);
    assert.ok(stat.size >= m.minBytes, `Model too small (${stat.size} bytes): ${label}`);
    const head = readFileSync(abs).subarray(0, 64).toString('utf8').trimStart().toLowerCase();
    assert.equal(head.startsWith('<!doctype') || head.startsWith('<html'), false, `Model is HTML fallback: ${label}`);
  }
});

test('clusterByAverageLink never puts two faces from the same photo into one person cluster', () => {
  const faces = [
    {
      face_id: 'f1',
      photo_path: 'group_01.jpg',
      det_score: 0.95,
      blur_score: 140,
      face_size_px: 120,
      embedding: [1, 0, 0],
    },
    {
      face_id: 'f2',
      photo_path: 'group_01.jpg',
      det_score: 0.94,
      blur_score: 135,
      face_size_px: 118,
      embedding: [0.999, 0.02, 0], // nearly identical embedding, same photo
    },
    {
      face_id: 'f3',
      photo_path: 'group_01.jpg',
      det_score: 0.85,
      blur_score: 30, // blurry review face from the same photo
      face_size_px: 100,
      embedding: [0.998, 0.01, 0],
    },
  ];
  const { clusters, review } = clusterByAverageLink(faces, 0.35, 0.6, 75, 56, {
    mustLink: [['group_01.jpg::f1', 'group_01.jpg::f2']],
    cannotLink: [],
  });
  assert.equal(clusters.length, 2, 'Two good faces in the same photo must stay separate');
  for (const c of clusters) {
    assert.equal(c.face_ids.length, 1, `Cluster ${c.cluster_id} contains multiple faces from the same photo`);
  }
  assert.equal(review.length, 1, 'Blurry face from the same photo must stay in review rather than doubling');
});

test('groupUnreadableFiles collapses many identical errors into one summary entry sorted by count', () => {
  const many = [
    ...Array.from({ length: 200 }, (_, i) => ({
      path: `IMG_${i}.heic`,
      reason: 'Image format could not be decoded by this browser.',
    })),
    { path: 'bad_a.jpg', reason: 'File is empty.' },
    { path: 'bad_b.jpg', reason: '  file is empty.  ' },
  ];
  const grouped = groupUnreadableFiles(many);
  assert.equal(grouped.length, 2);
  assert.equal(grouped[0].count, 200);
  assert.equal(grouped[1].count, 2);
  assert.equal(grouped[0].paths.length, 200);
  assert.deepEqual(grouped[1].paths, ['bad_a.jpg', 'bad_b.jpg']);
});

test('moveAllFlaggedFaces moves valid matches atomically, blocks same-photo collisions, and supports single Undo', () => {
  const original: EngineImportResult = {
    run_id: 'r_move_all',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.45,
    total_images_scanned: 4,
    clusters: [
      { cluster_id: 'p1', name: 'Aarav', is_named: true, face_ids: ['f1', 'f2', 'f3'], centroid: [1, 0, 0] },
      { cluster_id: 'p2', name: 'Meera', is_named: true, face_ids: ['f4', 'f5'], centroid: [0, 1, 0] },
    ],
    all_faces: [
      { face_id: 'f1', photo_path: 'img1.jpg', det_score: 0.95, blur_score: 140, face_size_px: 120, embedding: [1, 0, 0] },
      { face_id: 'f2', photo_path: 'img2.jpg', det_score: 0.94, blur_score: 135, face_size_px: 115, embedding: [0.99, 0.14, 0] },
      // Misplaced Meera face on img3.jpg (safe to move to Meera)
      { face_id: 'f3', photo_path: 'img3.jpg', det_score: 0.92, blur_score: 120, face_size_px: 110, embedding: [0.05, 0.99, 0] },
      { face_id: 'f4', photo_path: 'img4.jpg', det_score: 0.93, blur_score: 125, face_size_px: 112, embedding: [0, 1, 0] },
      // Same photo as f1, mistakenly in Meera and closer to Aarav -> MUST be skipped to preserve same-photo rule
      { face_id: 'f5', photo_path: 'img1.jpg', det_score: 0.9, blur_score: 118, face_size_px: 108, embedding: [0.98, 0.19, 0] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  const snapshot = structuredClone(original);
  const flags = findSuspiciousMatches(original, 0.45);
  assert.ok(flags.some((f) => f.faceId === 'f3' && f.closestOtherClusterId === 'p2'));
  assert.ok(flags.some((f) => f.faceId === 'f5' && f.closestOtherClusterId === 'p1'));

  const batch = moveAllFlaggedFaces(original, flags);
  assert.equal(batch.movedCount, 1);
  assert.equal(batch.skippedSamePhotoCount, 1);

  const hydrated = hydrateClusterPhotoPaths(batch.result.clusters, batch.result.all_faces ?? []);
  const p1 = hydrated.find((c) => c.cluster_id === 'p1')!;
  const p2 = hydrated.find((c) => c.cluster_id === 'p2')!;
  assert.deepEqual(p1.face_ids.sort(), ['f1', 'f2']);
  assert.deepEqual(p2.face_ids.sort(), ['f3', 'f4', 'f5']);
  assert.equal(p1.photo_count, 2);
  assert.equal(p2.photo_count, 3);

  // Single Undo restores original unmodified snapshot identically
  assert.deepEqual(snapshot.clusters, original.clusters);
});

test('Extras analytics work consistently after both photo sorting and video frame sorting', () => {
  const buildRun = (prefix: string): EngineImportResult => {
    const raw: EngineImportResult = {
      run_id: `r_${prefix}`,
      input_dir: prefix,
      output_dir: 'out',
      similarity_threshold: 0.45,
      total_images_scanned: 3,
      clusters: [
        { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['f1', 'f2'], centroid: [1, 0] },
        { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['f3', 'f4'], centroid: [0, 1] },
      ],
      all_faces: [
        { face_id: 'f1', photo_path: `${prefix}_00001.jpg`, det_score: 0.96, blur_score: 180, face_size_px: 120, embedding: [1, 0] },
        { face_id: 'f2', photo_path: `${prefix}_00002.jpg`, det_score: 0.86, blur_score: 35, face_size_px: 95, embedding: [0.99, 0.14] },
        { face_id: 'f3', photo_path: `${prefix}_00001.jpg`, det_score: 0.93, blur_score: 150, face_size_px: 110, embedding: [0, 1] },
        { face_id: 'f4', photo_path: `${prefix}_00003.jpg`, det_score: 0.91, blur_score: 130, face_size_px: 105, embedding: [0.1, 0.99] },
      ],
      review_faces: [],
      no_face_paths: [],
      unreadable_files: [],
      copy_actions: [],
    };
    return { ...raw, clusters: hydrateClusterPhotoPaths(raw.clusters, raw.all_faces ?? []) };
  };

  for (const kind of ['photo', 'frame'] as const) {
    const run = buildRun(kind);
    // Selfie search
    const selfie = matchSelfieEmbedding([1, 0], run, 0.45);
    assert.equal(selfie.matchedClusters.length, 1);
    assert.equal(selfie.matches.length, 2);
    // Best shots, together albums, blur
    assert.ok(computeBestShots(run).length >= 2);
    assert.equal(computeTogetherAlbums(run).length, 1);
    assert.equal(findBlurryPhotosInResult(run, 75).length, 1);
    // Rename & merge preserve photo_count / photo_paths
    const renamed = renameEngineCluster(run, 'c1', 'Kiran');
    assert.equal(renamed.clusters.find((c) => c.cluster_id === 'c1')?.name, 'Kiran');
    const mergedRaw = mergeEngineClusters(renamed, 'c1', 'c2');
    const merged = hydrateClusterPhotoPaths(mergedRaw.clusters, mergedRaw.all_faces ?? []);
    assert.equal(merged.length, 1);
    assert.equal(merged[0].face_ids.length, 4);
    assert.equal(merged[0].photo_count, 3);
    // Timeline works for video frames
    if (kind === 'frame') {
      const tl = computeVideoTimelines(run, 1);
      assert.equal(tl.length, 2);
      assert.equal(tl[0].total_frames_present, 2);
      assert.equal(tl[1].total_frames_present, 2);
    }
  }
});

test('previewUtils detects HEIC/RAW formats, explains failures clearly, and normalizes face bboxes', () => {
  assert.equal(isHeicFileOrName({ name: 'IMG_1024.HEIC' }), true);
  assert.equal(isHeicFileOrName({ name: 'photo.heif' }), true);
  assert.equal(isHeicFileOrName({ name: 'photo.bin', mimeType: 'image/heic' }), true);
  assert.equal(isHeicFileOrName({ name: 'photo.jpg', mimeType: 'image/jpeg' }), false);

  assert.equal(isRawOrTiffName({ name: 'DSC_0001.CR2' }), true);
  assert.equal(isRawOrTiffName({ name: 'scan.tiff' }), true);
  assert.equal(isRawOrTiffName({ name: 'photo.webp' }), false);

  const heicMsg = getUnpreviewableReason('IMG_1024.HEIC', 'image/heic', true);
  assert.match(heicMsg, /HEIC/i);
  assert.match(heicMsg, /JPG/i);

  const rawMsg = getUnpreviewableReason('DSC_0001.DNG', 'application/octet-stream', false);
  assert.match(rawMsg, /RAW|TIFF/i);

  const norm = normalizeBbox([100, 50, 300, 250], 1000, 500);
  assert.deepEqual(norm, [0.1, 0.1, 0.3, 0.5]);

  const clamped = normalizeBbox([-20, 0, 1200, 600], 1000, 500);
  assert.deepEqual(clamped, [0, 0, 1, 1]);

  assert.equal(normalizeBbox([10, 10, 5, 50], 1000, 500), undefined);
  assert.equal(normalizeBbox(undefined, 1000, 500), undefined);
});

test('matchSelfieEmbedding matches against every face in a group photo and returns bbox metadata', () => {
  const run: EngineImportResult = {
    run_id: 'r_selfie_group',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.45,
    total_images_scanned: 2,
    clusters: [
      { cluster_id: 'c1', name: 'Neha', is_named: true, face_ids: ['f_left', 'f_solo'], centroid: [0.5, 0.5, 0] },
      { cluster_id: 'c2', name: 'Vikram', is_named: true, face_ids: ['f_right'], centroid: [0, 1, 0] },
    ],
    all_faces: [
      // Group photo with 3 faces: target person is the 2nd face (middle)
      {
        face_id: 'f_left',
        photo_path: 'group.jpg',
        bbox: [20, 40, 120, 140],
        bbox_norm: [0.02, 0.08, 0.12, 0.28],
        det_score: 0.95,
        blur_score: 180,
        face_size_px: 100,
        embedding: [0, 1, 0],
      },
      {
        face_id: 'f_mid',
        photo_path: 'group.jpg',
        bbox: [400, 60, 520, 180],
        bbox_norm: [0.4, 0.12, 0.52, 0.36],
        det_score: 0.94,
        blur_score: 175,
        face_size_px: 120,
        embedding: [0.99, 0.1, 0],
      },
      {
        face_id: 'f_right',
        photo_path: 'group.jpg',
        bbox: [780, 50, 880, 150],
        bbox_norm: [0.78, 0.1, 0.88, 0.3],
        det_score: 0.93,
        blur_score: 160,
        face_size_px: 100,
        embedding: [0, 0, 1],
      },
      // Solo photo with 1 face
      {
        face_id: 'f_solo',
        photo_path: 'solo.jpg',
        bbox: [100, 100, 300, 300],
        bbox_norm: [0.1, 0.1, 0.3, 0.3],
        det_score: 0.96,
        blur_score: 210,
        face_size_px: 200,
        embedding: [0.95, 0.31, 0],
      },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  const out = matchSelfieEmbedding([1, 0, 0], run, 0.45);
  assert.equal(out.usedFallback, false);
  assert.equal(out.matches.length, 2);
  assert.equal(out.matches[0].photo_path, 'group.jpg');
  assert.equal(out.matches[0].matched_face_id, 'f_mid');
  assert.deepEqual(out.matches[0].bbox, [400, 60, 520, 180]);
  assert.deepEqual(out.matches[0].bbox_norm, [0.4, 0.12, 0.52, 0.36]);
  assert.equal(out.matches[0].total_faces_in_photo, 3);
  assert.ok(out.matches[0].similarity > 0.98);
  assert.equal(out.matches[1].photo_path, 'solo.jpg');
  assert.equal(out.matches[1].total_faces_in_photo, 1);
});

test('findBlurryPhotosWithWholeScores includes photos with no detected face and protects sharp bokeh portraits', () => {
  const result: EngineImportResult = {
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.45,
    total_images_scanned: 4,
    clusters: [],
    all_faces: [
      // Sharp portrait with dreamy bokeh background (whole photo blurry, face sharp)
      {
        face_id: 'f_bokeh',
        photo_path: 'portrait_bokeh.jpg',
        det_score: 0.96,
        blur_score: 185,
        face_size_px: 140,
        embedding: [1, 0, 0],
      },
      // Blurry face photo
      {
        face_id: 'f_blur',
        photo_path: 'face_blur.jpg',
        det_score: 0.85,
        blur_score: 28,
        face_size_px: 100,
        embedding: [0, 1, 0],
      },
    ],
    review_faces: [],
    no_face_paths: ['landscape_blur.jpg', 'landscape_sharp.jpg'],
    unreadable_files: [],
    copy_actions: [],
  };

  const wholeScores = new Map<string, number>([
    ['portrait_bokeh.jpg', 32],
    ['face_blur.jpg', 40],
    ['landscape_blur.jpg', 18.5],
    ['landscape_sharp.jpg', 210],
  ]);

  const found = findBlurryPhotosWithWholeScores(
    ['portrait_bokeh.jpg', 'face_blur.jpg', 'landscape_blur.jpg', 'landscape_sharp.jpg'],
    result,
    wholeScores,
    75
  );

  assert.equal(found.length, 2);
  assert.equal(found[0].photo_path, 'landscape_blur.jpg');
  assert.equal(found[0].has_face, false);
  assert.equal(found[0].basis, 'whole-photo');
  assert.equal(found[0].blur_score, 18.5);
  assert.equal(found[1].photo_path, 'face_blur.jpg');
  assert.equal(found[1].has_face, true);
  assert.equal(found[1].basis, 'face');
  assert.equal(found[1].blur_score, 28);
  assert.equal(found[1].whole_blur_score, 40);

  // Lowering sensitivity threshold to 25 leaves only the very blurry no-face photo
  const strict = findBlurryPhotosWithWholeScores(
    ['portrait_bokeh.jpg', 'face_blur.jpg', 'landscape_blur.jpg', 'landscape_sharp.jpg'],
    result,
    wholeScores,
    25
  );
  assert.equal(strict.length, 1);
  assert.equal(strict[0].photo_path, 'landscape_blur.jpg');
});

test('rotateRgbaQuarterTurn and remapRotatedDetectionToOriginal preserve exact pixel mapping', async () => {
  const { rotateRgbaQuarterTurn, remapRotatedDetectionToOriginal } = await import('./scrfdMath');
  const w = 3;
  const h = 2;
  const src = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    src[i * 4] = i + 1;
    src[i * 4 + 3] = 255;
  }

  for (const deg of [90, 270] as const) {
    const rot: { rgba: Uint8ClampedArray; width: number; height: number } =
      rotateRgbaQuarterTurn(src, w, h, deg);
    assert.equal(rot.width, h);
    assert.equal(rot.height, w);
    for (let ry = 0; ry < rot.height; ry++) {
      for (let rx = 0; rx < rot.width; rx++) {
        const val: number = rot.rgba[(ry * rot.width + rx) * 4];
        const mapped = remapRotatedDetectionToOriginal(
          { bbox: [rx, ry, rx, ry], score: 0.9, landmarks5: [[rx, ry], [rx, ry], [rx, ry], [rx, ry], [rx, ry]] },
          w,
          h,
          deg
        );
        const [ox, oy] = mapped.landmarks5[0];
        assert.equal(src[(oy * w + ox) * 4], val, `deg=${deg} (${rx},${ry}) -> (${ox},${oy})`);
      }
    }
  }
});
test('isPlausibleHumanFaceEmbedding rejects weak large non-human embeddings without color rules and keeps humans/small/blurry faces', () => {
  // Large sharp lion/idol signature: weak SCRFD score + weak pre-norm ArcFace magnitude
  assert.equal(
    isPlausibleHumanFaceEmbedding({ detScore: 0.52, rawEmbNorm: 14.1, faceSizePx: 245, blurScore: 180 }),
    false
  );
  assert.equal(
    isPlausibleHumanFaceEmbedding({ detScore: 0.52, rawEmbNorm: 12.5, faceSizePx: 187, blurScore: 140 }),
    false
  );
  // Real human faces (even with moderate score under colored event lighting) stay accepted
  assert.equal(
    isPlausibleHumanFaceEmbedding({ detScore: 0.62, rawEmbNorm: 15.8, faceSizePx: 180, blurScore: 120 }),
    true
  );
  assert.equal(
    isPlausibleHumanFaceEmbedding({ detScore: 0.78, rawEmbNorm: 14.9, faceSizePx: 180, blurScore: 120 }),
    true
  );
  // Small crowd faces and blurry faces are never rejected by embedding norm
  assert.equal(
    isPlausibleHumanFaceEmbedding({ detScore: 0.48, rawEmbNorm: 11.5, faceSizePx: 42, blurScore: 95 }),
    true
  );
  assert.equal(
    isPlausibleHumanFaceEmbedding({ detScore: 0.50, rawEmbNorm: 12.0, faceSizePx: 120, blurScore: 22 }),
    true
  );
  assert.ok(Math.abs(computeVectorL2Norm([3, 4]) - 5) < 1e-6);
});

test('shouldAutoCrowdTile triggers automatically on small-face group/crowd scenes but skips solo closeups', () => {
  const mkDet = (x: number, y: number, sz: number): ScrfdDetection => ({
    bbox: [x, y, x + sz, y + sz],
    score: 0.75,
    landmarks5: [
      [x + sz * 0.3, y + sz * 0.35],
      [x + sz * 0.7, y + sz * 0.35],
      [x + sz * 0.5, y + sz * 0.55],
      [x + sz * 0.35, y + sz * 0.75],
      [x + sz * 0.65, y + sz * 0.75],
    ],
  });
  // Solo closeup: skip tiling for speed
  assert.equal(shouldAutoCrowdTile([mkDet(200, 100, 320)], 960, 720, false), false);
  // Close-up couple: skip tiling for speed
  assert.equal(shouldAutoCrowdTile([mkDet(120, 120, 200), mkDet(520, 120, 210)], 960, 720, false), false);
  // School/group photo with 3 small faces: auto-tile!
  assert.equal(shouldAutoCrowdTile([mkDet(80, 200, 52), mkDet(280, 200, 55), mkDet(480, 200, 50)], 960, 640, false), true);
  // Wide distant crowd where initial pass only saw 1 tiny face: auto-tile!
  assert.equal(shouldAutoCrowdTile([mkDet(420, 300, 44)], 960, 640, false), true);
  // Manual crowd mode always tiles when maxSide >= 700
  assert.equal(shouldAutoCrowdTile([mkDet(200, 100, 320)], 960, 720, true), true);
  // Tiny images never tile
  assert.equal(shouldAutoCrowdTile([mkDet(10, 10, 30), mkDet(60, 10, 30)], 480, 360, false), false);
});

test('isPlausibleHumanFaceDetection accepts upright sideways child profile (0.47) and rejects wide lion snout', () => {
  const childSideProfile: ScrfdDetection = {
    bbox: [50, 40, 140, 190], // aspect 0.60
    score: 0.47,
    landmarks5: [
      [110, 96],
      [119, 98],
      [126, 122],
      [108, 146],
      [114, 147],
    ],
  };
  assert.equal(isPlausibleHumanFaceDetection(childSideProfile, 0.42), true);

  const wideLionSnout: ScrfdDetection = {
    bbox: [100, 100, 240, 220], // aspect 1.17
    score: 0.78,
    landmarks5: [
      [148, 140],
      [192, 140], // eyeDist = 44
      [170, 186], // nose far below eyes
      [130, 198],
      [210, 198], // mouthWidth = 80 > eyeDist * 1.48
    ],
  };
  assert.equal(isPlausibleHumanFaceDetection(wideLionSnout, 0.42), false);
});

test('classifyUploadedFiles accepts .jfif and .jpe image extensions', () => {
  const mk = (name: string, type = '') => new File([new Uint8Array(32)], name, { type });
  const stats = classifyUploadedFiles([mk('portrait.jfif'), mk('family.JPE'), mk('notes.txt', 'text/plain')]);
  assert.equal(stats.images.count, 2);
  assert.equal(stats.unsupported.count, 1);
});

test('nmsDetections suppresses nested close-up duplicate (IoU < 0.4) while keeping adjacent crowd faces', () => {
  const outerChild: ScrfdDetection = {
    bbox: [100, 80, 420, 460], // 320x380 = 121600
    score: 0.91,
    landmarks5: [
      [190, 210],
      [330, 210],
      [260, 290],
      [205, 360],
      [315, 360],
    ],
  };
  // Tighter inner face box (area ~41600, IoU = 41600/121600 = 0.34 < 0.4, IoMin = 1.0)
  const nestedInner: ScrfdDetection = {
    bbox: [160, 150, 360, 358],
    score: 0.62,
    landmarks5: [
      [195, 212],
      [325, 212],
      [260, 288],
      [210, 340],
      [310, 340],
    ],
  };
  // Distinct neighbor sitting right beside the child in a group photo
  const neighbor: ScrfdDetection = {
    bbox: [410, 95, 650, 390],
    score: 0.87,
    landmarks5: [
      [485, 195],
      [575, 195],
      [530, 255],
      [490, 320],
      [570, 320],
    ],
  };
  const deduped = nmsDetections([outerChild, nestedInner, neighbor], 0.4);
  assert.equal(deduped.length, 2);
  assert.equal(deduped[0].score, 0.91);
  assert.equal(deduped[1].score, 0.87);
});

test('scoreFaceShotFactors ranks sharp frontal portrait above blurry wide-smile shot and omits fake light constant', () => {
  const sharpFrontal = {
    face_id: 'sharp',
    photo_path: 'a_sharp.jpg',
    bbox: [200, 150, 380, 350],
    bbox_norm: [0.35, 0.25, 0.65, 0.65] as [number, number, number, number],
    det_score: 0.95,
    blur_score: 210,
    face_size_px: 180,
    landmarks_5: [[245, 225], [335, 225], [290, 270], [260, 315], [320, 315]],
    embedding: [1, 0],
  };
  const blurrySmile = {
    face_id: 'blur',
    photo_path: 'b_blur.jpg',
    bbox: [150, 100, 410, 400],
    bbox_norm: [0.30, 0.20, 0.70, 0.70] as [number, number, number, number],
    det_score: 0.88,
    blur_score: 38,
    face_size_px: 260,
    landmarks_5: [[220, 210], [340, 210], [280, 270], [205, 330], [355, 330]],
    embedding: [1, 0],
  };
  const sharpScore = scoreFaceShotFactors(sharpFrontal);
  const blurScore = scoreFaceShotFactors(blurrySmile);
  assert.equal(sharpScore.light, 0);
  assert.ok(sharpScore.total > blurScore.total);

  const ranked = computeAllRankedShots({
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.34,
    total_images_scanned: 2,
    all_faces: [blurrySmile, sharpFrontal],
    clusters: [{ cluster_id: 'c1', name: 'Kid', is_named: true, face_ids: ['blur', 'sharp'], centroid: [1, 0] }],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  });
  assert.equal(ranked[0].shots[0].photo_path, 'a_sharp.jpg');
  assert.equal(ranked[0].shots[1].photo_path, 'b_blur.jpg');

  const withLight = scoreFaceShotFactors(sharpFrontal, 0.9);
  assert.equal(withLight.light, 0.9);
});

test('computePersonTimelineByDate orders oldest to newest without fabricating ages', () => {
  const result: EngineImportResult = {
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.34,
    total_images_scanned: 3,
    all_faces: [
      { face_id: 'f1', photo_path: 'p_new', det_score: 0.9, blur_score: 100, face_size_px: 120, embedding: [1, 0] },
      { face_id: 'f2', photo_path: 'p_old', det_score: 0.9, blur_score: 100, face_size_px: 120, embedding: [1, 0] },
      { face_id: 'f3', photo_path: 'p_nodate', det_score: 0.9, blur_score: 100, face_size_px: 120, embedding: [1, 0] },
    ],
    clusters: [{ cluster_id: 'c1', name: 'Riya', is_named: true, face_ids: ['f1', 'f2', 'f3'], centroid: [1, 0] }],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };
  const timeline = computePersonTimelineByDate(
    [
      { id: 'p_new', name: 'IMG_20240615_093000.jpg' },
      { id: 'p_old', name: '2021-03-04_birthday.jpg' },
      { id: 'p_nodate', name: 'portrait.jpg' },
    ],
    result
  );
  assert.equal(timeline.length, 1);
  assert.equal(timeline[0].datedCount, 2);
  assert.equal(timeline[0].unknownDateCount, 1);
  assert.deepEqual(timeline[0].buckets.map((b) => b.dateKey), ['2021-03-04', '2024-06-15', 'Unknown date']);
});

test('buildScanFileReport tallies scanned, with-faces, no-face, skipped, and failed files accurately', () => {
  const report = buildScanFileReport(
    {
      input_dir: 'in',
      output_dir: 'out',
      similarity_threshold: 0.34,
      total_images_scanned: 5,
      all_faces: [
        { face_id: 'f1', photo_path: 'a.jpg', det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [1, 0] },
        { face_id: 'f2', photo_path: 'a.jpg', det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [0, 1] },
        { face_id: 'f3', photo_path: 'b.jpg', det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [1, 0] },
      ],
      clusters: [],
      review_faces: [],
      no_face_paths: ['c.jpg', 'd.jpg'],
      unreadable_files: [{ path: 'bad.jpg', reason: 'Corrupt header' }],
      copy_actions: [],
    },
    [{ name: 'clip.mp4', reason: 'Video file' }]
  );
  assert.equal(report.totalScanned, 5);
  assert.equal(report.withFacesCount, 2);
  assert.equal(report.noFaceCount, 2);
  assert.equal(report.failedCount, 1);
  assert.equal(report.skippedCount, 1);
});


test('measureFaceAppearance rates dark glasses below visible eyes and black frames as badly lit', () => {
  const crop = (paint: (x: number, y: number) => number) => {
    const px = new Uint8ClampedArray(112 * 112 * 4);
    for (let y = 0; y < 112; y++) {
      for (let x = 0; x < 112; x++) {
        const v = paint(x, y);
        px.set([v, v, v, 255], (y * 112 + x) * 4);
      }
    }
    return px;
  };
  const inEyeBand = (x: number, y: number) => y >= 45 && y < 58 && ((x >= 29 && x < 49) || (x >= 64 && x < 84));
  const open = measureFaceAppearance(crop((x, y) => (inEyeBand(x, y) ? (x % 6 < 3 ? 60 : 180) : 135)));
  const glasses = measureFaceAppearance(crop((x, y) => (inEyeBand(x, y) ? 18 : 135)));
  const dark = measureFaceAppearance(crop(() => 4));
  assert.ok(open.eye_detail > 0.7);
  assert.ok(glasses.eye_detail < 0.1);
  assert.ok(open.light_score > 0.8);
  assert.ok(dark.light_score < 0.05);
});

test('a tiny graphic face never outranks a large clear portrait', () => {
  const base = { photo_path: 'p', det_score: 0.95, embedding: [1, 0], light_score: 0.8 };
  const sticker = scoreFaceShotFactors({ ...base, face_id: 's', blur_score: 900, face_size_px: 45, eye_detail: 0.8 });
  const portrait = scoreFaceShotFactors({ ...base, face_id: 'p', blur_score: 200, face_size_px: 240, eye_detail: 0.7 });
  assert.ok(portrait.total > sticker.total);
});
