import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ARCFACE_TEMPLATE_112,
  classifyUploadedFiles,
  computeBestShots,
  computeTogetherAlbums,
  computeVideoTimelines,
  decodeScrfdStrides,
  estimateSimilarityTransform,
  estimateVideoExtraction,
  estimateVideoFrameCount,
  findBlurryPhotosInResult,
  formatDuration,
  invertAffine2x3,
} from './scrfdMath';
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
