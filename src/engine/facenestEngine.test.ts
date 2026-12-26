import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clusterByCosine,
  computeLaplacianVariance,
  isInsideOutputFolder,
  isSupportedImage,
  mergeEngineClusters,
  renameEngineCluster,
  resolveUniqueFilename,
  splitFaceToNewCluster,
} from './facenestEngine';
import type { EngineFaceObservation, EngineImportResult } from '../types/facenest';

function basis(idx: number): number[] {
  const v = new Array(8).fill(0);
  v[idx] = 1;
  return v;
}

test('output folder exclusion and extension filtering', () => {
  assert.equal(isInsideOutputFolder('trip/FaceNest_Sorted/Person 1/a.jpg'), true);
  assert.equal(isInsideOutputFolder('trip/day1/FaceNest_Sorted/b.png'), true);
  assert.equal(isInsideOutputFolder('trip/day1/a.jpg'), false);

  assert.equal(isSupportedImage('a.JPG'), true);
  assert.equal(isSupportedImage('b.heic'), true);
  assert.equal(isSupportedImage('c.webp'), true);
  assert.equal(isSupportedImage('d.png'), true);
  assert.equal(isSupportedImage('notes.txt'), false);
});

test('duplicate filenames are never skipped', () => {
  const used = new Set<string>();
  assert.deepEqual(resolveUniqueFilename('IMG_001.jpg', used), {
    name: 'IMG_001.jpg',
    isDuplicate: false,
  });
  assert.deepEqual(resolveUniqueFilename('IMG_001.jpg', used), {
    name: 'IMG_001 (1).jpg',
    isDuplicate: true,
  });
  assert.deepEqual(resolveUniqueFilename('img_001.JPG', used), {
    name: 'img_001 (2).JPG',
    isDuplicate: true,
  });
});

test('cosine clustering keeps singletons and matches blurry faces, sends unknown ones to Review', () => {
  const faces: EngineFaceObservation[] = [
    { face_id: 'f1', photo_path: '/a.jpg', bbox: [0, 0, 100, 100], det_score: 0.96, blur_score: 240, face_size_px: 140, embedding: basis(0) },
    { face_id: 'f2', photo_path: '/b.jpg', bbox: [0, 0, 100, 100], det_score: 0.94, blur_score: 210, face_size_px: 120, embedding: basis(1) },
    { face_id: 'f3', photo_path: '/blur.jpg', bbox: [0, 0, 100, 100], det_score: 0.52, blur_score: 30, face_size_px: 80, embedding: basis(0) },
    { face_id: 'f4', photo_path: '/unknown.jpg', bbox: [0, 0, 100, 100], det_score: 0.52, blur_score: 30, face_size_px: 80, embedding: basis(2) },
  ];
  const { clusters, review } = clusterByCosine(faces, 0.45);
  assert.equal(clusters.length, 2, 'Person seen once must still get a folder');
  assert.equal(review.length, 1);
  assert.equal(review[0].face_id, 'f4');
  assert.ok(clusters.some((c) => c.face_ids.includes('f3')));
});

test('Laplacian variance distinguishes flat blur from sharp edges', () => {
  const w = 16;
  const h = 16;
  const flat = new Uint8ClampedArray(w * h * 4).fill(120);
  const sharp = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const c = (x + y) % 2 === 0 ? 255 : 0;
      const i = (y * w + x) * 4;
      sharp[i] = c;
      sharp[i + 1] = c;
      sharp[i + 2] = c;
      sharp[i + 3] = 255;
    }
  }
  assert.equal(computeLaplacianVariance(flat, w, h), 0);
  assert.ok(computeLaplacianVariance(sharp, w, h) > 5000);
});

test('rename, merge, and split operate on real engine result structures', () => {
  const base: EngineImportResult = {
    input_dir: '/src',
    output_dir: '/out',
    similarity_threshold: 0.45,
    total_images_scanned: 2,
    clusters: [
      { cluster_id: 'p1', name: 'Person 1', is_named: false, face_ids: ['f1', 'f2'], centroid: basis(0) },
      { cluster_id: 'p2', name: 'Person 2', is_named: false, face_ids: ['f3'], centroid: basis(1) },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [
      { source_path: '/src/a.jpg', destination_path: '/out/Person 1/a.jpg', destination_folder: 'Person 1', reason: 'person' },
      { source_path: '/src/b.jpg', destination_path: '/out/Person 2/b.jpg', destination_folder: 'Person 2', reason: 'person' },
    ],
  };

  const renamed = renameEngineCluster(base, 'p1', 'Arjun');
  assert.equal(renamed.clusters[0].name, 'Arjun');
  assert.equal(renamed.copy_actions[0].destination_folder, 'Arjun');

  const merged = mergeEngineClusters(renamed, 'p1', 'p2');
  assert.equal(merged.clusters.length, 1);
  assert.equal(merged.clusters[0].face_ids.length, 3);

  const split = splitFaceToNewCluster(merged, 'p1', 'f3');
  assert.equal(split.clusters.length, 2);
});

test('average-link clustering is order-independent across shuffled inputs', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const vec = (a: number, b: number, c: number) => [a, b, c, 0, 0, 0, 0, 0];
  const baseFaces: EngineFaceObservation[] = [
    { face_id: 'f1', constraint_key: 'k1', photo_path: '/1.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: vec(0.95, 0.3, 0) },
    { face_id: 'f2', constraint_key: 'k2', photo_path: '/2.jpg', bbox: [0, 0, 100, 100], det_score: 0.92, blur_score: 200, face_size_px: 120, embedding: vec(0.92, 0.35, 0.05) },
    { face_id: 'f3', constraint_key: 'k3', photo_path: '/3.jpg', bbox: [0, 0, 100, 100], det_score: 0.90, blur_score: 200, face_size_px: 120, embedding: vec(0.60, 0.78, 0.1) },
    { face_id: 'f4', constraint_key: 'k4', photo_path: '/4.jpg', bbox: [0, 0, 100, 100], det_score: 0.93, blur_score: 200, face_size_px: 120, embedding: vec(0.05, 0.95, 0.3) },
    { face_id: 'f5', constraint_key: 'k5', photo_path: '/5.jpg', bbox: [0, 0, 100, 100], det_score: 0.91, blur_score: 200, face_size_px: 120, embedding: vec(0, 0.97, 0.22) },
    { face_id: 'f6', constraint_key: 'k6', photo_path: '/6.jpg', bbox: [0, 0, 100, 100], det_score: 0.94, blur_score: 200, face_size_px: 120, embedding: vec(0, 0.05, 0.99) },
  ];

  const signature = (list: EngineFaceObservation[]) => {
    const res = clusterByAverageLink(list, 0.72);
    return res.clusters
      .map((c) => [...c.face_ids].sort().join(','))
      .sort()
      .join('|');
  };

  const refSig = signature(baseFaces);
  assert.equal(signature([...baseFaces].reverse()), refSig);
  assert.equal(signature([baseFaces[2], baseFaces[5], baseFaces[0], baseFaces[4], baseFaces[1], baseFaces[3]]), refSig);
  assert.equal(signature([baseFaces[4], baseFaces[3], baseFaces[2], baseFaces[1], baseFaces[0], baseFaces[5]]), refSig);
});

test('average-link clustering enforces must-link and cannot-link corrections (split overrides merge)', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const faces: EngineFaceObservation[] = [
    { face_id: 'a1', constraint_key: 'ka1', photo_path: '/a1.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: basis(0) },
    { face_id: 'a2', constraint_key: 'ka2', photo_path: '/a2.jpg', bbox: [0, 0, 100, 100], det_score: 0.94, blur_score: 200, face_size_px: 120, embedding: basis(0) },
    { face_id: 'b1', constraint_key: 'kb1', photo_path: '/b1.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: basis(1) },
  ];

  // Must-link forces orthogonal faces ka1 and kb1 together
  const mergedRes = clusterByAverageLink(faces, 0.45, 0.6, 75, 56, {
    mustLink: [['ka1', 'kb1']],
    cannotLink: [],
  });
  assert.equal(mergedRes.clusters.length, 1);
  assert.equal(mergedRes.clusters[0].face_ids.length, 3);

  // Cannot-link splits identical faces ka1 and ka2, and overrides older must-link on ka1/kb1
  const splitRes = clusterByAverageLink(faces, 0.45, 0.6, 75, 56, {
    mustLink: [['ka1', 'kb1']],
    cannotLink: [['ka1', 'ka2'], ['ka1', 'kb1']],
  });
  assert.equal(splitRes.clusters.length, 3);
});

test('computeRecommendedWorkers respects WebGPU, memory, cores, and high-accuracy mode', async () => {
  const { computeRecommendedWorkers } = await import('../utils/browserFaceClient');
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 16, deviceMemoryGb: 16, hasWebGpu: true, highAccuracy: false }), 1);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 8, deviceMemoryGb: 2, hasWebGpu: false, highAccuracy: false }), 1);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 2, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: false }), 1);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 8, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: false }), 3);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 4, deviceMemoryGb: 4, hasWebGpu: false, highAccuracy: true }), 1);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 4, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: true }), 2);
});

