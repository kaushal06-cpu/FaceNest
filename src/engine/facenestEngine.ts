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
