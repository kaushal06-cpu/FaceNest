import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_THRESHOLDS,
  assignReviewFaceToCluster,
  computeBlurScoreFromPixels,
  cosineSimilarity,
  mergeClusters,
  renameCluster,
  runOfflineSortEngine,
  splitFaceFromCluster,
  upsertRememberedPerson,
} from './facenestEngine';
import { SAMPLE_LIBRARY } from '../data/sampleLibrary';

test('cosineSimilarity returns 1 for identical vectors and near 0 for orthogonal', () => {
  assert.equal(Math.round(cosineSimilarity([1, 0, 0], [1, 0, 0]) * 1000) / 1000, 1);
  assert.equal(cosineSimilarity([1, 0, 0], [0, 1, 0]), 0);
});

test('computeBlurScoreFromPixels distinguishes sharp checkerboard from flat blurry image', () => {
  const w = 16;
  const h = 16;
  const flat = new Uint8ClampedArray(w * h * 4).fill(128);
  const sharp = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const val = (x + y) % 2 === 0 ? 255 : 0;
      const idx = (y * w + x) * 4;
      sharp[idx] = val;
      sharp[idx + 1] = val;
      sharp[idx + 2] = val;
      sharp[idx + 3] = 255;
    }
  }
  assert.equal(computeBlurScoreFromPixels(flat, w, h), 0);
  assert.ok(computeBlurScoreFromPixels(sharp, w, h) > 5000);
});

test('sorting engine classifies sharp, blurry, side-face, group, and no-face photos accurately', () => {
  const res = runOfflineSortEngine(SAMPLE_LIBRARY, DEFAULT_THRESHOLDS, []);

  // Total 7 faces across 5 photos, 1 photo without faces
  assert.equal(res.totalFacesDetected, 7);
  assert.deepEqual(res.noFacePhotoIds, ['photo-alpine-noface']);

  // Blurry photo goes to Review
  assert.ok(
    res.reviewItems.some((r) => r.photoId === 'photo-maya-blurry'),
    'Blurry low-confidence face should be routed to Review'
  );

  // Sharp people clusters (Maya, Arjun, Elena) exist
  assert.ok(res.clusters.length >= 3, `Expected >=3 clusters, got ${res.clusters.length}`);

  // Arjun side-profile groups with Arjun sharp & group face
  const arjunCluster = res.clusters.find((c) => c.faceIds.includes('face-arjun-1'));
  assert.ok(arjunCluster, 'Arjun cluster should exist');
  assert.ok(arjunCluster.faceIds.includes('face-arjun-side'), 'Side-profile Arjun should cluster with Arjun');
  assert.ok(arjunCluster.faceIds.includes('face-group-arjun'), 'Group photo Arjun should cluster with Arjun');

  // Group photo is copied to EVERY matching person folder
  const groupCopies = res.manifest.filter(
    (op) => op.photoId === 'photo-group-rooftop' && op.reason === 'group-multi-copy'
  );
  assert.equal(groupCopies.length, 3, 'Group photo must be copied to all 3 matched person folders');

  // Every manifest operation must be COPY (never move or delete)
  assert.ok(res.manifest.every((op) => op.operation === 'COPY'));
  assert.ok(res.manifest.some((op) => op.destinationFolder === 'FaceNest_Sorted/No Face'));
  assert.ok(res.manifest.some((op) => op.destinationFolder === 'FaceNest_Sorted/Review'));
});

test('rename, remember across scans, merge, split, and assign review work deterministically', () => {
  const initial = runOfflineSortEngine(SAMPLE_LIBRARY, DEFAULT_THRESHOLDS, []);
  const mayaCluster = initial.clusters.find((c) => c.faceIds.includes('face-maya-1'));
  const arjunCluster = initial.clusters.find((c) => c.faceIds.includes('face-arjun-1'));
  assert.ok(mayaCluster && arjunCluster);

  // Rename Maya and save to memory
  const renamed = renameCluster(initial, SAMPLE_LIBRARY, mayaCluster.id, 'Maya Lin');
  const updatedMaya = renamed.clusters.find((c) => c.id === mayaCluster.id)!;
  assert.equal(updatedMaya.name, 'Maya Lin');
  assert.ok(
    renamed.manifest.some((m) => m.destinationFolder === 'FaceNest_Sorted/Maya Lin')
  );

  const memory = upsertRememberedPerson([], updatedMaya, SAMPLE_LIBRARY);
  assert.equal(memory.length, 1);

  // Re-scan with remembered people -> Maya Lin automatically recognized
  const rescan = runOfflineSortEngine(SAMPLE_LIBRARY, DEFAULT_THRESHOLDS, memory);
  assert.ok(rescan.clusters.some((c) => c.name === 'Maya Lin' && c.matchedMemoryId === memory[0].id));

  // Merge two clusters
  const merged = mergeClusters(renamed, SAMPLE_LIBRARY, mayaCluster.id, arjunCluster.id);
  assert.equal(merged.clusters.length, renamed.clusters.length - 1);

  // Split a face back out into a new person
  const split = splitFaceFromCluster(merged, SAMPLE_LIBRARY, mayaCluster.id, 'face-arjun-1', 'new-person');
  assert.equal(split.clusters.length, merged.clusters.length + 1);

  // Assign blurry review face into Maya Lin
  const assigned = assignReviewFaceToCluster(renamed, SAMPLE_LIBRARY, 'face-maya-blur', mayaCluster.id);
  assert.ok(!assigned.reviewItems.some((r) => r.faceId === 'face-maya-blur'));
  assert.ok(
    assigned.clusters.find((c) => c.id === mayaCluster.id)!.faceIds.includes('face-maya-blur')
  );
});
