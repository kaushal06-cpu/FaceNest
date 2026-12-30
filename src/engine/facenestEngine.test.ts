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
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 8, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: false }), 2);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 4, deviceMemoryGb: 4, hasWebGpu: false, highAccuracy: true }), 1);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 4, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: true }), 2);
});

test('average-link sends blurry ambiguous face between two close clusters to Review', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const vec = (a: number, b: number) => {
    const n = Math.hypot(a, b);
    return [a / n, b / n, 0, 0, 0, 0, 0, 0];
  };
  // Two distinct clear clusters separated enough not to merge at 0.72
  const faces: EngineFaceObservation[] = [
    { face_id: 'a1', photo_path: '/a1.jpg', bbox: [0, 0, 100, 100], det_score: 0.96, blur_score: 220, face_size_px: 140, embedding: vec(0.95, 0.31) },
    { face_id: 'a2', photo_path: '/a2.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 210, face_size_px: 135, embedding: vec(0.96, 0.28) },
    { face_id: 'b1', photo_path: '/b1.jpg', bbox: [0, 0, 100, 100], det_score: 0.96, blur_score: 220, face_size_px: 140, embedding: vec(0.31, 0.95) },
    { face_id: 'b2', photo_path: '/b2.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 210, face_size_px: 135, embedding: vec(0.28, 0.96) },
    // Blurry face sitting almost equidistant between A and B (~0.88 to A, ~0.87 to B)
    { face_id: 'ambig', photo_path: '/blur_mid.jpg', bbox: [0, 0, 80, 80], det_score: 0.62, blur_score: 28, face_size_px: 70, embedding: vec(0.72, 0.69) },
  ];
  const res = clusterByAverageLink(faces, 0.72, 0.6, 75, 56);
  assert.equal(res.clusters.length, 2);
  assert.equal(res.review.length, 1);
  assert.equal(res.review[0].face_id, 'ambig');
  assert.ok(res.clusters.every((c) => !c.face_ids.includes('ambig')));
});

test('knownPeople ignores generic names and matches clusters one-to-one', async () => {
  const { applyKnownPeopleNames, isRememberableName } = await import('../utils/knownPeople');
  assert.equal(isRememberableName('Person 1'), false);
  assert.equal(isRememberableName('person 12'), false);
  assert.equal(isRememberableName('Unnamed Person'), false);
  assert.equal(isRememberableName('A'), false);
  assert.equal(isRememberableName('Priya'), true);

  const clusters = [
    { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['f1'], centroid: [0.99, 0.14, 0, 0] },
    { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['f2'], centroid: [0.95, 0.31, 0, 0] },
    { cluster_id: 'c3', name: 'Person 3', is_named: false, face_ids: ['f3'], centroid: [0, 0, 1, 0] },
    { cluster_id: 'c4', name: 'Manual', is_named: true, face_ids: ['f4'], centroid: [0, 0, 0, 1] },
  ];
  const known = [
    { id: 'k1', name: 'Priya', embedding: [1, 0, 0, 0], sampleCount: 3, updatedAt: 1 },
    { id: 'k2', name: 'Rohan', embedding: [0, 0, 1, 0], sampleCount: 2, updatedAt: 2 },
  ];

  const { clusters: mapped, matchedCount } = applyKnownPeopleNames(clusters, known, 0.52);
  assert.equal(matchedCount, 2);
  // Stronger match (c1) gets Priya; c2 stays unnamed because Priya is already taken one-to-one
  assert.equal(mapped[0].name, 'Priya');
  assert.equal(mapped[0].is_named, true);
  assert.equal(mapped[1].name, 'Person 2');
  assert.equal(mapped[1].is_named, false);
  assert.equal(mapped[2].name, 'Rohan');
  assert.equal(mapped[2].is_named, true);
  assert.equal(mapped[3].name, 'Manual');

  // Must not duplicate a name already assigned to an existing named cluster
  const withExistingNamed = [
    { cluster_id: 'c_named', name: 'Priya', is_named: true, face_ids: ['f0'], centroid: [1, 0, 0, 0] },
    { cluster_id: 'c_unnamed', name: 'Person 9', is_named: false, face_ids: ['f9'], centroid: [0.99, 0.14, 0, 0] },
  ];
  const deduped = applyKnownPeopleNames(withExistingNamed, known, 0.52);
  assert.equal(deduped.matchedCount, 0);
  assert.equal(deduped.clusters[1].name, 'Person 9');
  assert.equal(deduped.clusters[1].is_named, false);
});

test('findSuggestedClusterMerges detects close split groups and prefers named target', async () => {
  const { findSuggestedClusterMerges } = await import('../utils/suspiciousMatches');
  const vec = (a: number, b: number) => {
    const n = Math.hypot(a, b);
    return [a / n, b / n, 0, 0];
  };
  const result: EngineImportResult = {
    input_dir: '/src',
    output_dir: '/out',
    similarity_threshold: 0.45,
    total_images_scanned: 4,
    clusters: [
      { cluster_id: 'p1', name: 'Person 1', is_named: false, face_ids: ['f1', 'f2', 'f3'], centroid: vec(0.98, 0.2) },
      { cluster_id: 'p2', name: 'Meera', is_named: true, face_ids: ['f4'], centroid: vec(0.94, 0.34) },
      { cluster_id: 'p3', name: 'Person 3', is_named: false, face_ids: ['f5'], centroid: [0, 0, 1, 0] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  const suggestions = findSuggestedClusterMerges(result, 0.45);
  assert.equal(suggestions.length, 1);
  assert.equal(suggestions[0].targetClusterId, 'p2');
  assert.equal(suggestions[0].sourceClusterId, 'p1');
  assert.ok(suggestions[0].similarity > 0.9);
});

test('autoMergeConfidentSplits merges confident split groups while blocking same-photo overlap and cannotLink', async () => {
  const { autoMergeConfidentSplits } = await import('./facenestEngine');
  const vec = (a: number, b: number) => {
    const n = Math.hypot(a, b);
    return [a / n, b / n, 0, 0];
  };

  const allFaces: EngineFaceObservation[] = [
    { face_id: 'f1', constraint_key: 'k1', photo_path: '/p1.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: vec(0.99, 0.14) },
    { face_id: 'f2', constraint_key: 'k2', photo_path: '/p2.jpg', bbox: [0, 0, 100, 100], det_score: 0.94, blur_score: 190, face_size_px: 118, embedding: vec(0.98, 0.2) },
    // Same photo as f1 -> must NOT auto-merge with c1 even if identical embedding
    { face_id: 'f3', constraint_key: 'k3', photo_path: '/p1.jpg', bbox: [120, 0, 220, 100], det_score: 0.93, blur_score: 185, face_size_px: 115, embedding: vec(0.99, 0.14) },
    // Distinct photo & high similarity, blocked only when cannotLink is provided
    { face_id: 'f4', constraint_key: 'k4', photo_path: '/p4.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: vec(0.99, 0.12) },
    // Completely different person -> must stay separate
    { face_id: 'f5', constraint_key: 'k5', photo_path: '/p5.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [0, 0, 1, 0] },
  ];

  // Confident split groups merge when photos are disjoint
  const basic = autoMergeConfidentSplits(
    [
      { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['f1'], centroid: vec(0.99, 0.14) },
      { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['f2'], centroid: vec(0.98, 0.2) },
      { cluster_id: 'c4', name: 'Person 4', is_named: false, face_ids: ['f4'], centroid: vec(0.99, 0.12) },
      { cluster_id: 'c5', name: 'Person 5', is_named: false, face_ids: ['f5'], centroid: [0, 0, 1, 0] },
    ],
    allFaces,
    0.45
  );
  assert.equal(basic.mergedCount, 2);
  assert.equal(basic.clusters.length, 2);
  const big = basic.clusters.find((c) => c.face_ids.includes('f1'))!;
  assert.deepEqual([...big.face_ids].sort(), ['f1', 'f2', 'f4']);
  assert.ok(basic.clusters.some((c) => c.face_ids.includes('f5')));

  // Same-photo overlap (f1 & f3 both on /p1.jpg) must NEVER merge into one cluster
  const samePhoto = autoMergeConfidentSplits(
    [
      { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['f1'], centroid: vec(0.99, 0.14) },
      { cluster_id: 'c3', name: 'Person 3', is_named: false, face_ids: ['f3'], centroid: vec(0.99, 0.14) },
    ],
    allFaces,
    0.45
  );
  assert.equal(samePhoto.mergedCount, 0);
  assert.equal(samePhoto.clusters.length, 2);

  // User cannotLink constraint blocks auto-merge even for nearly identical faces
  const constrained = autoMergeConfidentSplits(
    [
      { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['f1'], centroid: vec(0.99, 0.14) },
      { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['f2'], centroid: vec(0.98, 0.2) },
      { cluster_id: 'c4', name: 'Person 4', is_named: false, face_ids: ['f4'], centroid: vec(0.99, 0.12) },
    ],
    allFaces,
    0.45,
    { mustLink: [], cannotLink: [['k1', 'k4']] }
  );
  assert.equal(constrained.mergedCount, 1);
  assert.ok(constrained.clusters.some((c) => c.face_ids.includes('f1') && !c.face_ids.includes('f4')));
});

test('computeRecommendedWorkers supports fast and responsive speed profiles', async () => {
  const { computeRecommendedWorkers } = await import('../utils/browserFaceClient');
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 8, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: false, speedProfile: 'fast' }), 4);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 4, deviceMemoryGb: 4, hasWebGpu: false, highAccuracy: false, speedProfile: 'fast' }), 2);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 8, deviceMemoryGb: 2, hasWebGpu: false, highAccuracy: false, speedProfile: 'fast' }), 1);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 8, deviceMemoryGb: 8, hasWebGpu: false, highAccuracy: false, speedProfile: 'responsive' }), 2);
  assert.equal(computeRecommendedWorkers({ hardwareConcurrency: 4, deviceMemoryGb: 4, hasWebGpu: false, highAccuracy: false, speedProfile: 'responsive' }), 1);
});

test('computeWorkerAndThreadPlan strictly keeps workers x threads below hardwareConcurrency', async () => {
  const { computeWorkerAndThreadPlan } = await import('../utils/browserFaceClient');
  // Check across all common phone and PC core counts (2..16) in both profiles
  for (const cores of [2, 4, 6, 8, 12, 16]) {
    for (const profile of ['fast', 'responsive'] as const) {
      const plan = computeWorkerAndThreadPlan({
        hardwareConcurrency: cores,
        deviceMemoryGb: 8,
        hasWebGpu: false,
        highAccuracy: false,
        speedProfile: profile,
        crossOriginIsolated: true,
      });
      assert.equal(plan.workers * plan.threadsPerWorker, plan.totalThreads);
      assert.ok(
        plan.totalThreads < cores,
        `Expected totalThreads (${plan.totalThreads}) < cores (${cores}) for profile=${profile}`
      );
    }
  }
  // Single-core fallback keeps 1 worker x 1 thread
  const single = computeWorkerAndThreadPlan({
    hardwareConcurrency: 1,
    deviceMemoryGb: 2,
    hasWebGpu: false,
    highAccuracy: false,
    speedProfile: 'fast',
    crossOriginIsolated: true,
  });
  assert.equal(single.totalThreads, 1);

  // Non-isolated fallback keeps threadsPerWorker = 1
  const noCoi = computeWorkerAndThreadPlan({
    hardwareConcurrency: 8,
    deviceMemoryGb: 8,
    hasWebGpu: false,
    highAccuracy: false,
    speedProfile: 'fast',
    crossOriginIsolated: false,
  });
  assert.equal(noCoi.threadsPerWorker, 1);
  assert.equal(noCoi.workers, 4);
});

test('shouldRunDetailedPass skips 640px only for 1 large clear plausible face', async () => {
  const { shouldRunDetailedPass } = await import('../utils/scrfdMath');
  const plausibleFace = (x1: number, y1: number, x2: number, y2: number, score: number) => {
    const w = x2 - x1;
    const h = y2 - y1;
    return {
      bbox: [x1, y1, x2, y2] as [number, number, number, number],
      score,
      landmarks5: [
        [x1 + w * 0.3, y1 + h * 0.38],
        [x1 + w * 0.7, y1 + h * 0.38],
        [x1 + w * 0.5, y1 + h * 0.58],
        [x1 + w * 0.34, y1 + h * 0.78],
        [x1 + w * 0.66, y1 + h * 0.78],
      ] as Array<[number, number]>,
    };
  };
  // 0 faces -> must escalate to 640px
  assert.equal(shouldRunDetailedPass([], 960, 720), true);
  // 1 large clear plausible face (>= 12% of photo area) -> skip 640px
  assert.equal(shouldRunDetailedPass([plausibleFace(200, 100, 560, 520, 0.88)], 960, 720), false);
  // 1 implausible detection (missing landmarks) -> must escalate to 640px
  assert.equal(shouldRunDetailedPass([{ bbox: [200, 100, 560, 520], score: 0.88, landmarks5: [] }], 960, 720), true);
  // 1 medium face occupying < 12% of photo area -> escalate so nearby people aren't missed
  assert.equal(shouldRunDetailedPass([plausibleFace(200, 100, 420, 360, 0.88)], 960, 720), true);
  // Borderline score -> escalate to 640px
  assert.equal(shouldRunDetailedPass([plausibleFace(200, 100, 560, 520, 0.52)], 960, 720), true);
  // 2+ faces (group photo) -> always escalate to 640px
  assert.equal(
    shouldRunDetailedPass(
      [
        plausibleFace(100, 100, 420, 480, 0.9),
        plausibleFace(480, 100, 800, 480, 0.9),
      ],
      960,
      720
    ),
    true
  );
});

test('findSuggestedClusterMerges has no 12-pair cap, marks doubtful pairs, and blocks same-photo & cannotLink', async () => {
  const { findSuggestedClusterMerges } = await import('../utils/suspiciousMatches');
  const vec = (angle: number) => [Math.cos(angle), Math.sin(angle), 0, 0];

  const allFaces: EngineFaceObservation[] = [];
  const clusters = [];
  for (let i = 0; i < 20; i++) {
    const emb = vec(i * 0.008);
    allFaces.push({
      face_id: `f${i}`,
      constraint_key: `k${i}`,
      photo_path: `/p${i}.jpg`,
      bbox: [0, 0, 100, 100],
      det_score: 0.95,
      blur_score: 200,
      face_size_px: 120,
      embedding: emb,
    });
    clusters.push({
      cluster_id: `c${i}`,
      name: i < 2 ? `Named ${i}` : `Person ${i + 1}`,
      is_named: i < 2,
      face_ids: [`f${i}`],
      centroid: emb,
    });
  }
  // Add a face sharing /p0.jpg to cluster c19 -> must block pair c0::c19
  allFaces.push({
    face_id: 'f19_dup',
    constraint_key: 'k19_dup',
    photo_path: '/p0.jpg',
    bbox: [150, 0, 250, 100],
    det_score: 0.95,
    blur_score: 200,
    face_size_px: 120,
    embedding: vec(19 * 0.008),
  });
  clusters[19].face_ids.push('f19_dup');

  const result: EngineImportResult = {
    input_dir: '/src',
    output_dir: '/out',
    similarity_threshold: 0.45,
    total_images_scanned: 20,
    clusters,
    all_faces: allFaces,
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  const pairs = findSuggestedClusterMerges(result, 0.45, Infinity, {
    mustLink: [],
    cannotLink: [['k0', 'k1']],
  });
  assert.ok(pairs.length > 12, `Expected >12 suggestions with no cap, got ${pairs.length}`);
  assert.ok(
    !pairs.some((p) => (p.targetClusterId === 'c0' && p.sourceClusterId === 'c19') || (p.targetClusterId === 'c19' && p.sourceClusterId === 'c0')),
    'Same-photo pair must be blocked'
  );
  assert.ok(
    !pairs.some((p) => (p.targetClusterId === 'c0' && p.sourceClusterId === 'c1') || (p.targetClusterId === 'c1' && p.sourceClusterId === 'c0')),
    'cannotLink pair must be blocked'
  );
  // Check two named clusters (c1 and c2? c0 & c1 are blocked, so mark c2 named too to verify doubtful tag)
  result.clusters[2].is_named = true;
  result.clusters[2].name = 'Named 2';
  const withDoubtful = findSuggestedClusterMerges(result, 0.45, Infinity, {
    mustLink: [],
    cannotLink: [['k0', 'k1']],
  });
  const namedPair = withDoubtful.find(
    (p) => (p.targetClusterId === 'c1' && p.sourceClusterId === 'c2') || (p.targetClusterId === 'c2' && p.sourceClusterId === 'c1')
  );
  assert.ok(namedPair?.doubtful, 'Two named groups should be marked doubtful');
});

test('runMergeAllFixedPoint completes follow-up merges, honors excluded pairs, and guards same-photo conflicts', async () => {
  const { runMergeAllFixedPoint, clusterPairId } = await import('../utils/suspiciousMatches');
  const norm = (v: number[]) => {
    const n = Math.hypot(...v);
    return v.map((x) => x / n);
  };
  // Chain: c1 ~ c2, c2 ~ c3, plus c4 unticked against all, and c5 shares /p1.jpg with c1
  const e1 = norm([1, 0, 0, 0]);
  const e2 = norm([0.92, 0.39, 0, 0]);
  const e3 = norm([0.85, 0.52, 0, 0]);
  const e4 = norm([0.82, 0.57, 0, 0]);

  const allFaces: EngineFaceObservation[] = [
    { face_id: 'f1', constraint_key: 'k1', photo_path: '/p1.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: e1 },
    { face_id: 'f2', constraint_key: 'k2', photo_path: '/p2.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: e2 },
    { face_id: 'f3', constraint_key: 'k3', photo_path: '/p3.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: e3 },
    { face_id: 'f4', constraint_key: 'k4', photo_path: '/p4.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: e4 },
    { face_id: 'f5', constraint_key: 'k5', photo_path: '/p1.jpg', bbox: [120, 0, 220, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: e1 },
  ];

  const initial: EngineImportResult = {
    input_dir: '/src',
    output_dir: '/out',
    similarity_threshold: 0.45,
    total_images_scanned: 4,
    clusters: [
      { cluster_id: 'c1', name: 'Alice', is_named: true, face_ids: ['f1'], centroid: e1 },
      { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['f2'], centroid: e2 },
      { cluster_id: 'c3', name: 'Person 3', is_named: false, face_ids: ['f3'], centroid: e3 },
      { cluster_id: 'c4', name: 'Person 4', is_named: false, face_ids: ['f4'], centroid: e4 },
      { cluster_id: 'c5', name: 'Person 5', is_named: false, face_ids: ['f5'], centroid: e1 },
    ],
    all_faces: allFaces,
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };

  // Exclude c4 from merging with every other cluster so unticked pair stays separate
  const excluded = new Set([
    clusterPairId('c1', 'c4'),
    clusterPairId('c2', 'c4'),
    clusterPairId('c3', 'c4'),
    clusterPairId('c5', 'c4'),
  ]);
  const outcome = runMergeAllFixedPoint(initial, 0.45, { excludedPairIds: excluded });
  assert.ok(outcome.totalMerges >= 2, `Expected >=2 merges, got ${outcome.totalMerges}`);
  assert.equal(outcome.peopleBefore, 5);
  assert.equal(outcome.peopleAfter, 3, 'Expected c1+c2+c3, excluded c4, and same-photo-blocked c5');
  assert.ok(outcome.result.clusters.some((c) => c.face_ids.length === 1 && c.face_ids[0] === 'f4'), 'Excluded c4 must stay separate');
  for (const c of outcome.result.clusters) {
    const paths = c.face_ids.map((id) => allFaces.find((f) => f.face_id === id)!.photo_path);
    assert.equal(new Set(paths).size, paths.length, 'No cluster may ever contain two faces from /p1.jpg');
  }
  assert.ok(outcome.constraintRecords.length >= 2);
});

test('clusterByAverageLink Stage 2 never assigns two blurry faces from the same photo to one person', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const faces: EngineFaceObservation[] = [
    { face_id: 'a1', photo_path: '/clear.jpg', bbox: [0, 0, 140, 140], det_score: 0.96, blur_score: 240, face_size_px: 140, embedding: basis(0) },
    { face_id: 'b1', photo_path: '/group_blur.jpg', bbox: [10, 10, 90, 90], det_score: 0.55, blur_score: 22, face_size_px: 70, embedding: basis(0) },
    { face_id: 'b2', photo_path: '/group_blur.jpg', bbox: [120, 10, 200, 90], det_score: 0.58, blur_score: 25, face_size_px: 72, embedding: basis(0) },
  ];
  const res = clusterByAverageLink(faces, 0.45);
  assert.equal(res.clusters.length, 1);
  assert.equal(res.clusters[0].face_ids.length, 2, 'Only one of the two same-photo blurry faces may join the person');
  assert.equal(res.review.length, 1, 'Second same-photo blurry face must remain in Review');
  const paths = res.clusters[0].face_ids.map((id) => faces.find((f) => f.face_id === id)!.photo_path);
  assert.equal(new Set(paths).size, paths.length, 'No duplicate photo_path allowed in any cluster');
});

test('isSideOrProfileFace detects frontal vs strongly turned side faces from landmarks', async () => {
  const { isSideOrProfileFace, estimateFaceYawRatio } = await import('./facenestEngine');
  const frontal: EngineFaceObservation = {
    face_id: 'fr',
    photo_path: '/fr.jpg',
    bbox: [0, 0, 100, 100],
    det_score: 0.95,
    blur_score: 200,
    face_size_px: 100,
    landmarks_5: [[30, 40], [70, 40], [50, 58], [35, 76], [65, 76]],
    embedding: basis(0),
  };
  const side: EngineFaceObservation = {
    face_id: 'sd',
    photo_path: '/sd.jpg',
    bbox: [0, 0, 100, 100],
    det_score: 0.92,
    blur_score: 200,
    face_size_px: 100,
    landmarks_5: [[25, 40], [55, 40], [62, 58], [30, 76], [52, 76]],
    embedding: basis(0),
  };
  assert.ok(estimateFaceYawRatio(frontal.landmarks_5) < 0.1);
  assert.equal(isSideOrProfileFace(frontal), false);
  assert.ok(estimateFaceYawRatio(side.landmarks_5) > 0.35);
  assert.equal(isSideOrProfileFace(side), true);
});

test('getReviewTopSuggestions returns top 3 ranked matches excluding same-photo and cannotLink clusters', async () => {
  const { getReviewTopSuggestions } = await import('../utils/suspiciousMatches');
  const allFaces: EngineFaceObservation[] = [
    { face_id: 'f1', constraint_key: 'k1', photo_path: '/p1.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [1, 0, 0, 0] },
    { face_id: 'f2', constraint_key: 'k2', photo_path: '/shared.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [0.99, 0.1, 0, 0] },
    { face_id: 'f3', constraint_key: 'k3', photo_path: '/p3.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [0.85, 0.52, 0, 0] },
    { face_id: 'f4', constraint_key: 'k4', photo_path: '/p4.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [0.7, 0.71, 0, 0] },
    { face_id: 'f5', constraint_key: 'k5', photo_path: '/p5.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [0.5, 0.86, 0, 0] },
    { face_id: 'rv', constraint_key: 'krv', photo_path: '/shared.jpg', bbox: [120, 0, 220, 100], det_score: 0.5, blur_score: 20, face_size_px: 60, embedding: [0.98, 0.2, 0, 0] },
  ];
  const clusters = [
    { cluster_id: 'c1', name: 'Blocked CannotLink', is_named: true, face_ids: ['f1'], centroid: [1, 0, 0, 0] },
    { cluster_id: 'c2', name: 'Blocked SamePhoto', is_named: true, face_ids: ['f2'], centroid: [0.99, 0.1, 0, 0] },
    { cluster_id: 'c3', name: 'Best Valid', is_named: true, face_ids: ['f3'], centroid: [0.85, 0.52, 0, 0] },
    { cluster_id: 'c4', name: 'Second Valid', is_named: true, face_ids: ['f4'], centroid: [0.7, 0.71, 0, 0] },
    { cluster_id: 'c5', name: 'Third Valid', is_named: true, face_ids: ['f5'], centroid: [0.5, 0.86, 0, 0] },
  ];
  const suggestions = getReviewTopSuggestions(allFaces[5], clusters, allFaces, 3, {
    mustLink: [],
    cannotLink: [['krv', 'k1']],
  });
  assert.equal(suggestions.length, 3);
  assert.deepEqual(
    suggestions.map((s) => s.clusterId),
    ['c3', 'c4', 'c5']
  );
});

test('mergeEngineClusters recomputes weighted centroid from all_faces embeddings', () => {
  const base: EngineImportResult = {
    input_dir: '/src',
    output_dir: '/out',
    similarity_threshold: 0.45,
    total_images_scanned: 3,
    clusters: [
      { cluster_id: 'p1', name: 'Alice', is_named: true, face_ids: ['f1', 'f2'], centroid: [1, 0, 0, 0] },
      { cluster_id: 'p2', name: 'Person 2', is_named: false, face_ids: ['f3'], centroid: [0, 1, 0, 0] },
    ],
    all_faces: [
      { face_id: 'f1', photo_path: '/a.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [1, 0, 0, 0] },
      { face_id: 'f2', photo_path: '/b.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [1, 0, 0, 0] },
      { face_id: 'f3', photo_path: '/c.jpg', bbox: [0, 0, 100, 100], det_score: 0.95, blur_score: 200, face_size_px: 120, embedding: [0, 1, 0, 0] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };
  const merged = mergeEngineClusters(base, 'p1', 'p2');
  const c = merged.clusters[0];
  const expectedNorm = Math.hypot(2, 1);
  assert.ok(Math.abs(c.centroid[0] - 2 / expectedNorm) < 1e-6);
  assert.ok(Math.abs(c.centroid[1] - 1 / expectedNorm) < 1e-6);
});

test('clusterByAverageLink accepts softer faces into existing groups and sends lone blurry/tiny faces to Review', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const faces: EngineFaceObservation[] = [
    // Clear anchor face for Person 1
    { face_id: 'sharp1', photo_path: '/p1.jpg', bbox: [0, 0, 120, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: basis(0) },
    // Soft/small face matching Person 1 -> allowed into Stage 1 & grouped with Person 1
    { face_id: 'soft_match', photo_path: '/p2.jpg', bbox: [0, 0, 38, 38], det_score: 0.62, blur_score: 20, face_size_px: 38, embedding: basis(0) },
    // Lone blurry face -> must go to Review, NOT a new person folder
    { face_id: 'lone_blur', photo_path: '/p3.jpg', bbox: [0, 0, 90, 90], det_score: 0.72, blur_score: 25, face_size_px: 90, embedding: basis(1) },
    // Lone tiny face -> must go to Review, NOT a new person folder
    { face_id: 'lone_tiny', photo_path: '/p4.jpg', bbox: [0, 0, 38, 38], det_score: 0.72, blur_score: 120, face_size_px: 38, embedding: basis(2) },
    // Sharp solo portrait -> must keep its own person folder
    { face_id: 'sharp_solo', photo_path: '/p5.jpg', bbox: [0, 0, 100, 100], det_score: 0.90, blur_score: 120, face_size_px: 100, embedding: basis(3) },
  ];
  const res = clusterByAverageLink(faces, 0.34, 0.60, 15.0, 36.0);
  assert.equal(res.clusters.length, 2);
  const p1 = res.clusters.find((c) => c.face_ids.includes('sharp1'));
  const solo = res.clusters.find((c) => c.face_ids.includes('sharp_solo'));
  assert.ok(p1, 'Anchor cluster must exist');
  assert.ok(p1.face_ids.includes('soft_match'), 'Soft/small matching face should join Person 1');
  assert.ok(solo, 'Sharp solo portrait should keep its own cluster');
  assert.deepEqual(
    res.review.map((f) => f.face_id).sort(),
    ['lone_blur', 'lone_tiny']
  );
});

test('clusterByAverageLink Stage 2 keeps very blurry borderline faces in Review to avoid mixing people', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const borderline = [0.32, Math.sqrt(1 - 0.32 * 0.32), ...Array(510).fill(0)];
  const strong = [0.42, Math.sqrt(1 - 0.42 * 0.42), ...Array(510).fill(0)];
  const faces: EngineFaceObservation[] = [
    { face_id: 'a1', photo_path: '/a1.jpg', bbox: [0, 0, 120, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: basis(0) },
    { face_id: 'a2', photo_path: '/a2.jpg', bbox: [0, 0, 120, 120], det_score: 0.94, blur_score: 170, face_size_px: 118, embedding: basis(0) },
    { face_id: 'vblur_border', photo_path: '/b.jpg', bbox: [0, 0, 60, 60], det_score: 0.78, blur_score: 8, face_size_px: 60, embedding: borderline },
    { face_id: 'vblur_strong', photo_path: '/c.jpg', bbox: [0, 0, 60, 60], det_score: 0.78, blur_score: 8, face_size_px: 60, embedding: strong },
  ];
  const res = clusterByAverageLink(faces, 0.34, 0.60, 15.0, 36.0);
  const p1 = res.clusters.find((c) => c.face_ids.includes('a1'));
  assert.ok(p1);
  assert.ok(!p1.face_ids.includes('vblur_border'), 'Very blurry face at 0.32 should stay in Review');
  assert.ok(p1.face_ids.includes('vblur_strong'), 'Very blurry face at 0.42 should join Person 1');
  assert.ok(res.review.some((f) => f.face_id === 'vblur_border'));
});

test('separateOthersFromClusters moves one-off background faces to Others while keeping recurring people and clear solo portraits', async () => {
  const { separateOthersFromClusters } = await import('./facenestEngine');
  const allFaces: EngineFaceObservation[] = [
    { face_id: 'p1_a', photo_path: '/group.jpg', bbox: [0, 0, 120, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: basis(0) },
    { face_id: 'p1_b', photo_path: '/solo1.jpg', bbox: [0, 0, 120, 120], det_score: 0.94, blur_score: 175, face_size_px: 118, embedding: basis(0) },
    // One-off background face inside a multi-face photo -> Others
    { face_id: 'bg_one', photo_path: '/group.jpg', bbox: [200, 0, 290, 90], det_score: 0.9, blur_score: 140, face_size_px: 90, embedding: basis(1) },
    // Small one-off distant face -> Others
    { face_id: 'small_one', photo_path: '/street.jpg', bbox: [0, 0, 55, 55], det_score: 0.88, blur_score: 110, face_size_px: 55, embedding: basis(2) },
    // Large clear solo portrait -> kept as Person
    { face_id: 'solo_clear', photo_path: '/portrait.jpg', bbox: [0, 0, 160, 160], det_score: 0.96, blur_score: 210, face_size_px: 160, embedding: basis(3) },
    // Explicitly named singleton -> kept as Person
    { face_id: 'named_one', photo_path: '/named.jpg', bbox: [0, 0, 60, 60], det_score: 0.9, blur_score: 140, face_size_px: 60, embedding: basis(4) },
  ];
  const clusters = [
    { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['p1_a', 'p1_b'], centroid: basis(0) },
    { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['bg_one'], centroid: basis(1) },
    { cluster_id: 'c3', name: 'Person 3', is_named: false, face_ids: ['small_one'], centroid: basis(2) },
    { cluster_id: 'c4', name: 'Person 4', is_named: false, face_ids: ['solo_clear'], centroid: basis(3) },
    { cluster_id: 'c5', name: 'Asha', is_named: true, face_ids: ['named_one'], centroid: basis(4) },
  ];
  const out = separateOthersFromClusters(clusters, allFaces);
  assert.deepEqual(
    out.others.map((f) => f.face_id).sort(),
    ['bg_one', 'small_one']
  );
  assert.equal(out.clusters.length, 3);
  assert.ok(out.clusters.some((c) => c.name === 'Asha' && c.is_named));
  assert.ok(out.clusters.some((c) => c.face_ids.includes('solo_clear')));
});

test('resolveScanSettings handles all 16 combinations of scan toggles consistently', async () => {
  const { resolveScanSettings } = await import('../utils/browserFaceClient');
  for (const fastMode of [false, true]) {
    for (const retryCloseup of [false, true]) {
      for (const crowdMode of [false, true]) {
        for (const speedProfile of ['responsive', 'fast'] as const) {
          const s = resolveScanSettings({ fastMode, retryCloseup, crowdMode, speedProfile, isLowRamDevice: false });
          assert.equal(s.fastMode, fastMode);
          assert.equal(s.retryCloseup, retryCloseup);
          assert.equal(s.crowdMode, crowdMode);
          assert.equal(s.speedProfile, speedProfile);
          if (crowdMode) {
            assert.ok(s.inputSize >= 480, 'Crowd mode must keep detector resolution >= 480');
            assert.ok(s.decodeMaxSide >= 1400, 'Crowd mode must keep decode size >= 1400 for tiling');
            assert.equal(s.detScoreThreshold, 0.36);
          } else if (fastMode) {
            assert.equal(s.inputSize, 320);
            assert.equal(s.decodeMaxSide, 640);
          }
        }
      }
    }
  }
});

test('sharedFaceCacheKey and getCandidateCacheKeys share scans between Sort and Find People on v8', async () => {
  const { sharedFaceCacheKey, getCandidateCacheKeys } = await import('../utils/browserFaceClient');
  const hash = 'abc123def456';
  const sortKey = sharedFaceCacheKey(hash, 640, 'mbf', false);
  const findKey = sharedFaceCacheKey(hash, 640, 'mbf', false);
  assert.equal(sortKey, findKey);
  assert.ok(sortKey.endsWith(':v8'));
  assert.ok(
    !getCandidateCacheKeys(hash, 640, 'mbf', false).includes(sharedFaceCacheKey(hash, 320, 'mbf', false)),
    'A full-resolution scan must not reuse a low-resolution Fast scan'
  );

  const cands = getCandidateCacheKeys(hash, 480, 'mbf', false);
  assert.equal(cands[0], sharedFaceCacheKey(hash, 480, 'mbf', false));
  assert.ok(cands.includes(sharedFaceCacheKey(hash, 640, 'mbf', false)), 'Should reuse higher-res 640px Sort scan in 480px Find People');
  assert.ok(cands.includes(sharedFaceCacheKey(hash, 480, 'mbf', true)), 'Non-crowd scan should reuse higher-recall crowd scan');
  assert.ok(cands.includes(`${hash}:480:mbf:std:v5`), 'Should still read non-empty v5 entries');
  assert.ok(cands.includes(`${hash}:480:mbf:std:v4`), 'Should still read non-empty v4 entries');
  assert.ok(cands.includes(`${hash}:480:mbf:std:cpu3`), 'Should still read legacy Sort cache');
  assert.ok(cands.includes(`${hash}:480:mbf:std:fp1`), 'Should still read legacy Find People cache');

  const crowdCands = getCandidateCacheKeys(hash, 640, 'mbf', true);
  assert.ok(!crowdCands.includes(`${hash}:640:mbf:std:v8`), 'Crowd mode must not silently reuse lower-recall standard scan');
});

test('matchResumedItems skips finished items after reload by id, relPath, or name', async () => {
  const { matchResumedItems } = await import('../utils/browserFaceClient');
  const reselected = [
    { id: 'img_new_0_a.jpg', relPath: 'trip/a.jpg', name: 'a.jpg' },
    { id: 'img_1_b.jpg', relPath: 'trip/b.jpg', name: 'b.jpg' },
    { id: 'img_2_c.jpg', relPath: 'trip/c.jpg', name: 'c.jpg' },
    { id: 'img_3_d.jpg', relPath: 'other/d.jpg', name: 'd.jpg' },
  ];
  const res = matchResumedItems(
    reselected,
    ['img_0_a.jpg', 'img_1_b.jpg'],
    [
      { id: 'img_0_a.jpg', relPath: 'trip/a.jpg', name: 'a.jpg' },
      { id: 'img_1_b.jpg', relPath: 'trip/b.jpg', name: 'b.jpg' },
      { id: 'old_d', relPath: 'folder/d.jpg', name: 'd.jpg' },
    ]
  );
  assert.deepEqual(
    res.pendingItems.map((it) => it.name),
    ['c.jpg']
  );
  assert.equal(res.matchedCompletedIds.size, 3);
});

test('shouldTrustCachedFaceEntry never trusts empty [] from v5, v4, legacy, unverified v6, or lower-res keys', async () => {
  const { sharedFaceCacheKey, shouldTrustCachedFaceEntry } = await import('../utils/browserFaceClient');
  const hash = 'deadbeef01';
  const req640 = sharedFaceCacheKey(hash, 640, 'mbf', false);
  const req480 = sharedFaceCacheKey(hash, 480, 'mbf', false);
  const validFace = [{ det_score: 0.92, embedding: [0.6, 0.8] }];

  // Empty [] from unverified v6 key must NEVER be trusted
  assert.equal(shouldTrustCachedFaceEntry(req640, req640, [], false), false);
  // Empty [] from verified v6 exact key IS trusted
  assert.equal(shouldTrustCachedFaceEntry(req640, req640, [], true), true);
  // Empty [] from v5 (which used hue tint rejection), v4, or legacy keys must NEVER be trusted
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:v5`, [], true), false);
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:v4`, [], true), false);
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:cpu3`, [], true), false);
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:fp1`, [], true), false);
  // Empty [] from lower-resolution pass (320 or 480 for 640) must NEVER be trusted
  assert.equal(shouldTrustCachedFaceEntry(req640, sharedFaceCacheKey(hash, 320, 'mbf', false), [], true), false);
  assert.equal(shouldTrustCachedFaceEntry(req640, req480, [], true), false);
  // Empty [] from verified higher-res or crowd v6 pass IS safe
  assert.equal(shouldTrustCachedFaceEntry(req480, req640, [], true), true);
  assert.equal(shouldTrustCachedFaceEntry(req640, sharedFaceCacheKey(hash, 640, 'mbf', true), [], true), true);
  // Crowd mode must not accept empty result from standard mode
  assert.equal(shouldTrustCachedFaceEntry(sharedFaceCacheKey(hash, 640, 'mbf', true), req640, [], true), false);
  // Valid non-empty face hit can still be reused from v5, v4, or legacy keys
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:v5`, validFace, false), true);
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:v4`, validFace, false), true);
  assert.equal(shouldTrustCachedFaceEntry(req640, `${hash}:640:mbf:std:cpu3`, validFace, false), true);
  // Invalid embeddings are always rejected
  assert.equal(shouldTrustCachedFaceEntry(req640, req640, [{ det_score: 0.9, embedding: [0, 0] }], true), false);
});

test('splitFaceToNewCluster assigns the smallest unused consecutive Person N label', () => {
  const base = {
    run_id: 'r1',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.45,
    match_threshold: 0.45,
    total_images_scanned: 3,
    model_name: 'test',
    provider: 'WASM',
    cache_hits: 0,
    images_per_sec: 1,
    elapsed_seconds: 1,
    clusters: [
      { cluster_id: 'p1', name: 'Person 1', is_named: false, face_ids: ['f1', 'f2'], centroid: [1, 0] },
      { cluster_id: 'p3', name: 'Person 3', is_named: false, face_ids: ['f3'], centroid: [0, 1] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };
  const next = splitFaceToNewCluster(base, 'p1', 'f2');
  const created = next.clusters.find((c) => c.face_ids.includes('f2'));
  assert.equal(created?.name, 'Person 2');
});

test('resolveScanSettings guarantees identical detection parameters on phone and PC', async () => {
  const { resolveScanSettings } = await import('../utils/browserFaceClient');
  for (const fastMode of [false, true]) {
    for (const retryCloseup of [false, true]) {
      for (const crowdMode of [false, true]) {
        for (const speedProfile of ['responsive', 'fast'] as const) {
          const pc = resolveScanSettings({ fastMode, retryCloseup, crowdMode, speedProfile, isLowRamDevice: false });
          const phone = resolveScanSettings({ fastMode, retryCloseup, crowdMode, speedProfile, isLowRamDevice: true });
          assert.equal(phone.inputSize, pc.inputSize);
          assert.equal(phone.decodeMaxSide, pc.decodeMaxSide);
          assert.equal(phone.detScoreThreshold, pc.detScoreThreshold);
        }
      }
    }
  }
});

test('computeAllRankedShots ranks ALL photos per person with 6-factor breakdown', async () => {
  const { computeAllRankedShots } = await import('../utils/scrfdMath');
  const res = {
    run_id: 'r',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.42,
    match_threshold: 0.42,
    total_images_scanned: 3,
    model_name: 'm',
    provider: 'WASM',
    cache_hits: 0,
    images_per_sec: 1,
    elapsed_seconds: 1,
    all_faces: [
      { face_id: 'f1', photo_path: 'blurry.jpg', bbox: [0, 0, 50, 50], bbox_norm: [0.05, 0.05, 0.15, 0.15] as [number, number, number, number], det_score: 0.65, blur_score: 20, face_size_px: 50, embedding: [1, 0] },
      { face_id: 'f2', photo_path: 'sharp.jpg', bbox: [0, 0, 180, 180], bbox_norm: [0.3, 0.25, 0.7, 0.65] as [number, number, number, number], det_score: 0.96, blur_score: 210, face_size_px: 180, embedding: [1, 0] },
      { face_id: 'f3', photo_path: 'mid.jpg', bbox: [0, 0, 110, 110], bbox_norm: [0.2, 0.2, 0.45, 0.45] as [number, number, number, number], det_score: 0.85, blur_score: 110, face_size_px: 110, embedding: [1, 0] },
    ],
    clusters: [{ cluster_id: 'p1', name: 'Asha', is_named: true, face_ids: ['f1', 'f2', 'f3'], centroid: [1, 0] }],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };
  const ranked = computeAllRankedShots(res);
  assert.equal(ranked.length, 1);
  assert.equal(ranked[0].shots.length, 3);
  assert.equal(ranked[0].shots[0].photo_path, 'sharp.jpg');
  assert.equal(ranked[0].shots[2].photo_path, 'blurry.jpg');
  const bd = ranked[0].shots[0].breakdown;
  assert.ok(bd);
  for (const key of ['sharpness', 'openEyes', 'smile', 'pose', 'light', 'framing', 'total'] as const) {
    assert.ok(Number.isFinite(bd[key]) && bd[key] >= 0 && bd[key] <= 1);
  }
});

test('computePhotoTimelineByDate groups items by filename date descending with people names', async () => {
  const { computePhotoTimelineByDate } = await import('../utils/scrfdMath');
  const buckets = computePhotoTimelineByDate(
    [
      { id: 'p1', name: 'IMG_20230105_120000.jpg' },
      { id: 'p2', name: 'IMG_20240615_093000.jpg' },
      { id: 'p3', name: '2024-06-15_evening.jpg' },
      { id: 'p4', name: 'random.jpg' },
    ],
    {
      run_id: 'r',
      input_dir: 'in',
      output_dir: 'out',
      similarity_threshold: 0.42,
      match_threshold: 0.42,
      total_images_scanned: 4,
      model_name: 'm',
      provider: 'WASM',
      cache_hits: 0,
      images_per_sec: 1,
      elapsed_seconds: 1,
      all_faces: [
        { face_id: 'f1', photo_path: 'p2', bbox: [0, 0, 100, 100], det_score: 0.9, blur_score: 100, face_size_px: 100, embedding: [1, 0] },
        { face_id: 'f2', photo_path: 'p1', bbox: [0, 0, 100, 100], det_score: 0.9, blur_score: 100, face_size_px: 100, embedding: [0, 1] },
      ],
      clusters: [
        { cluster_id: 'c1', name: 'Asha', is_named: true, face_ids: ['f1'], centroid: [1, 0] },
        { cluster_id: 'c2', name: 'Ravi', is_named: true, face_ids: ['f2'], centroid: [0, 1] },
      ],
      review_faces: [],
      no_face_paths: [],
      unreadable_files: [],
      copy_actions: [],
    }
  );
  assert.equal(buckets[0].dateKey, '2024-06-15');
  assert.equal(buckets[0].photoCount, 2);
  assert.deepEqual(buckets[0].peopleNames, ['Asha']);
  assert.equal(buckets[1].dateKey, '2023-01-05');
  assert.deepEqual(buckets[1].peopleNames, ['Ravi']);
  assert.equal(buckets[2].dateKey, 'Unknown date');
});

test('moveAllFlaggedFaces exposes blockedMoves and forceMoveFaceIntoCluster allows photo-in-photo override', async () => {
  const { moveAllFlaggedFaces, forceMoveFaceIntoCluster } = await import('../utils/suspiciousMatches');
  const base = {
    run_id: 'r',
    input_dir: 'in',
    output_dir: 'out',
    similarity_threshold: 0.42,
    match_threshold: 0.42,
    total_images_scanned: 1,
    model_name: 'm',
    provider: 'WASM',
    cache_hits: 0,
    images_per_sec: 1,
    elapsed_seconds: 1,
    all_faces: [
      { face_id: 'f_live', photo_path: 'frame.jpg', bbox: [0, 0, 100, 100], det_score: 0.9, blur_score: 120, face_size_px: 100, embedding: [1, 0] },
      { face_id: 'f_print', photo_path: 'frame.jpg', bbox: [120, 0, 220, 100], det_score: 0.9, blur_score: 100, face_size_px: 100, embedding: [0.95, 0.31] },
    ],
    clusters: [
      { cluster_id: 'c1', name: 'Asha', is_named: true, face_ids: ['f_live'], centroid: [1, 0] },
      { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['f_print'], centroid: [0.95, 0.31] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
  };
  const outcome = moveAllFlaggedFaces(base, [
    {
      faceId: 'f_print',
      clusterId: 'c2',
      clusterName: 'Person 2',
      photoPath: 'frame.jpg',
      ownSimilarity: 0.2,
      closestOtherClusterId: 'c1',
      closestOtherClusterName: 'Asha',
      closestOtherSimilarity: 0.95,
      reason: 'closer to Asha',
    },
  ]);
  assert.equal(outcome.movedCount, 0);
  assert.equal(outcome.blockedMoves.length, 1);
  assert.equal(outcome.blockedMoves[0].existingFaceId, 'f_live');
  assert.equal(outcome.blockedMoves[0].targetClusterId, 'c1');

  const forced = forceMoveFaceIntoCluster(base, 'c2', 'c1', 'f_print');
  const c1 = forced.clusters.find((c) => c.cluster_id === 'c1');
  assert.ok(c1?.face_ids.includes('f_live'));
  assert.ok(c1?.face_ids.includes('f_print'));
});

test('isSupportedImage accepts .jfif and .jpe extensions', () => {
  assert.equal(isSupportedImage('portrait.jfif'), true);
  assert.equal(isSupportedImage('PORTRAIT.JFIF'), true);
  assert.equal(isSupportedImage('family.jpe'), true);
  assert.equal(isSupportedImage('family.JPE'), true);
});

test('clusterByAverageLink promotes clear solo portrait at 0.54, attaches unambiguous 0.46 match, and populates review_reasons', async () => {
  const { clusterByAverageLink } = await import('./facenestEngine');
  const faces: EngineFaceObservation[] = [
    { face_id: 'anchor', photo_path: '/a.jpg', bbox: [0, 0, 120, 120], det_score: 0.92, blur_score: 160, face_size_px: 120, embedding: basis(0) },
    // Strong unambiguous match with det_score 0.46 (< 0.50) must join existing person
    { face_id: 'low_match', photo_path: '/m.jpg', bbox: [0, 0, 90, 90], det_score: 0.46, blur_score: 80, face_size_px: 90, embedding: basis(0) },
    // Clear solo portrait with det_score 0.54 (old printed portrait) must become a Person folder
    { face_id: 'solo_print', photo_path: '/print.jpg', bbox: [0, 0, 110, 110], det_score: 0.54, blur_score: 65, face_size_px: 110, embedding: basis(1) },
    // Unmatched low-score small blurry face must go to Review with structured reasons
    { face_id: 'rv_face', photo_path: '/rv.jpg', bbox: [0, 0, 30, 30], det_score: 0.44, blur_score: 10, face_size_px: 30, embedding: basis(2) },
  ];
  const res = clusterByAverageLink(faces, 0.34, 0.52, 15.0, 36.0);
  const anchorCluster = res.clusters.find((c) => c.face_ids.includes('anchor'));
  const soloCluster = res.clusters.find((c) => c.face_ids.includes('solo_print'));
  assert.ok(anchorCluster?.face_ids.includes('low_match'), 'Strong unambiguous 0.46 match should join existing person');
  assert.ok(soloCluster, 'Clear solo portrait at det_score 0.54 should become a Person folder');
  const rv = res.review.find((f) => f.face_id === 'rv_face');
  assert.ok(rv, 'Low-score tiny blurry unmatched face should stay in Review');
  assert.ok(rv.review_reasons?.includes('low_score'));
  assert.ok(rv.review_reasons?.includes('blur'));
  assert.ok(rv.review_reasons?.includes('small'));
});

test('hasSamePhotoViolation stays false across autoMergeConfidentSplits even with 1 shared photo', async () => {
  const { autoMergeConfidentSplits, hasSamePhotoViolation } = await import('./facenestEngine');
  const norm = (v: number[]) => {
    const n = Math.hypot(...v);
    return v.map((x) => x / n);
  };
  const allFaces: EngineFaceObservation[] = [
    { face_id: 'a1', photo_path: '/p1.jpg', bbox: [0, 0, 120, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: norm([1, 0, 0, 0]) },
    { face_id: 'a2', photo_path: '/p2.jpg', bbox: [0, 0, 120, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: norm([0.99, 0.1, 0, 0]) },
    { face_id: 'b1', photo_path: '/p1.jpg', bbox: [180, 0, 300, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: norm([0.99, 0.08, 0, 0]) },
    { face_id: 'b2', photo_path: '/p3.jpg', bbox: [0, 0, 120, 120], det_score: 0.95, blur_score: 180, face_size_px: 120, embedding: norm([0.98, 0.14, 0, 0]) },
  ];
  const merged = autoMergeConfidentSplits(
    [
      { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['a1', 'a2'], centroid: norm([0.995, 0.05, 0, 0]) },
      { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['b1', 'b2'], centroid: norm([0.985, 0.11, 0, 0]) },
    ],
    allFaces,
    0.34
  );
  assert.equal(merged.mergedCount, 0, 'Must never merge clusters that share even 1 photo');
  assert.equal(hasSamePhotoViolation(merged.clusters, allFaces), false);
});

test('separateOthersFromClusters keeps clear main subject in a 2-face photo as a Person', async () => {
  const { separateOthersFromClusters } = await import('./facenestEngine');
  const allFaces: EngineFaceObservation[] = [
    { face_id: 'main', photo_path: '/two.jpg', bbox: [0, 0, 160, 160], det_score: 0.94, blur_score: 150, face_size_px: 160, embedding: basis(0) },
    { face_id: 'bg', photo_path: '/two.jpg', bbox: [220, 0, 290, 70], det_score: 0.85, blur_score: 90, face_size_px: 70, embedding: basis(1) },
  ];
  const out = separateOthersFromClusters(
    [
      { cluster_id: 'c1', name: 'Person 1', is_named: false, face_ids: ['main'], centroid: basis(0) },
      { cluster_id: 'c2', name: 'Person 2', is_named: false, face_ids: ['bg'], centroid: basis(1) },
    ],
    allFaces
  );
  assert.ok(out.clusters.some((c) => c.face_ids.includes('main')), 'Clear main subject must stay a Person');
  assert.ok(out.others.some((f) => f.face_id === 'bg'), 'Small secondary face should move to Others');
});

test('applyKnownPeopleNames lets a much better-matching cluster reclaim a weakly held remembered name', async () => {
  const { applyKnownPeopleNames } = await import('../utils/knownPeople');
  const known = [
    { id: 'k1', name: 'Riya', embedding: [1, 0, 0, 0], sampleCount: 3, updatedAt: 1 },
  ];
  const clusters = [
    // Weakly matched cluster already holding "Riya" (sim = 0.35 < 0.45)
    { cluster_id: 'c_weak', name: 'Riya', is_named: true, face_ids: ['f1'], centroid: [0.35, 0.936, 0, 0] },
    // Much stronger unnamed match for "Riya" (sim = 0.95)
    { cluster_id: 'c_strong', name: 'Person 2', is_named: false, face_ids: ['f2'], centroid: [0.95, 0.312, 0, 0] },
  ];
  const { clusters: mapped, matchedCount } = applyKnownPeopleNames(clusters, known, 0.52);
  assert.equal(matchedCount, 1);
  assert.equal(mapped.find((c) => c.cluster_id === 'c_strong')?.name, 'Riya');
  assert.equal(mapped.find((c) => c.cluster_id === 'c_weak')?.is_named, false);
  const names = mapped.map((c) => c.name.toLowerCase());
  assert.equal(new Set(names).size, names.length, 'No duplicate names allowed');
});


test('a cut-off ZIP recovers its complete entries and is flagged as incomplete', async () => {
  const { extractSafeZipFromBlob } = await import('../utils/zipSecurity');
  // Two stored entries, sizes only in trailing data descriptors, third entry cut mid-data.
  const entry = (name: string, body: Uint8Array) => {
    const n = new TextEncoder().encode(name);
    const head = new Uint8Array(30 + n.length);
    const hv = new DataView(head.buffer);
    hv.setUint32(0, 0x04034b50, true);
    hv.setUint16(6, 0x08, true);
    hv.setUint16(26, n.length, true);
    head.set(n, 30);
    const desc = new Uint8Array(16);
    const dv = new DataView(desc.buffer);
    dv.setUint32(0, 0x08074b50, true);
    dv.setUint32(8, body.length, true);
    dv.setUint32(12, body.length, true);
    return [head, body, desc];
  };
  const body = new Uint8Array(5000).map((_, i) => i % 251);
  const cut = entry('c.jpg', body);
  const zip = new Blob([...entry('a.jpg', body), ...entry('b.jpg', body), cut[0], body.slice(0, 100)] as BlobPart[]);
  const res = await extractSafeZipFromBlob(zip, ['images'], { skipStorageCheck: true });
  assert.equal(res.truncated, true);
  assert.deepEqual(res.files.map((f) => f.name), ['a.jpg', 'b.jpg']);
  assert.deepEqual(res.files[1].data, body);
  await assert.rejects(() => extractSafeZipFromBlob(new Blob([new Uint8Array(200)]), ['images']));
});
