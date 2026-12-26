import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyPersonFeedback,
  assessFaceQuality,
  buildFindPeopleCsv,
  categorizeFindResults,
  computeVideoTimeRanges,
  formatTimecode,
  matchFacesInSourceToPeople,
  rematchAllSources,
  scoreFaceAgainstPerson,
  type FindDetectedFace,
  type FindPerson,
  type FindSearchSourceItem,
} from './findPeopleEngine';

function unitVec(vals: number[]): number[] {
  const n = Math.hypot(...vals);
  return n > 0 ? vals.map((v) => v / n) : vals;
}

function makePerson(id: string, name: string, refs: number[][]): FindPerson {
  return {
    id,
    name,
    references: refs.map((embedding, idx) => ({
      id: `${id}_r${idx}`,
      fileName: `${name}_${idx}.jpg`,
      embedding: unitVec(embedding),
      bboxNorm: [0.2, 0.2, 0.6, 0.6],
      blurScore: 180,
      faceSizePx: 140,
      detScore: 0.96,
      isBlurry: false,
      isSmall: false,
      isSide: false,
      warnings: [],
    })),
    confirmedEmbeddings: [],
    rejectedEmbeddings: [],
    createdAt: 1,
  };
}

test('assessFaceQuality warns on blurry, small, and side faces', () => {
  const clear = assessFaceQuality({
    blurScore: 180,
    faceSizePx: 130,
    detScore: 0.95,
    landmarks_5: [[30, 40], [70, 40], [50, 58], [35, 76], [65, 76]],
  });
  assert.equal(clear.isBlurry, false);
  assert.equal(clear.isSmall, false);
  assert.equal(clear.isSide, false);
  assert.equal(clear.warnings.length, 0);

  const hard = assessFaceQuality({
    blurScore: 22,
    faceSizePx: 32,
    detScore: 0.55,
    landmarks_5: [[25, 40], [55, 40], [62, 58], [30, 76], [52, 76]],
  });
  assert.equal(hard.isBlurry, true);
  assert.equal(hard.isSmall, true);
  assert.equal(hard.isSide, true);
  assert.ok(hard.warnings.length >= 2);
});

test('matchFacesInSourceToPeople never assigns two faces in one image to the same person', () => {
  const alice = makePerson('alice', 'Alice', [[1, 0, 0, 0]]);
  const src: FindSearchSourceItem = {
    id: 'img_1',
    sourceKind: 'image',
    fileName: 'group.jpg',
    relPath: 'group.jpg',
  };
  const faces: FindDetectedFace[] = [
    { faceIndex: 0, bboxNorm: [0.1, 0.1, 0.3, 0.4], detScore: 0.95, blurScore: 200, faceSizePx: 120, embedding: unitVec([0.99, 0.1, 0, 0]) },
    { faceIndex: 1, bboxNorm: [0.5, 0.1, 0.7, 0.4], detScore: 0.94, blurScore: 190, faceSizePx: 118, embedding: unitVec([0.95, 0.31, 0, 0]) },
  ];

  const matches = matchFacesInSourceToPeople(src, faces, [alice]);
  assert.equal(matches.length, 1, 'Only the strongest matching face in a photo may be assigned to Alice');
  assert.equal(matches[0].faceIndex, 0);
  assert.equal(matches[0].status, 'confident');
});

test('multi-reference matching blends best reference and top-2 mean and puts blurry borderline matches in Possible', () => {
  const bob = makePerson('bob', 'Bob', [
    [1, 0, 0, 0],
    [0.92, 0.39, 0, 0],
  ]);
  const src: FindSearchSourceItem = {
    id: 'img_blur',
    sourceKind: 'image',
    fileName: 'blur_bob.jpg',
    relPath: 'blur_bob.jpg',
  };
  const blurryFace: FindDetectedFace = {
    faceIndex: 0,
    bboxNorm: [0.2, 0.2, 0.4, 0.5],
    detScore: 0.65,
    blurScore: 25,
    faceSizePx: 60,
    embedding: unitVec([0.28, 0.96, 0, 0]),
  };
  const scored = scoreFaceAgainstPerson(blurryFace.embedding, bob);
  assert.ok(scored.rawScore > 0.5 && scored.rawScore < 0.58, `Expected score in (0.5, 0.58), got ${scored.rawScore}`);

  // Even at confidentThreshold 0.52, a blurry face at ~0.56 goes into Possible (hard-face margin requires >=0.58)
  const matches = matchFacesInSourceToPeople(src, [blurryFace], [bob], { confidentThreshold: 0.52 });
  assert.equal(matches.length, 1);
  assert.equal(matches[0].status, 'possible');
  assert.ok(matches[0].reasonTags.includes('Blurry'));
});

test('feedback learning boosts confirmed embeddings and penalizes rejected false positives', () => {
  const base = makePerson('p1', 'Priya', [[1, 0, 0, 0]]);
  const falsePos = unitVec([0.46, 0.89, 0, 0]);
  const before = scoreFaceAgainstPerson(falsePos, base);
  const afterReject = applyPersonFeedback(base, falsePos, 'rejected');
  const afterScore = scoreFaceAgainstPerson(falsePos, afterReject);
  assert.ok(afterScore.score < before.score - 0.15, 'Rejected face should be strongly penalized');

  const trueNewAngle = unitVec([0.42, 0, 0.91, 0]);
  const beforeConfirm = scoreFaceAgainstPerson(trueNewAngle, base);
  const afterConfirm = applyPersonFeedback(base, trueNewAngle, 'confirmed');
  const afterConfirmScore = scoreFaceAgainstPerson(trueNewAngle, afterConfirm);
  assert.ok(afterConfirmScore.score > beforeConfirm.score + 0.3, 'Confirmed new angle should boost future score');
});

test('computeVideoTimeRanges groups consecutive detections and formatTimecode formats MM:SS and HH:MM:SS', () => {
  assert.equal(formatTimecode(12), '00:12');
  assert.equal(formatTimecode(125), '02:05');
  assert.equal(formatTimecode(3725), '1:02:05');

  const alice = makePerson('alice', 'Alice', [[1, 0, 0, 0]]);
  const scanned = [0, 0.5, 1.0, 12.0, 12.5, 13.0].map((t) => ({
    sourceItem: {
      id: `v1_${t}`,
      sourceKind: 'video-frame' as const,
      fileName: `trip_${t}.jpg`,
      relPath: 'trip.mp4',
      videoId: 'v1',
      videoFileName: 'trip.mp4',
      timestampSeconds: t,
    },
    faces: [
      {
        faceIndex: 0,
        bboxNorm: [0.3, 0.2, 0.5, 0.5] as [number, number, number, number],
        detScore: 0.95,
        blurScore: 180,
        faceSizePx: 110,
        embedding: unitVec([1, 0, 0, 0]),
      },
    ],
  }));

  const matches = rematchAllSources(scanned, [alice]);
  const ranges = computeVideoTimeRanges(matches, 'alice', 1.6);
  assert.equal(ranges.length, 2);
  assert.equal(ranges[0].startSeconds, 0);
  assert.equal(ranges[0].endSeconds, 1.0);
  assert.equal(ranges[0].frameCount, 3);
  assert.equal(ranges[1].startSeconds, 12.0);
  assert.equal(ranges[1].endSeconds, 13.0);
});

test('categorizeFindResults separates Confident, Possible, and Not found; CSV escapes properly', () => {
  const alice = makePerson('alice', 'Alice, MD', [[1, 0, 0, 0]]);
  const bob = makePerson('bob', 'Bob', [[0, 1, 0, 0]]);
  const carol = makePerson('carol', 'Carol', [[0, 0, 1, 0]]);

  const matches = rematchAllSources(
    [
      {
        sourceItem: { id: 'p1', sourceKind: 'pdf-page', fileName: 'album_p1.jpg', relPath: 'album.pdf', pageNumber: 1 },
        faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.3, 0.3], detScore: 0.95, blurScore: 200, faceSizePx: 120, embedding: [1, 0, 0, 0] }],
      },
      {
        sourceItem: { id: 'v1', sourceKind: 'video-frame', fileName: 'v_00-05.jpg', relPath: 'party.mp4', videoId: 'v', videoFileName: 'party.mp4', timestampSeconds: 5 },
        faces: [{ faceIndex: 0, bboxNorm: [0.2, 0.2, 0.4, 0.4], detScore: 0.9, blurScore: 180, faceSizePx: 100, embedding: unitVec([0.42, 0.91, 0, 0]) }],
      },
    ],
    [alice, bob, carol],
    { confidentThreshold: 0.48 }
  );

  // Override Bob's match as possible by testing score logic cleanly
  const { confidentByPerson, notFoundPeople } = categorizeFindResults([alice, bob, carol], matches);
  assert.equal(confidentByPerson.get('alice')?.length, 1);
  assert.equal(notFoundPeople.length, 1);
  assert.equal(notFoundPeople[0].id, 'carol');

  const csv = buildFindPeopleCsv(matches, [alice, bob, carol], true);
  assert.ok(csv.includes('"Alice, MD"'));
  assert.ok(csv.includes('Page 1'));
  assert.ok(csv.includes('00:05'));
});
