import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyDecisionToMatches,
  applyPersonFeedback,
  assessFaceQuality,
  buildFindMatchId,
  buildFindPeopleCsv,
  categorizeFindResults,
  computeFindMatchCounts,
  computeRecheckPlan,
  computeVideoTimeRanges,
  formatTimecode,
  matchFacesInSourceToPeople,
  rematchAllSources,
  scoreFaceAgainstPerson,
  type FindDetectedFace,
  type FindPerson,
  type FindSearchSourceItem,
} from './findPeopleEngine';
import {
  createEmptyLearningState,
  recordFeedbackInState,
} from './localLearner';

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

test('3 people x 330 matches: Confirm/Reject only touch targeted IDs, counts always sum to total, and re-check keeps every decision', () => {
  const p1 = makePerson('p1', 'Asha', [[1, 0, 0, 0]]);
  const p2 = makePerson('p2', 'Ravi', [[0, 1, 0, 0]]);
  const p3 = makePerson('p3', 'Meera', [[0, 0, 1, 0]]);
  const people = [p1, p2, p3];

  // Build 110 sources, each containing 3 faces matching p1, p2, and p3 (total = 330 matches).
  const scanned = Array.from({ length: 110 }, (_, idx) => {
    const isBorderline = idx % 3 === 0;
    const simSure = [0.92, 0.39, 0, 0];
    const simMaybe = [0.42, 0.9, 0, 0];
    const sourceItem: FindSearchSourceItem = {
      id: `src_${idx}`,
      sourceKind: 'image',
      fileName: `photo_${idx}.jpg`,
      relPath: `album/photo_${idx}.jpg`,
    };
    const faces: FindDetectedFace[] = [
      {
        faceIndex: 0,
        bboxNorm: [0.05, 0.1, 0.25, 0.45],
        detScore: 0.95,
        blurScore: 180,
        faceSizePx: 120,
        embedding: unitVec(isBorderline ? [0.42, 0, 0, 0.91] : [0.96, 0, 0, 0.28]),
      },
      {
        faceIndex: 1,
        bboxNorm: [0.35, 0.1, 0.55, 0.45],
        detScore: 0.95,
        blurScore: 180,
        faceSizePx: 120,
        embedding: unitVec(isBorderline ? [0, 0.41, 0, 0.91] : [0, 0.95, 0, 0.31]),
      },
      {
        faceIndex: 2,
        bboxNorm: [0.65, 0.1, 0.85, 0.45],
        detScore: 0.95,
        blurScore: 180,
        faceSizePx: 120,
        embedding: unitVec(isBorderline ? simMaybe.slice(1).concat([0]) : simSure.slice(2).concat([0.39, 0])),
      },
    ];
    // Explicitly align face 2 to p3 (index 2) so all 3 people match every source.
    faces[2].embedding = unitVec(isBorderline ? [0, 0, 0.41, 0.91] : [0, 0, 0.95, 0.31]);
    return { sourceItem, faces };
  });

  const initial = rematchAllSources(scanned, people, {
    confidentThreshold: 0.48,
    possibleThreshold: 0.34,
  });
  assert.equal(initial.length, 330);

  const c0 = computeFindMatchCounts(initial);
  assert.equal(c0.total, 330);
  assert.equal(c0.pending, 330);
  assert.equal(c0.confirmed, 0);
  assert.equal(c0.rejected, 0);
  assert.equal(c0.pending + c0.confirmed + c0.rejected, c0.total);

  // Confirm 1 match — ONLY that match changes; all 329 other matches keep exact id, score, and status.
  const targetConfirm = initial[0];
  const step1 = applyDecisionToMatches(initial, [targetConfirm.id], 'confirmed');
  assert.equal(step1.changedCount, 1);
  for (let i = 0; i < initial.length; i++) {
    if (initial[i].id === targetConfirm.id) {
      assert.equal(step1.matches[i].status, 'confirmed');
      assert.equal(step1.matches[i].score, initial[i].score);
    } else {
      assert.deepEqual(step1.matches[i], initial[i], 'Non-targeted match must never change');
    }
  }
  const c1 = computeFindMatchCounts(step1.matches);
  assert.equal(c1.pending, 329);
  assert.equal(c1.confirmed, 1);
  assert.equal(c1.rejected, 0);
  assert.equal(c1.pending + c1.confirmed + c1.rejected, 330);

  // Double-click idempotence: confirming the same match again changes 0 items.
  const doubleClick = applyDecisionToMatches(step1.matches, [targetConfirm.id], 'confirmed');
  assert.equal(doubleClick.changedCount, 0);

  // Reject 1 match — ONLY that match changes; snapshot learning state beforehand for Undo check.
  const targetReject = step1.matches.find((m) => m.personId === 'p2' && m.status === 'confident')!;
  const learningBefore = createEmptyLearningState();
  const learningAfter = recordFeedbackInState(learningBefore, {
    action: 'reject',
    label: 0,
    personId: targetReject.personId,
    similarity: targetReject.score,
    faceAKey: targetReject.sourceItem.id,
    faceBKey: `${targetReject.personId}:${targetReject.faceIndex}`,
  });
  assert.equal(learningAfter.feedback.length, 1);

  const step2 = applyDecisionToMatches(step1.matches, [targetReject.id], 'rejected');
  assert.equal(step2.changedCount, 1);
  const c2 = computeFindMatchCounts(step2.matches);
  assert.equal(c2.pending, 328);
  assert.equal(c2.confirmed, 1);
  assert.equal(c2.rejected, 1);
  assert.equal(c2.pending + c2.confirmed + c2.rejected, 330);

  // Bulk confirm ALL remaining Maybe pending matches in one step (including ones beyond page limit of 24).
  const maybeIds = step2.matches.filter((m) => m.status === 'possible').map((m) => m.id);
  assert.ok(maybeIds.length > 60, `Expected >60 maybe matches across 3 people, got ${maybeIds.length}`);
  const step3 = applyDecisionToMatches(step2.matches, maybeIds, 'confirmed');
  assert.equal(step3.changedCount, maybeIds.length);
  const c3 = computeFindMatchCounts(step3.matches);
  assert.equal(c3.maybePending, 0);
  assert.equal(c3.pending + c3.confirmed + c3.rejected, 330);
  assert.equal(c3.confirmed, 1 + maybeIds.length);
  assert.equal(c3.rejected, 1);

  // Manual Re-check with MUCH looser strictness (0.35) AND feedback applied:
  // rejected match MUST NEVER return as pending/confident/possible for p2; confirmed match stays confirmed!
  const feedbackPeople = people.map((p) =>
    p.id === targetReject.personId
      ? applyPersonFeedback(p, targetReject.embedding, 'rejected')
      : p
  );
  const overrides = new Map<string, 'confirmed' | 'rejected'>([
    [targetConfirm.id, 'confirmed'],
    [targetReject.id, 'rejected'],
  ]);
  for (const id of maybeIds) overrides.set(id, 'confirmed');

  const plan = computeRecheckPlan(step3.matches, scanned, feedbackPeople, {
    confidentThreshold: 0.35,
    possibleThreshold: 0.28,
    overrides,
  });
  assert.equal(plan.keptConfirmed, 1 + maybeIds.length);
  assert.equal(plan.keptRejected, 1);
  const recheckedReject = plan.proposedMatches.find((m) => m.id === targetReject.id);
  assert.ok(recheckedReject, 'Rejected match record must remain preserved');
  assert.equal(recheckedReject!.status, 'rejected', 'Rejected match must never return as pending for that person');
  assert.equal(recheckedReject!.score, targetReject.score, 'Rejected match entry must remain immutable');
  const stableIdCheck = buildFindMatchId(targetReject.personId, targetReject.sourceItem, targetReject.faceIndex);
  assert.equal(stableIdCheck, targetReject.id);

  // Also test ultra-strict Re-check (0.99): confirmed & rejected decisions MUST still be preserved!
  const strictPlan = computeRecheckPlan(step3.matches, scanned, feedbackPeople, {
    confidentThreshold: 0.99,
    possibleThreshold: 0.95,
    overrides,
  });
  assert.equal(strictPlan.keptConfirmed, 1 + maybeIds.length);
  assert.equal(strictPlan.keptRejected, 1);
  const cStrict = computeFindMatchCounts(strictPlan.proposedMatches);
  assert.equal(cStrict.confirmed, 1 + maybeIds.length);
  assert.equal(cStrict.rejected, 1);
  assert.equal(cStrict.pending + cStrict.confirmed + cStrict.rejected, cStrict.total);
});

test('high-score blurry faces never auto-enter Confident and blurry confirmations are not added to template', () => {
  const alice = makePerson('alice', 'Alice', [[1, 0, 0, 0]]);
  const src: FindSearchSourceItem = {
    id: 'img_high_blur',
    sourceKind: 'image',
    fileName: 'blur_high.jpg',
    relPath: 'blur_high.jpg',
  };
  const blurryFace: FindDetectedFace = {
    faceIndex: 0,
    bboxNorm: [0.2, 0.2, 0.5, 0.6],
    detScore: 0.9,
    blurScore: 20,
    faceSizePx: 110,
    embedding: unitVec([0.99, 0.14, 0, 0]),
  };

  const matches = matchFacesInSourceToPeople(src, [blurryFace], [alice], { confidentThreshold: 0.48 });
  assert.equal(matches.length, 1);
  assert.equal(matches[0].status, 'possible');
  assert.equal(matches[0].autoStatus, 'possible');

  const newAngle = unitVec([0.4, 0.92, 0, 0]);
  const afterBlurryConfirm = applyPersonFeedback(alice, newAngle, 'confirmed', 20);
  assert.equal(afterBlurryConfirm.confirmedEmbeddings.length, 0);

  const afterSharpConfirm = applyPersonFeedback(alice, newAngle, 'confirmed', 180);
  assert.equal(afterSharpConfirm.confirmedEmbeddings.length, 1);
});

test('competitor margin keeps lookalike faces in Possible with Close match tag', () => {
  const p1 = makePerson('p1', 'Person A', [[1, 0, 0, 0]]);
  const p2 = makePerson('p2', 'Person B', [[0, 1, 0, 0]]);
  const src: FindSearchSourceItem = {
    id: 'img_lookalike',
    sourceKind: 'image',
    fileName: 'lookalike.jpg',
    relPath: 'lookalike.jpg',
  };
  // Score vs p1 ~= 0.72, score vs p2 ~= 0.69 (margin 0.03 < 0.06) -> must stay in Possible!
  const ambiguousFace: FindDetectedFace = {
    faceIndex: 0,
    bboxNorm: [0.2, 0.2, 0.5, 0.6],
    detScore: 0.95,
    blurScore: 180,
    faceSizePx: 120,
    embedding: unitVec([0.72, 0.69, 0, 0]),
  };
  const res = matchFacesInSourceToPeople(src, [ambiguousFace], [p1, p2], {
    confidentThreshold: 0.48,
    competitorMargin: 0.06,
  });
  assert.equal(res.length, 1);
  assert.equal(res[0].status, 'possible');
  assert.ok(res[0].reasonTags.includes('Close match'));

  // With a clear lead (score vs p1 ~= 0.95, vs p2 ~= 0.31), enters Confident cleanly.
  const clearFace: FindDetectedFace = {
    ...ambiguousFace,
    embedding: unitVec([0.95, 0.31, 0, 0]),
  };
  const resClear = matchFacesInSourceToPeople(src, [clearFace], [p1, p2], {
    confidentThreshold: 0.48,
    competitorMargin: 0.06,
  });
  assert.equal(resClear.length, 1);
  assert.equal(resClear[0].status, 'confident');
});

test('Maybe cutoff 0.38 rejects 0.35-0.36 false matches even when blurry or small', async () => {
  const {
    computePossibleThreshold,
    DEFAULT_FIND_POSSIBLE_THRESHOLD,
  } = await import('./findPeopleEngine');
  assert.equal(DEFAULT_FIND_POSSIBLE_THRESHOLD, 0.38);
  assert.equal(computePossibleThreshold(0.48), 0.38);
  assert.equal(computePossibleThreshold(0.40), 0.36);

  const p = makePerson('p1', 'Reference', [[1, 0, 0, 0]]);
  const src: FindSearchSourceItem = {
    id: 'img_holi_36',
    sourceKind: 'image',
    fileName: 'glasses_paint.jpg',
    relPath: 'glasses_paint.jpg',
  };
  // Similarity 0.36 (exact reported Maybe Pending false match) — both sharp and blurry must be excluded!
  const sharp36: FindDetectedFace = {
    faceIndex: 0,
    bboxNorm: [0.2, 0.2, 0.5, 0.6],
    detScore: 0.85,
    blurScore: 150,
    faceSizePx: 110,
    embedding: unitVec([0.36, 0.933, 0, 0]),
  };
  const blurry36: FindDetectedFace = { ...sharp36, blurScore: 25, faceSizePx: 40 };

  assert.equal(matchFacesInSourceToPeople(src, [sharp36], [p], { confidentThreshold: 0.48 }).length, 0);
  assert.equal(matchFacesInSourceToPeople(src, [blurry36], [p], { confidentThreshold: 0.48 }).length, 0);
});

test('addMatchAsReference adds only confirmed non-duplicate matches and supports undo removal', async () => {
  const { addMatchAsReference, removeReferenceFromPerson } = await import('./findPeopleEngine');
  const alice = makePerson('alice', 'Alice', [[1, 0, 0, 0]]);
  const baseMatch = {
    id: 'm1',
    personId: 'alice',
    sourceItem: { id: 's1', sourceKind: 'image' as const, fileName: 'glasses.jpg', relPath: 'glasses.jpg' },
    faceIndex: 0,
    faceCountInSource: 1,
    bboxNorm: [0.1, 0.1, 0.5, 0.5] as [number, number, number, number],
    score: 0.72,
    rawScore: 0.72,
    status: 'confident' as const,
    autoStatus: 'confident' as const,
    reasonTags: [],
    blurScore: 140,
    faceSizePx: 100,
    embedding: unitVec([0.6, 0.8, 0, 0]),
  };

  // Must refuse pending/unconfirmed match
  const refused = addMatchAsReference(alice, baseMatch);
  assert.equal(refused.addedRefId, null);
  assert.equal(refused.reason, 'not_confirmed');
  assert.equal(refused.person.references.length, 1);

  // Accepts confirmed match
  const added = addMatchAsReference(alice, { ...baseMatch, status: 'confirmed' });
  assert.ok(added.addedRefId);
  assert.equal(added.person.references.length, 2);

  // Blocks duplicate
  const dup = addMatchAsReference(added.person, { ...baseMatch, status: 'confirmed' });
  assert.equal(dup.addedRefId, null);
  assert.equal(dup.reason, 'duplicate');

  // Undo cleanly removes only the added reference
  const undone = removeReferenceFromPerson(added.person, added.addedRefId!);
  assert.equal(undone.references.length, 1);
  assert.equal(undone.references[0].id, alice.references[0].id);
});


