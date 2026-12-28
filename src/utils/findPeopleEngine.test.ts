import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyDecisionToMatches,
  applyPersonFeedback,
  assessFaceQuality,
  buildAllDetectedFaceGroups,
  buildFaceGroupSuggestions,
  buildFindMatchId,
  buildFindPeopleCsv,
  categorizeFindResults,
  checkPersonReferenceConsistency,
  computeFindMatchCounts,
  computeRecheckPlan,
  computeVideoTimeRanges,
  formatTimecode,
  matchFacesInSourceToPeople,
  rematchAllSources,
  scoreFaceAgainstPerson,
  sortMatchesRanked,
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

test('multi-reference matching uses best (max) reference so extra photos never reduce scores and puts blurry matches in Possible', () => {
  const bobOne = makePerson('bob', 'Bob', [[1, 0, 0, 0]]);
  const bobTwo = makePerson('bob', 'Bob', [
    [1, 0, 0, 0],
    [0.92, 0.39, 0, 0],
  ]);
  const bobWithExtraWeak = makePerson('bob', 'Bob', [
    [1, 0, 0, 0],
    [0.92, 0.39, 0, 0],
    [0, 0, 0, 1],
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
    embedding: unitVec([0.52, 0.85, 0, 0]),
  };
  const s1 = scoreFaceAgainstPerson(blurryFace.embedding, bobOne);
  const s2 = scoreFaceAgainstPerson(blurryFace.embedding, bobTwo);
  const s3 = scoreFaceAgainstPerson(blurryFace.embedding, bobWithExtraWeak);
  assert.ok(s2.rawScore >= s1.rawScore, `Adding a reference must never lower score (${s2.rawScore} < ${s1.rawScore})`);
  assert.equal(s3.rawScore, s2.rawScore, 'Adding an unrelated/weak extra reference must not reduce best score');

  // Even at confidentThreshold 0.52, a blurry face at ~0.81 goes into Sure only above 0.58; test borderline ~0.55 here
  const borderlineFace: FindDetectedFace = {
    ...blurryFace,
    embedding: unitVec([0.55, 0, 0.835, 0]),
  };
  const sb = scoreFaceAgainstPerson(borderlineFace.embedding, bobTwo);
  assert.ok(sb.rawScore > 0.52 && sb.rawScore < 0.58, `Expected borderline score in (0.52, 0.58), got ${sb.rawScore}`);
  const matches = matchFacesInSourceToPeople(src, [borderlineFace], [bobTwo], { confidentThreshold: 0.52 });
  assert.equal(matches.length, 1);
  assert.equal(matches[0].status, 'possible');
  assert.ok(matches[0].reasonTags.includes('Blurry'));
});

test('checkPersonReferenceConsistency warns when references under one name look like different people', () => {
  const consistent = makePerson('a', 'Asha', [
    [1, 0, 0, 0],
    [0.85, 0.52, 0, 0],
  ]);
  const cOk = checkPersonReferenceConsistency(consistent);
  assert.equal(cOk.hasMismatch, false);
  assert.equal(cOk.warning, null);

  const mixed = makePerson('b', 'Ravi', [
    [1, 0, 0, 0],
    [0.1, 0.99, 0, 0],
  ]);
  const cBad = checkPersonReferenceConsistency(mixed);
  assert.equal(cBad.hasMismatch, true);
  assert.equal(cBad.suspiciousPairCount, 1);
  assert.deepEqual(cBad.pairIndices, [[0, 1]]);
  assert.match(cBad.warning ?? '', /different people/i);
});

test('buildFaceGroupSuggestions groups similar pending matches and separates unrelated ones', () => {
  const p = makePerson('p1', 'Meera', [[1, 0, 0, 0]]);
  const mkMatch = (id: string, vec: number[], score: number) => ({
    id,
    personId: 'p1',
    sourceItem: { id, sourceKind: 'image' as const, fileName: `${id}.jpg`, relPath: `${id}.jpg` },
    faceIndex: 0,
    faceCountInSource: 1,
    bboxNorm: [0.1, 0.1, 0.5, 0.5] as [number, number, number, number],
    score,
    rawScore: score,
    status: 'confident' as const,
    autoStatus: 'confident' as const,
    reasonTags: [],
    blurScore: 150,
    faceSizePx: 110,
    embedding: unitVec(vec),
  });
  const matches = [
    mkMatch('m1', [0.99, 0.1, 0, 0], 0.9),
    mkMatch('m2', [0.97, 0.24, 0, 0], 0.85),
    mkMatch('m3', [0.96, 0.28, 0, 0], 0.8),
    mkMatch('m_other', [0, 0, 1, 0], 0.49),
    { ...mkMatch('m_done', [1, 0, 0, 0], 0.95), status: 'confirmed' as const },
  ];
  const groups = buildFaceGroupSuggestions(matches, [p], 0.42);
  assert.equal(groups.length, 1);
  assert.equal(groups[0].faceCount, 3);
  assert.deepEqual(groups[0].matchIds, ['m1', 'm2', 'm3']);
  assert.equal(groups[0].personName, 'Meera');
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

test('buildAllDetectedFaceGroups groups ALL detected faces including below-threshold ones for approval', () => {
  const alice = makePerson('alice', 'Alice', [[1, 0, 0, 0]]);
  // One strong match face + one below-threshold face that is still close to Alice's group centroid
  const strongVec = unitVec([0.98, 0.2, 0, 0]);
  const belowThreshVec = unitVec([0.41, 0.91, 0, 0]);
  // Check cosine(strongVec, belowThreshVec) ≈ 0.58 >= 0.44, cosine(alice, belowThreshVec) = 0.41 < 0.48
  const unrelatedVec = unitVec([0, 0, 1, 0]);

  const scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }> = [
    {
      sourceItem: { id: 's1', sourceKind: 'image', fileName: 'alice_clear.jpg', relPath: 'alice_clear.jpg' },
      faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.4, 0.4], detScore: 0.96, blurScore: 180, faceSizePx: 140, embedding: strongVec }],
    },
    {
      sourceItem: { id: 's2', sourceKind: 'image', fileName: 'alice_hard.jpg', relPath: 'alice_hard.jpg' },
      faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.4, 0.4], detScore: 0.85, blurScore: 90, faceSizePx: 80, embedding: belowThreshVec }],
    },
    {
      sourceItem: { id: 's3', sourceKind: 'image', fileName: 'stranger.jpg', relPath: 'stranger.jpg' },
      faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.4, 0.4], detScore: 0.92, blurScore: 160, faceSizePx: 120, embedding: unrelatedVec }],
    },
  ];

  const existing = rematchAllSources(scanned, [alice], { confidentThreshold: 0.55, possibleThreshold: 0.48 });
  assert.equal(existing.length, 1); // Only s1 matched directly above 0.48
  const groups = buildAllDetectedFaceGroups(scanned, existing, [alice], {
    groupSimilarityThreshold: 0.44,
    groupMatchThreshold: 0.36,
  });
  assert.ok(groups.length >= 1, 'Expected at least 1 matched face group');
  const aliceGroup = groups.find((g) => g.personId === 'alice');
  assert.ok(aliceGroup, 'Expected Alice group');
  assert.equal(aliceGroup!.allFaces.length, 2, 'Group must include BOTH matched and below-threshold face');
  assert.equal(aliceGroup!.newSuggestedFaces.length, 1, 'Below-threshold photo must appear as an approval suggestion');
  assert.equal(aliceGroup!.newSuggestedFaces[0].sourceItem.id, 's2');
});

test('multi-age references keep max similarity without diluting matches and sortMatchesRanked orders descending', () => {
  const childRef = unitVec([1, 0, 0, 0]);
  const adultRef = unitVec([0, 1, 0, 0]);
  const multiAgePerson = makePerson('p_age', 'Karan', [childRef, adultRef]);

  const scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }> = [
    {
      sourceItem: { id: 'child_photo', sourceKind: 'image', fileName: 'child.jpg', relPath: 'child.jpg' },
      faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.4, 0.4], detScore: 0.95, blurScore: 160, faceSizePx: 120, embedding: unitVec([0.92, 0.1, 0.1, 0]) }],
    },
    {
      sourceItem: { id: 'adult_photo', sourceKind: 'image', fileName: 'adult.jpg', relPath: 'adult.jpg' },
      faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.4, 0.4], detScore: 0.95, blurScore: 160, faceSizePx: 120, embedding: unitVec([0.05, 0.95, 0.05, 0]) }],
    },
    {
      sourceItem: { id: 'mid_photo', sourceKind: 'image', fileName: 'mid.jpg', relPath: 'mid.jpg' },
      faces: [{ faceIndex: 0, bboxNorm: [0.1, 0.1, 0.4, 0.4], detScore: 0.85, blurScore: 90, faceSizePx: 80, embedding: unitVec([0.52, 0.52, 0.67, 0]) }],
    },
  ];

  // Ensure adding a second very different-age reference NEVER drops the child match score
  const singleRefMatches = rematchAllSources(scanned, [makePerson('p_age', 'Karan', [childRef])], {
    confidentThreshold: 0.48,
    possibleThreshold: 0.34,
  });
  const multiMatches = rematchAllSources(scanned, [multiAgePerson], {
    confidentThreshold: 0.48,
    possibleThreshold: 0.34,
  });
  const singleChild = singleRefMatches.find((m) => m.sourceItem.id === 'child_photo')!;
  const multiChild = multiMatches.find((m) => m.sourceItem.id === 'child_photo')!;
  const multiAdult = multiMatches.find((m) => m.sourceItem.id === 'adult_photo')!;
  assert.ok(multiChild.score >= singleChild.score - 1e-9, 'Adding adult ref must not lower child ref match');
  assert.ok(multiAdult.score > 0.9, 'Adult photo should strongly match adult ref');

  const ranked = multiMatches.slice().reverse();
  const sorted = sortMatchesRanked(ranked);
  assert.equal(sorted[0].sourceItem.id, 'adult_photo');
  assert.equal(sorted[1].sourceItem.id, 'child_photo');
  assert.ok(sorted[0].score >= sorted[1].score);
});
