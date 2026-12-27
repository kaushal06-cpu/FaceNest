import test from 'node:test';
import assert from 'node:assert/strict';
import {
  addPersonReference,
  applyEmbeddingAdapter,
  BULK_ACTION_WEIGHT,
  createEmptyLearningState,
  evaluateModelAccuracy,
  PROVISIONAL_AUTO_THRESHOLD,
  purgeLearningForRunInState,
  recordFeedbackInState,
  recordSafeUploadSignalsInState,
  SINGLE_ACTION_WEIGHT,
  splitTrainHoldout,
  trainMatchScorer,
  wouldViolateCannotLink,
} from './localLearner';

test('single feedback has higher weight than bulk feedback and records cannot-link pairs', () => {
  let st = createEmptyLearningState();
  st = recordFeedbackInState(st, {
    action: 'confirm',
    label: 1,
    similarity: 0.55,
    personId: 'p1',
    personName: 'Asha',
  });
  st = recordFeedbackInState(st, {
    action: 'reject',
    label: 0,
    bulk: true,
    reason: 'wrong_person',
    faceAKey: 'f_a',
    faceBKey: 'f_b',
    similarity: 0.42,
    personId: 'p1',
  });

  assert.equal(st.feedback[0].weight, BULK_ACTION_WEIGHT);
  assert.equal(st.feedback[0].reason, 'wrong_person');
  assert.equal(st.feedback[1].weight, SINGLE_ACTION_WEIGHT);
  assert.equal(wouldViolateCannotLink(st, ['f_a'], ['f_b']), true);
  assert.equal(wouldViolateCannotLink(st, ['f_a'], ['f_c']), false);
});

test('provisional examples require high confidence and are overridden by user rejection', () => {
  let st = createEmptyLearningState();
  const emb = [1, 0, 0, 0];

  // Below threshold -> rejected as provisional
  st = addPersonReference(st, {
    personId: 'p1',
    personName: 'Asha',
    embedding: emb,
    provisional: true,
    similarityToPerson: PROVISIONAL_AUTO_THRESHOLD - 0.1,
  });
  assert.equal(st.people['p1'], undefined);

  // Above threshold -> accepted as provisional
  st = addPersonReference(st, {
    personId: 'p1',
    personName: 'Asha',
    embedding: emb,
    provisional: true,
    similarityToPerson: PROVISIONAL_AUTO_THRESHOLD + 0.08,
  });
  assert.equal(st.people['p1'].references.length, 1);
  assert.equal(st.people['p1'].references[0].provisional, true);

  // User rejects that face -> provisional reference is removed
  st = recordFeedbackInState(st, {
    action: 'reject',
    label: 0,
    personId: 'p1',
    similarity: 0.8,
    embedding: emb,
  });
  assert.equal(st.people['p1'].references.length, 0);
});

test('keeps diverse references per person and caps count while keeping confirmed over provisional', () => {
  let st = createEmptyLearningState();
  const basis = (i: number) => Array.from({ length: 16 }, (_, j) => (i === j ? 1 : 0));
  for (let i = 0; i < 4; i++) {
    st = addPersonReference(st, {
      personId: 'p1',
      personName: 'Ravi',
      embedding: basis(i),
      provisional: true,
      similarityToPerson: 0.85,
      poseTag: 'front',
    });
  }
  for (let i = 4; i < 16; i++) {
    st = addPersonReference(st, {
      personId: 'p1',
      personName: 'Ravi',
      embedding: basis(i),
      provisional: false,
      poseTag: i % 2 === 0 ? 'side' : 'blurred',
    });
  }
  assert.equal(st.people['p1'].references.length, 12);
  assert.equal(
    st.people['p1'].references.filter((r) => r.provisional).length,
    0,
    '12 confirmed references should evict all provisional ones'
  );
  assert.equal(
    st.people['p1'].references.filter((r) => !r.provisional).length,
    12
  );
});

test('trainMatchScorer improves/maintains accuracy, versions model, and purges by source run', () => {
  let st = createEmptyLearningState();
  for (let i = 0; i < 6; i++) {
    st = recordFeedbackInState(st, {
      action: 'confirm',
      label: 1,
      similarity: 0.52 + i * 0.03,
      blurScore: 150,
      faceSizePx: 110,
      personId: 'p1',
      personName: 'Asha',
      sourceRunId: 'run_keep',
    });
    st = recordFeedbackInState(st, {
      action: 'reject',
      label: 0,
      similarity: 0.25 + i * 0.02,
      blurScore: 30,
      faceSizePx: 50,
      personId: 'p1',
      sourceRunId: 'run_delete',
    });
  }

  const prevAcc = evaluateModelAccuracy(st.model, st.feedback);
  const trained = trainMatchScorer(st);
  assert.ok(trained.model.evalScore >= prevAcc);
  assert.ok(trained.model.version >= 2 || trained.model.rolledBackFrom !== undefined);
  assert.ok(trained.history.length >= 1);

  const purged = purgeLearningForRunInState(trained, 'run_delete');
  assert.equal(purged.feedback.some((f) => f.sourceRunId === 'run_delete'), false);
  assert.equal(purged.feedback.some((f) => f.sourceRunId === 'run_keep'), true);
});

test('trainMatchScorer keeps active model and records rollback when candidate accuracy drops', () => {
  let st = createEmptyLearningState();
  // Seed a model that already separates the boundary cleanly on existing data.
  st.model = {
    ...st.model,
    version: 3,
    pairCount: 10,
    weights: [20, 0, 0, 0],
    bias: -10,
    evalScore: 1,
  };
  // Strongly skewed/noisy labels with heavy positive examples at low similarity would degrade
  // the clean boundary if blindly accepted after clamping/regularization.
  for (let i = 0; i < 5; i++) {
    st = recordFeedbackInState(st, {
      action: 'confirm',
      label: 1,
      similarity: 0.51 + i * 0.01,
      blurScore: 120,
      faceSizePx: 100,
      personId: 'p1',
      personName: 'Asha',
    });
    st = recordFeedbackInState(st, {
      action: 'reject',
      label: 0,
      similarity: 0.49 - i * 0.01,
      blurScore: 120,
      faceSizePx: 100,
      personId: 'p1',
      personName: 'Asha',
    });
  }
  // Add one very high-similarity reject so the updated linear model cannot beat perfect score 1.0
  // after similarity weight is clamped down and shifted.
  st = recordFeedbackInState(st, {
    action: 'confirm',
    label: 1,
    similarity: 0.505,
    blurScore: 20,
    faceSizePx: 40,
    personId: 'p1',
  });
  const trained = trainMatchScorer(st);
  // Active model must never regress below previous weighted accuracy on the same dataset.
  const before = evaluateModelAccuracy(st.model, st.feedback);
  const after = evaluateModelAccuracy(trained.model, trained.feedback);
  assert.ok(after >= before, `Expected active accuracy ${after} >= ${before}`);
  if (trained.model.rolledBackFrom !== undefined) {
    assert.equal(trained.model.version, 3);
    assert.equal(trained.history[0].status, 'rolled_back');
  }
});

test('applyEmbeddingAdapter scales 16 buckets and returns L2-normalized vector', () => {
  const emb = Array.from({ length: 32 }, (_, i) => (i % 2 === 0 ? 0.5 : -0.25));
  const scale = Array.from({ length: 16 }, (_, b) => (b === 0 ? 1.15 : 0.9));
  const adapted = applyEmbeddingAdapter(emb, scale);
  assert.equal(adapted.length, emb.length);
  const norm = Math.sqrt(adapted.reduce((s, v) => s + v * v, 0));
  assert.ok(Math.abs(norm - 1) < 1e-6, `Expected unit norm, got ${norm}`);
  assert.notDeepEqual(adapted, emb);
});

test('splitTrainHoldout produces deterministic 80/20 split when >= 10 entries', () => {
  let st = createEmptyLearningState();
  for (let i = 0; i < 15; i++) {
    st = recordFeedbackInState(st, {
      action: i % 2 === 0 ? 'confirm' : 'reject',
      label: i % 2 === 0 ? 1 : 0,
      similarity: i % 2 === 0 ? 0.6 : 0.3,
      personId: 'p1',
    });
  }
  const { train, holdout } = splitTrainHoldout(st.feedback);
  assert.equal(holdout.length, 3);
  assert.equal(train.length, 12);
});

test('recordSafeUploadSignalsInState stores same-photo cannot-link pairs and high-confidence provisional refs only', () => {
  let st = createEmptyLearningState();
  const emb = Array.from({ length: 16 }, (_, i) => (i === 0 ? 1 : 0));
  st = recordSafeUploadSignalsInState(st, {
    samePhotoFaceKeys: ['photo1_f0', 'photo1_f1', 'photo1_f2'],
    sourceRunId: 'run_1',
    confidentMatches: [
      { personId: 'p1', personName: 'Asha', embedding: emb, similarity: 0.85 },
      { personId: 'p2', personName: 'Ravi', embedding: emb, similarity: 0.45 },
    ],
  });
  assert.equal(wouldViolateCannotLink(st, ['photo1_f0'], ['photo1_f1']), true);
  assert.equal(wouldViolateCannotLink(st, ['photo1_f1'], ['photo1_f2']), true);
  assert.equal(wouldViolateCannotLink(st, ['photo1_f0'], ['photo1_f2']), true);
  assert.equal(st.people['p1'].references.length, 1);
  assert.equal(st.people['p1'].references[0].provisional, true);
  assert.equal(st.people['p2'], undefined);
});

test('trainMatchScorer strictly rolls back on tie or regression after initial fit', () => {
  let st = createEmptyLearningState();
  st.model = {
    ...st.model,
    version: 2,
    pairCount: 12,
    weights: [12, 0, 0, 0],
    bias: -6,
    evalScore: 1,
    holdoutScore: 1,
  };
  for (let i = 0; i < 6; i++) {
    st = recordFeedbackInState(st, {
      action: 'confirm',
      label: 1,
      similarity: 0.7 + i * 0.02,
      personId: 'p1',
    });
    st = recordFeedbackInState(st, {
      action: 'reject',
      label: 0,
      similarity: 0.2 + i * 0.02,
      personId: 'p1',
    });
  }
  const trained = trainMatchScorer(st);
  // Previous model already gets 100% on holdout, so candidate cannot strictly beat it.
  assert.equal(trained.model.version, 2);
  assert.equal(trained.model.rolledBackFrom, 3);
  assert.equal(trained.history[0].status, 'rolled_back');
});

