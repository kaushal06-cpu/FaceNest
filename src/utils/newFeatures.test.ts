import assert from 'node:assert/strict';
import test from 'node:test';
import type { EngineImportResult } from '../types/facenest';
import { findPhotosWithAllPeople } from './togetherSearch';
import {
  FACENEST_BACKUP_FORMAT,
  FACENEST_BACKUP_VERSION,
  parseLocalBackupJson,
} from './localBackup';
import {
  buildFindMatchId,
  buildReferencesFromSortCluster,
  explainPhotoForPerson,
  findMoreLikeConfirmed,
  type FindMatchEntry,
  type FindPerson,
} from './findPeopleEngine';

test('findPhotosWithAllPeople returns only photos containing every chosen person', () => {
  const result = {
    run_id: 'r1',
    input_dir: 'test',
    output_dir: 'out',
    similarity_threshold: 0.34,
    total_images_scanned: 4,
    model_name: 'test',
    clusters: [
      { cluster_id: 'a', name: 'Alice', is_named: true, face_ids: ['f1', 'f2'], photo_paths: ['p1.jpg', 'p2.jpg'], centroid: [1, 0] },
      { cluster_id: 'b', name: 'Bob', is_named: true, face_ids: ['f3', 'f4'], photo_paths: ['p2.jpg', 'p3.jpg'], centroid: [0, 1] },
      { cluster_id: 'c', name: 'Carol', is_named: true, face_ids: ['f5'], photo_paths: ['p2.jpg', 'p4.jpg'], centroid: [0.5, 0.5] },
    ],
    review_faces: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
    all_faces: [],
  } as EngineImportResult;

  assert.equal(findPhotosWithAllPeople(result, ['a']).matchCount, 0);
  const ab = findPhotosWithAllPeople(result, ['a', 'b']);
  assert.deepEqual(ab.photoPaths, ['p2.jpg']);
  const abc = findPhotosWithAllPeople(result, ['a', 'b', 'c']);
  assert.deepEqual(abc.photoPaths, ['p2.jpg']);
  const bc = findPhotosWithAllPeople(result, ['b', 'c']);
  assert.deepEqual(bc.photoPaths, ['p2.jpg']);
});

test('parseLocalBackupJson validates schema and rejects malformed or foreign files', () => {
  assert.throws(() => parseLocalBackupJson('{not json'), /not valid JSON/);
  assert.throws(() => parseLocalBackupJson('{"format":"other","version":1}'), /not a recognized FaceNest/);

  const valid = JSON.stringify({
    format: FACENEST_BACKUP_FORMAT,
    version: FACENEST_BACKUP_VERSION,
    exportedAt: 123456,
    knownPeople: [
      { id: 'kp1', name: 'Alice', embedding: [1, 0, 0], sampleCount: 2, updatedAt: 123 },
      { id: 'bad', name: 'Empty', embedding: [], sampleCount: 0, updatedAt: 0 },
    ],
    constraints: { mustLink: [['a', 'b']], cannotLink: [['c', 'd']] },
    learningState: { feedback: [{ action: 'confirm' }] },
    mediaHistory: [{ id: 'h1', kind: 'find' }],
  });
  const parsed = parseLocalBackupJson(valid);
  assert.equal(parsed.knownPeople.length, 1);
  assert.equal(parsed.knownPeople[0].name, 'Alice');
  assert.equal(parsed.constraints.mustLink.length, 1);
  assert.equal(parsed.constraints.cannotLink.length, 1);
  assert.equal(parsed.learningState.feedback.length, 1);
  assert.equal(parsed.mediaHistory.length, 1);
});

test('buildReferencesFromSortCluster picks clearest diverse faces and skips duplicates', () => {
  const cluster = { cluster_id: 'c1', name: 'Kid', face_ids: ['f1', 'f2', 'f3', 'f4'] };
  const allFaces = [
    { face_id: 'f1', photo_path: 'sharp1.jpg', det_score: 0.95, blur_score: 120, face_size_px: 120, embedding: [1, 0, 0] },
    { face_id: 'f2', photo_path: 'dup_of_f1.jpg', det_score: 0.94, blur_score: 118, face_size_px: 118, embedding: [0.999, 0.01, 0] },
    { face_id: 'f3', photo_path: 'sharp_side.jpg', det_score: 0.9, blur_score: 95, face_size_px: 100, embedding: [0.6, 0.8, 0] },
    { face_id: 'f4', photo_path: 'blurry.jpg', det_score: 0.7, blur_score: 20, face_size_px: 32, embedding: [0, 0, 1] },
  ];
  const refs = buildReferencesFromSortCluster(cluster, allFaces, 2);
  assert.equal(refs.length, 2);
  assert.equal(refs[0].fileName, 'sharp1.jpg');
  assert.equal(refs[1].fileName, 'sharp_side.jpg');
});

test('findMoreLikeConfirmed returns only NEW candidates and keeps confirmed/rejected untouched', () => {
  const person: FindPerson = {
    id: 'p1',
    name: 'Kid',
    references: [
      {
        id: 'r1',
        fileName: 'ref1.jpg',
        embedding: [1, 0, 0],
        bboxNorm: [0, 0, 1, 1],
        blurScore: 100,
        faceSizePx: 120,
        detScore: 0.95,
        isBlurry: false,
        isSmall: false,
        isSide: false,
        warnings: [],
      },
    ],
    confirmedEmbeddings: [[0, 1, 0]],
    rejectedEmbeddings: [],
    createdAt: 1,
  };
  const srcA = { id: 'a', sourceKind: 'image' as const, fileName: 'a.jpg', relPath: 'a.jpg' };
  const srcB = { id: 'b', sourceKind: 'image' as const, fileName: 'b.jpg', relPath: 'b.jpg' };
  const srcC = { id: 'c', sourceKind: 'image' as const, fileName: 'c.jpg', relPath: 'c.jpg' };
  const existing: FindMatchEntry[] = [
    {
      id: buildFindMatchId('p1', srcA, 0),
      personId: 'p1',
      sourceItem: srcA,
      faceIndex: 0,
      faceCountInSource: 1,
      bboxNorm: [0, 0, 1, 1],
      score: 0.9,
      rawScore: 0.9,
      status: 'confirmed',
      autoStatus: 'confident',
      reasonTags: [],
      blurScore: 100,
      faceSizePx: 100,
      embedding: [0, 1, 0],
    },
    {
      id: buildFindMatchId('p1', srcB, 0),
      personId: 'p1',
      sourceItem: srcB,
      faceIndex: 0,
      faceCountInSource: 1,
      bboxNorm: [0, 0, 1, 1],
      score: 0.8,
      rawScore: 0.8,
      status: 'rejected',
      autoStatus: 'confident',
      reasonTags: [],
      blurScore: 100,
      faceSizePx: 100,
      embedding: [0.95, 0.3, 0],
    },
  ];
  const scanned = [
    { sourceItem: srcA, faces: [{ faceIndex: 0, bboxNorm: [0, 0, 1, 1] as [number, number, number, number], detScore: 0.9, blurScore: 100, faceSizePx: 100, embedding: [0, 1, 0] }] },
    { sourceItem: srcB, faces: [{ faceIndex: 0, bboxNorm: [0, 0, 1, 1] as [number, number, number, number], detScore: 0.9, blurScore: 100, faceSizePx: 100, embedding: [0.95, 0.3, 0] }] },
    { sourceItem: srcC, faces: [{ faceIndex: 0, bboxNorm: [0, 0, 1, 1] as [number, number, number, number], detScore: 0.9, blurScore: 100, faceSizePx: 100, embedding: [0.6, 0.8, 0] }] },
  ];
  const extra = findMoreLikeConfirmed(scanned, [person], existing, {
    confidentThreshold: 0.48,
    possibleThreshold: 0.38,
  });
  assert.equal(extra.length, 1);
  assert.equal(extra[0].sourceItem.id, 'c');
});

test('explainPhotoForPerson reports no-face, quality hold, rejection block, and below-cutoff clearly', () => {
  const person: FindPerson = {
    id: 'p1',
    name: 'Sam',
    references: [
      {
        id: 'r1',
        fileName: 'ref.jpg',
        embedding: [1, 0, 0],
        bboxNorm: [0, 0, 1, 1],
        blurScore: 100,
        faceSizePx: 120,
        detScore: 0.95,
        isBlurry: false,
        isSmall: false,
        isSide: false,
        warnings: [],
      },
    ],
    confirmedEmbeddings: [],
    rejectedEmbeddings: [[0.9, 0.4358, 0]],
    createdAt: 1,
  };

  const noFace = explainPhotoForPerson('blank.jpg', [], person, 0.48, 0.38);
  assert.equal(noFace.faceCount, 0);
  assert.match(noFace.summary, /No face was detected/i);

  const blurryHigh = explainPhotoForPerson(
    'blur.jpg',
    [{ faceIndex: 0, bboxNorm: [0, 0, 1, 1], detScore: 0.9, blurScore: 20, faceSizePx: 100, embedding: [1, 0, 0] }],
    person,
    0.48,
    0.38
  );
  assert.equal(blurryHigh.faces[0].verdict, 'blocked_by_quality');

  const below = explainPhotoForPerson(
    'other.jpg',
    [{ faceIndex: 0, bboxNorm: [0, 0, 1, 1], detScore: 0.9, blurScore: 100, faceSizePx: 100, embedding: [0, 0, 1] }],
    person,
    0.48,
    0.38
  );
  assert.equal(below.faces[0].verdict, 'below_cutoff');
  assert.match(below.faces[0].reason, /below the 38% Maybe cut-off/);
});

