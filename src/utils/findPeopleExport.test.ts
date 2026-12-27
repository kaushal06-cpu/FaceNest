import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import {
  buildExportItemsFromHistory,
  buildExportItemsFromLive,
  buildFindExportCsv,
  buildFindExportManifest,
  buildSingleZipPartBlob,
  buildStandaloneCsvFromItems,
  computeZipPartPlan,
  matchReselectedFilesSafely,
  type FindExportMatchItem,
} from './findPeopleExport';
import type { FindMatchEntry, FindPerson } from './findPeopleEngine';
import type { FindPeopleHistoryPayload } from './facenestDb';
import { extractSafeZipFromBlob } from './zipSecurity';

function sha256Node(blob: Blob): Promise<string> {
  return blob.arrayBuffer().then((ab) => crypto.createHash('sha256').update(new Uint8Array(ab)).digest('hex'));
}

function makeFakeImageBytes(seed: number, length = 128): Uint8Array {
  const out = new Uint8Array(length);
  // JPEG SOI header
  out[0] = 0xff;
  out[1] = 0xd8;
  out[2] = 0xff;
  out[3] = 0xe0;
  for (let i = 4; i < length; i++) out[i] = (seed * 31 + i * 17) & 0xff;
  return out;
}

function makeTestPeopleAndMatches(): {
  people: FindPerson[];
  matches: FindMatchEntry[];
  blobs: Map<string, Blob>;
} {
  const people: FindPerson[] = [
    {
      id: 'p_alice',
      name: 'Alice',
      references: [],
      confirmedEmbeddings: [],
      rejectedEmbeddings: [],
      createdAt: 1,
    },
    {
      id: 'p_bob',
      name: 'Bob/Jr..',
      references: [],
      confirmedEmbeddings: [],
      rejectedEmbeddings: [],
      createdAt: 2,
    },
  ];

  const img1 = new Blob([new Uint8Array(makeFakeImageBytes(1, 2048))], { type: 'image/jpeg' });
  const img2 = new Blob([new Uint8Array(makeFakeImageBytes(2, 1024))], { type: 'image/jpeg' });
  const pdf1 = new Blob([new Uint8Array(makeFakeImageBytes(3, 1536))], { type: 'image/jpeg' });
  const vid1 = new Blob([new Uint8Array(makeFakeImageBytes(4, 1792))], { type: 'image/jpeg' });

  const blobs = new Map<string, Blob>([
    ['src_img1', img1],
    ['src_img2', img2],
    ['src_pdf1', pdf1],
    ['src_vid1', vid1],
  ]);

  const baseMatch = (
    id: string,
    personId: string,
    sourceItem: FindMatchEntry['sourceItem'],
    status: FindMatchEntry['status'],
    score: number
  ): FindMatchEntry => ({
    id,
    personId,
    sourceItem,
    faceIndex: 0,
    faceCountInSource: 1,
    bboxNorm: [0.1, 0.1, 0.5, 0.5],
    score,
    rawScore: score,
    status,
    autoStatus: status === 'possible' ? 'possible' : 'confident',
    reasonTags: [],
    blurScore: 100,
    faceSizePx: 80,
    embedding: [],
  });

  const matches: FindMatchEntry[] = [
    // Alice confident photo
    baseMatch('m1', 'p_alice', { id: 'src_img1', sourceKind: 'image', fileName: 'group.jpg', relPath: 'trip/group.jpg' }, 'confident', 0.81),
    // Alice confirmed PDF page
    baseMatch('m2', 'p_alice', { id: 'src_pdf1', sourceKind: 'pdf-page', fileName: 'album_page_003.jpg', relPath: 'album.pdf', pageNumber: 3, totalPages: 5 }, 'confirmed', 0.77),
    // Alice possible video frame
    baseMatch('m3', 'p_alice', { id: 'src_vid1', sourceKind: 'video-frame', fileName: 'clip_00-12.jpg', relPath: 'clip.mp4', videoId: 'v1', videoFileName: 'clip.mp4', timestampSeconds: 12 }, 'possible', 0.41),
    // Alice rejected photo (must NEVER appear in ZIP or CSV)
    baseMatch('m4', 'p_alice', { id: 'src_img2', sourceKind: 'image', fileName: 'wrong.jpg', relPath: 'wrong.jpg' }, 'rejected', 0.52),
    // Bob confident on same group photo (shared sourceId, separate folder!)
    baseMatch('m5', 'p_bob', { id: 'src_img1', sourceKind: 'image', fileName: 'group.jpg', relPath: 'trip/group.jpg' }, 'confident', 0.74),
  ];

  return { people, matches, blobs };
}

test('manifest separates Possible subfolder, excludes Rejected, sanitizes folder names, and tracks types', () => {
  const { people, matches, blobs } = makeTestPeopleAndMatches();
  const items = buildExportItemsFromLive(matches, people);

  // Without Possible
  const mWithout = buildFindExportManifest(items, { includePossible: false, memoryBlobs: blobs });
  assert.equal(mWithout.includedEntries.length, 3);
  assert.equal(mWithout.availableEntries.length, 3);
  assert.equal(mWithout.missingEntries.length, 0);
  assert.equal(mWithout.possibleExcludedCount, 1);
  assert.equal(mWithout.rejectedExcludedCount, 1);
  assert.equal(mWithout.photosCount, 2);
  assert.equal(mWithout.pdfPagesCount, 1);
  assert.equal(mWithout.videoFramesCount, 0);
  assert.ok(mWithout.includedEntries.every((e) => !e.folder.endsWith('/Possible')));
  assert.ok(mWithout.includedEntries.every((e) => e.zipFileName !== 'wrong.jpg'));
  assert.ok(mWithout.includedEntries.every((e) => !e.folder.includes('..')));

  // With Possible
  const mWith = buildFindExportManifest(items, { includePossible: true, memoryBlobs: blobs });
  assert.equal(mWith.includedEntries.length, 4);
  assert.equal(mWith.possibleIncludedCount, 1);
  assert.equal(mWith.rejectedExcludedCount, 1);
  assert.equal(mWith.videoFramesCount, 1);
  const possibleEntry = mWith.includedEntries.find((e) => e.status === 'possible');
  assert.ok(possibleEntry);
  assert.equal(possibleEntry.folder, 'Alice/Possible');
  assert.equal(possibleEntry.zipPath, 'Alice/Possible/clip_00-12.jpg');
});

test('ZIP export includes exact original image bytes, PDF page, video frame, and matches.csv (round-trip verified)', async () => {
  const { people, matches, blobs } = makeTestPeopleAndMatches();
  const items = buildExportItemsFromLive(matches, people);
  const manifest = buildFindExportManifest(items, { includePossible: true, memoryBlobs: blobs });
  const parts = computeZipPartPlan(manifest.availableEntries, 'Find_Test');
  assert.equal(parts.length, 1);

  const csvText = buildFindExportCsv(manifest.includedEntries);
  const built = await buildSingleZipPartBlob(parts[0], csvText, async (e) => blobs.get(e.source.sourceId) ?? null);
  assert.equal(built.addedCount, 4);
  assert.equal(built.skippedMissingCount, 0);

  const extracted = await extractSafeZipFromBlob(built.blob, ['images', 'pdfs', 'videos']);
  const extractedImages = extracted.files.map((f) => f.relPath).sort();
  assert.deepEqual(extractedImages, [
    'Alice/Possible/clip_00-12.jpg',
    'Alice/album_page_003.jpg',
    'Alice/group.jpg',
    'Bob_Jr/group.jpg',
  ]);
  assert.equal(extracted.skippedUnsafe, 0);

  // Verify exact byte integrity for Alice/group.jpg
  const aliceGroup = extracted.files.find((f) => f.relPath === 'Alice/group.jpg');
  assert.ok(aliceGroup);
  const expectedBytes = new Uint8Array(await blobs.get('src_img1')!.arrayBuffer());
  assert.deepEqual(aliceGroup.data, expectedBytes);

  // Verify matches.csv is present inside the ZIP and excludes rejected match
  const rawZipText = new TextDecoder().decode(new Uint8Array(await built.blob.arrayBuffer()));
  assert.ok(rawZipText.includes('matches.csv'));
  assert.ok(rawZipText.includes('Alice/Possible/clip_00-12.jpg'));
  assert.ok(!rawZipText.includes('wrong.jpg'));
});

test('multi-part ZIP splitting keeps every part valid with matches.csv and reports progress', async () => {
  const items: FindExportMatchItem[] = [];
  const blobs = new Map<string, Blob>();
  for (let i = 0; i < 6; i++) {
    const id = `src_${i}`;
    const b = new Blob([new Uint8Array(makeFakeImageBytes(i + 10, 400_000))], { type: 'image/jpeg' });
    blobs.set(id, b);
    items.push({
      matchId: `m_${i}`,
      personId: 'p1',
      personName: 'Zara',
      status: 'confident',
      score: 0.85,
      source: { sourceId: id, sourceKind: 'image', fileName: `photo_${i}.jpg`, relPath: `photo_${i}.jpg` },
    });
  }

  const manifest = buildFindExportManifest(items, { includePossible: true, memoryBlobs: blobs });
  const parts = computeZipPartPlan(manifest.availableEntries, 'Big_Run', {
    maxPartBytes: 1024 * 1024, // 1 MB cap forces multiple parts
    maxFilesPerPart: 2,
  });
  assert.equal(parts.length, 3);
  assert.equal(parts[0].filename, 'Big_Run_part1of3.zip');
  assert.equal(parts[2].filename, 'Big_Run_part3of3.zip');

  const partMap = new Map<string, string>();
  for (const p of parts) {
    for (const e of p.entries) partMap.set(e.key, p.filename);
  }
  const csvText = buildFindExportCsv(manifest.includedEntries, { partByEntryKey: partMap });

  let totalImagesExtracted = 0;
  let progressTicks = 0;
  for (const part of parts) {
    const built = await buildSingleZipPartBlob(part, csvText, async (e) => blobs.get(e.source.sourceId) ?? null, {
      onProgress: () => {
        progressTicks += 1;
      },
    });
    assert.equal(built.addedCount, 2);
    const extracted = await extractSafeZipFromBlob(built.blob, ['images']);
    totalImagesExtracted += extracted.files.length;
    const rawText = new TextDecoder().decode(new Uint8Array(await built.blob.arrayBuffer()));
    assert.ok(rawText.includes('matches.csv'));
    assert.ok(rawText.includes('Big_Run_part1of3.zip'));
  }

  assert.equal(totalImagesExtracted, 6);
  assert.equal(progressTicks, 6);
});

test('History CSV excludes rejected matches and reports missing originals honestly when unsaved', () => {
  const payload: FindPeopleHistoryPayload = {
    people: [{ id: 'p1', name: 'Priya', referenceCount: 1, faceCount: 1 }],
    totalSources: 3,
    totalFiles: 3,
    matchedCount: 1,
    possibleCount: 1,
    rejectedCount: 1,
    confidentThreshold: 0.48,
    matches: [
      { sourceId: 's1', label: 'a.jpg', fileName: 'a.jpg', kind: 'image', personId: 'p1', personName: 'Priya', score: 0.82, tier: 'confident', decision: 'confirmed' },
      { sourceId: 's2', label: 'b.jpg', fileName: 'b.jpg', kind: 'image', personId: 'p1', personName: 'Priya', score: 0.41, tier: 'possible', decision: 'none' },
      { sourceId: 's3', label: 'c.jpg', fileName: 'c.jpg', kind: 'image', personId: 'p1', personName: 'Priya', score: 0.55, tier: 'confident', decision: 'rejected' },
    ],
  };

  const items = buildExportItemsFromHistory(payload);
  const manifest = buildFindExportManifest(items, { includePossible: true });
  assert.equal(manifest.availableEntries.length, 0);
  assert.equal(manifest.missingEntries.length, 2);
  assert.equal(manifest.rejectedExcludedCount, 1);

  const csv = buildStandaloneCsvFromItems(items, true);
  assert.ok(csv.includes('a.jpg'));
  assert.ok(csv.includes('b.jpg'));
  assert.ok(!csv.includes('c.jpg'));
});

test('safe reselection matches by SHA-256, rejects wrong same-name files, and handles PDFs/videos', async () => {
  const goodImgBytes = makeFakeImageBytes(91, 512);
  const badImgBytes = makeFakeImageBytes(92, 512);
  const goodImgFile = new File([new Uint8Array(goodImgBytes)], 'renamed_copy.jpg', { type: 'image/jpeg' });
  const goodHash = await sha256Node(goodImgFile);
  const wrongSameNameFile = new File([new Uint8Array(badImgBytes)], 'expected_hash.jpg', { type: 'image/jpeg' });
  const pdfFile = new File([new Uint8Array(makeFakeImageBytes(93, 600))], 'book.pdf', { type: 'application/pdf' });
  const vidFile = new File([new Uint8Array(makeFakeImageBytes(94, 700))], 'party.mp4', { type: 'video/mp4' });

  const missing = [
    {
      source: {
        sourceId: 'img_ok',
        sourceKind: 'image' as const,
        fileName: 'orig.jpg',
        relPath: 'orig.jpg',
        sourceSizeBytes: goodImgFile.size,
        sourceSha256: goodHash,
      },
      affectedPeople: ['Alice'],
      matchCount: 1,
    },
    {
      source: {
        sourceId: 'img_bad',
        sourceKind: 'image' as const,
        fileName: 'expected_hash.jpg',
        relPath: 'expected_hash.jpg',
        sourceSizeBytes: 512,
        sourceSha256: 'deadbeef'.repeat(8),
      },
      affectedPeople: ['Bob'],
      matchCount: 1,
    },
    {
      source: {
        sourceId: 'pdf_p2',
        sourceKind: 'pdf-page' as const,
        fileName: 'book_page_002.jpg',
        relPath: 'book.pdf',
        pageNumber: 2,
        containerFileName: 'book.pdf',
        containerSizeBytes: pdfFile.size,
      },
      affectedPeople: ['Alice'],
      matchCount: 1,
    },
    {
      source: {
        sourceId: 'vid_t5',
        sourceKind: 'video-frame' as const,
        fileName: 'party_00-05.jpg',
        relPath: 'party.mp4',
        videoFileName: 'party.mp4',
        containerFileName: 'party.mp4',
        containerSizeBytes: vidFile.size,
        timestampSeconds: 5,
      },
      affectedPeople: ['Alice'],
      matchCount: 1,
    },
  ];

  let requestedPdfPages: number[] = [];
  let requestedVidTimes: number[] = [];

  const res = await matchReselectedFilesSafely(missing, [goodImgFile, wrongSameNameFile, pdfFile, vidFile], {
    sha256File: sha256Node,
    renderPdfPages: async (_file, pageNumbers) => {
      requestedPdfPages = pageNumbers;
      return new Map([[2, new Blob([new Uint8Array(makeFakeImageBytes(100, 128))], { type: 'image/jpeg' })]]);
    },
    extractVideoFrames: async (_file, timestamps) => {
      requestedVidTimes = timestamps;
      return new Map([[5, new Blob([new Uint8Array(makeFakeImageBytes(101, 128))], { type: 'image/jpeg' })]]);
    },
  });

  assert.equal(res.matchedSourceIds.length, 3);
  assert.ok(res.matchedBlobs.has('img_ok'));
  assert.ok(!res.matchedBlobs.has('img_bad')); // wrong file with same name rejected!
  assert.ok(res.matchedBlobs.has('pdf_p2'));
  assert.ok(res.matchedBlobs.has('vid_t5'));
  assert.deepEqual(requestedPdfPages, [2]);
  assert.deepEqual(requestedVidTimes, [5]);
  assert.equal(res.stillMissingCount, 1);
  assert.equal(res.rejectedMismatches.length, 1);
  assert.equal(res.rejectedMismatches[0].fileName, 'expected_hash.jpg');
});
