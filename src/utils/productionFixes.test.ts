import assert from 'node:assert/strict';
import test from 'node:test';

import { APP_VERSION } from './appVersion';
import { detectSilentTotalFailure } from './browserFaceClient';
import { planZipParts } from './browserMedia';
import { readFileSync } from 'node:fs';
import {
  buildUnsupportedPasteNote,
  clearRegisteredPasteZonesForTest,
  markPasteZoneActive,
  registerPasteZone,
  resolveActivePasteHandler,
  resolvePasteDispatch,
  shouldIgnoreGlobalPasteTarget,
} from './clipboardUpload';

test('P2: detectSilentTotalFailure blocks large zero-face batches and error-wiped runs while allowing normal batches', () => {
  // Healthy batch with faces -> no failure
  assert.equal(detectSilentTotalFailure({ decodedCount: 139, faceCount: 120, errorCount: 2 }), null);
  // Small batch of 3 landscapes with 0 faces and 0 errors -> allowed
  assert.equal(detectSilentTotalFailure({ decodedCount: 3, faceCount: 0, errorCount: 0 }), null);
  // Large batch (e.g. 139/139 "No Face") -> blocked with clear versioned error
  const largeZero = detectSilentTotalFailure({ decodedCount: 139, faceCount: 0, errorCount: 0 });
  assert.ok(largeZero);
  assert.match(largeZero, /139/);
  assert.match(largeZero, new RegExp(APP_VERSION.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
  assert.match(largeZero, /NOT cached or saved/i);
  // Inference error run with 0 faces -> blocked
  const errZero = detectSilentTotalFailure({ decodedCount: 4, faceCount: 0, errorCount: 2 });
  assert.ok(errZero);
  assert.match(errZero, /failed across 2 item/i);
});

test('P4: buildUnsupportedPasteNote no longer falsely claims video/PDF/ZIP can never be pasted', () => {
  const note = buildUnsupportedPasteNote(['images', 'videos', 'pdfs', 'zips']);
  assert.doesNotMatch(note, /cannot paste .*video/i);
  assert.match(note, /Ctrl\+V/);
  assert.match(note, /file picker/i);

  const audioNote = buildUnsupportedPasteNote(['images', 'zips', 'audio']);
  assert.match(audioNote, /audio/i);
  assert.match(audioNote, /ZIP/i);
});

test('P4: shouldIgnoreGlobalPasteTarget skips form inputs and contenteditable elements', () => {
  assert.equal(shouldIgnoreGlobalPasteTarget({ tagName: 'INPUT' } as unknown as EventTarget), true);
  assert.equal(shouldIgnoreGlobalPasteTarget({ tagName: 'TEXTAREA' } as unknown as EventTarget), true);
  assert.equal(shouldIgnoreGlobalPasteTarget({ tagName: 'SELECT' } as unknown as EventTarget), true);
  assert.equal(
    shouldIgnoreGlobalPasteTarget({ tagName: 'DIV', isContentEditable: true } as unknown as EventTarget),
    true
  );
  assert.equal(
    shouldIgnoreGlobalPasteTarget({
      tagName: 'DIV',
      getAttribute: (k: string) => (k === 'contenteditable' ? 'true' : null),
    } as unknown as EventTarget),
    true
  );
  assert.equal(shouldIgnoreGlobalPasteTarget({ tagName: 'DIV' } as unknown as EventTarget), false);
  assert.equal(shouldIgnoreGlobalPasteTarget(null), false);
});

test('P4: global paste router targets active tab primary zone, then last hovered/clicked zone', () => {
  clearRegisteredPasteZonesForTest();
  const calls: string[] = [];
  const offPhotos = registerPasteZone('studio', 'photos', () => calls.push('photos'), true);
  const offMusic = registerPasteZone('studio', 'music', () => calls.push('music'), false);
  const offSort = registerPasteZone('sort', 'main', () => calls.push('sort'), true);

  // Freshly opened tab routes to its primary zone without needing focus
  resolveActivePasteHandler('studio')?.([]);
  assert.deepEqual(calls, ['photos']);

  // Hovering/clicking secondary music zone switches routing for that tab
  markPasteZoneActive('studio', 'music');
  resolveActivePasteHandler('studio')?.([]);
  assert.deepEqual(calls, ['photos', 'music']);

  // Switching tab routes independently
  resolveActivePasteHandler('sort')?.([]);
  assert.deepEqual(calls, ['photos', 'music', 'sort']);

  // Unregistering active zone falls back cleanly to primary zone
  offMusic();
  resolveActivePasteHandler('studio')?.([]);
  assert.deepEqual(calls, ['photos', 'music', 'sort', 'photos']);

  offPhotos();
  offSort();
  assert.equal(resolveActivePasteHandler('studio'), null);
});

test('P5: planZipParts splits large exports by byte budget and file count without dropping files', () => {
  assert.deepEqual(planZipParts([]), []);

  const byBytes = planZipParts(
    [
      { id: 1, sizeBytes: 60 },
      { id: 2, sizeBytes: 50 },
      { id: 3, sizeBytes: 40 },
      { id: 4, sizeBytes: 150 }, // single oversized item gets its own part
      { id: 5, sizeBytes: 20 },
    ],
    100,
    10
  );
  assert.deepEqual(
    byBytes.map((p) => p.map((x) => x.id)),
    [[1], [2, 3], [4], [5]]
  );

  const byCount = planZipParts(
    [
      { id: 'a', sizeBytes: 1 },
      { id: 'b', sizeBytes: 1 },
      { id: 'c', sizeBytes: 1 },
      { id: 'd', sizeBytes: 1 },
      { id: 'e', sizeBytes: 1 },
    ],
    10_000,
    2
  );
  assert.deepEqual(
    byCount.map((p) => p.map((x) => x.id)),
    [['a', 'b'], ['c', 'd'], ['e']]
  );
});

test('P4: resolvePasteDispatch routes audio on Extras straight to audio library and guides pasted ZIPs clearly', () => {
  clearRegisteredPasteZonesForTest();
  const calls: string[] = [];
  registerPasteZone('extras', 'selfie', () => calls.push('selfie'), true);
  registerPasteZone('extras', 'duplicates', () => calls.push('duplicates'), false);
  registerPasteZone('extras', 'audio', () => calls.push('audio'), false);

  const mp3 = new File([new Uint8Array(8)], 'song.mp3', { type: 'audio/mpeg' });
  const zip = new File([new Uint8Array(8)], 'album.zip', { type: 'application/zip' });
  const img = new File([new Uint8Array(8)], 'face.jpg', { type: 'image/jpeg' });

  // No zone hovered: audio routes directly to extras:audio
  const audioDispatch = resolvePasteDispatch('extras', [mp3]);
  assert.equal(audioDispatch.zoneId, 'audio');
  audioDispatch.handler?.([mp3]);
  assert.deepEqual(calls, ['audio']);

  // No zone hovered: ZIP returns a clear notice instead of silently hitting selfie
  const zipDispatch = resolvePasteDispatch('extras', [zip]);
  assert.equal(zipDispatch.handler, null);
  assert.ok(zipDispatch.notice);
  assert.match(zipDispatch.notice, /Duplicate finder/i);
  assert.match(zipDispatch.notice, /Blur finder/i);
  assert.match(zipDispatch.notice, /Contact sheet PDF/i);

  // No zone hovered: images still fall back to primary selfie zone
  const imgDispatch = resolvePasteDispatch('extras', [img]);
  assert.equal(imgDispatch.zoneId, 'selfie');

  // Once user explicitly hovers Duplicates, ZIP goes straight there
  markPasteZoneActive('extras', 'duplicates');
  const dupDispatch = resolvePasteDispatch('extras', [zip]);
  assert.equal(dupDispatch.zoneId, 'duplicates');
  dupDispatch.handler?.([zip]);
  assert.deepEqual(calls, ['audio', 'duplicates']);
});

test('P5: deploy-pages.yml passes VITE_APP_VERSION during production build', () => {
  const yml = readFileSync('.github/workflows/deploy-pages.yml', 'utf8');
  assert.match(yml, /VITE_APP_VERSION:/);
  assert.match(yml, /git rev-parse --short HEAD/);
});


test('off-thread grouping returns the same people as grouping in place', async () => {
  const { buildResultOffThread } = await import('./groupWorkerClient');
  const { buildResultFromObservations } = await import('./buildResult');
  const face = (id: string, embedding: number[]) => ({
    face_id: id,
    photo_path: `${id}.jpg`,
    det_score: 0.9,
    blur_score: 200,
    face_size_px: 120,
    embedding,
  });
  const faces = [face('a', [1, 0, 0]), face('b', [0.99, 0.05, 0]), face('c', [0, 1, 0]), face('d', [0.05, 0.99, 0])];
  const args: Parameters<typeof buildResultFromObservations> = ['run', 'test', faces, [], [], 4, 0.34, 'On-device', 0, 1];
  const inPlace = buildResultFromObservations(...args);
  const offThread = await buildResultOffThread(...args);
  assert.deepEqual(
    offThread.clusters.map((c) => c.face_ids),
    inPlace.clusters.map((c) => c.face_ids)
  );
});
