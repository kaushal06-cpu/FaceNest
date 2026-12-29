import assert from 'node:assert/strict';
import test from 'node:test';

import { APP_VERSION } from './appVersion';
import { detectSilentTotalFailure } from './browserFaceClient';
import { planZipParts } from './browserMedia';
import {
  buildUnsupportedPasteNote,
  clearRegisteredPasteZonesForTest,
  markPasteZoneActive,
  registerPasteZone,
  resolveActivePasteHandler,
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
