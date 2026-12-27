import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MAX_CUSTOM_AUDIO_TRACKS,
  formatAudioCountLabel,
  getAudioExtension,
  isAllowedCustomAudioFile,
  isQuotaExceededError,
  planCustomAudioBatch,
  reorderCustomAudioList,
  validateCustomAudioHeader,
} from './customAudioLibrary';

/**
 * Generates a real, minimal RIFF/WAVE PCM mono audio buffer with a sine tone.
 */
function generateWavBytes(freqHz = 440, durationSec = 0.25, sampleRate = 8000): Uint8Array {
  const numSamples = Math.max(1, Math.floor(sampleRate * durationSec));
  const dataBytes = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < numSamples; i++) {
    const sample = Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
    view.setInt16(44 + i * 2, Math.round(sample * 16000), true);
  }
  return new Uint8Array(buf);
}

test('getAudioExtension and isAllowedCustomAudioFile accept MP3, M4A, WAV, OGG and reject others', () => {
  assert.equal(getAudioExtension('song.MP3'), 'mp3');
  assert.equal(isAllowedCustomAudioFile({ name: 'a.mp3', size: 1024 }).ok, true);
  assert.equal(isAllowedCustomAudioFile({ name: 'b.m4a', size: 1024 }).ok, true);
  assert.equal(isAllowedCustomAudioFile({ name: 'c.wav', size: 1024 }).ok, true);
  assert.equal(isAllowedCustomAudioFile({ name: 'd.ogg', size: 1024 }).ok, true);
  assert.equal(isAllowedCustomAudioFile({ name: 'noext', type: 'audio/mpeg', size: 1024 }).ok, true);

  // Reject empty and unsupported formats
  assert.equal(isAllowedCustomAudioFile({ name: 'empty.mp3', size: 0 }).ok, false);
  assert.equal(isAllowedCustomAudioFile({ name: 'doc.pdf', type: 'application/pdf', size: 200 }).ok, false);
  assert.equal(isAllowedCustomAudioFile({ name: 'clip.mp4', type: 'video/mp4', size: 500 }).ok, false);
  assert.equal(isAllowedCustomAudioFile({ name: 'track.flac', type: 'audio/flac', size: 500 }).ok, false);
});

test('validateCustomAudioHeader validates MP3/M4A/WAV/OGG magic bytes and rejects HTML/corrupt data', () => {
  const wav = generateWavBytes(440, 0.1);
  assert.equal(validateCustomAudioHeader('wav', wav.subarray(0, 64)).ok, true);
  assert.equal(validateCustomAudioHeader('mp3', wav.subarray(0, 64)).ok, false);

  const id3Mp3 = new Uint8Array([0x49, 0x44, 0x33, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
  assert.equal(validateCustomAudioHeader('mp3', id3Mp3).ok, true);

  const syncMp3 = new Uint8Array([0xff, 0xfb, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00]);
  assert.equal(validateCustomAudioHeader('mp3', syncMp3).ok, true);

  const m4a = new Uint8Array([0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70, 0x4d, 0x34, 0x41, 0x20]);
  assert.equal(validateCustomAudioHeader('m4a', m4a).ok, true);

  const ogg = new Uint8Array([0x4f, 0x67, 0x67, 0x53, 0x00, 0x02, 0x00, 0x00]);
  assert.equal(validateCustomAudioHeader('ogg', ogg).ok, true);

  const html = new TextEncoder().encode('<!DOCTYPE html><html><body>404</body></html>');
  const htmlCheck = validateCustomAudioHeader('mp3', html);
  assert.equal(htmlCheck.ok, false);
  assert.match(htmlCheck.reason ?? '', /HTML/i);

  const tiny = new Uint8Array([0x01, 0x02]);
  assert.equal(validateCustomAudioHeader('wav', tiny).ok, false);
});

test('accepts 100 generated WAV files, reports 100/100, and blocks the 101st with a clear message', () => {
  const files = Array.from({ length: 101 }, (_, i) => {
    const bytes = generateWavBytes(220 + i * 5, 0.05, 8000);
    return {
      name: `track_${String(i + 1).padStart(3, '0')}.wav`,
      type: 'audio/wav',
      size: bytes.byteLength,
      bytes,
    };
  });

  // Verify every single generated file has a valid WAV header
  for (const f of files) {
    assert.equal(validateCustomAudioHeader('wav', f.bytes.subarray(0, 64)).ok, true);
  }

  // Batch add 101 at once into an empty library
  const plan = planCustomAudioBatch(0, files, MAX_CUSTOM_AUDIO_TRACKS);
  assert.equal(plan.accepted.length, 100);
  assert.equal(plan.rejected.length, 0);
  assert.deepEqual(plan.blockedByLimit, ['track_101.wav']);
  assert.match(plan.limitMessage ?? '', /100/);
  assert.equal(formatAudioCountLabel(plan.accepted.length), '100/100');

  // Trying to add another file when already at 100/100 blocks with a clear message
  const extraPlan = planCustomAudioBatch(100, [files[100]], MAX_CUSTOM_AUDIO_TRACKS);
  assert.equal(extraPlan.accepted.length, 0);
  assert.deepEqual(extraPlan.blockedByLimit, ['track_101.wav']);
  assert.match(extraPlan.limitMessage ?? '', /Limit reached \(100\/100\)/i);
  assert.equal(formatAudioCountLabel(37), '37/100');
});

test('planCustomAudioBatch rejects bad files without consuming the 100-track quota', () => {
  const batch = [
    { name: 'bad.txt', type: 'text/plain', size: 50 },
    { name: 'empty.wav', type: 'audio/wav', size: 0 },
    { name: 'good1.mp3', type: 'audio/mpeg', size: 2048 },
    { name: 'good2.ogg', type: 'audio/ogg', size: 2048 },
  ];
  const plan = planCustomAudioBatch(98, batch, 100);
  assert.equal(plan.accepted.length, 2);
  assert.equal(plan.rejected.length, 2);
  assert.equal(plan.blockedByLimit.length, 0);
});

test('reorderCustomAudioList moves items without mutating original array', () => {
  const orig = ['a', 'b', 'c', 'd'];
  const movedDown = reorderCustomAudioList(orig, 0, 2);
  assert.deepEqual(movedDown, ['b', 'c', 'a', 'd']);
  assert.deepEqual(orig, ['a', 'b', 'c', 'd']);

  const movedUp = reorderCustomAudioList(orig, 3, 1);
  assert.deepEqual(movedUp, ['a', 'd', 'b', 'c']);

  const outOfRange = reorderCustomAudioList(orig, 0, 99);
  assert.deepEqual(outOfRange, orig);
});

test('isQuotaExceededError detects standard browser quota errors', () => {
  assert.equal(isQuotaExceededError({ name: 'QuotaExceededError' }), true);
  assert.equal(isQuotaExceededError({ name: 'NS_ERROR_DOM_QUOTA_REACHED' }), true);
  assert.equal(isQuotaExceededError({ code: 22 }), true);
  assert.equal(isQuotaExceededError(new Error('Storage quota exceeded')), true);
  assert.equal(isQuotaExceededError(new Error('Network failed')), false);
  assert.equal(isQuotaExceededError(null), false);
});
