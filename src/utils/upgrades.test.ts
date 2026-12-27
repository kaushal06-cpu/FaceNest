import test from 'node:test';
import assert from 'node:assert/strict';
import { formatFriendlyEngineError } from './engineAssets.ts';
import {
  ALL_MUSIC_TRACKS,
  EXTENDED_SYNTH_TRACKS,
  filterAllMusicTracks,
  synthesizeTrackWavBlob,
} from '../data/extendedMusicLibrary.ts';
import { ROYALTY_FREE_TRACKS } from '../data/royaltyFreeTracks.ts';
import {
  createEmptyLearningState,
  rollbackToVersion,
  trainMatchScorer,
  type LearningFeedbackEntry,
} from './localLearner.ts';

test('formatFriendlyEngineError reports URL, HTTP status, content-type, and reason', () => {
  const msg = formatFriendlyEngineError('Could not load w600k_mbf.onnx', [
    {
      url: 'https://example.test/models/w600k_mbf.onnx',
      status: 404,
      contentType: 'text/html',
      reason: 'Received a text/HTML error page instead of model data.',
    },
  ]);
  assert.match(msg, /https:\/\/example\.test\/models\/w600k_mbf\.onnx/);
  assert.match(msg, /HTTP 404/);
  assert.match(msg, /text\/html/);
  assert.match(msg, /Received a text\/HTML error page/);
  assert.match(msg, /not cached/i);
});

test('extended music library has 100 CC0 tracks with license, credit, and search', () => {
  assert.equal(ROYALTY_FREE_TRACKS.length, 40);
  assert.equal(EXTENDED_SYNTH_TRACKS.length, 60);
  assert.equal(ALL_MUSIC_TRACKS.length, 100);
  for (const t of ALL_MUSIC_TRACKS) {
    assert.ok(t.licenseName.includes('CC0'), `Track ${t.id} missing CC0 licence`);
    assert.ok(t.credit.length > 0, `Track ${t.id} missing credit`);
  }
  const diwali = filterAllMusicTracks('diwali', 'All', 'synth-cc0');
  assert.equal(diwali.length, 1);
  assert.equal(diwali[0].title, 'Diwali Spark');
  const mp3Only = filterAllMusicTracks('', 'Calm', 'studio-mp3');
  assert.ok(mp3Only.length > 0 && mp3Only.every((t) => t.sourceKind === 'studio-mp3'));
});

test('on-demand CC0 synth track generates a valid RIFF/WAVE blob', async () => {
  const track = EXTENDED_SYNTH_TRACKS[0];
  const blob = synthesizeTrackWavBlob(track, 8000);
  assert.equal(blob.type, 'audio/wav');
  const buf = new Uint8Array(await blob.arrayBuffer());
  assert.ok(buf.byteLength > 44);
  const riff = String.fromCharCode(buf[0], buf[1], buf[2], buf[3]);
  const wave = String.fromCharCode(buf[8], buf[9], buf[10], buf[11]);
  assert.equal(riff, 'RIFF');
  assert.equal(wave, 'WAVE');
});

test('localLearner tracks accuracyBefore/After, whatChanged, trigger, and supports rollback', () => {
  let state = createEmptyLearningState();
  const makeEntry = (i: number, sim: number, label: 0 | 1): LearningFeedbackEntry => ({
    id: `fb_${i}`,
    ts: 1000 + i * 100,
    action: label === 1 ? 'confirm' : 'reject',
    label,
    weight: 1.0,
    features: [sim, 0.7, 0.8, 0.1],
  });
  state.feedback = [
    makeEntry(1, 0.92, 1),
    makeEntry(2, 0.88, 1),
    makeEntry(3, 0.85, 1),
    makeEntry(4, 0.81, 1),
    makeEntry(5, 0.25, 0),
    makeEntry(6, 0.30, 0),
    makeEntry(7, 0.35, 0),
    makeEntry(8, 0.20, 0),
  ];

  const v1Version = state.model.version;
  state = trainMatchScorer(state, { trigger: 'confirm' });
  assert.ok(state.history.length >= 1);
  const latest = state.history[0];
  assert.equal(typeof latest.accuracyBefore, 'number');
  assert.equal(typeof latest.accuracyAfter, 'number');
  assert.ok(typeof latest.whatChanged === 'string' && latest.whatChanged.length > 0);
  assert.equal(latest.trigger, 'confirm');
  assert.ok(latest.modelSnapshot);

  // Rolling back to v1 succeeds and records a rollback history entry
  const rolled = rollbackToVersion(state, v1Version);
  assert.equal(rolled.ok, true);
  assert.equal(rolled.state.model.version, v1Version);
  assert.equal(rolled.state.history[0].trigger, 'rollback');
  assert.equal(rolled.state.history[0].status, 'rolled_back');
});
