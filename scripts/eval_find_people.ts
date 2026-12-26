/**
 * Synthetic Find People benchmark covering:
 * - 12 target people (10 present, 2 absent -> checks "Not found")
 * - Blurry & side faces
 * - Group photos
 * - 120-face crowd photo (100+ faces)
 * - 20-page PDF
 * - 30-minute video @ 2 fps (3,600 frames)
 *
 * NOTE: Synthetic embeddings — NOT real user photos or real-device browser timings.
 */
import { performance } from 'node:perf_hooks';
import {
  categorizeFindResults,
  computeVideoTimeRanges,
  DEFAULT_FIND_CONFIDENT_THRESHOLD,
  rematchAllSources,
  type FindDetectedFace,
  type FindPerson,
  type FindSearchSourceItem,
} from '../src/utils/findPeopleEngine';

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function norm(v: number[]): number[] {
  const n = Math.hypot(...v);
  return n > 0 ? v.map((x) => x / n) : v;
}

function addNoise(rng: () => number, base: number[], sigma: number): number[] {
  const out = base.map((x) => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return x + g * sigma;
  });
  return norm(out);
}

const rng = mulberry32(20261226);
const DIM = 128;

// Generate 12 target people + 150 distractors
const targetVecs = Array.from({ length: 12 }, () => addNoise(rng, new Array(DIM).fill(0), 1));
const distractorVecs = Array.from({ length: 150 }, () => addNoise(rng, new Array(DIM).fill(0), 1));

const people: FindPerson[] = targetVecs.map((v, i) => ({
  id: `p${i}`,
  name: `Person ${i + 1}`,
  references: [
    {
      id: `p${i}_r0`,
      fileName: `p${i}_ref1.jpg`,
      embedding: addNoise(rng, v, 0.03),
      bboxNorm: [0.2, 0.2, 0.6, 0.6],
      blurScore: 200,
      faceSizePx: 140,
      detScore: 0.96,
      isBlurry: false,
      isSmall: false,
      isSide: false,
      warnings: [],
    },
    {
      id: `p${i}_r1`,
      fileName: `p${i}_ref2.jpg`,
      embedding: addNoise(rng, v, 0.04),
      bboxNorm: [0.2, 0.2, 0.6, 0.6],
      blurScore: 185,
      faceSizePx: 130,
      detScore: 0.95,
      isBlurry: false,
      isSmall: false,
      isSide: false,
      warnings: [],
    },
  ],
  confirmedEmbeddings: [],
  rejectedEmbeddings: [],
  createdAt: i,
}));

// People 0..9 appear in the dataset; People 10..11 are absent (must be "Not found").
const scanned: Array<{ sourceItem: FindSearchSourceItem; faces: FindDetectedFace[] }> = [];
const truth = new Map<string, string>(); // `${sourceId}::${faceIndex}` -> personId | 'distractor'

// 1) 40 solo/group photos (including blurry & side faces)
for (let i = 0; i < 40; i++) {
  const sid = `img_${i}`;
  const isGroup = i >= 20;
  const count = isGroup ? 4 : 1;
  const faces: FindDetectedFace[] = [];
  for (let f = 0; f < count; f++) {
    const pid = (i + f) % 10;
    const isBlurry = i % 4 === 0;
    const isSide = i % 5 === 0;
    const noise = isBlurry ? 0.11 : isSide ? 0.095 : 0.05;
    faces.push({
      faceIndex: f,
      bboxNorm: [f * 0.2, 0.2, f * 0.2 + 0.18, 0.55],
      detScore: isBlurry ? 0.58 : 0.94,
      blurScore: isBlurry ? 28 : 190,
      faceSizePx: isBlurry ? 46 : 120,
      landmarks_5: isSide
        ? [[25, 40], [55, 40], [62, 58], [30, 76], [52, 76]]
        : [[30, 40], [70, 40], [50, 58], [35, 76], [65, 76]],
      embedding: addNoise(rng, targetVecs[pid], noise),
    });
    truth.set(`${sid}::${f}`, `p${pid}`);
  }
  scanned.push({
    sourceItem: { id: sid, sourceKind: 'image', fileName: `photo_${i}.jpg`, relPath: `photo_${i}.jpg` },
    faces,
  });
}

// 2) One 120-face crowd photo containing 5 targets (p0..p4) + 115 distractors
{
  const sid = 'crowd_120';
  const faces: FindDetectedFace[] = [];
  for (let f = 0; f < 120; f++) {
    const isTarget = f < 5;
    const vec = isTarget ? addNoise(rng, targetVecs[f], 0.08) : distractorVecs[f % distractorVecs.length];
    faces.push({
      faceIndex: f,
      bboxNorm: [(f % 12) * 0.08, Math.floor(f / 12) * 0.09, (f % 12) * 0.08 + 0.06, Math.floor(f / 12) * 0.09 + 0.07],
      detScore: 0.72,
      blurScore: 70,
      faceSizePx: 42,
      embedding: vec,
    });
    truth.set(`${sid}::${f}`, isTarget ? `p${f}` : 'distractor');
  }
  scanned.push({
    sourceItem: { id: sid, sourceKind: 'image', fileName: 'stadium_crowd_120.jpg', relPath: 'stadium_crowd_120.jpg' },
    faces,
  });
}

// 3) 20-page PDF (2 faces per page, targets p5..p9 appear)
for (let p = 1; p <= 20; p++) {
  const sid = `pdf_p${p}`;
  const isTargetPage = p <= 10;
  const pid = 5 + ((p - 1) % 5);
  const faces: FindDetectedFace[] = [
    {
      faceIndex: 0,
      bboxNorm: [0.1, 0.2, 0.35, 0.5],
      detScore: 0.9,
      blurScore: 140,
      faceSizePx: 88,
      embedding: isTargetPage ? addNoise(rng, targetVecs[pid], 0.06) : distractorVecs[p],
    },
    {
      faceIndex: 1,
      bboxNorm: [0.55, 0.2, 0.8, 0.5],
      detScore: 0.89,
      blurScore: 135,
      faceSizePx: 85,
      embedding: distractorVecs[(p + 30) % distractorVecs.length],
    },
  ];
  truth.set(`${sid}::0`, isTargetPage ? `p${pid}` : 'distractor');
  truth.set(`${sid}::1`, 'distractor');
  scanned.push({
    sourceItem: { id: sid, sourceKind: 'pdf-page', fileName: `yearbook_p${p}.jpg`, relPath: 'yearbook.pdf', pageNumber: p, totalPages: 20 },
    faces,
  });
}

// 4) 30-minute video @ 2 fps = 3,600 frames (targets appear in bursts)
for (let i = 0; i < 3600; i++) {
  const t = i * 0.5;
  const sid = `vid_${i}`;
  const faces: FindDetectedFace[] = [];
  if (i >= 100 && i < 120) {
    faces.push({ faceIndex: 0, bboxNorm: [0.3, 0.2, 0.5, 0.5], detScore: 0.92, blurScore: 140, faceSizePx: 95, embedding: addNoise(rng, targetVecs[0], 0.06) });
    truth.set(`${sid}::0`, 'p0');
  } else if (i >= 1000 && i < 1012) {
    faces.push({ faceIndex: 0, bboxNorm: [0.35, 0.2, 0.55, 0.5], detScore: 0.88, blurScore: 110, faceSizePx: 85, embedding: addNoise(rng, targetVecs[7], 0.07) });
    truth.set(`${sid}::0`, 'p7');
  } else if (i % 6 === 0) {
    faces.push({ faceIndex: 0, bboxNorm: [0.4, 0.25, 0.6, 0.55], detScore: 0.86, blurScore: 120, faceSizePx: 90, embedding: distractorVecs[i % distractorVecs.length] });
    truth.set(`${sid}::0`, 'distractor');
  }
  scanned.push({
    sourceItem: {
      id: sid,
      sourceKind: 'video-frame',
      fileName: `long_video_${t.toFixed(1)}s.jpg`,
      relPath: 'long_video.mp4',
      videoId: 'vid_long',
      videoFileName: 'long_video.mp4',
      timestampSeconds: t,
      durationSeconds: 1800,
    },
    faces,
  });
}

const totalFaces = scanned.reduce((s, r) => s + r.faces.length, 0);
const t0 = performance.now();
const matches = rematchAllSources(scanned, people, {
  confidentThreshold: DEFAULT_FIND_CONFIDENT_THRESHOLD,
});
const elapsedMs = performance.now() - t0;

const { confidentByPerson, possibleByPerson, notFoundPeople } = categorizeFindResults(people, matches);

let wrongMatchesConfident = 0;
let wrongMatchesPossible = 0;
let missedPeople = 0;
let samePhotoViolations = 0;

for (const m of matches) {
  const gt = truth.get(`${m.sourceItem.id}::${m.faceIndex}`);
  if (gt !== m.personId) {
    if (m.status === 'confident' || m.status === 'confirmed') wrongMatchesConfident += 1;
    else if (m.status === 'possible') wrongMatchesPossible += 1;
  }
}

for (let i = 0; i < 10; i++) {
  const pid = `p${i}`;
  if ((confidentByPerson.get(pid)?.length ?? 0) + (possibleByPerson.get(pid)?.length ?? 0) === 0) {
    missedPeople += 1;
  }
}

const seenPerSourcePerson = new Set<string>();
for (const m of matches) {
  const k = `${m.sourceItem.id}::${m.personId}`;
  if (seenPerSourcePerson.has(k)) samePhotoViolations += 1;
  seenPerSourcePerson.add(k);
}

const p0Ranges = computeVideoTimeRanges(matches, 'p0', 1.6);
const p7Ranges = computeVideoTimeRanges(matches, 'p7', 1.6);

console.log('=== FIND PEOPLE SYNTHETIC BENCHMARK (NOT real user photos) ===');
console.log(`People: 12 target (10 present, 2 absent) | Sources: ${scanned.length} (40 photos, 1x 120-face crowd, 20 PDF pages, 3600 video frames = 30 min @ 2 fps)`);
console.log(`Total faces scanned: ${totalFaces}`);
console.log(`Matching latency (Node CPU): ${elapsedMs.toFixed(1)} ms (${((totalFaces * people.length) / Math.max(0.001, elapsedMs / 1000)).toFixed(0)} comparisons/s)`);
console.log(`Confident matches: ${Array.from(confidentByPerson.values()).reduce((s, l) => s + l.length, 0)}`);
console.log(`Possible matches: ${Array.from(possibleByPerson.values()).reduce((s, l) => s + l.length, 0)}`);
console.log(`Not found (expected 2: Person 11 & 12): ${notFoundPeople.map((p) => p.name).join(', ')}`);
console.log(`Missed present people (0..9): ${missedPeople}`);
console.log(`Wrong matches (Confident): ${wrongMatchesConfident}`);
console.log(`Wrong matches (Possible): ${wrongMatchesPossible}`);
console.log(`Same-photo violations: ${samePhotoViolations}`);
console.log(`Video time ranges found: p0=${p0Ranges.length} (${p0Ranges[0]?.startSeconds}s–${p0Ranges[0]?.endSeconds}s), p7=${p7Ranges.length} (${p7Ranges[0]?.startSeconds}s–${p7Ranges[0]?.endSeconds}s)`);
