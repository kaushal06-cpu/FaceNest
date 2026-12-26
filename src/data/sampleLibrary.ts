import { l2Normalize } from '../engine/facenestEngine';
import type { PhotoItem, PipelineStage } from '../types/facenest';

// Deterministic 12-D basis vectors representing distinct ArcFace embeddings
const BASE_MAYA = l2Normalize([0.82, 0.24, -0.31, 0.45, -0.18, 0.52, -0.11, 0.28, 0.34, -0.22, 0.16, 0.09]);
const BASE_ARJUN = l2Normalize([-0.28, 0.76, 0.41, -0.15, 0.62, -0.21, 0.49, -0.32, 0.11, 0.44, -0.29, 0.18]);
const BASE_ELENA = l2Normalize([0.15, -0.42, 0.68, 0.31, -0.54, 0.19, 0.27, 0.61, -0.38, 0.12, 0.53, -0.24]);

function jitter(base: number[], offsets: number[]): number[] {
  return l2Normalize(base.map((v, i) => v + (offsets[i] ?? 0)));
}

// Derived realistic embeddings reflecting pose/blur cosine variance
const EMB_MAYA_SHARP = jitter(BASE_MAYA, [0.02, -0.01, 0.03, -0.02, 0.01, 0.01, -0.02, 0.02, 0.0, -0.01, 0.02, -0.01]);
const EMB_MAYA_GROUP = jitter(BASE_MAYA, [-0.04, 0.06, -0.02, 0.05, -0.03, -0.02, 0.05, -0.01, -0.04, 0.03, -0.03, 0.04]);
const EMB_MAYA_BLURRY = jitter(BASE_MAYA, [0.18, -0.16, 0.21, -0.14, 0.19, -0.11, 0.17, -0.12, 0.14, -0.15, 0.11, -0.09]);

const EMB_ARJUN_SHARP = jitter(BASE_ARJUN, [0.01, 0.03, -0.02, 0.02, -0.01, 0.03, -0.02, 0.01, -0.02, 0.02, 0.01, -0.02]);
const EMB_ARJUN_SIDE = jitter(BASE_ARJUN, [0.14, -0.09, 0.11, -0.12, -0.06, 0.15, -0.08, 0.13, -0.07, 0.11, 0.09, -0.08]);
const EMB_ARJUN_GROUP = jitter(BASE_ARJUN, [-0.05, -0.04, 0.06, -0.03, 0.05, -0.04, 0.03, -0.06, 0.04, -0.03, 0.05, -0.02]);

const EMB_ELENA_GROUP = jitter(BASE_ELENA, [0.02, -0.02, 0.03, -0.01, 0.02, -0.02, 0.01, 0.03, -0.02, 0.01, -0.02, 0.02]);

export const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: 'scan',
    title: 'Scan Source Folder',
    detail: 'Read EXIF orientation and file hashes without modifying originals',
    durationMs: 420,
  },
  {
    id: 'detect',
    title: 'SCRFD Face Detection',
    detail: 'Detect frontal, side-profile, and multi-person faces with 5 landmarks',
    durationMs: 560,
  },
  {
    id: 'align',
    title: 'Align & Score Quality',
    detail: 'Warp to 112x112 canonical crop, compute Laplacian blur and face size',
    durationMs: 480,
  },
  {
    id: 'embed',
    title: 'ArcFace Embeddings',
    detail: 'Generate L2-normalized 512-D identity vectors via ONNX Runtime',
    durationMs: 580,
  },
  {
    id: 'cluster',
    title: 'HDBSCAN Clustering',
    detail: 'Group vectors by cosine similarity and match remembered people',
    durationMs: 520,
  },
  {
    id: 'copy',
    title: 'Copy-Only Output',
    detail: 'Write safe copies to person folders, Review, and No Face',
    durationMs: 460,
  },
];

export const SAMPLE_LIBRARY: PhotoItem[] = [
  {
    id: 'photo-maya-sharp',
    filename: 'IMG_4012_park_portrait.jpg',
    relativePath: 'DCIM/Camera/IMG_4012_park_portrait.jpg',
    src: '/src/assets/images/sample_sharp_maya_1798270538411.jpg',
    width: 1024,
    height: 1024,
    sizeBytes: 3_420_000,
    category: 'sharp',
    capturedAt: '2026-10-14 14:22',
    faces: [
      {
        id: 'face-maya-1',
        photoId: 'photo-maya-sharp',
        box: { x: 0.38, y: 0.23, w: 0.24, h: 0.26, focusX: 50, focusY: 36 },
        detConfidence: 0.98,
        blurScore: 342.4,
        faceSizePx: 248,
        yawDeg: 4,
        embedding: EMB_MAYA_SHARP,
        note: 'Sharp frontal portrait',
      },
    ],
  },
  {
    id: 'photo-arjun-sharp',
    filename: 'IMG_4029_cafe_portrait.jpg',
    relativePath: 'DCIM/Camera/IMG_4029_cafe_portrait.jpg',
    src: '/src/assets/images/sample_sharp_arjun_1798270537932.jpg',
    width: 1024,
    height: 1024,
    sizeBytes: 3_180_000,
    category: 'sharp',
    capturedAt: '2026-10-15 10:08',
    faces: [
      {
        id: 'face-arjun-1',
        photoId: 'photo-arjun-sharp',
        box: { x: 0.40, y: 0.19, w: 0.20, h: 0.24, focusX: 50, focusY: 31 },
        detConfidence: 0.97,
        blurScore: 318.9,
        faceSizePx: 214,
        yawDeg: 6,
        embedding: EMB_ARJUN_SHARP,
        note: 'Sharp frontal portrait',
      },
    ],
  },
  {
    id: 'photo-maya-blurry',
    filename: 'IMG_4041_dusk_walk_blur.jpg',
    relativePath: 'DCIM/Camera/IMG_4041_dusk_walk_blur.jpg',
    src: '/src/assets/images/sample_blurry_maya_1798270538996.jpg',
    width: 1024,
    height: 1024,
    sizeBytes: 2_640_000,
    category: 'blurry',
    capturedAt: '2026-10-15 18:54',
    faces: [
      {
        id: 'face-maya-blur',
        photoId: 'photo-maya-blurry',
        box: { x: 0.39, y: 0.29, w: 0.12, h: 0.14, focusX: 45, focusY: 36 },
        detConfidence: 0.66,
        blurScore: 54.2,
        faceSizePx: 122,
        yawDeg: 28,
        embedding: EMB_MAYA_BLURRY,
        note: 'Motion blur & low confidence',
      },
    ],
  },
  {
    id: 'photo-arjun-side',
    filename: 'IMG_4055_window_profile.jpg',
    relativePath: 'DCIM/Camera/IMG_4055_window_profile.jpg',
    src: '/src/assets/images/sample_sideface_arjun_1798270539222.jpg',
    width: 1024,
    height: 1024,
    sizeBytes: 2_950_000,
    category: 'side-face',
    capturedAt: '2026-10-16 09:40',
    faces: [
      {
        id: 'face-arjun-side',
        photoId: 'photo-arjun-side',
        box: { x: 0.36, y: 0.26, w: 0.23, h: 0.26, focusX: 49, focusY: 39 },
        detConfidence: 0.84,
        blurScore: 264.7,
        faceSizePx: 236,
        yawDeg: 74,
        embedding: EMB_ARJUN_SIDE,
        note: 'Side-profile (74° yaw)',
      },
    ],
  },
  {
    id: 'photo-group-rooftop',
    filename: 'IMG_4088_rooftop_trio.jpg',
    relativePath: 'DCIM/Camera/IMG_4088_rooftop_trio.jpg',
    src: '/src/assets/images/sample_group_friends_1798270540906.jpg',
    width: 1200,
    height: 900,
    sizeBytes: 4_820_000,
    category: 'group',
    capturedAt: '2026-10-17 17:45',
    faces: [
      {
        id: 'face-group-maya',
        photoId: 'photo-group-rooftop',
        box: { x: 0.23, y: 0.34, w: 0.16, h: 0.22, focusX: 31, focusY: 45 },
        detConfidence: 0.96,
        blurScore: 288.1,
        faceSizePx: 192,
        yawDeg: 11,
        embedding: EMB_MAYA_GROUP,
        note: 'Group photo (left)',
      },
      {
        id: 'face-group-arjun',
        photoId: 'photo-group-rooftop',
        box: { x: 0.43, y: 0.23, w: 0.14, h: 0.21, focusX: 50, focusY: 33 },
        detConfidence: 0.97,
        blurScore: 294.6,
        faceSizePx: 174,
        yawDeg: 5,
        embedding: EMB_ARJUN_GROUP,
        note: 'Group photo (center)',
      },
      {
        id: 'face-group-elena',
        photoId: 'photo-group-rooftop',
        box: { x: 0.61, y: 0.33, w: 0.16, h: 0.23, focusX: 69, focusY: 44 },
        detConfidence: 0.95,
        blurScore: 281.3,
        faceSizePx: 196,
        yawDeg: 14,
        embedding: EMB_ELENA_GROUP,
        note: 'Group photo (right)',
      },
    ],
  },
  {
    id: 'photo-alpine-noface',
    filename: 'IMG_4103_alpine_lake.jpg',
    relativePath: 'DCIM/Camera/IMG_4103_alpine_lake.jpg',
    src: '/src/assets/images/sample_noface_mountain_1798270539586.jpg',
    width: 1200,
    height: 900,
    sizeBytes: 5_110_000,
    category: 'no-face',
    capturedAt: '2026-10-18 19:18',
    faces: [],
  },
];

export const EMBEDDING_SEEDS = {
  maya: BASE_MAYA,
  arjun: BASE_ARJUN,
  elena: BASE_ELENA,
};
