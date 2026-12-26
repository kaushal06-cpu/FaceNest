export type PhotoCategory = 'sharp' | 'blurry' | 'side-face' | 'group' | 'no-face' | 'custom';

export interface FaceBox {
  /** Normalized 0..1 coordinates relative to image dimensions */
  x: number;
  y: number;
  w: number;
  h: number;
  /** CSS object-position crop helper for crisp avatar framing */
  focusX: number;
  focusY: number;
}

export interface FaceDetection {
  id: string;
  photoId: string;
  box: FaceBox;
  /** SCRFD detection confidence 0..1 */
  detConfidence: number;
  /** Laplacian variance blur score (higher = sharper) */
  blurScore: number;
  /** Estimated shortest face edge in pixels */
  faceSizePx: number;
  /** Estimated head yaw angle in degrees (0 = frontal, 75 = side profile) */
  yawDeg: number;
  /** L2-normalized ArcFace-style embedding vector */
  embedding: number[];
  /** Human-readable label hint for inspection */
  note?: string;
}

export interface PhotoItem {
  id: string;
  filename: string;
  relativePath: string;
  src: string;
  width: number;
  height: number;
  sizeBytes: number;
  category: PhotoCategory;
  capturedAt: string;
  faces: FaceDetection[];
}

export interface PersonCluster {
  id: string;
  name: string;
  isNamed: boolean;
  /** Reference face id used for cluster thumbnail */
  coverFaceId: string;
  /** Face ids belonging to this cluster */
  faceIds: string[];
  /** Centroid L2-normalized embedding */
  centroid: number[];
  /** Matched against a previously remembered named identity */
  matchedMemoryId?: string;
  /** Cosine similarity score to matched memory (if any) */
  memorySimilarity?: number;
}

export interface RememberedPerson {
  id: string;
  name: string;
  centroid: number[];
  sampleCount: number;
  avatarSrc: string;
  avatarFocusX: number;
  avatarFocusY: number;
  updatedAt: string;
}

export interface ScanThresholds {
  minDetConfidence: number;
  minBlurScore: number;
  minFaceSizePx: number;
  similarityThreshold: number;
  minClusterSize: number;
}

export interface ReviewItem {
  faceId: string;
  photoId: string;
  reasons: string[];
  suggestedClusterId?: string;
  suggestedSimilarity?: number;
}

export interface CopyOperation {
  id: string;
  sourcePath: string;
  destinationFolder: string;
  destinationPath: string;
  filename: string;
  operation: 'COPY';
  reason: 'person' | 'group-multi-copy' | 'review' | 'no-face';
  photoId: string;
}

export interface ScanResult {
  clusters: PersonCluster[];
  reviewItems: ReviewItem[];
  noFacePhotoIds: string[];
  manifest: CopyOperation[];
  scannedAt: string;
  totalFacesDetected: number;
  groupPhotoCopies: number;
}

export interface HistorySnapshot {
  label: string;
  result: ScanResult;
  timestamp: string;
}

export type PipelineStageId =
  | 'idle'
  | 'scan'
  | 'detect'
  | 'align'
  | 'embed'
  | 'cluster'
  | 'copy'
  | 'done';

export interface PipelineStage {
  id: Exclude<PipelineStageId, 'idle' | 'done'>;
  title: string;
  detail: string;
  durationMs: number;
}

export type NavTab = 'scanner' | 'people' | 'memory' | 'blueprint';
