export type SupportedExt = 'jpg' | 'jpeg' | 'png' | 'webp' | 'heic' | 'heif';

export interface ScannedLocalFile {
  id: string;
  relativePath: string;
  filename: string;
  ext: SupportedExt;
  sizeBytes: number;
  previewUrl?: string;
  width?: number;
  height?: number;
  exifOrientation: number;
  blurScore?: number;
  status: 'ok' | 'unreadable' | 'needs-native-heic';
  errorReason?: string;
  plannedCopyName: string;
  isDuplicateFilename: boolean;
}

export interface EngineFaceObservation {
  face_id: string;
  photo_path: string;
  bbox: number[];
  landmarks_5?: number[][];
  det_score: number;
  blur_score: number;
  face_size_px: number;
  embedding: number[];
}

export interface EnginePersonCluster {
  cluster_id: string;
  name: string;
  is_named: boolean;
  face_ids: string[];
  centroid: number[];
}

export interface EngineUnreadableFile {
  path: string;
  reason: string;
}

export interface EngineCopyAction {
  source_path: string;
  destination_path: string;
  destination_folder: string;
  reason: 'person' | 'group' | 'review' | 'no_face';
}

export interface EngineImportResult {
  input_dir: string;
  output_dir: string;
  similarity_threshold: number;
  total_images_scanned: number;
  clusters: EnginePersonCluster[];
  review_faces: EngineFaceObservation[];
  no_face_paths: string[];
  unreadable_files: EngineUnreadableFile[];
  copy_actions: EngineCopyAction[];
  /** Optional flat list of all faces if exported for live threshold re-clustering */
  all_faces?: EngineFaceObservation[];
}

export interface HistoryEntry {
  label: string;
  result: EngineImportResult;
}

export type AppTab = 'scan' | 'video' | 'folders' | 'review' | 'code';
