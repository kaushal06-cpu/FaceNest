export type SupportedExt = 'jpg' | 'jpeg' | 'jpe' | 'jfif' | 'png' | 'webp' | 'heic' | 'heif';

export type ThemeMode = 'light' | 'dark';

export type LogoVariant = 'woven' | 'brush' | 'etched';

export type AppTab = 'sort' | 'find' | 'video' | 'studio' | 'history' | 'extras';

export type ReviewReasonCode =
  | 'low_score'
  | 'blur'
  | 'small'
  | 'side_angle'
  | 'ambiguous';

export interface EngineFaceObservation {
  /** 0..1 exposure quality of the aligned face; absent on scans made before it was measured. */
  light_score?: number;
  /** 0..1 visible detail around the eyes (low for dark glasses, closed or blurred eyes). */
  eye_detail?: number;
  face_id: string;
  photo_path: string;
  bbox?: number[];
  bbox_norm?: [number, number, number, number];
  landmarks_5?: number[][];
  det_score: number;
  blur_score: number;
  face_size_px: number;
  embedding: number[];
  constraint_key?: string;
  review_reasons?: ReviewReasonCode[];
}

export interface EnginePersonCluster {
  cluster_id: string;
  name: string;
  is_named: boolean;
  face_ids: string[];
  photo_paths?: string[];
  photo_count?: number;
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
  reason: 'person' | 'group' | 'others' | 'review' | 'no_face';
}

export interface EngineImportResult {
  run_id?: string;
  input_dir: string;
  output_dir: string;
  similarity_threshold: number;
  match_threshold?: number;
  total_images_scanned: number;
  model_name?: string;
  provider?: string;
  cache_hits?: number;
  images_per_sec?: number;
  elapsed_seconds?: number;
  max_between_person_similarity?: number | null;
  clusters: EnginePersonCluster[];
  others_faces?: EngineFaceObservation[];
  others_paths?: string[];
  review_faces: EngineFaceObservation[];
  review_paths?: string[];
  no_face_paths: string[];
  unreadable_files: EngineUnreadableFile[];
  copy_actions: EngineCopyAction[];
  all_faces?: EngineFaceObservation[];
}

export interface BackendHealth {
  ok: boolean;
  offline: boolean;
  engine_ready: boolean;
  insightface_installed: boolean;
  providers: string[];
  active_provider: string;
  ffmpeg_installed: boolean;
  ffprobe_installed: boolean;
  missing: string[];
  os?: string;
  cache: { cached_files: number };
  runs_count: number;
  resolutions: string[];
}

export interface BackendJobSnapshot {
  job_id: string;
  job_type: string;
  status: 'queued' | 'running' | 'paused' | 'completed' | 'cancelled' | 'error';
  done: number;
  total: number;
  percent: number;
  images_per_sec: number;
  elapsed_seconds: number;
  eta_seconds: number | null;
  cache_hits: number;
  message: string;
  error: string | null;
  run_id: string | null;
}

export interface BackendRunSummary {
  id: string;
  name: string;
  run_type: 'photos' | 'video' | 'slideshow';
  source_path: string;
  output_dir: string;
  status: string;
  created_at: number;
  match_threshold: number;
  total_items: number;
  people_count: number;
  review_count: number;
  no_face_count: number;
  unreadable_count: number;
  images_per_sec: number;
  elapsed_seconds: number;
  provider: string;
  cache_hits: number;
  thumbnails: string[];
}

export interface BackendRunDetail extends BackendRunSummary {
  payload: Record<string, unknown>;
  undo_depth?: number;
}
