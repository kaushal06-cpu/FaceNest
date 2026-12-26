import type { BackendHealth, BackendJobSnapshot, BackendRunDetail, BackendRunSummary } from '../types/facenest';

const API_BASE = '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function mediaUrl(absPath: string): string {
  return `/api/file?path=${encodeURIComponent(absPath)}`;
}

export function mediaDownloadUrl(absPath: string): string {
  return `/api/file?path=${encodeURIComponent(absPath)}&download=1`;
}

export function runZipUrl(runId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/download-zip`;
}

export const backendApi = {
  health: () => requestJson<BackendHealth>('/api/health'),

  pickFolder: (title = 'Choose a folder') =>
    requestJson<{ path: string | null }>(`/api/system/pick-folder?title=${encodeURIComponent(title)}`, {
      method: 'POST',
    }),
  pickFile: (kind: 'video' | 'image' | 'audio') =>
    requestJson<{ path: string | null }>(`/api/system/pick-file?kind=${kind}`, { method: 'POST' }),
  pickFiles: (kind: 'image' | 'video' | 'audio' = 'image') =>
    requestJson<{ paths: string[] }>(`/api/system/pick-files?kind=${kind}`, { method: 'POST' }),
  saveFile: (defaultName: string, extension: string) =>
    requestJson<{ path: string | null }>(
      `/api/system/save-file?default_name=${encodeURIComponent(defaultName)}&extension=${encodeURIComponent(extension)}`,
      { method: 'POST' }
    ),
  openFolder: (path: string) =>
    requestJson<{ opened: string }>('/api/system/open-folder', {
      method: 'POST',
      body: JSON.stringify({ path }),
    }),
  listFolderPhotos: (path: string) =>
    requestJson<{ folder: string; count: number; photos: string[] }>(
      `/api/folder/photos?path=${encodeURIComponent(path)}`
    ),
  uploadFiles: (files: File[], folderName = 'browser_upload') => {
    const fd = new FormData();
    fd.append('folder_name', folderName);
    for (const file of files) {
      fd.append('files', file, file.name);
    }
    return requestJson<{
      session_id: string;
      upload_dir: string;
      count: number;
      files: Array<{ name: string; path: string; size: number }>;
      skipped: string[];
    }>('/api/uploads', { method: 'POST', body: fd });
  },

  startSort: (body: {
    folder_path: string;
    match_threshold: number;
    fast: boolean;
    retry_closeup: boolean;
    copy_files: boolean;
  }) =>
    requestJson<BackendJobSnapshot>('/api/sort/start', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getJob: (jobId: string) => requestJson<BackendJobSnapshot>(`/api/jobs/${jobId}`),
  pauseJob: (jobId: string) => requestJson<BackendJobSnapshot>(`/api/jobs/${jobId}/pause`, { method: 'POST' }),
  resumeJob: (jobId: string) => requestJson<BackendJobSnapshot>(`/api/jobs/${jobId}/resume`, { method: 'POST' }),
  cancelJob: (jobId: string) => requestJson<BackendJobSnapshot>(`/api/jobs/${jobId}/cancel`, { method: 'POST' }),

  regroupRun: (runId: string, match_threshold: number, apply_copy = false) =>
    requestJson<{ run_id: string; payload: Record<string, unknown>; undo_depth: number }>(
      `/api/runs/${runId}/regroup`,
      {
        method: 'POST',
        body: JSON.stringify({ match_threshold, apply_copy }),
      }
    ),

  clearCache: () => requestJson<{ cleared_entries: number }>('/api/cache', { method: 'DELETE' }),

  probeVideo: (path: string) =>
    requestJson<{
      video: {
        path: string;
        width: number;
        height: number;
        fps: number;
        duration_seconds: number;
        decoded_frame_count: number;
        file_size_bytes: number;
      };
      estimated_mb: number;
      disk_check: { ok: boolean; free_mb: number; required_mb: number };
    }>(`/api/video/probe?path=${encodeURIComponent(path)}`),

  extractVideo: (body: {
    video_path: string;
    output_dir?: string;
    classify_people: boolean;
    match_threshold: number;
    jpeg_quality: number;
  }) =>
    requestJson<BackendJobSnapshot>('/api/video/extract', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  pagedFrames: (framesDir: string, page: number, pageSize = 48) =>
    requestJson<{
      frames_dir: string;
      total_frames: number;
      page: number;
      page_size: number;
      total_pages: number;
      frames: Array<{ index: number; name: string; path: string }>;
    }>(
      `/api/video/frames?frames_dir=${encodeURIComponent(framesDir)}&page=${page}&page_size=${pageSize}`
    ),

  makeVideo: (body: {
    image_paths: string[];
    output_path: string;
    seconds_per_image: number;
    resolution: string;
    fade_seconds: number;
    music_path?: string;
    title: string;
  }) =>
    requestJson<{
      output_path: string;
      image_count: number;
      resolution: string;
      duration_seconds: number;
      file_size_bytes: number;
      elapsed_seconds: number;
      run_id?: string;
    }>('/api/make-video', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  listRuns: () => requestJson<{ runs: BackendRunSummary[] }>('/api/runs'),
  getRun: (runId: string) => requestJson<BackendRunDetail>(`/api/runs/${runId}`),
  renameRun: (runId: string, name: string) =>
    requestJson<{ ok: boolean }>(`/api/runs/${runId}`, {
      method: 'PATCH',
      body: JSON.stringify({ name }),
    }),
  removeRun: (runId: string) =>
    requestJson<{ ok: boolean }>(`/api/runs/${runId}`, { method: 'DELETE' }),

  bestShots: (runId: string) =>
    requestJson<{
      best_shots: Array<{
        cluster_id: string;
        name: string;
        best_shot: {
          photo_path: string;
          quality_score: number;
          blur_score: number;
          det_score: number;
          face_size_px: number;
        } | null;
        ranked_count: number;
      }>;
    }>(`/api/runs/${runId}/best-shots`),

  togetherAlbums: (runId: string) =>
    requestJson<{
      albums: Array<{
        album_id: string;
        people_ids: string[];
        title: string;
        photo_count: number;
        photo_paths: string[];
      }>;
    }>(`/api/runs/${runId}/together-albums`),

  personTimeline: (runId: string, fps = 25) =>
    requestJson<{
      timelines: Array<{
        cluster_id: string;
        name: string;
        total_frames_present: number;
        total_duration_seconds: number;
        segments: Array<{
          start_frame: number;
          end_frame: number;
          start_seconds: number;
          end_seconds: number;
          frame_count: number;
        }>;
      }>;
    }>(`/api/runs/${runId}/person-timeline?fps=${fps}`),

  blurryItems: (runId: string, threshold: number) =>
    requestJson<{ blurry: Array<{ photo_path: string; blur_score: number }> }>(
      `/api/runs/${runId}/blurry?threshold=${threshold}`
    ),

  duplicates: (folder: string) =>
    requestJson<{
      groups: Array<{ sha256: string; count: number; wasted_bytes: number; paths: string[] }>;
    }>(`/api/duplicates?folder=${encodeURIComponent(folder)}`),

  cleanupMove: (paths: string[], trash_dir: string) =>
    requestJson<{ moved_count: number; trash_dir: string; manifest_path: string }>(
      '/api/cleanup/move',
      { method: 'POST', body: JSON.stringify({ paths, trash_dir }) }
    ),

  cleanupRestore: (manifest_path: string) =>
    requestJson<{ restored_count: number }>('/api/cleanup/restore', {
      method: 'POST',
      body: JSON.stringify({ manifest_path }),
    }),

  contactSheetPdf: (body: {
    image_paths: string[];
    output_path: string;
    title: string;
    cols?: number;
    rows?: number;
  }) =>
    requestJson<{ output_path: string; pages: number; image_count: number; file_size_bytes: number }>(
      '/api/contact-sheet-pdf',
      { method: 'POST', body: JSON.stringify(body) }
    ),

  selfieSearch: (runId: string, file: File, threshold: number) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('threshold', String(threshold));
    return requestJson<{
      matches: Array<{ photo_path: string; similarity: number; det_score: number; blur_score: number }>;
      message?: string;
    }>(`/api/runs/${runId}/selfie-search`, { method: 'POST', body: fd });
  },

  renameCluster: (runId: string, clusterId: string, name: string) =>
    requestJson<{ payload: Record<string, unknown>; undo_depth: number }>(
      `/api/runs/${runId}/clusters/${clusterId}/rename`,
      { method: 'POST', body: JSON.stringify({ name }) }
    ),

  mergeClusters: (runId: string, targetId: string, sourceId: string) =>
    requestJson<{ payload: Record<string, unknown>; undo_depth: number }>(
      `/api/runs/${runId}/clusters/merge`,
      { method: 'POST', body: JSON.stringify({ target_id: targetId, source_id: sourceId }) }
    ),

  splitCluster: (runId: string, clusterId: string, faceId: string) =>
    requestJson<{ payload: Record<string, unknown>; undo_depth: number }>(
      `/api/runs/${runId}/clusters/${clusterId}/split`,
      { method: 'POST', body: JSON.stringify({ face_id: faceId }) }
    ),

  undoRun: (runId: string) =>
    requestJson<{ ok: boolean; undone_action?: string; payload?: Record<string, unknown>; undo_depth?: number }>(
      `/api/runs/${runId}/undo`,
      { method: 'POST' }
    ),

  exportPersonVideo: (
    runId: string,
    clusterId: string,
    body: { output_path?: string; seconds_per_image?: number; resolution?: string; fade_seconds?: number; music_path?: string }
  ) =>
    requestJson<{ output_path: string; duration_seconds: number; file_size_bytes: number }>(
      `/api/runs/${runId}/clusters/${clusterId}/export-video`,
      { method: 'POST', body: JSON.stringify(body) }
    ),
};
