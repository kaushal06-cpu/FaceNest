"""FaceNest Local Offline FastAPI Backend.

Runs entirely on 127.0.0.1 (no cloud uploads, no telemetry).
Exposes REST APIs for:
  - Stage 1 & 2: Folder sorting, live threshold regrouping, cache stats, pause/resume/cancel
  - Stage 3: Full-length FFmpeg frame extraction with disk check & paged thumbnails
  - Stage 4: FFmpeg slideshow MP4 maker (seconds, resolution, fade, optional music)
  - Stage 5: SQLite history (list, reopen, rename, open folder, remove)
  - Stage 6: Selfie search, best shot, duplicates, blur finder, appearance video, merge/split/rename/undo
  - Native desktop file/folder picker dialogs (via tkinter)

Start with one command from repo root:
  python3 start_facenest.py
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.core.db import FaceNestDB
from backend.core.extras import (
    export_person_appearances_video,
    find_blurry_items,
    find_exact_duplicates,
    find_person_by_embedding,
    merge_clusters_with_undo,
    rank_best_shots_per_person,
    rename_cluster_with_undo,
    split_face_with_undo,
)
from backend.core.sorter import (
    DEFAULT_MATCH_THRESHOLD,
    JobController,
    cluster_faces_with_slider,
    detect_available_provider,
    discover_photos,
    run_folder_sort_job,
    write_sorted_output,
)
from backend.core.video_extractor import (
    check_disk_space,
    estimate_frames_bytes,
    extract_all_frames_to_disk,
    get_paged_frames,
    probe_video,
)
from backend.core.video_maker import RESOLUTIONS, build_slideshow_mp4

REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = REPO_ROOT / "dist"
ALLOWED_MEDIA_EXT = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
    ".mp3", ".wav", ".m4a", ".aac", ".flac",
}

app = FastAPI(title="FaceNest Offline Local Backend", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8765",
        "http://127.0.0.1:8765",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
)

DB = FaceNestDB()
JOBS: dict[str, JobController] = {}
JOBS_LOCK = threading.Lock()


def _register_job(job_type: str) -> JobController:
    jid = uuid.uuid4().hex[:10]
    ctrl = JobController(job_id=jid, job_type=job_type)
    with JOBS_LOCK:
        JOBS[jid] = ctrl
    return ctrl


def _get_job(job_id: str) -> JobController:
    with JOBS_LOCK:
        ctrl = JOBS.get(job_id)
    if not ctrl:
        raise HTTPException(status_code=404, detail="Job not found.")
    return ctrl


# ----------------------------------------------------------------------
# Health & Environment Capability Check
# ----------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    providers, active = detect_available_provider()
    has_insightface = False
    try:
        import insightface  # noqa: F401

        has_insightface = True
    except Exception:
        pass
    return {
        "ok": True,
        "offline": True,
        "engine_ready": bool(providers and has_insightface),
        "insightface_installed": has_insightface,
        "providers": providers,
        "active_provider": active,
        "ffmpeg_installed": bool(shutil.which("ffmpeg")),
        "ffprobe_installed": bool(shutil.which("ffprobe")),
        "cache": DB.cache_stats(),
        "runs_count": len(DB.list_runs(limit=500)),
        "resolutions": list(RESOLUTIONS.keys()),
    }


# ----------------------------------------------------------------------
# Native OS Pickers & Safe Local File Preview
# ----------------------------------------------------------------------
@app.post("/api/system/pick-folder")
def pick_folder() -> dict[str, str | None]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Select photo folder for FaceNest")
        root.destroy()
        return {"path": selected or None}
    except Exception as exc:
        raise HTTPException(status_code=501, detail=f"Desktop picker unavailable: {exc}")


@app.post("/api/system/pick-file")
def pick_file(kind: str = Query("video", pattern="^(video|image|audio)$")) -> dict[str, str | None]:
    filetypes = {
        "video": [("Video files", "*.mp4 *.mov *.avi *.mkv *.webm *.m4v *.3gp"), ("All files", "*.*")],
        "image": [("Image files", "*.jpg *.jpeg *.png *.webp *.bmp *.heic *.heif"), ("All files", "*.*")],
        "audio": [("Audio files", "*.mp3 *.wav *.m4a *.aac *.flac"), ("All files", "*.*")],
    }[kind]
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(title=f"Select {kind} file", filetypes=filetypes)
        root.destroy()
        return {"path": selected or None}
    except Exception as exc:
        raise HTTPException(status_code=501, detail=f"Desktop picker unavailable: {exc}")


@app.post("/api/system/open-folder")
def open_folder(body: dict[str, str]) -> dict[str, Any]:
    raw = (body.get("path") or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Folder path is required.")
    target = Path(raw).resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Folder does not exist.")
    sys_name = platform.system()
    if sys_name == "Windows":
        subprocess.Popen(["explorer", str(target)])
    elif sys_name == "Darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return {"opened": str(target)}


@app.get("/api/file")
def serve_local_media(path: str = Query(...)):
    target = Path(path).resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    if target.suffix.lower() not in ALLOWED_MEDIA_EXT:
        raise HTTPException(status_code=403, detail="Only image, video, and audio files can be previewed.")
    return FileResponse(str(target))


@app.get("/api/folder/photos")
def list_folder_photos(path: str = Query(...)) -> dict[str, Any]:
    target = Path(path).resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Folder not found.")
    photos = discover_photos(target)
    return {"folder": str(target), "count": len(photos), "photos": [str(p) for p in photos]}


# ----------------------------------------------------------------------
# Stage 1 & 2: Sort Photos + Slider Regroup + Pause / Resume / Cancel
# ----------------------------------------------------------------------
class SortRequest(BaseModel):
    folder_path: str
    match_threshold: float = Field(default=DEFAULT_MATCH_THRESHOLD, ge=0.15, le=0.95)
    fast: bool = False
    det_size: int | None = None
    retry_closeup: bool = False
    copy_files: bool = True


@app.post("/api/sort/start")
def start_sort(req: SortRequest) -> dict[str, Any]:
    ctrl = _register_job("photos")

    def worker() -> None:
        try:
            run_folder_sort_job(
                req.folder_path,
                DB,
                ctrl,
                match_threshold=req.match_threshold,
                fast=req.fast,
                det_size=req.det_size,
                retry_closeup=req.retry_closeup,
                copy_files=req.copy_files,
            )
        except Exception as exc:
            ctrl.status = "error"
            ctrl.error = str(exc)

    threading.Thread(target=worker, daemon=True).start()
    return ctrl.snapshot()


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    return _get_job(job_id).snapshot()


@app.post("/api/jobs/{job_id}/pause")
def pause_job(job_id: str) -> dict[str, Any]:
    ctrl = _get_job(job_id)
    ctrl.pause()
    return ctrl.snapshot()


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str) -> dict[str, Any]:
    ctrl = _get_job(job_id)
    ctrl.resume()
    return ctrl.snapshot()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    ctrl = _get_job(job_id)
    ctrl.cancel()
    return ctrl.snapshot()


class RegroupRequest(BaseModel):
    match_threshold: float = Field(ge=0.15, le=0.95)
    apply_copy: bool = False


@app.post("/api/runs/{run_id}/regroup")
def regroup_run(run_id: str, req: RegroupRequest) -> dict[str, Any]:
    run = DB.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    payload = dict(run["payload"])
    all_faces = payload.get("all_faces") or []
    if not all_faces:
        raise HTTPException(status_code=400, detail="This run has no cached face embeddings to regroup.")

    clustered = cluster_faces_with_slider(all_faces, match_threshold=req.match_threshold)
    payload["match_threshold"] = req.match_threshold
    payload["clusters"] = clustered["clusters"]
    payload["review_faces"] = clustered["review_faces"]
    payload["review_paths"] = clustered["review_paths"]
    payload["max_between_person_similarity"] = clustered["max_between_person_similarity"]

    if req.apply_copy and payload.get("input_dir") and payload.get("output_dir"):
        actions = write_sorted_output(
            Path(payload["input_dir"]),
            Path(payload["output_dir"]),
            clustered,
            payload.get("no_face_paths", []),
            payload.get("unreadable_files", []),
        )
        payload["copy_actions"] = actions

    DB.update_run_payload(
        run_id,
        payload,
        match_threshold=req.match_threshold,
        people_count=len(clustered["clusters"]),
        review_count=len(clustered["review_paths"]),
        save_undo_label=f"Regroup at {req.match_threshold:.2f}",
    )
    return {"run_id": run_id, "payload": payload, "undo_depth": DB.undo_depth(run_id)}


@app.delete("/api/cache")
def clear_cache() -> dict[str, int]:
    deleted = DB.clear_cache()
    return {"cleared_entries": deleted}


# ----------------------------------------------------------------------
# Stage 3: Full-Length Video Frame Extraction & Paged Thumbnails
# ----------------------------------------------------------------------
@app.get("/api/video/probe")
def api_probe_video(path: str = Query(...)) -> dict[str, Any]:
    info = probe_video(path)
    est = estimate_frames_bytes(info["width"], info["height"], max(1, info["decoded_frame_count"]))
    disk = check_disk_space(Path(path).resolve().parent, est)
    return {"video": info, "estimated_mb": round(est / (1024 * 1024), 1), "disk_check": disk}


class VideoExtractRequest(BaseModel):
    video_path: str
    output_dir: str | None = None
    classify_people: bool = False
    match_threshold: float = Field(default=DEFAULT_MATCH_THRESHOLD, ge=0.15, le=0.95)
    jpeg_quality: int = Field(default=3, ge=2, le=15)


@app.post("/api/video/extract")
def start_video_extract(req: VideoExtractRequest) -> dict[str, Any]:
    ctrl = _register_job("video")

    def worker() -> None:
        try:
            extract_all_frames_to_disk(
                req.video_path,
                req.output_dir,
                jpeg_quality=req.jpeg_quality,
                db=DB,
                controller=ctrl,
                classify_people=req.classify_people,
                match_threshold=req.match_threshold,
            )
        except Exception as exc:
            ctrl.status = "error"
            ctrl.error = str(exc)

    threading.Thread(target=worker, daemon=True).start()
    return ctrl.snapshot()


@app.get("/api/video/frames")
def api_paged_frames(
    frames_dir: str = Query(...),
    page: int = Query(1, ge=1),
    page_size: int = Query(48, ge=1, le=200),
) -> dict[str, Any]:
    return get_paged_frames(frames_dir, page=page, page_size=page_size)


# ----------------------------------------------------------------------
# Stage 4: Make Video Slideshow MP4 with FFmpeg
# ----------------------------------------------------------------------
class MakeVideoRequest(BaseModel):
    image_paths: list[str]
    output_path: str
    seconds_per_image: float = Field(default=2.5, ge=0.5, le=30.0)
    resolution: str = "1080p"
    fade_seconds: float = Field(default=0.5, ge=0.0, le=5.0)
    music_path: str | None = None
    title: str = "FaceNest Slideshow"


@app.post("/api/make-video")
def api_make_video(req: MakeVideoRequest) -> dict[str, Any]:
    try:
        return build_slideshow_mp4(
            req.image_paths,
            req.output_path,
            seconds_per_image=req.seconds_per_image,
            resolution=req.resolution,
            fade_seconds=req.fade_seconds,
            music_path=req.music_path or None,
            db=DB,
            title=req.title,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------------------
# Stage 5: SQLite History CRUD
# ----------------------------------------------------------------------
@app.get("/api/runs")
def api_list_runs(limit: int = Query(100, ge=1, le=500)) -> dict[str, Any]:
    return {"runs": DB.list_runs(limit=limit)}


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> dict[str, Any]:
    run = DB.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    run["undo_depth"] = DB.undo_depth(run_id)
    return run


@app.patch("/api/runs/{run_id}")
def api_rename_run(run_id: str, body: dict[str, str]) -> dict[str, Any]:
    name = (body.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name cannot be empty.")
    if not DB.rename_run(run_id, name):
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"ok": True, "id": run_id, "name": name}


@app.delete("/api/runs/{run_id}")
def api_remove_run(run_id: str) -> dict[str, Any]:
    if not DB.remove_run(run_id):
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"ok": True, "removed_id": run_id}


# ----------------------------------------------------------------------
# Stage 6: Extras (selfie search, best shot, duplicates, blur, merge/split/rename/undo)
# ----------------------------------------------------------------------
@app.get("/api/runs/{run_id}/best-shots")
def api_best_shots(run_id: str) -> dict[str, Any]:
    run = DB.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"best_shots": rank_best_shots_per_person(run["payload"])}


@app.get("/api/runs/{run_id}/blurry")
def api_blurry(run_id: str, threshold: float = Query(45.0, ge=1.0, le=500.0)) -> dict[str, Any]:
    run = DB.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"blurry": find_blurry_items(run["payload"], blur_threshold=threshold)}


@app.get("/api/duplicates")
def api_duplicates(folder: str = Query(...)) -> dict[str, Any]:
    return {"groups": find_exact_duplicates(folder)}


@app.post("/api/runs/{run_id}/selfie-search")
async def api_selfie_search(
    run_id: str,
    file: UploadFile = File(...),
    threshold: float = Form(0.45),
) -> dict[str, Any]:
    run = DB.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    try:
        import sys

        engine_dir = str(REPO_ROOT / "facenest_pc_engine")
        if engine_dir not in sys.path:
            sys.path.insert(0, engine_dir)
        import facenest_sort  # type: ignore

        suffix = Path(file.filename or "selfie.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            data = await file.read()
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            engine = facenest_sort.load_engine(fast=False)
            img = facenest_sort.read_photo(tmp_path)
            if img is None:
                raise HTTPException(status_code=400, detail="Could not read selfie image.")
            faces = facenest_sort.analyse(engine, img, retry_closeup=True)
            if not faces:
                return {"matches": [], "message": "No face detected in the selfie."}
            query_emb = faces[0][0]
            matches = find_person_by_embedding(
                query_emb, run["payload"].get("all_faces", []), threshold=threshold
            )
            return {"matches": matches, "threshold": threshold}
        finally:
            tmp_path.unlink(missing_ok=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=501, detail=f"Selfie search requires InsightFace/ONNX Runtime: {exc}")


@app.post("/api/runs/{run_id}/clusters/{cluster_id}/rename")
def api_rename_cluster(run_id: str, cluster_id: str, body: dict[str, str]) -> dict[str, Any]:
    payload = rename_cluster_with_undo(DB, run_id, cluster_id, body.get("name", ""))
    return {"payload": payload, "undo_depth": DB.undo_depth(run_id)}


@app.post("/api/runs/{run_id}/clusters/merge")
def api_merge_clusters(run_id: str, body: dict[str, str]) -> dict[str, Any]:
    payload = merge_clusters_with_undo(DB, run_id, body.get("target_id", ""), body.get("source_id", ""))
    return {"payload": payload, "undo_depth": DB.undo_depth(run_id)}


@app.post("/api/runs/{run_id}/clusters/{cluster_id}/split")
def api_split_cluster(run_id: str, cluster_id: str, body: dict[str, str]) -> dict[str, Any]:
    payload = split_face_with_undo(DB, run_id, cluster_id, body.get("face_id", ""))
    return {"payload": payload, "undo_depth": DB.undo_depth(run_id)}


@app.post("/api/runs/{run_id}/undo")
def api_undo(run_id: str) -> dict[str, Any]:
    res = DB.undo_last_change(run_id)
    if not res:
        return JSONResponse({"ok": False, "message": "Nothing to undo."}, status_code=200)
    return {"ok": True, **res, "undo_depth": DB.undo_depth(run_id)}


@app.post("/api/runs/{run_id}/clusters/{cluster_id}/export-video")
def api_person_video(run_id: str, cluster_id: str, body: dict[str, Any]) -> dict[str, Any]:
    out = body.get("output_path")
    if not out:
        run = DB.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found.")
        out = str(Path(run["output_dir"]) / f"{cluster_id}_appearances.mp4")
    return export_person_appearances_video(
        DB,
        run_id,
        cluster_id,
        out,
        seconds_per_image=float(body.get("seconds_per_image", 2.0)),
        resolution=str(body.get("resolution", "1080p")),
        fade_seconds=float(body.get("fade_seconds", 0.35)),
        music_path=body.get("music_path") or None,
    )


# ----------------------------------------------------------------------
# Serve built React app (single-command production mode)
# ----------------------------------------------------------------------
if DIST_DIR.exists() and (DIST_DIR / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        candidate = DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(DIST_DIR / "index.html"))
