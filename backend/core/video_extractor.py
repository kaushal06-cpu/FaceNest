"""Stage 3: Full-length video frame extraction to disk with disk-space guard.

Extracts EVERY decoded frame with NO frame limit directly to disk using FFmpeg
(`-fps_mode passthrough` or `-vsync 0`), checks free disk space before writing,
and exposes paged thumbnail listings so the browser never loads all frames into RAM.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .db import FaceNestDB
from .sorter import JobController

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp", ".m4v"}


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Required tool '{name}' was not found on PATH. Install FFmpeg to use video features.")
    return path


def probe_video(video_path: str | Path) -> dict[str, Any]:
    """Reads true metadata and decoded frame count using ffprobe."""
    ffprobe = _require_tool("ffprobe")
    vp = Path(video_path).resolve()
    if not vp.exists() or not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,duration",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(vp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip() or 'unknown error'}")

    data = json.loads(proc.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}

    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    fps_raw = str(stream.get("r_frame_rate") or "0/1")
    if "/" in fps_raw:
        num, den = fps_raw.split("/", 1)
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(fps_raw or 0.0)

    duration = float(stream.get("duration") or fmt.get("duration") or 0.0)
    nb_read = stream.get("nb_read_frames")
    nb_hdr = stream.get("nb_frames")
    decoded_frames = 0
    if nb_read and str(nb_read).isdigit():
        decoded_frames = int(nb_read)
    elif nb_hdr and str(nb_hdr).isdigit():
        decoded_frames = int(nb_hdr)

    return {
        "path": str(vp),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_seconds": round(duration, 3),
        "decoded_frame_count": decoded_frames,
        "file_size_bytes": int(fmt.get("size") or vp.stat().st_size),
    }


def estimate_frames_bytes(width: int, height: int, frame_count: int, jpeg_q: int = 3) -> int:
    """Conservative byte estimate per JPEG frame so extraction doesn't fill the disk."""
    pixels = max(320 * 240, width * height)
    # Typical JPEG bytes per pixel at high quality (q=2..5) ~0.18–0.32
    bpp = 0.28 if jpeg_q <= 3 else 0.18
    per_frame = max(18_000, int(pixels * bpp))
    return per_frame * max(1, frame_count)


def check_disk_space(target_dir: Path, required_bytes: int, safety_factor: float = 1.2) -> dict[str, Any]:
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(target_dir))
    needed = int(required_bytes * safety_factor)
    ok = usage.free >= needed
    return {
        "ok": ok,
        "free_bytes": int(usage.free),
        "required_bytes": needed,
        "free_mb": round(usage.free / (1024 * 1024), 1),
        "required_mb": round(needed / (1024 * 1024), 1),
    }


def extract_all_frames_to_disk(
    video_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    jpeg_quality: int = 3,
    min_free_override_bytes: int | None = None,
    db: FaceNestDB | None = None,
    controller: JobController | None = None,
    classify_people: bool = False,
    match_threshold: float = 0.45,
) -> dict[str, Any]:
    """Extracts EVERY decoded frame of a video to disk with NO frame limit."""
    ffmpeg = _require_tool("ffmpeg")
    vp = Path(video_path).resolve()
    info = probe_video(vp)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_root = Path(output_dir).resolve() if output_dir else vp.parent / f"{vp.stem}_FaceNest_Video_{stamp}"
    frames_dir = out_root / "All Frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    est_bytes = estimate_frames_bytes(
        info["width"], info["height"], max(1, info["decoded_frame_count"]), jpeg_quality
    )
    req_bytes = min_free_override_bytes if min_free_override_bytes is not None else est_bytes
    disk = check_disk_space(out_root, req_bytes)
    if not disk["ok"]:
        msg = (
            f"Not enough free disk space to extract all frames: "
            f"need ~{disk['required_mb']} MB, only {disk['free_mb']} MB free."
        )
        if controller:
            controller.status = "error"
            controller.error = msg
        raise RuntimeError(msg)

    started = time.time()
    if controller:
        controller.status = "running"
        controller.total = info["decoded_frame_count"]
        controller.started_at = started
        controller.message = "Extracting all frames to disk..."

    pattern = str(frames_dir / "frame_%06d.jpg")
    # Parameterized arg list — NO shell=True.
    # -vsync 0 preserves every single decoded frame 1:1 (no drops, no duplicates).
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(vp),
        "-vsync",
        "0",
        "-q:v",
        str(max(2, min(15, int(jpeg_quality)))),
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.strip() or "FFmpeg frame extraction failed."
        if controller:
            controller.status = "error"
            controller.error = err
        raise RuntimeError(err)

    saved_files = sorted(frames_dir.glob("frame_*.jpg"))
    saved_count = len(saved_files)
    elapsed = max(0.01, time.time() - started)
    fps_rate = saved_count / elapsed

    classification_result = None
    if classify_people and db is not None and saved_files:
        from .sorter import run_folder_sort_job

        sort_ctrl = controller or JobController(job_id="video_sort", job_type="video")
        classification_result = run_folder_sort_job(
            frames_dir,
            db,
            sort_ctrl,
            match_threshold=match_threshold,
            copy_files=True,
            output_dir=out_root / "Sorted People",
        )

    result = {
        "video_path": str(vp),
        "output_dir": str(out_root),
        "frames_dir": str(frames_dir),
        "decoded_frame_count": info["decoded_frame_count"],
        "saved_frame_count": saved_count,
        "frames_match": info["decoded_frame_count"] == 0 or saved_count == info["decoded_frame_count"],
        "width": info["width"],
        "height": info["height"],
        "fps": info["fps"],
        "duration_seconds": info["duration_seconds"],
        "disk_check": disk,
        "elapsed_seconds": round(elapsed, 2),
        "frames_per_sec": round(fps_rate, 1),
        "classified": bool(classification_result),
        "people_count": len(classification_result["clusters"]) if classification_result else 0,
    }

    if db is not None and not classify_people:
        thumbs = [str(p) for p in saved_files[:6]]
        run_id = db.create_run(
            name=f"{vp.name} (All Frames)",
            run_type="video",
            source_path=str(vp),
            output_dir=str(out_root),
            status="completed",
            match_threshold=match_threshold,
            total_items=saved_count,
            people_count=0,
            review_count=0,
            no_face_count=0,
            unreadable_count=0,
            images_per_sec=round(fps_rate, 1),
            elapsed_seconds=round(elapsed, 2),
            provider="ffmpeg",
            cache_hits=0,
            thumbnails=thumbs,
            payload=result,
        )
        result["run_id"] = run_id
        if controller:
            controller.run_id = run_id

    if controller:
        controller.done = saved_count
        controller.total = max(controller.total, saved_count)
        controller.status = "completed"
        controller.message = f"Saved {saved_count} frames to disk"

    return result


def get_paged_frames(frames_dir: str | Path, page: int = 1, page_size: int = 48) -> dict[str, Any]:
    """Lists only one page of frame paths so large videos never overwhelm browser RAM."""
    fdir = Path(frames_dir).resolve()
    if not fdir.exists() or not fdir.is_dir():
        raise FileNotFoundError(f"Frames folder not found: {fdir}")
    all_frames = sorted(p for p in fdir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    total = len(all_frames)
    safe_size = max(1, min(200, int(page_size)))
    total_pages = max(1, math.ceil(total / safe_size))
    safe_page = max(1, min(total_pages, int(page)))
    start = (safe_page - 1) * safe_size
    chunk = all_frames[start : start + safe_size]
    return {
        "frames_dir": str(fdir),
        "total_frames": total,
        "page": safe_page,
        "page_size": safe_size,
        "total_pages": total_pages,
        "frames": [{"index": start + i + 1, "name": p.name, "path": str(p)} for i, p in enumerate(chunk)],
    }
