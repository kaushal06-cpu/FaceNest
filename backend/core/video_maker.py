"""Stage 4: Export ordered photos (or a person's appearances) to MP4 using FFmpeg.

Supports seconds per image, resolution presets, crossfade transitions, and
optional music audio track. Uses strictly parameterized list args (no shell=True).
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

from .db import FaceNestDB

RESOLUTIONS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
    "vertical": (1080, 1920),
}


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("FFmpeg is not installed on PATH. Install FFmpeg to export MP4 videos.")
    return path


def build_slideshow_mp4(
    image_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    seconds_per_image: float = 2.5,
    resolution: str = "1080p",
    fade_seconds: float = 0.5,
    music_path: str | Path | None = None,
    fps: int = 30,
    db: FaceNestDB | None = None,
    title: str = "FaceNest Slideshow",
) -> dict[str, Any]:
    """Builds a real H.264 MP4 slideshow with optional crossfades and background music."""
    ffmpeg = _require_ffmpeg()
    valid_images = [Path(p).resolve() for p in image_paths if Path(p).is_file()]
    if not valid_images:
        raise ValueError("Select at least one valid image to create a video.")

    if resolution not in RESOLUTIONS:
        raise ValueError(f"Unsupported resolution '{resolution}'. Choose from: {', '.join(RESOLUTIONS)}")
    width, height = RESOLUTIONS[resolution]

    dur = max(0.5, min(30.0, float(seconds_per_image)))
    fade = max(0.0, min(dur * 0.45, float(fade_seconds)))
    safe_fps = max(12, min(60, int(fps)))

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    music_file: Path | None = None
    if music_path:
        cand = Path(music_path).resolve()
        if not cand.exists() or not cand.is_file():
            raise FileNotFoundError(f"Music file not found: {cand}")
        music_file = cand

    started = time.time()
    n = len(valid_images)
    total_duration = n * dur - max(0, n - 1) * fade

    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for img in valid_images:
        cmd.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(img)])
    if music_file is not None:
        cmd.extend(["-stream_loop", "-1", "-i", str(music_file)])

    filters: list[str] = []
    for i in range(n):
        filters.append(
            f"[{i}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=#0B0B0C,"
            f"setsar=1,fps={safe_fps},format=yuv420p[v{i}]"
        )

    if n == 1:
        video_out_label = "[v0]"
    elif fade <= 0.0:
        concat_inputs = "".join(f"[v{i}]" for i in range(n))
        filters.append(f"{concat_inputs}concat=n={n}:v=1:a=0[vout]")
        video_out_label = "[vout]"
    else:
        prev = "v0"
        for i in range(1, n):
            offset = i * (dur - fade)
            out_lbl = "vout" if i == n - 1 else f"vx{i}"
            filters.append(
                f"[{prev}][v{i}]xfade=transition=fade:duration={fade:.3f}:offset={offset:.3f}[{out_lbl}]"
            )
            prev = out_lbl
        video_out_label = "[vout]"

    if music_file is not None:
        audio_idx = n
        fade_out_start = max(0.0, total_duration - min(1.5, total_duration * 0.2))
        filters.append(
            f"[{audio_idx}:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=out:st={fade_out_start:.3f}:d={min(1.5, total_duration * 0.2):.3f}[aout]"
        )

    cmd.extend(["-filter_complex", ";".join(filters)])
    cmd.extend(["-map", video_out_label])
    if music_file is not None:
        cmd.extend(["-map", "[aout]", "-c:a", "aac", "-b:a", "160k"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-t",
            f"{total_duration:.3f}",
            str(out_file),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg export failed: {proc.stderr.strip() or 'unknown error'}")

    elapsed = round(max(0.01, time.time() - started), 2)
    result = {
        "output_path": str(out_file),
        "image_count": n,
        "resolution": f"{width}x{height}",
        "seconds_per_image": dur,
        "fade_seconds": fade,
        "has_music": music_file is not None,
        "duration_seconds": round(total_duration, 2),
        "file_size_bytes": out_file.stat().st_size,
        "elapsed_seconds": elapsed,
    }

    if db is not None:
        run_id = db.create_run(
            name=title,
            run_type="slideshow",
            source_path=str(valid_images[0].parent),
            output_dir=str(out_file.parent),
            status="completed",
            total_items=n,
            elapsed_seconds=elapsed,
            provider="ffmpeg",
            thumbnails=[str(p) for p in valid_images[:4]],
            payload=result,
        )
        result["run_id"] = run_id

    return result
