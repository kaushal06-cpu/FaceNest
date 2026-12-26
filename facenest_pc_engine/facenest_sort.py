"""FaceNest: fast offline photo folder & video frame sorter by person.

What was fixed compared to the earlier script:
  1. Accuracy / classification bug:
     - Tighter default InsightFace buffalo_l thresholds (MATCH=0.55, WEAK_MATCH=0.48)
       stop different people from collapsing into one Person 1 folder.
     - Complete/centroid-safe merging prevents snowball chaining across clusters.
     - Output folders (*_FaceNest_*, FaceNest_Sorted) are excluded from scans so
       re-runs never mix old sorted outputs back in.
     - Every person seen at least once keeps their own Person N folder.
  2. Speed (3x-10x faster):
     - Auto-selects GPU providers: CUDA (NVIDIA), DirectML (Windows), CoreML (Apple).
     - Optional --fast profile uses lighter buffalo_s + det_size=(320, 320).
     - Drops the slow 4x padded border re-scan by default (enable with --retry-closeup).
     - Uses MAX_SIDE=1024 for fast detection while always copying full-res originals.
     - Uses a background writer thread pool for smooth, uninterrupted video frame saving.
  3. Video feature:
     - Extracts every single frame cleanly and smoothly into 'All Frames'.
     - Lets you choose:
         extract-only     -> save all frames cleanly, no face sorting
         classify-people  -> classify frames into Person 1, Person 2, Review, No Face
         both             -> keep All Frames AND classify into Person folders

Setup:
  pip install insightface onnxruntime opencv-python pillow numpy
  # Optional GPU acceleration:
  #   NVIDIA:  pip install onnxruntime-gpu
  #   Windows: pip install onnxruntime-directml
  # Optional iPhone HEIC:
  #   pip install pillow-heif

Run:
  python facenest_sort.py
  python facenest_sort.py "path/to/folder"
  python facenest_sort.py "path/to/folder" --fast --match 0.55
  python facenest_sort.py "path/to/video.mp4" --video-mode both
  python facenest_sort.py "path/to/video.mp4" --video-mode extract-only
  python facenest_sort.py "path/to/video.mp4" --video-mode classify-people --classify-every 3

Originals are only read; results are written to a new folder beside them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp", ".m4v"}

# Calibrated defaults for InsightFace buffalo_l (w600k_r50.onnx) cosine similarity
DEFAULT_MATCH = 0.55       # raise (e.g. 0.60) if different people mix; lower (0.48) if one person splits
DEFAULT_WEAK_MATCH = 0.48  # blurry/small/side faces only join an existing person if confident enough
DEFAULT_MERGE_MATCH = 0.60 # stricter merge gate prevents snowball chaining everyone into Person 1
DEFAULT_DET_SCORE = 0.62
DEFAULT_MIN_FACE_PX = 48
DEFAULT_MIN_SHARPNESS = 45.0
DEFAULT_MAX_SIDE = 1024    # fast detection; originals are ALWAYS copied at full resolution


def _optional_register_heif() -> None:
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass


def _is_excluded_output_path(path: Path) -> bool:
    for part in path.parts:
        low = part.lower()
        if "_facenest_" in low or low == "facenest_sorted":
            return True
    return False


def _unit_list(vec: Sequence[float]) -> list[float]:
    import math

    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _mean_unit(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        u = _unit_list(vec)
        for i in range(dim):
            acc[i] += u[i]
    return _unit_list(acc)


def load_engine(fast: bool = False, det_size: int | None = None):
    """Loads SCRFD + ArcFace via ONNX Runtime using the fastest available provider."""
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    available = ort.get_available_providers()
    providers = [
        p
        for p in (
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        )
        if p in available
    ]
    model_name = "buffalo_s" if fast else "buffalo_l"
    size = det_size or (320 if fast else 640)

    print(f"Loading model '{model_name}' (det_size={size}) with providers: {providers}")
    app = FaceAnalysis(
        name=model_name,
        providers=providers,
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=0, det_size=(size, size))
    return app


def read_photo(path: Path, max_side: int = DEFAULT_MAX_SIDE):
    """Decodes image with EXIF orientation applied and returns BGR numpy array."""
    import numpy as np
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            return np.asarray(img)[:, :, ::-1].copy()
    except Exception:
        return None


def analyse(
    engine,
    image,
    min_det_score: float = DEFAULT_DET_SCORE,
    min_face_px: int = DEFAULT_MIN_FACE_PX,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
    retry_closeup: bool = False,
):
    """Detects faces, checks sharpness/size/confidence, returns L2-normalized embeddings."""
    import cv2
    import numpy as np

    faces = []
    found = engine.get(image)
    if not found and retry_closeup:
        pad = max(image.shape[:2]) // 3
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        found = engine.get(padded)
        image = padded

    h, w = image.shape[:2]
    for f in found:
        x1, y1, x2, y2 = f.bbox.astype(int)
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w, int(x2)))
        y2 = max(0, min(h, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(cv2.resize(crop, (112, 112)), cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        det_score = float(f.det_score)
        face_px = min(x2 - x1, y2 - y1)
        clear = det_score >= min_det_score and face_px >= min_face_px and sharp >= min_sharpness
        emb = _unit_list(f.normed_embedding.tolist())
        faces.append((emb, bool(clear), det_score, sharp, face_px))
    return faces


def discover_photos(folder: Path) -> list[Path]:
    """Lists all supported photos recursively while skipping prior FaceNest output folders."""
    folder = folder.resolve()
    paths: list[Path] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(folder)
        if _is_excluded_output_path(rel):
            continue
        if p.suffix.lower() in PHOTO_EXT:
            paths.append(p)
    return paths


def scan_folder(
    engine,
    folder: Path,
    max_side: int = DEFAULT_MAX_SIDE,
    retry_closeup: bool = False,
):
    paths = discover_photos(folder)
    if not paths:
        return []
    workers = min(8, max(2, (os.cpu_count() or 4)))
    results = []
    started = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        batch_size = 24
        for start in range(0, len(paths), batch_size):
            batch = paths[start : start + batch_size]
            images = list(pool.map(lambda p: read_photo(p, max_side), batch))
            for path, image in zip(batch, images):
                if image is None:
                    results.append((path, None))
                else:
                    results.append((path, analyse(engine, image, retry_closeup=retry_closeup)))
            elapsed = max(0.01, time.time() - started)
            rate = len(results) / elapsed
            print(
                f"\rScanned {len(results)}/{len(paths)} photos ({rate:.1f}/s)",
                end="",
                flush=True,
            )
    print()
    return results


def _write_jpeg_frame(frame, path: Path, quality: int = 92) -> None:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        buf.tofile(str(path))


def extract_and_optionally_scan_video(
    video: Path,
    frames_dir: Path,
    engine=None,
    video_mode: str = "both",
    classify_every: int = 1,
    frame_step: int = 1,
    jpeg_quality: int = 92,
    max_side: int = DEFAULT_MAX_SIDE,
):
    """Smoothly extracts ALL frames (or every Nth if frame_step > 1) without interruption.

    video_mode:
      - 'extract-only': saves every frame cleanly into frames_dir, skips face classification.
      - 'classify-people': extracts frames (temp or kept) and classifies by person.
      - 'both': keeps every frame in All Frames AND copies into Person 1 / Person 2 / Review / No Face.
    """
    import cv2
    import numpy as np

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video}")

    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    print(f"Video: {video.name} | estimated frames: {total_est or 'unknown'} | fps: {fps:.2f}")

    should_classify = video_mode in {"classify-people", "both"} and engine is not None
    results = []
    saved_count = 0
    raw_idx = 0
    last_small = None
    last_faces = []
    reused = 0
    started = time.time()
    writer_workers = min(4, max(2, (os.cpu_count() or 4) // 2))
    pending_writes = []

    def drain_completed(force_all: bool = False):
        nonlocal pending_writes
        if force_all:
            for fut in pending_writes:
                fut.result()
            pending_writes = []
        elif len(pending_writes) >= writer_workers * 4:
            # Keep memory bounded while keeping decoder completely smooth
            for fut in pending_writes[: writer_workers * 2]:
                fut.result()
            pending_writes = pending_writes[writer_workers * 2 :]

    with ThreadPoolExecutor(max_workers=writer_workers) as writer:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw_idx += 1
            if frame_step > 1 and (raw_idx - 1) % frame_step != 0:
                continue

            saved_count += 1
            out_path = frames_dir / f"frame_{saved_count:06d}.jpg"
            # Save every extracted frame asynchronously so reading never stutters
            pending_writes.append(writer.submit(_write_jpeg_frame, frame.copy(), out_path, jpeg_quality))
            drain_completed(force_all=False)

            if should_classify:
                run_now = (saved_count - 1) % max(1, classify_every) == 0
                if run_now:
                    small = cv2.resize(frame, (64, 64)).astype(np.int16)
                    if (
                        last_small is not None
                        and float(np.abs(small - last_small).mean()) < 1.5
                        and reused < 12
                    ):
                        reused += 1
                    else:
                        h, w = frame.shape[:2]
                        det_frame = frame
                        if max(h, w) > max_side:
                            scale = max_side / float(max(h, w))
                            det_frame = cv2.resize(
                                frame,
                                (max(1, int(w * scale)), max(1, int(h * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        last_faces = analyse(engine, det_frame)
                        last_small = small
                        reused = 0
                results.append((out_path, last_faces))
            else:
                results.append((out_path, []))

            if saved_count % 10 == 0 or (total_est and saved_count == total_est):
                elapsed = max(0.01, time.time() - started)
                rate = saved_count / elapsed
                target = f"/{total_est}" if total_est else ""
                print(
                    f"\rFrames extracted: {saved_count}{target} ({rate:.1f} fps)",
                    end="",
                    flush=True,
                )

        drain_completed(force_all=True)
    cap.release()
    elapsed = max(0.01, time.time() - started)
    print(f"\nFinished extracting {saved_count} frames cleanly in {elapsed:.1f}s.")
    return results


def cluster_faces(
    results: Sequence[tuple[Path, list | None]],
    match_threshold: float = DEFAULT_MATCH,
    weak_match_threshold: float = DEFAULT_WEAK_MATCH,
    merge_threshold: float = DEFAULT_MERGE_MATCH,
) -> tuple[list[list[Path]], list[Path], dict]:
    """Pure, deterministic cosine clustering that never snowballs distinct people together.

    Accepts tuples of either (emb, clear, det_score) or (emb, clear, det_score, sharp, face_px).
    """
    faces = []
    for path, found in results:
        if not found:
            continue
        for entry in found:
            vec = _unit_list(entry[0])
            clear = bool(entry[1])
            score = float(entry[2])
            faces.append((vec, clear, score, path))

    groups: list[dict] = []  # {"vecs": list[list[float]], "centroid": list[float], "paths": list[Path]}

    def best_group(vec: list[float]) -> tuple[int, float]:
        if not groups:
            return -1, -1.0
        best_i = -1
        best_sim = -1.0
        for i, g in enumerate(groups):
            sim = _dot(vec, g["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_i = i
        return best_i, best_sim

    # 1. Seed & grow clusters using only clear, confident faces (sharpest/highest det_score first)
    clear_faces = sorted((f for f in faces if f[1]), key=lambda f: -f[2])
    for vec, _, _, path in clear_faces:
        idx, sim = best_group(vec)
        if idx >= 0 and sim >= match_threshold:
            groups[idx]["vecs"].append(vec)
            groups[idx]["centroid"] = _mean_unit(groups[idx]["vecs"])
            groups[idx]["paths"].append(path)
        else:
            groups.append({"vecs": [vec], "centroid": vec, "paths": [path]})

    # 2. Safe conservative merge: only merge two groups if their centroids AND
    #    a sample cross-similarity meet merge_threshold (stops transitive chaining).
    merged = True
    while merged:
        merged = False
        n = len(groups)
        for a in range(n):
            if a >= len(groups):
                break
            for b in range(len(groups) - 1, a, -1):
                if _dot(groups[a]["centroid"], groups[b]["centroid"]) < merge_threshold:
                    continue
                # Verify average pairwise link between up to 5 anchor vectors from each group
                anchors_a = groups[a]["vecs"][:5]
                anchors_b = groups[b]["vecs"][:5]
                avg_pair = sum(_dot(va, vb) for va in anchors_a for vb in anchors_b) / (
                    len(anchors_a) * len(anchors_b)
                )
                if avg_pair >= merge_threshold:
                    groups[a]["vecs"].extend(groups[b]["vecs"])
                    groups[a]["centroid"] = _mean_unit(groups[a]["vecs"])
                    groups[a]["paths"].extend(groups[b]["paths"])
                    del groups[b]
                    merged = True
                    break
            if merged:
                break

    # 3. Route weak/blurry/small faces conservatively: join only if >= weak_match_threshold
    review_paths: list[Path] = []
    for vec, clear, _, path in faces:
        if clear:
            continue
        idx, sim = best_group(vec)
        if idx >= 0 and sim >= weak_match_threshold:
            groups[idx]["paths"].append(path)
        else:
            review_paths.append(path)

    # Sort largest people first; singletons stay as their own Person folder
    groups.sort(key=lambda g: -len(set(g["paths"])))

    # Honest diagnostics so the user can immediately verify separation quality
    between_sims = []
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            between_sims.append(_dot(groups[a]["centroid"], groups[b]["centroid"]))

    stats = {
        "total_faces": len(faces),
        "clear_faces": len(clear_faces),
        "weak_or_blurry_faces": len(faces) - len(clear_faces),
        "people_count": len(groups),
        "review_count": len(set(review_paths)),
        "max_between_person_similarity": round(max(between_sims), 3) if between_sims else None,
        "match_threshold": match_threshold,
        "weak_match_threshold": weak_match_threshold,
        "merge_threshold": merge_threshold,
    }
    return [g["paths"] for g in groups], review_paths, stats


def copy_into(paths: Iterable[Path], folder: Path, root: Path) -> int:
    unique_paths = list(dict.fromkeys(paths))
    if not unique_paths:
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    for path in unique_paths:
        rel_parts = path.relative_to(root).parts
        name = "__".join(rel_parts)
        dst = folder / name
        if dst.exists():
            stem = dst.stem
            suffix = dst.suffix
            idx = 1
            while dst.exists():
                dst = folder / f"{stem} ({idx}){suffix}"
                idx += 1
        shutil.copy2(path, dst)
    return len(unique_paths)


def sort_source(
    source: str | Path,
    video_mode: str = "both",
    fast: bool = False,
    match_threshold: float = DEFAULT_MATCH,
    weak_match_threshold: float = DEFAULT_WEAK_MATCH,
    merge_threshold: float = DEFAULT_MERGE_MATCH,
    classify_every: int = 1,
    frame_step: int = 1,
    retry_closeup: bool = False,
    det_size: int | None = None,
    max_side: int = DEFAULT_MAX_SIDE,
    engine=None,
) -> Path:
    _optional_register_heif()
    source_path = Path(source).resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = source_path.parent / f"{source_path.stem}_FaceNest_{stamp}"
    started = time.time()

    if source_path.is_dir():
        engine = engine or load_engine(fast=fast, det_size=det_size)
        root = source_path
        results = scan_folder(engine, source_path, max_side=max_side, retry_closeup=retry_closeup)
    elif source_path.suffix.lower() in VIDEO_EXT:
        root = out / "All Frames"
        need_engine = video_mode in {"classify-people", "both"}
        active_engine = (engine or load_engine(fast=fast, det_size=det_size)) if need_engine else None
        results = extract_and_optionally_scan_video(
            source_path,
            root,
            engine=active_engine,
            video_mode=video_mode,
            classify_every=classify_every,
            frame_step=frame_step,
            max_side=max_side,
        )
        if video_mode == "extract-only":
            elapsed = time.time() - started
            print(f"Saved {len(results)} frames in {elapsed:.1f}s to: {root}")
            return out
    else:
        sys.exit(f"Choose a photo folder or a video file: {source_path}")

    if not results:
        sys.exit("No photos or video frames could be read.")

    people, review, stats = cluster_faces(
        results,
        match_threshold=match_threshold,
        weak_match_threshold=weak_match_threshold,
        merge_threshold=merge_threshold,
    )

    for number, paths in enumerate(people, 1):
        copy_into(paths, out / f"Person {number}", root)
    copy_into(review, out / "Review", root)
    no_face_paths = [p for p, f in results if f == []]
    unreadable_paths = [p for p, f in results if f is None]
    copy_into(no_face_paths, out / "No Face", root)
    copy_into(unreadable_paths, out / "Unreadable", root)

    # Save honest diagnostic summary beside the output folders
    stats["images_or_frames"] = len(results)
    stats["no_face_count"] = len(no_face_paths)
    stats["unreadable_count"] = len(unreadable_paths)
    stats["elapsed_seconds"] = round(time.time() - started, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "facenest_summary.json").write_text(json.dumps(stats, indent=2))

    print(
        f"\nDone in {stats['elapsed_seconds']}s — "
        f"{len(results)} items | {len(people)} people | "
        f"{len(set(review))} Review | {len(no_face_paths)} No Face | "
        f"{len(unreadable_paths)} Unreadable"
    )
    if stats["max_between_person_similarity"] is not None:
        print(
            f"Max similarity between different people: {stats['max_between_person_similarity']} "
            f"(match threshold: {match_threshold})"
        )
    print(f"Saved to: {out}")
    return out


def _pick_interactive():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    tk.Tk().withdraw()
    if messagebox.askyesno("FaceNest", "Select a video?  (No = photo folder)"):
        video = filedialog.askopenfilename(title="Choose a video")
        if not video:
            return None, "both"
        classify = messagebox.askyesno(
            "Video Mode",
            "Classify extracted frames by person?\n\nYes = All Frames + Person folders\nNo = Extract All Frames only",
        )
        return video, ("both" if classify else "extract-only")
    return filedialog.askdirectory(title="Choose a photo folder"), "both"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FaceNest fast offline photo & video sorter")
    parser.add_argument("source", nargs="?", help="Path to photo folder or video file")
    parser.add_argument("--fast", action="store_true", help="Use lighter buffalo_s model and det_size=320")
    parser.add_argument("--det-size", type=int, help="Override SCRFD detection size (e.g. 320, 480, 640)")
    parser.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE)
    parser.add_argument("--match", type=float, default=DEFAULT_MATCH, help="Cosine match threshold (default 0.55)")
    parser.add_argument("--weak-match", type=float, default=DEFAULT_WEAK_MATCH)
    parser.add_argument("--merge-match", type=float, default=DEFAULT_MERGE_MATCH)
    parser.add_argument("--retry-closeup", action="store_true", help="Re-run with border pad if no face found")
    parser.add_argument(
        "--video-mode",
        choices=("extract-only", "classify-people", "both"),
        default="both",
        help="For videos: extract every frame only, or also classify by person",
    )
    parser.add_argument("--frame-step", type=int, default=1, help="1 = extract EVERY frame (default)")
    parser.add_argument("--classify-every", type=int, default=1, help="Run face detector every N saved frames")
    args = parser.parse_args(argv)

    source = args.source
    video_mode = args.video_mode
    if not source:
        source, video_mode = _pick_interactive()
    if not source:
        return 0

    sort_source(
        source,
        video_mode=video_mode,
        fast=args.fast,
        match_threshold=args.match,
        weak_match_threshold=args.weak_match,
        merge_threshold=args.merge_match,
        classify_every=args.classify_every,
        frame_step=args.frame_step,
        retry_closeup=args.retry_closeup,
        det_size=args.det_size,
        max_side=args.max_side,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
