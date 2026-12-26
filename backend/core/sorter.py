"""Stage 1 & 2: Offline sorting, threshold regrouping without rescanning,
parallel decoding, SQLite embedding caching, progress/ETA, pause/resume/cancel.

Originals are strictly read-only. Output files are copied only.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .db import FaceNestDB

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
DEFAULT_MATCH_THRESHOLD = 0.45
DEFAULT_WEAK_MARGIN = 0.05
DEFAULT_DET_SCORE = 0.58
DEFAULT_MIN_FACE_PX = 40
DEFAULT_MIN_SHARPNESS = 40.0
DEFAULT_MAX_SIDE = 1024


def unit_vector(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def mean_unit(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        u = unit_vector(v)
        for i in range(dim):
            acc[i] += u[i]
    return unit_vector(acc)


def is_excluded_output_path(rel_path: Path) -> bool:
    for part in rel_path.parts:
        low = part.lower()
        if "_facenest_" in low or low == "facenest_sorted":
            return True
    return False


def discover_photos(folder: Path) -> list[Path]:
    folder = folder.resolve()
    paths: list[Path] = []
    if not folder.exists() or not folder.is_dir():
        return paths
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        if is_excluded_output_path(p.relative_to(folder)):
            continue
        if p.suffix.lower() in PHOTO_EXT:
            paths.append(p)
    return paths


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class JobController:
    """Thread-safe pause, resume, cancel, and live ETA/rate progress tracker."""

    job_id: str
    job_type: str
    total: int = 0
    done: int = 0
    status: str = "queued"  # queued | running | paused | completed | cancelled | error
    message: str = ""
    error: str | None = None
    run_id: str | None = None
    cache_hits: int = 0
    started_at: float = field(default_factory=time.time)
    paused_total_sec: float = 0.0
    _paused_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _resume_event: threading.Event = field(default_factory=threading.Event)
    _cancel_event: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        self._resume_event.set()

    def pause(self) -> None:
        with self._lock:
            if self.status == "running":
                self.status = "paused"
                self._paused_at = time.time()
                self._resume_event.clear()

    def resume(self) -> None:
        with self._lock:
            if self.status == "paused":
                if self._paused_at is not None:
                    self.paused_total_sec += time.time() - self._paused_at
                    self._paused_at = None
                self.status = "running"
                self._resume_event.set()

    def cancel(self) -> None:
        with self._lock:
            self._cancel_event.set()
            self._resume_event.set()
            if self.status in {"queued", "running", "paused"}:
                self.status = "cancelled"

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def wait_if_paused(self) -> bool:
        """Blocks while paused. Returns False if cancelled."""
        while not self._resume_event.is_set():
            if self._cancel_event.is_set():
                return False
            self._resume_event.wait(timeout=0.1)
        return not self._cancel_event.is_set()

    def update(self, done: int, message: str = "", cache_hits: int | None = None) -> None:
        with self._lock:
            self.done = done
            if message:
                self.message = message
            if cache_hits is not None:
                self.cache_hits = cache_hits

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            active_elapsed = now - self.started_at - self.paused_total_sec
            if self._paused_at is not None:
                active_elapsed -= now - self._paused_at
            active_elapsed = max(0.01, active_elapsed)
            rate = self.done / active_elapsed if self.done > 0 else 0.0
            remaining = max(0, self.total - self.done)
            eta = (remaining / rate) if rate > 0 else None
            return {
                "job_id": self.job_id,
                "job_type": self.job_type,
                "status": self.status,
                "done": self.done,
                "total": self.total,
                "percent": round((self.done / self.total) * 100, 1) if self.total > 0 else 0.0,
                "images_per_sec": round(rate, 2),
                "elapsed_seconds": round(active_elapsed, 2),
                "eta_seconds": round(eta, 1) if eta is not None else None,
                "cache_hits": self.cache_hits,
                "message": self.message,
                "error": self.error,
                "run_id": self.run_id,
            }


def cluster_faces_with_slider(
    all_faces: Sequence[dict[str, Any]],
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    min_det_score: float = DEFAULT_DET_SCORE,
    min_face_px: int = DEFAULT_MIN_FACE_PX,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
) -> dict[str, Any]:
    """Deterministic cosine clustering that regroups cached faces in milliseconds.

    Each item in all_faces should have:
      face_id, photo_path, embedding, det_score, blur_score, face_size_px, bbox (optional).

    Returns clusters (Person 1..N, singletons kept) and review_faces.
    """
    match_t = max(0.15, min(0.95, float(match_threshold)))
    merge_t = min(0.95, max(match_t + 0.08, 0.53))
    weak_t = max(0.20, match_t - DEFAULT_WEAK_MARGIN)

    clear_faces: list[dict[str, Any]] = []
    weak_faces: list[dict[str, Any]] = []
    for f in all_faces:
        det = float(f.get("det_score", 0.0))
        sharp = float(f.get("blur_score", 0.0))
        size_px = int(f.get("face_size_px", 0))
        if det >= min_det_score and sharp >= min_sharpness and size_px >= min_face_px:
            clear_faces.append(f)
        else:
            weak_faces.append(f)

    # Sort sharpest / highest confidence first for stable seeds
    clear_faces.sort(key=lambda f: (-(float(f.get("det_score", 0.0))), -float(f.get("blur_score", 0.0))))

    groups: list[dict[str, Any]] = []

    def best_group(vec: Sequence[float]) -> tuple[int, float]:
        best_idx = -1
        best_sim = -1.0
        for i, g in enumerate(groups):
            sim = cosine_sim(vec, g["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        return best_idx, best_sim

    for f in clear_faces:
        vec = unit_vector(f["embedding"])
        idx, sim = best_group(vec)
        if idx >= 0 and sim >= match_t:
            groups[idx]["vecs"].append(vec)
            groups[idx]["centroid"] = mean_unit(groups[idx]["vecs"])
            groups[idx]["faces"].append(f)
        else:
            groups.append({"vecs": [vec], "centroid": vec, "faces": [f]})

    # Conservative anchor-pair merge prevents transitive snowball chaining
    merged = True
    while merged:
        merged = False
        for a in range(len(groups)):
            if a >= len(groups):
                break
            for b in range(len(groups) - 1, a, -1):
                if cosine_sim(groups[a]["centroid"], groups[b]["centroid"]) < merge_t:
                    continue
                aa = groups[a]["vecs"][:5]
                bb = groups[b]["vecs"][:5]
                avg_pair = sum(cosine_sim(va, vb) for va in aa for vb in bb) / (len(aa) * len(bb))
                if avg_pair >= merge_t:
                    groups[a]["vecs"].extend(groups[b]["vecs"])
                    groups[a]["centroid"] = mean_unit(groups[a]["vecs"])
                    groups[a]["faces"].extend(groups[b]["faces"])
                    del groups[b]
                    merged = True
                    break
            if merged:
                break

    review_faces: list[dict[str, Any]] = []
    for f in weak_faces:
        vec = unit_vector(f["embedding"])
        idx, sim = best_group(vec)
        if idx >= 0 and sim >= weak_t:
            groups[idx]["faces"].append(f)
        else:
            review_faces.append(f)

    # Sort largest clusters first; singletons stay as their own Person N folder
    groups.sort(key=lambda g: (-len({f["photo_path"] for f in g["faces"]}), -len(g["faces"])))

    clusters: list[dict[str, Any]] = []
    for idx, g in enumerate(groups, 1):
        photo_paths = list(dict.fromkeys(f["photo_path"] for f in g["faces"]))
        clusters.append(
            {
                "cluster_id": f"person_{idx}",
                "name": f"Person {idx}",
                "is_named": False,
                "face_ids": [f["face_id"] for f in g["faces"]],
                "photo_paths": photo_paths,
                "centroid": [round(x, 6) for x in g["centroid"]],
                "photo_count": len(photo_paths),
            }
        )

    between = []
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            between.append(cosine_sim(groups[a]["centroid"], groups[b]["centroid"]))

    return {
        "match_threshold": match_t,
        "clusters": clusters,
        "review_faces": review_faces,
        "review_paths": list(dict.fromkeys(f["photo_path"] for f in review_faces)),
        "max_between_person_similarity": round(max(between), 3) if between else None,
    }


def copy_into_folder(paths: Iterable[Path], target_dir: Path, root_dir: Path) -> list[dict[str, str]]:
    """Copy-only writer. Never skips duplicate filenames across subfolders."""
    unique = list(dict.fromkeys(Path(p) for p in paths))
    if not unique:
        return []
    target_dir.mkdir(parents=True, exist_ok=True)
    actions: list[dict[str, str]] = []
    for src in unique:
        if not src.exists():
            continue
        try:
            rel_parts = src.resolve().relative_to(root_dir.resolve()).parts
            name = "__".join(rel_parts)
        except Exception:
            name = src.name
        dst = target_dir / name
        if dst.exists():
            stem, suffix = dst.stem, dst.suffix
            i = 1
            while dst.exists():
                dst = target_dir / f"{stem} ({i}){suffix}"
                i += 1
        shutil.copy2(src, dst)
        actions.append({"source_path": str(src), "destination_path": str(dst)})
    return actions


def write_sorted_output(
    root_dir: Path,
    output_dir: Path,
    clustered: dict[str, Any],
    no_face_paths: Sequence[str],
    unreadable_files: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    """Writes Person 1..N, Review, No Face folders without moving or deleting originals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_actions: list[dict[str, Any]] = []

    for cluster in clustered["clusters"]:
        folder_name = cluster["name"].replace("/", "_").replace("\\", "_")
        acts = copy_into_folder(
            [Path(p) for p in cluster["photo_paths"]],
            output_dir / folder_name,
            root_dir,
        )
        for a in acts:
            a["destination_folder"] = folder_name
            a["reason"] = "person"
        all_actions.extend(acts)

    rev_acts = copy_into_folder(
        [Path(p) for p in clustered["review_paths"]],
        output_dir / "Review",
        root_dir,
    )
    for a in rev_acts:
        a["destination_folder"] = "Review"
        a["reason"] = "review"
    all_actions.extend(rev_acts)

    nf_acts = copy_into_folder(
        [Path(p) for p in no_face_paths],
        output_dir / "No Face",
        root_dir,
    )
    for a in nf_acts:
        a["destination_folder"] = "No Face"
        a["reason"] = "no_face"
    all_actions.extend(nf_acts)

    return all_actions


def detect_available_provider() -> tuple[list[str], str]:
    try:
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        ordered = [
            p
            for p in (
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CoreMLExecutionProvider",
                "CPUExecutionProvider",
            )
            if p in avail
        ]
        if ordered:
            return ordered, ordered[0]
    except Exception:
        pass
    return [], "unavailable (install onnxruntime & insightface)"


def run_folder_sort_job(
    source_dir: str | Path,
    db: FaceNestDB,
    controller: JobController,
    *,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    fast: bool = False,
    max_side: int = DEFAULT_MAX_SIDE,
    det_size: int | None = None,
    retry_closeup: bool = False,
    copy_files: bool = True,
    output_dir: str | Path | None = None,
    analyzer: Callable[[Path, int], tuple[list[dict[str, Any]], float | None, int | None, int | None, bool]] | None = None,
) -> dict[str, Any]:
    """Executes Stage 1 + 2 photo folder sorting with caching, parallel decode,
    pause/resume/cancel, live progress, and SQLite persistence.
    """
    src = Path(source_dir).resolve()
    if not src.exists() or not src.is_dir():
        controller.status = "error"
        controller.error = f"Folder not found: {src}"
        raise FileNotFoundError(controller.error)

    model_name = "buffalo_s" if fast else "buffalo_l"
    resolved_det = det_size or (320 if fast else 640)
    provider_label = "custom-test-analyzer" if analyzer is not None else detect_available_provider()[1]

    paths = discover_photos(src)
    controller.total = len(paths)
    controller.status = "running"
    controller.started_at = time.time()
    controller.message = f"Discovered {len(paths)} photos"

    if not paths:
        controller.status = "error"
        controller.error = "No supported photos found in the selected folder."
        raise ValueError(controller.error)

    engine = None
    if analyzer is None:
        # Load real SCRFD + ArcFace via InsightFace ONNX Runtime
        sys_engine_dir = str(Path(__file__).resolve().parents[2] / "facenest_pc_engine")
        import sys

        if sys_engine_dir not in sys.path:
            sys.path.insert(0, sys_engine_dir)
        import facenest_sort  # type: ignore

        engine = facenest_sort.load_engine(fast=fast, det_size=resolved_det)

        def default_analyzer(p: Path, m_side: int):
            img = facenest_sort.read_photo(p, max_side=m_side)
            if img is None:
                return [], None, None, None, True
            h, w = img.shape[:2]
            raw_faces = facenest_sort.analyse(engine, img, retry_closeup=retry_closeup)
            faces = []
            max_sharp = 0.0
            for idx, tup in enumerate(raw_faces):
                emb, _clear, det_score, sharp, face_px = tup
                max_sharp = max(max_sharp, float(sharp))
                faces.append(
                    {
                        "face_id": f"{p.name}:{idx}:{hashlib.md5(str(p).encode()).hexdigest()[:6]}",
                        "photo_path": str(p),
                        "embedding": emb,
                        "det_score": float(det_score),
                        "blur_score": float(sharp),
                        "face_size_px": int(face_px),
                        "bbox": [],
                    }
                )
            return faces, (max_sharp if raw_faces else None), w, h, False

        active_analyzer = default_analyzer
    else:
        active_analyzer = analyzer

    all_faces: list[dict[str, Any]] = []
    no_face_paths: list[str] = []
    unreadable_files: list[dict[str, str]] = []
    cache_hits = 0
    done = 0

    def process_one(p: Path) -> tuple[Path, bool, list[dict[str, Any]], bool]:
        st = p.stat()
        cached = db.get_cached_file(str(p), st.st_size, st.st_mtime_ns, model_name, resolved_det)
        if cached is not None:
            return p, True, cached["faces"], cached["unreadable"]
        faces, blur_score, width, height, unreadable = active_analyzer(p, max_side)
        sha = None
        if not unreadable:
            try:
                sha = file_sha256(p)
            except Exception:
                sha = None
        db.put_cached_file(
            path=str(p),
            model_name=model_name,
            det_size=resolved_det,
            size_bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            faces=faces,
            unreadable=unreadable,
            sha256=sha,
            blur_score=blur_score,
            width=width,
            height=height,
        )
        return p, False, faces, unreadable

    workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batch_size = 16
        for start in range(0, len(paths), batch_size):
            if not controller.wait_if_paused():
                controller.status = "cancelled"
                return controller.snapshot()
            batch = paths[start : start + batch_size]
            for p, was_hit, faces, unreadable in pool.map(process_one, batch):
                if controller.is_cancelled():
                    controller.status = "cancelled"
                    return controller.snapshot()
                if was_hit:
                    cache_hits += 1
                if unreadable:
                    unreadable_files.append({"path": str(p), "reason": "Could not decode image"})
                elif not faces:
                    no_face_paths.append(str(p))
                else:
                    all_faces.extend(faces)
                done += 1
                controller.update(done, f"Processed {p.name}", cache_hits=cache_hits)

    clustered = cluster_faces_with_slider(all_faces, match_threshold=match_threshold)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir).resolve() if output_dir else src.parent / f"{src.name}_FaceNest_{stamp}"
    copy_actions: list[dict[str, Any]] = []
    if copy_files:
        copy_actions = write_sorted_output(src, out_dir, clustered, no_face_paths, unreadable_files)

    snap = controller.snapshot()
    payload = {
        "input_dir": str(src),
        "output_dir": str(out_dir),
        "model_name": model_name,
        "det_size": resolved_det,
        "provider": provider_label,
        "match_threshold": match_threshold,
        "total_images_scanned": len(paths),
        "cache_hits": cache_hits,
        "images_per_sec": snap["images_per_sec"],
        "elapsed_seconds": snap["elapsed_seconds"],
        "clusters": clustered["clusters"],
        "review_faces": clustered["review_faces"],
        "review_paths": clustered["review_paths"],
        "no_face_paths": no_face_paths,
        "unreadable_files": unreadable_files,
        "copy_actions": copy_actions,
        "all_faces": all_faces,
        "max_between_person_similarity": clustered["max_between_person_similarity"],
    }

    thumbs = [c["photo_paths"][0] for c in clustered["clusters"] if c["photo_paths"]][:6]
    run_id = db.create_run(
        name=src.name,
        run_type="photos",
        source_path=str(src),
        output_dir=str(out_dir),
        status="completed",
        match_threshold=match_threshold,
        total_items=len(paths),
        people_count=len(clustered["clusters"]),
        review_count=len(clustered["review_paths"]),
        no_face_count=len(no_face_paths),
        unreadable_count=len(unreadable_files),
        images_per_sec=snap["images_per_sec"],
        elapsed_seconds=snap["elapsed_seconds"],
        provider=provider_label,
        cache_hits=cache_hits,
        thumbnails=thumbs,
        payload=payload,
    )
    controller.run_id = run_id
    controller.status = "completed"
    controller.message = f"Done: {len(clustered['clusters'])} people"
    payload["run_id"] = run_id
    return payload
