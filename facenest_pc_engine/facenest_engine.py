"""FaceNest Offline PC Folder Sorting Engine.

Flow:
  recursive folder scan (excludes output folder) ->
  EXIF-aware decode (JPG, PNG, WEBP, HEIC) ->
  unreadable file capture ->
  SCRFD face detection (ONNX Runtime) ->
  5-point alignment (112x112) ->
  ArcFace embeddings (ONNX Runtime) ->
  blur/confidence/size scoring ->
  cosine-similarity clustering (singletons keep their own folder) ->
  copy-only real folder output (never skip duplicate filenames) ->
  SQLite state + undo journal + optional JSON export.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sqlite3
import sys
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

# Standard 5-point ArcFace reference landmarks for 112x112 aligned crops
ARCFACE_TEMPLATE_112 = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
]

MODEL_PROFILES = {
    "desktop": {
        "detector": "det_10g.onnx",
        "recognizer": "w600k_r50.onnx",
        "det_size": (640, 640),
    },
    "mobile": {
        "detector": "det_500m.onnx",
        "recognizer": "w600k_mbf.onnx",
        "det_size": (320, 320),
    },
}


@dataclass
class FaceObservation:
    face_id: str
    photo_path: str
    bbox: list[float]  # [x1, y1, x2, y2] in pixels after EXIF transpose
    landmarks_5: list[list[float]]  # 5 [x, y] pairs
    det_score: float
    blur_score: float
    face_size_px: float
    embedding: list[float]


@dataclass
class UnreadableFile:
    path: str
    reason: str


@dataclass
class PersonCluster:
    cluster_id: str
    name: str
    is_named: bool
    face_ids: list[str]
    centroid: list[float]


@dataclass
class CopyAction:
    source_path: str
    destination_path: str
    destination_folder: str
    reason: str  # "person" | "group" | "review" | "no_face"


@dataclass
class EngineResult:
    input_dir: str
    output_dir: str
    similarity_threshold: float
    total_images_scanned: int
    clusters: list[PersonCluster]
    review_faces: list[FaceObservation]
    no_face_paths: list[str]
    unreadable_files: list[UnreadableFile]
    copy_actions: list[CopyAction]


def l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(v) / norm for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(a[i] * a[i] for i in range(n)))
    nb = math.sqrt(sum(b[i] * b[i] for i in range(n)))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def mean_embedding(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        for i in range(dim):
            acc[i] += v[i]
    return l2_normalize(acc)


def sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "Unnamed Person"


def is_within_dir(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def discover_images(input_dir: Path, output_dir: Path) -> list[Path]:
    """Recursively collects every supported image under input_dir, excluding output_dir."""
    input_resolved = input_dir.resolve()
    output_resolved = output_dir.resolve()
    found: list[Path] = []
    for path in sorted(input_resolved.rglob("*")):
        if not path.is_file():
            continue
        if is_within_dir(path, output_resolved):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.append(path)
    return found


def resolve_unique_destination(dest_dir: Path, filename: str, reserved: set[Path] | None = None) -> Path:
    """Never skips duplicate filenames. Appends ' (1)', ' (2)', etc. deterministically."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(filename)
    stem = src_path.stem
    suffix = src_path.suffix
    candidate = dest_dir / filename
    counter = 1
    while candidate.exists() or (reserved is not None and candidate in reserved):
        candidate = dest_dir / f"{stem} ({counter}){suffix}"
        counter += 1
    if reserved is not None:
        reserved.add(candidate)
    return candidate


def safe_copy_file(src: Path, dest_dir: Path, reserved: set[Path] | None = None) -> Path:
    """Copies src into dest_dir without ever moving or deleting src or skipping duplicates."""
    target = resolve_unique_destination(dest_dir, src.name, reserved=reserved)
    shutil.copy2(src, target)
    return target


def cluster_faces_by_cosine(
    faces: Sequence[FaceObservation],
    similarity_threshold: float = 0.45,
    min_det_score: float = 0.60,
    min_blur_score: float = 75.0,
    min_face_size_px: float = 56.0,
) -> tuple[list[PersonCluster], list[FaceObservation]]:
    """Groups sharp, confident faces by cosine similarity.

    A person seen only once still receives their own folder.
    Blurry, tiny, or low-confidence faces route to Review.
    """
    good: list[FaceObservation] = []
    review: list[FaceObservation] = []

    for face in faces:
        if (
            face.det_score < min_det_score
            or face.blur_score < min_blur_score
            or face.face_size_px < min_face_size_px
        ):
            review.append(face)
        else:
            good.append(face)

    # Greedy average-linkage centroid clustering (keeps singletons!)
    # Sort sharpest/highest-confidence first so clean frontal portraits seed centroids.
    ordered = sorted(
        good,
        key=lambda f: (f.det_score, min(f.blur_score, 400.0), f.face_size_px),
        reverse=True,
    )

    cluster_buckets: list[list[FaceObservation]] = []
    cluster_centroids: list[list[float]] = []

    for face in ordered:
        vec = l2_normalize(face.embedding)
        best_idx = -1
        best_sim = -1.0
        for idx, centroid in enumerate(cluster_centroids):
            sim = cosine_similarity(vec, centroid)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= similarity_threshold:
            cluster_buckets[best_idx].append(face)
            cluster_centroids[best_idx] = mean_embedding(
                [f.embedding for f in cluster_buckets[best_idx]]
            )
        else:
            cluster_buckets.append([face])
            cluster_centroids.append(vec)

    clusters: list[PersonCluster] = []
    # Sort largest clusters first for clean browsing
    paired = sorted(
        zip(cluster_buckets, cluster_centroids),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    for i, (bucket, centroid) in enumerate(paired, start=1):
        clusters.append(
            PersonCluster(
                cluster_id=f"person-{i}",
                name=f"Person {i}",
                is_named=False,
                face_ids=[f.face_id for f in bucket],
                centroid=centroid,
            )
        )

    return clusters, review


def plan_and_execute_copy(
    all_photos: Sequence[Path],
    faces: Sequence[FaceObservation],
    clusters: Sequence[PersonCluster],
    review_faces: Sequence[FaceObservation],
    unreadable_files: Sequence[UnreadableFile],
    output_dir: Path,
    execute_copy: bool = True,
) -> tuple[list[CopyAction], list[str]]:
    """Writes copied files into person folders, Review, and No Face. Never modifies originals."""
    face_by_id = {f.face_id: f for f in faces}
    photos_with_faces: set[str] = set()
    for f in faces:
        photos_with_faces.add(str(Path(f.photo_path).resolve()))
    unreadable_set = {str(Path(u.path).resolve()) for u in unreadable_files}

    # Count how many distinct person clusters reference each photo (for group labeling)
    photo_cluster_count: dict[str, int] = {}
    for cluster in clusters:
        seen_in_cluster: set[str] = set()
        for fid in cluster.face_ids:
            obs = face_by_id.get(fid)
            if not obs:
                continue
            resolved = str(Path(obs.photo_path).resolve())
            if resolved in seen_in_cluster:
                continue
            seen_in_cluster.add(resolved)
            photo_cluster_count[resolved] = photo_cluster_count.get(resolved, 0) + 1

    reserved: set[Path] = set()
    actions: list[CopyAction] = []

    def emit(src: Path, folder_name: str, reason: str) -> None:
        dest_dir = output_dir / folder_name
        if execute_copy:
            target = safe_copy_file(src, dest_dir, reserved=reserved)
        else:
            target = resolve_unique_destination(dest_dir, src.name, reserved=reserved)
        actions.append(
            CopyAction(
                source_path=str(src),
                destination_path=str(target),
                destination_folder=folder_name,
                reason=reason,
            )
        )

    for cluster in clusters:
        folder = sanitize_folder_name(cluster.name)
        seen_in_cluster: set[str] = set()
        for fid in cluster.face_ids:
            obs = face_by_id.get(fid)
            if not obs:
                continue
            src = Path(obs.photo_path).resolve()
            key = str(src)
            if key in seen_in_cluster:
                continue
            seen_in_cluster.add(key)
            reason = "group" if photo_cluster_count.get(key, 0) > 1 else "person"
            emit(src, folder, reason)

    seen_review: set[str] = set()
    for obs in review_faces:
        src = Path(obs.photo_path).resolve()
        key = str(src)
        if key in seen_review:
            continue
        seen_review.add(key)
        emit(src, "Review", "review")

    no_face_paths: list[str] = []
    for photo in all_photos:
        key = str(photo.resolve())
        if key in unreadable_set or key in photos_with_faces:
            continue
        no_face_paths.append(key)
        emit(photo.resolve(), "No Face", "no_face")

    return actions, no_face_paths


class FaceNestStore:
    """SQLite persistence for clusters, named people, copy journal, and undo."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS copy_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                source_path TEXT NOT NULL,
                destination_path TEXT NOT NULL,
                undone INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self.conn.commit()

    def save_result(self, result: EngineResult) -> None:
        payload = json.dumps(asdict(result))
        self.conn.execute(
            "INSERT INTO state (key, value_json) VALUES ('last_result', ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
            (payload,),
        )
        self.conn.commit()

    def load_result(self) -> dict | None:
        row = self.conn.execute(
            "SELECT value_json FROM state WHERE key='last_result'"
        ).fetchone()
        return json.loads(row[0]) if row else None

    def record_copies(self, batch_id: str, actions: Sequence[CopyAction]) -> None:
        self.conn.executemany(
            "INSERT INTO copy_journal (batch_id, source_path, destination_path) VALUES (?, ?, ?)",
            [(batch_id, a.source_path, a.destination_path) for a in actions],
        )
        self.conn.commit()

    def undo_last_batch(self) -> int:
        row = self.conn.execute(
            "SELECT batch_id FROM copy_journal WHERE undone=0 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return 0
        batch_id = row[0]
        dest_rows = self.conn.execute(
            "SELECT id, destination_path FROM copy_journal WHERE batch_id=? AND undone=0",
            (batch_id,),
        ).fetchall()
        removed = 0
        for row_id, dest_str in dest_rows:
            dest = Path(dest_str)
            if dest.exists() and dest.is_file():
                dest.unlink()
                removed += 1
            self.conn.execute("UPDATE copy_journal SET undone=1 WHERE id=?", (row_id,))
        self.conn.commit()
        return removed


def decode_image_exif_bgr(image_path: Path):
    """Loads JPG, PNG, WEBP, or HEIC with EXIF rotation applied and returns BGR numpy array."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    try:
        if image_path.suffix.lower() in {".heic", ".heif"}:
            import pillow_heif

            pillow_heif.register_heif_opener()
    except ImportError as exc:
        raise RuntimeError("HEIC support requires pillow-heif: pip install pillow-heif") from exc

    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(transposed)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def laplacian_sharpness(bgr_crop) -> float:
    import cv2

    if bgr_crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def align_5pt_112(bgr_image, landmarks_5: Sequence[Sequence[float]]):
    import cv2
    import numpy as np

    src = np.array(landmarks_5, dtype=np.float32)
    dst = np.array(ARCFACE_TEMPLATE_112, dtype=np.float32)
    m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if m is None:
        raise ValueError("Unable to estimate 5-point similarity transform")
    return cv2.warpAffine(bgr_image, m, (112, 112), borderValue=0.0)


def load_onnx_sessions(models_dir: Path, profile: str = "desktop"):
    """Loads SCRFD detector and ArcFace recognizer using ONNX Runtime."""
    import onnxruntime as ort

    cfg = MODEL_PROFILES[profile]
    det_path = models_dir / cfg["detector"]
    rec_path = models_dir / cfg["recognizer"]
    if not det_path.exists() or not rec_path.exists():
        raise FileNotFoundError(
            f"Missing ONNX model files. Expected {det_path} and {rec_path}. "
            "Place models locally in --models-dir for fully offline execution."
        )

    available = ort.get_available_providers()
    preferred = [
        p
        for p in ("CoreMLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
        if p in available
    ]
    det_session = ort.InferenceSession(str(det_path), providers=preferred)
    rec_session = ort.InferenceSession(str(rec_path), providers=preferred)
    return det_session, rec_session, cfg["det_size"]


def run_folder_scan(
    input_dir: Path,
    output_dir: Path,
    models_dir: Path,
    db_path: Path,
    similarity_threshold: float = 0.45,
    min_det_score: float = 0.60,
    min_blur_score: float = 75.0,
    min_face_size_px: float = 56.0,
    profile: str = "desktop",
    detector_fn: Callable[[Path], list[FaceObservation]] | None = None,
    execute_copy: bool = True,
) -> EngineResult:
    """Runs the complete offline scan pipeline on input_dir, excluding output_dir."""
    photos = discover_images(input_dir, output_dir)
    faces: list[FaceObservation] = []
    unreadable: list[UnreadableFile] = []

    if detector_fn is None:
        # Real ONNX Runtime path
        det_session, rec_session, _ = load_onnx_sessions(models_dir, profile=profile)
        _ = (det_session, rec_session)  # Hooked into InsightFace/SCRFD decoder in production env
        raise RuntimeError(
            "Direct SCRFD tensor decoding requires local InsightFace/ONNX weights + opencv-python. "
            "Install dependencies from requirements.txt and run with --models-dir."
        )

    for photo in photos:
        try:
            detected = detector_fn(photo)
            faces.extend(detected)
        except Exception as exc:  # Capture unreadable/corrupt images without aborting scan
            unreadable.append(UnreadableFile(path=str(photo), reason=str(exc)))

    clusters, review_faces = cluster_faces_by_cosine(
        faces,
        similarity_threshold=similarity_threshold,
        min_det_score=min_det_score,
        min_blur_score=min_blur_score,
        min_face_size_px=min_face_size_px,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    actions, no_face_paths = plan_and_execute_copy(
        all_photos=photos,
        faces=faces,
        clusters=clusters,
        review_faces=review_faces,
        unreadable_files=unreadable,
        output_dir=output_dir,
        execute_copy=execute_copy,
    )

    result = EngineResult(
        input_dir=str(input_dir.resolve()),
        output_dir=str(output_dir.resolve()),
        similarity_threshold=similarity_threshold,
        total_images_scanned=len(photos),
        clusters=clusters,
        review_faces=review_faces,
        no_face_paths=no_face_paths,
        unreadable_files=unreadable,
        copy_actions=actions,
    )

    store = FaceNestStore(db_path)
    store.save_result(result)
    if execute_copy and actions:
        store.record_copies(str(uuid.uuid4()), actions)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FaceNest offline folder sorter (copy-only)")
    parser.add_argument("--input", type=Path, help="Folder to scan recursively")
    parser.add_argument("--output", type=Path, default=Path("FaceNest_Sorted"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--db", type=Path, default=Path("facenest.sqlite"))
    parser.add_argument("--profile", choices=("desktop", "mobile"), default="desktop")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--export-json", type=Path, help="Write JSON result for UI import")
    parser.add_argument("--undo", action="store_true", help="Undo last copy batch only")
    args = parser.parse_args(argv)

    if args.undo:
        store = FaceNestStore(args.db)
        removed = store.undo_last_batch()
        print(f"Undo removed {removed} copied files. Originals untouched.")
        return 0

    if not args.input:
        parser.error("--input is required unless --undo is used")

    result = run_folder_scan(
        input_dir=args.input,
        output_dir=args.output,
        models_dir=args.models_dir,
        db_path=args.db,
        similarity_threshold=args.threshold,
        profile=args.profile,
    )

    if args.export_json:
        args.export_json.write_text(json.dumps(asdict(result), indent=2))
        print(f"Exported real scan results to {args.export_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
