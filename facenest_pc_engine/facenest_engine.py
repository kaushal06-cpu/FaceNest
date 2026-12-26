"""FaceNest PC Folder Sorting Engine — fully offline, copy-only.

Flow:
  input folder -> scan -> SCRFD detect -> 5-point align ->
  ArcFace ONNX embeddings -> blur/size scoring -> HDBSCAN cosine clustering ->
  copy-only person folders + Review + No Face.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}

# Canonical 5-point ArcFace 112x112 alignment template
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class FaceRecord:
    face_id: str
    photo_path: str
    bbox: list[float]
    det_score: float
    blur_score: float
    face_size_px: float
    embedding: list[float]


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec if norm == 0.0 else vec / norm


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def laplacian_blur_score(bgr_crop: np.ndarray) -> float:
    import cv2

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def align_face_112(img: np.ndarray, kps_5: np.ndarray) -> np.ndarray:
    import cv2

    matrix, _ = cv2.estimateAffinePartial2D(
        kps_5.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS
    )
    return cv2.warpAffine(img, matrix, (112, 112), borderValue=0.0)


class IdentityMemoryDB:
    """Persists named people locally in SQLite so future scans remember them."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS people (
                id TEXT PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                centroid_json TEXT NOT NULL,
                sample_count INTEGER NOT NULL
            )
            """
        )
        self.conn.commit()

    def load_people(self) -> list[tuple[str, str, np.ndarray]]:
        rows = self.conn.execute(
            "SELECT id, name, centroid_json FROM people"
        ).fetchall()
        return [
            (r[0], r[1], np.array(json.loads(r[2]), dtype=np.float32)) for r in rows
        ]

    def remember_person(self, name: str, centroid: np.ndarray, count: int) -> None:
        self.conn.execute(
            """
            INSERT INTO people (id, name, centroid_json, sample_count)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                centroid_json=excluded.centroid_json,
                sample_count=excluded.sample_count
            """,
            (
                str(uuid.uuid4()),
                name,
                json.dumps(l2_normalize(centroid).tolist()),
                count,
            ),
        )
        self.conn.commit()


def safe_copy(src: Path, dst_dir: Path, journal: list[dict]) -> Path:
    """Rule: COPY ONLY — never move or delete originals."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if not dst.exists():
        shutil.copy2(src, dst)
        journal.append({"op": "COPY", "src": str(src), "dst": str(dst)})
    return dst


def cluster_embeddings(
    faces: list[FaceRecord],
    min_blur: float = 120.0,
    min_size: float = 80.0,
    min_det: float = 0.72,
    sim_threshold: float = 0.62,
) -> tuple[dict[int, list[FaceRecord]], list[FaceRecord]]:
    passed: list[FaceRecord] = []
    review: list[FaceRecord] = []
    for f in faces:
        if f.det_score < min_det or f.blur_score < min_blur or f.face_size_px < min_size:
            review.append(f)
        else:
            passed.append(f)

    if len(passed) < 2:
        return ({0: passed} if passed else {}), review

    import hdbscan

    vectors = np.stack(
        [l2_normalize(np.array(f.embedding, dtype=np.float32)) for f in passed]
    )
    cosine_dist = np.clip(1.0 - (vectors @ vectors.T), 0.0, 2.0).astype(np.float64)

    clusterer = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=2,
        min_samples=1,
        cluster_selection_epsilon=1.0 - sim_threshold,
    )
    labels = clusterer.fit_predict(cosine_dist)

    clusters: dict[int, list[FaceRecord]] = {}
    for face, label in zip(passed, labels):
        if label == -1:
            review.append(face)
        else:
            clusters.setdefault(int(label), []).append(face)
    return clusters, review


def write_sorted_folders(
    all_photos: Iterable[Path],
    clusters: dict[int, list[FaceRecord]],
    review_faces: list[FaceRecord],
    output_root: Path,
    cluster_names: dict[int, str] | None = None,
) -> list[dict]:
    """Copies group photos into every matching person folder, Review, and No Face."""
    journal: list[dict] = []
    cluster_names = cluster_names or {}
    photos_with_faces: set[str] = set()

    for cid, records in clusters.items():
        folder_name = cluster_names.get(cid, f"Person {cid + 1}")
        seen_paths: set[str] = set()
        for rec in records:
            photos_with_faces.add(rec.photo_path)
            if rec.photo_path in seen_paths:
                continue
            seen_paths.add(rec.photo_path)
            safe_copy(Path(rec.photo_path), output_root / folder_name, journal)

    for rec in review_faces:
        photos_with_faces.add(rec.photo_path)
        safe_copy(Path(rec.photo_path), output_root / "Review", journal)

    for photo in all_photos:
        if str(photo) not in photos_with_faces:
            safe_copy(photo, output_root / "No Face", journal)

    (output_root / "facenest_journal.json").write_text(json.dumps(journal, indent=2))
    return journal


def undo_last_sort(journal_path: Path) -> int:
    """Deletes ONLY FaceNest copies recorded in the journal; originals stay intact."""
    journal = json.loads(journal_path.read_text())
    removed = 0
    for entry in reversed(journal):
        dst = Path(entry["dst"])
        if entry.get("op") == "COPY" and dst.exists():
            dst.unlink()
            removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="FaceNest Offline Copy-Only Photo Sorter")
    parser.add_argument("--input", type=Path, required=True, help="Source photo folder")
    parser.add_argument("--output", type=Path, default=Path("FaceNest_Sorted"))
    parser.add_argument("--db", type=Path, default=Path("facenest_memory.sqlite"))
    parser.add_argument("--undo", type=Path, help="Path to facenest_journal.json to undo")
    args = parser.parse_args()

    if args.undo:
        count = undo_last_sort(args.undo)
        print(f"Undo complete: removed {count} copied files. Originals untouched.")
        return

    photos = [p for p in args.input.rglob("*") if p.suffix.lower() in SUPPORTED_EXT]
    print(f"Found {len(photos)} photos in {args.input}. Remembered DB: {args.db}")
    print("Attach SCRFD (det_10g.onnx) and ArcFace (w600k_r50.onnx) to extract embeddings offline.")


if __name__ == "__main__":
    main()
