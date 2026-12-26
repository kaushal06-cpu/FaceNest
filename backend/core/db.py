"""SQLite storage for FaceNest: embedding cache, run history, and undo journal.

All SQL statements are strictly parameterized. No originals are ever modified.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "facenest_data" / "facenest.db"


class FaceNestDB:
    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS file_cache (
                    path TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    det_size INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT,
                    blur_score REAL,
                    width INTEGER,
                    height INTEGER,
                    unreadable INTEGER NOT NULL DEFAULT 0,
                    faces_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (path, model_name, det_size)
                );

                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    run_type TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    match_threshold REAL NOT NULL DEFAULT 0.45,
                    total_items INTEGER NOT NULL DEFAULT 0,
                    people_count INTEGER NOT NULL DEFAULT 0,
                    review_count INTEGER NOT NULL DEFAULT 0,
                    no_face_count INTEGER NOT NULL DEFAULT 0,
                    unreadable_count INTEGER NOT NULL DEFAULT 0,
                    images_per_sec REAL NOT NULL DEFAULT 0.0,
                    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
                    provider TEXT NOT NULL DEFAULT 'unknown',
                    cache_hits INTEGER NOT NULL DEFAULT 0,
                    thumbnails_json TEXT NOT NULL DEFAULT '[]',
                    payload_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS undo_stack (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    action_label TEXT NOT NULL,
                    previous_payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_undo_run ON undo_stack(run_id, id DESC);
                """
            )

    # ------------------------------------------------------------------
    # Stage 2: Embedding cache for unchanged files
    # ------------------------------------------------------------------
    def get_cached_file(
        self,
        path: str,
        size_bytes: int,
        mtime_ns: int,
        model_name: str,
        det_size: int,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT path, size_bytes, mtime_ns, sha256, blur_score, width, height,
                       unreadable, faces_json
                FROM file_cache
                WHERE path = ? AND model_name = ? AND det_size = ?
                """,
                (path, model_name, det_size),
            ).fetchone()
        if not row:
            return None
        if int(row["size_bytes"]) != int(size_bytes) or int(row["mtime_ns"]) != int(mtime_ns):
            return None
        return {
            "path": row["path"],
            "sha256": row["sha256"],
            "blur_score": row["blur_score"],
            "width": row["width"],
            "height": row["height"],
            "unreadable": bool(row["unreadable"]),
            "faces": json.loads(row["faces_json"]),
        }

    def put_cached_file(
        self,
        path: str,
        model_name: str,
        det_size: int,
        size_bytes: int,
        mtime_ns: int,
        faces: list[dict[str, Any]],
        unreadable: bool = False,
        sha256: str | None = None,
        blur_score: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO file_cache (
                    path, model_name, det_size, size_bytes, mtime_ns, sha256,
                    blur_score, width, height, unreadable, faces_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path, model_name, det_size) DO UPDATE SET
                    size_bytes = excluded.size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    sha256 = excluded.sha256,
                    blur_score = excluded.blur_score,
                    width = excluded.width,
                    height = excluded.height,
                    unreadable = excluded.unreadable,
                    faces_json = excluded.faces_json,
                    updated_at = excluded.updated_at
                """,
                (
                    path,
                    model_name,
                    int(det_size),
                    int(size_bytes),
                    int(mtime_ns),
                    sha256,
                    blur_score,
                    width,
                    height,
                    1 if unreadable else 0,
                    json.dumps(faces),
                    time.time(),
                ),
            )

    def clear_cache(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM file_cache")
            return int(cur.rowcount or 0)

    def cache_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM file_cache").fetchone()[0]
        return {"cached_files": int(total)}

    # ------------------------------------------------------------------
    # Stage 5: Run History CRUD
    # ------------------------------------------------------------------
    def create_run(
        self,
        *,
        name: str,
        run_type: str,
        source_path: str,
        output_dir: str,
        status: str = "completed",
        match_threshold: float = 0.45,
        total_items: int = 0,
        people_count: int = 0,
        review_count: int = 0,
        no_face_count: int = 0,
        unreadable_count: int = 0,
        images_per_sec: float = 0.0,
        elapsed_seconds: float = 0.0,
        provider: str = "unknown",
        cache_hits: int = 0,
        thumbnails: list[str] | None = None,
        payload: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> str:
        rid = run_id or uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, name, run_type, source_path, output_dir, status, created_at,
                    match_threshold, total_items, people_count, review_count,
                    no_face_count, unreadable_count, images_per_sec, elapsed_seconds,
                    provider, cache_hits, thumbnails_json, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    name,
                    run_type,
                    source_path,
                    output_dir,
                    status,
                    time.time(),
                    float(match_threshold),
                    int(total_items),
                    int(people_count),
                    int(review_count),
                    int(no_face_count),
                    int(unreadable_count),
                    float(images_per_sec),
                    float(elapsed_seconds),
                    provider,
                    int(cache_hits),
                    json.dumps(thumbnails or []),
                    json.dumps(payload or {}),
                ),
            )
        return rid

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, run_type, source_path, output_dir, status, created_at,
                       match_threshold, total_items, people_count, review_count,
                       no_face_count, unreadable_count, images_per_sec, elapsed_seconds,
                       provider, cache_hits, thumbnails_json
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(500, int(limit))),),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "run_type": r["run_type"],
                    "source_path": r["source_path"],
                    "output_dir": r["output_dir"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "match_threshold": r["match_threshold"],
                    "total_items": r["total_items"],
                    "people_count": r["people_count"],
                    "review_count": r["review_count"],
                    "no_face_count": r["no_face_count"],
                    "unreadable_count": r["unreadable_count"],
                    "images_per_sec": r["images_per_sec"],
                    "elapsed_seconds": r["elapsed_seconds"],
                    "provider": r["provider"],
                    "cache_hits": r["cache_hits"],
                    "thumbnails": json.loads(r["thumbnails_json"] or "[]"),
                }
            )
        return out

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if not r:
            return None
        return {
            "id": r["id"],
            "name": r["name"],
            "run_type": r["run_type"],
            "source_path": r["source_path"],
            "output_dir": r["output_dir"],
            "status": r["status"],
            "created_at": r["created_at"],
            "match_threshold": r["match_threshold"],
            "total_items": r["total_items"],
            "people_count": r["people_count"],
            "review_count": r["review_count"],
            "no_face_count": r["no_face_count"],
            "unreadable_count": r["unreadable_count"],
            "images_per_sec": r["images_per_sec"],
            "elapsed_seconds": r["elapsed_seconds"],
            "provider": r["provider"],
            "cache_hits": r["cache_hits"],
            "thumbnails": json.loads(r["thumbnails_json"] or "[]"),
            "payload": json.loads(r["payload_json"] or "{}"),
        }

    def rename_run(self, run_id: str, new_name: str) -> bool:
        cleaned = new_name.strip()
        if not cleaned:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE runs SET name = ? WHERE id = ?",
                (cleaned, run_id),
            )
            return int(cur.rowcount or 0) > 0

    def update_run_payload(
        self,
        run_id: str,
        payload: dict[str, Any],
        *,
        match_threshold: float | None = None,
        people_count: int | None = None,
        review_count: int | None = None,
        save_undo_label: str | None = None,
    ) -> bool:
        current = self.get_run(run_id)
        if not current:
            return False
        with self._connect() as conn:
            if save_undo_label:
                conn.execute(
                    """
                    INSERT INTO undo_stack (run_id, action_label, previous_payload_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (run_id, save_undo_label, json.dumps(current["payload"]), time.time()),
                )
            conn.execute(
                """
                UPDATE runs
                SET payload_json = ?,
                    match_threshold = COALESCE(?, match_threshold),
                    people_count = COALESCE(?, people_count),
                    review_count = COALESCE(?, review_count)
                WHERE id = ?
                """,
                (
                    json.dumps(payload),
                    float(match_threshold) if match_threshold is not None else None,
                    int(people_count) if people_count is not None else None,
                    int(review_count) if review_count is not None else None,
                    run_id,
                ),
            )
        return True

    def undo_last_change(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, action_label, previous_payload_json
                FROM undo_stack
                WHERE run_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
            if not row:
                return None
            prev = json.loads(row["previous_payload_json"])
            clusters = prev.get("clusters", [])
            review = prev.get("review_faces", [])
            threshold = prev.get("match_threshold", 0.45)
            conn.execute("DELETE FROM undo_stack WHERE id = ?", (row["id"],))
            conn.execute(
                """
                UPDATE runs
                SET payload_json = ?,
                    match_threshold = ?,
                    people_count = ?,
                    review_count = ?
                WHERE id = ?
                """,
                (
                    json.dumps(prev),
                    float(threshold),
                    len(clusters),
                    len(review),
                    run_id,
                ),
            )
        return {"undone_action": row["action_label"], "payload": prev}

    def undo_depth(self, run_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM undo_stack WHERE run_id = ?", (run_id,)
            ).fetchone()
            return int(row[0] or 0)

    def remove_run(self, run_id: str) -> bool:
        """Removes the run record from SQLite history ONLY. Never touches user files."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            return int(cur.rowcount or 0) > 0
