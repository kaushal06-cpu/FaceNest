"""Stage 5 & 6 verification tests (SQLite history persistence + extras + undo)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.core.db import FaceNestDB
from backend.core.extras import (
    find_blurry_items,
    find_exact_duplicates,
    find_person_by_embedding,
    merge_clusters_with_undo,
    rank_best_shots_per_person,
    rename_cluster_with_undo,
    split_face_with_undo,
)
from backend.core.sorter import unit_vector


class Stage5And6Tests(unittest.TestCase):
    def test_stage5_history_crud_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "history.db"
            db = FaceNestDB(db_file)

            rid = db.create_run(
                name="Wedding Shoot",
                run_type="photos",
                source_path="/photos/wedding",
                output_dir="/photos/wedding_FaceNest_1",
                total_items=42,
                people_count=6,
                review_count=3,
                no_face_count=2,
                images_per_sec=14.5,
                elapsed_seconds=2.9,
                thumbnails=["/photos/wedding/a.jpg"],
                payload={"clusters": [], "all_faces": []},
            )

            # Reconnect to prove true disk persistence
            db2 = FaceNestDB(db_file)
            runs = db2.list_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["id"], rid)
            self.assertEqual(runs[0]["total_items"], 42)
            self.assertEqual(runs[0]["people_count"], 6)

            # Rename
            self.assertTrue(db2.rename_run(rid, "Goa Wedding 2026"))
            self.assertEqual(db2.get_run(rid)["name"], "Goa Wedding 2026")

            # Remove from SQLite only
            self.assertTrue(db2.remove_run(rid))
            self.assertEqual(len(db2.list_runs()), 0)

            print(
                "\n[STAGE 5 SQLITE HISTORY REPORT]\n"
                "  Create -> reconnect -> list -> reopen -> rename -> remove: all OK"
            )

    def test_stage6_extras_and_persistent_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "dups"
            folder.mkdir()
            (folder / "orig.jpg").write_bytes(b"IDENTICAL_BYTES_123")
            (folder / "copy.jpg").write_bytes(b"IDENTICAL_BYTES_123")
            (folder / "unique.jpg").write_bytes(b"DIFFERENT_BYTES_456")

            dups = find_exact_duplicates(folder)
            self.assertEqual(len(dups), 1)
            self.assertEqual(dups[0]["count"], 2)

            va = unit_vector([1.0, 0.0, 0.0, 0.0])
            vb = unit_vector([0.0, 1.0, 0.0, 0.0])
            payload = {
                "match_threshold": 0.45,
                "all_faces": [
                    {"face_id": "f1", "photo_path": "a1.jpg", "embedding": va, "det_score": 0.95, "blur_score": 180.0, "face_size_px": 160},
                    {"face_id": "f2", "photo_path": "a2.jpg", "embedding": va, "det_score": 0.65, "blur_score": 25.0, "face_size_px": 60},
                    {"face_id": "f3", "photo_path": "b1.jpg", "embedding": vb, "det_score": 0.92, "blur_score": 120.0, "face_size_px": 130},
                ],
                "clusters": [
                    {"cluster_id": "person_1", "name": "Person 1", "is_named": False, "face_ids": ["f1", "f2"], "photo_paths": ["a1.jpg", "a2.jpg"], "centroid": va, "photo_count": 2},
                    {"cluster_id": "person_2", "name": "Person 2", "is_named": False, "face_ids": ["f3"], "photo_paths": ["b1.jpg"], "centroid": vb, "photo_count": 1},
                ],
                "review_faces": [],
            }

            # Selfie search
            matches = find_person_by_embedding(va, payload["all_faces"], threshold=0.45)
            self.assertEqual([m["photo_path"] for m in matches], ["a1.jpg", "a2.jpg"])

            # Best shot per person
            best = rank_best_shots_per_person(payload)
            self.assertEqual(best[0]["best_shot"]["photo_path"], "a1.jpg")

            # Blur finder
            blurry = find_blurry_items(payload, blur_threshold=45.0)
            self.assertEqual([b["photo_path"] for b in blurry], ["a2.jpg"])

            # Merge / Split / Rename with SQLite undo
            db = FaceNestDB(Path(tmp) / "extras.db")
            rid = db.create_run(
                name="Extras Test",
                run_type="photos",
                source_path=str(folder),
                output_dir=str(Path(tmp) / "out"),
                people_count=2,
                payload=payload,
            )

            rename_cluster_with_undo(db, rid, "person_1", "Aarav")
            self.assertEqual(db.get_run(rid)["payload"]["clusters"][0]["name"], "Aarav")

            merge_clusters_with_undo(db, rid, "person_1", "person_2")
            self.assertEqual(len(db.get_run(rid)["payload"]["clusters"]), 1)

            split_face_with_undo(db, rid, "person_1", "f3")
            self.assertEqual(len(db.get_run(rid)["payload"]["clusters"]), 2)
            self.assertEqual(db.undo_depth(rid), 3)

            # Undo all 3 operations back to original "Person 1"
            db.undo_last_change(rid)
            self.assertEqual(len(db.get_run(rid)["payload"]["clusters"]), 1)
            db.undo_last_change(rid)
            self.assertEqual(len(db.get_run(rid)["payload"]["clusters"]), 2)
            db.undo_last_change(rid)
            self.assertEqual(db.get_run(rid)["payload"]["clusters"][0]["name"], "Person 1")

            print(
                "\n[STAGE 6 EXTRAS REPORT]\n"
                f"  Exact SHA-256 duplicate group: {dups[0]['count']} identical files\n"
                f"  Selfie search matches: {[m['photo_path'] for m in matches]}\n"
                f"  Best shot for Person 1: {best[0]['best_shot']['photo_path']}\n"
                f"  Blurry photo detected: {[b['photo_path'] for b in blurry]}\n"
                "  Rename -> Merge -> Split -> 3x SQLite Undo: verified OK"
            )


if __name__ == "__main__":
    unittest.main()
