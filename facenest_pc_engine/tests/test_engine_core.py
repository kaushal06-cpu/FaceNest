"""Executable unit tests for FaceNest PC engine rules (stdlib unittest only).

NOTE: These tests verify file safety, duplicate handling, output exclusion,
singleton clustering, Review/No-Face/Unreadable routing, SQLite persistence,
and undo behavior using synthetic unit-test vectors. They do NOT measure
real-world ArcFace accuracy on photographs.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from facenest_engine import (
    FaceNestStore,
    FaceObservation,
    cluster_faces_by_cosine,
    discover_images,
    plan_and_execute_copy,
    resolve_unique_destination,
    run_folder_scan,
)


def _basis(dim: int, idx: int, extra: dict[int, float] | None = None) -> list[float]:
    vec = [0.0] * dim
    vec[idx] = 1.0
    if extra:
        for k, v in extra.items():
            vec[k] = v
    return vec


class FaceNestEngineTests(unittest.TestCase):
    def test_recursive_scan_excludes_output_folder_and_filters_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photos"
            nested = root / "trip" / "day1"
            out_dir = root / "FaceNest_Sorted"
            nested.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            (root / "a.jpg").write_bytes(b"1")
            (nested / "b.HEIC").write_bytes(b"2")
            (nested / "c.webp").write_bytes(b"3")
            (nested / "d.png").write_bytes(b"4")
            (nested / "notes.txt").write_text("skip")
            (out_dir / "already_copied.jpg").write_bytes(b"skip-output")

            found = discover_images(root, out_dir)
            names = {p.name for p in found}
            self.assertEqual(names, {"a.jpg", "b.HEIC", "c.webp", "d.png"})

    def test_duplicate_filenames_are_never_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out" / "Person 1"
            p1 = Path(tmp) / "dir1" / "IMG_0001.jpg"
            p2 = Path(tmp) / "dir2" / "IMG_0001.jpg"
            p3 = Path(tmp) / "dir3" / "IMG_0001.jpg"
            for p, content in [(p1, b"first"), (p2, b"second"), (p3, b"third")]:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content)

            reserved: set[Path] = set()
            t1 = resolve_unique_destination(out_dir, "IMG_0001.jpg", reserved)
            t2 = resolve_unique_destination(out_dir, "IMG_0001.jpg", reserved)
            t3 = resolve_unique_destination(out_dir, "IMG_0001.jpg", reserved)
            self.assertEqual(
                [t1.name, t2.name, t3.name],
                ["IMG_0001.jpg", "IMG_0001 (1).jpg", "IMG_0001 (2).jpg"],
            )

    def test_singleton_gets_folder_and_group_copies_to_all_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            out_dir = Path(tmp) / "out"
            db_path = Path(tmp) / "facenest.sqlite"
            (root / "sub").mkdir(parents=True)

            solo = root / "solo_once.jpg"
            group = root / "group.jpg"
            blurry = root / "blur.jpg"
            no_face = root / "lake.jpg"
            corrupt = root / "broken.jpg"
            dup = root / "sub" / "solo_once.jpg"
            for p in [solo, group, blurry, no_face, corrupt, dup]:
                p.write_bytes(b"bytes")

            def fake_test_detector(path: Path) -> list[FaceObservation]:
                if path == corrupt:
                    raise ValueError("Truncated JPEG header")
                if path == no_face:
                    return []
                if path == solo:
                    return [FaceObservation("f_solo", str(path), [0, 0, 100, 100], [], 0.96, 260.0, 150.0, _basis(8, 0))]
                if path == dup:
                    return [FaceObservation("f_dup", str(path), [0, 0, 100, 100], [], 0.95, 240.0, 140.0, _basis(8, 1))]
                if path == blurry:
                    return [FaceObservation("f_blur", str(path), [0, 0, 100, 100], [], 0.55, 32.0, 90.0, _basis(8, 0))]
                if path == group:
                    return [
                        FaceObservation("f_g1", str(path), [0, 0, 100, 100], [], 0.94, 210.0, 130.0, _basis(8, 0, {2: 0.1})),
                        FaceObservation("f_g2", str(path), [120, 0, 220, 100], [], 0.93, 215.0, 128.0, _basis(8, 3)),
                    ]
                return []

            result = run_folder_scan(
                input_dir=root,
                output_dir=out_dir,
                models_dir=Path(tmp) / "models",
                db_path=db_path,
                similarity_threshold=0.5,
                detector_fn=fake_test_detector,
                execute_copy=True,
            )

            # Person seen once (idx 1 and idx 3) MUST still get their own folder
            self.assertEqual(len(result.clusters), 3)
            self.assertEqual(len(result.review_faces), 1)
            self.assertEqual(len(result.no_face_paths), 1)
            self.assertEqual(len(result.unreadable_files), 1)
            self.assertIn("Truncated JPEG header", result.unreadable_files[0].reason)

            # Group photo copied to 2 distinct person folders
            group_copies = [a for a in result.copy_actions if Path(a.source_path) == group]
            self.assertEqual(len(group_copies), 2)

            # Originals still exist untouched
            for p in [solo, group, blurry, no_face, corrupt, dup]:
                self.assertTrue(p.exists())

            # Persistence survives reload
            store = FaceNestStore(db_path)
            reloaded = store.load_result()
            self.assertIsNotNone(reloaded)
            self.assertEqual(len(reloaded["clusters"]), 3)

            # Undo deletes ONLY copies, never originals
            removed = store.undo_last_batch()
            self.assertEqual(removed, len(result.copy_actions))
            for p in [solo, group, blurry, no_face, corrupt, dup]:
                self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
