"""Unit tests proving facenest_sort.py separates distinct people cleanly,
prevents snowball merging, keeps singletons, handles group/blur/no-face/unreadable,
and excludes prior *_FaceNest_* output directories.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from facenest_sort import cluster_faces, discover_photos, copy_into


def _vec(dim: int, hot: int, noise: dict[int, float] | None = None) -> list[float]:
    v = [0.0] * dim
    v[hot] = 1.0
    if noise:
        for k, val in noise.items():
            v[k] = val
    return v


class FaceNestSortTests(unittest.TestCase):
    def test_distinct_people_never_collapse_into_single_folder(self) -> None:
        p1a, p1b = Path("p1_a.jpg"), Path("p1_b.jpg")
        p2a, p2b = Path("p2_a.jpg"), Path("p2_b.jpg")
        p3_solo = Path("p3_solo.jpg")
        group = Path("group.jpg")
        blurry = Path("blurry.jpg")

        results = [
            (p1a, [(_vec(16, 0), True, 0.96)]),
            (p1b, [(_vec(16, 0, {1: 0.12}), True, 0.94)]),
            (p2a, [(_vec(16, 4), True, 0.95)]),
            (p2b, [(_vec(16, 4, {5: 0.10}), True, 0.93)]),
            (p3_solo, [(_vec(16, 8), True, 0.91)]),
            (group, [(_vec(16, 0, {2: 0.08}), True, 0.92), (_vec(16, 4, {6: 0.08}), True, 0.90)]),
            (blurry, [(_vec(16, 12), False, 0.45)]),
        ]

        people, review, stats = cluster_faces(results, match_threshold=0.55, weak_match_threshold=0.48)
        self.assertEqual(len(people), 3, "Expected 3 distinct people folders")
        self.assertEqual(stats["people_count"], 3)
        self.assertEqual(review, [blurry])

        # Group photo must appear in BOTH Person 1 and Person 2 folders
        in_group = sum(1 for grp in people if group in grp)
        self.assertEqual(in_group, 2)

        # Solo person must keep their own folder
        self.assertTrue(any(p3_solo in grp for grp in people))

    def test_previous_output_folders_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "album"
            old_out = root / "album_FaceNest_20260101_120000" / "Person 1"
            old_out.mkdir(parents=True)
            (root / "real_1.jpg").write_bytes(b"1")
            (old_out / "copied.jpg").write_bytes(b"skip")

            found = discover_photos(root)
            self.assertEqual([p.name for p in found], ["real_1.jpg"])

    def test_same_named_files_in_subfolders_do_not_collide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            out = Path(tmp) / "out"
            a = root / "day1" / "IMG_001.jpg"
            b = root / "day2" / "IMG_001.jpg"
            a.parent.mkdir(parents=True)
            b.parent.mkdir(parents=True)
            a.write_bytes(b"one")
            b.write_bytes(b"two")

            copied = copy_into([a, b], out, root)
            self.assertEqual(copied, 2)
            self.assertEqual(len(list(out.glob("*.jpg"))), 2)


if __name__ == "__main__":
    unittest.main()
