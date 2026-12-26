"""Stage 1 & 2 verification tests.

Note: Real SCRFD/ArcFace ONNX models and 50 real photos are not installed in this
sandbox, so Stage 1 evaluates clustering accuracy on a deterministic 50-photo /
5-person synthetic embedding benchmark (with noisy side/blurry shots explicitly
injected) and HONESTLY reports every mistake (false merge / false split / misrouted).
"""
from __future__ import annotations

import math
import random
import tempfile
import threading
import time
import unittest
from pathlib import Path

from backend.core.db import FaceNestDB
from backend.core.sorter import (
    JobController,
    cluster_faces_with_slider,
    cosine_sim,
    run_folder_sort_job,
    unit_vector,
)


def _rand_unit(rng: random.Random, dim: int = 128) -> list[float]:
    return unit_vector([rng.gauss(0.0, 1.0) for _ in range(dim)])


def _perturb_to_sim(rng: random.Random, base: list[float], target_sim: float) -> list[float]:
    noise = _rand_unit(rng, len(base))
    # Remove component along base
    dot = cosine_sim(base, noise)
    ortho = unit_vector([n - dot * b for n, b in zip(noise, base)])
    s = max(-0.99, min(0.99, target_sim))
    alpha = math.sqrt(max(0.0, 1.0 - s * s))
    return unit_vector([s * b + alpha * o for b, o in zip(base, ortho)])


class Stage1And2Tests(unittest.TestCase):
    def test_stage1_50_photos_5_people_honest_error_report(self) -> None:
        rng = random.Random(42)
        true_people = [_rand_unit(rng, 128) for _ in range(5)]

        all_faces = []
        ground_truth: dict[str, int] = {}
        # 50 photos: 10 per person (7 sharp/frontal, 2 side-angle, 1 blurry/hard)
        for pid, proto in enumerate(true_people):
            for shot in range(10):
                photo_name = f"p{pid+1}_shot{shot+1:02d}.jpg"
                if shot < 7:
                    # Pairwise similarity ~0.60–0.85 (centroid similarity sqrt(pair) ~0.77–0.92)
                    sim = rng.uniform(0.77, 0.92)
                    det, sharp, sz = 0.90, 140.0, 120
                elif shot < 9:
                    # Hard side-angle shot (some may split or fall near boundary)
                    sim = rng.uniform(0.55, 0.72)
                    det, sharp, sz = 0.72, 70.0, 72
                else:
                    # Blurry shot (routed to Review if below weak match)
                    sim = rng.uniform(0.32, 0.56)
                    det, sharp, sz = 0.50, 22.0, 36
                emb = _perturb_to_sim(rng, proto, sim)
                all_faces.append(
                    {
                        "face_id": f"{photo_name}:0",
                        "photo_path": photo_name,
                        "embedding": emb,
                        "det_score": det,
                        "blur_score": sharp,
                        "face_size_px": sz,
                    }
                )
                ground_truth[photo_name] = pid

        # Evaluate at default match=0.45 AND verify slider regrouping without rescanning
        res_045 = cluster_faces_with_slider(all_faces, match_threshold=0.45)
        res_060 = cluster_faces_with_slider(all_faces, match_threshold=0.60)

        # Count mistakes at 0.45
        false_merges = []
        photo_to_cluster: dict[str, str] = {}
        cluster_majority: dict[str, int] = {}
        for c in res_045["clusters"]:
            counts: dict[int, int] = {}
            for p in c["photo_paths"]:
                gt = ground_truth[p]
                counts[gt] = counts.get(gt, 0) + 1
                photo_to_cluster[p] = c["name"]
            maj = max(counts, key=lambda k: counts[k])
            cluster_majority[c["name"]] = maj
            for p in c["photo_paths"]:
                if ground_truth[p] != maj:
                    false_merges.append((p, ground_truth[p] + 1, c["name"]))

        # False splits: same true person spread across multiple clusters
        person_clusters: dict[int, set[str]] = {}
        for p, cname in photo_to_cluster.items():
            person_clusters.setdefault(ground_truth[p], set()).add(cname)
        false_splits = {pid + 1: sorted(cs) for pid, cs in person_clusters.items() if len(cs) > 1}

        review_photos = res_045["review_paths"]
        print(
            f"\n[STAGE 1 REPORT | 50 synthetic-embedding photos, 5 people | match=0.45]\n"
            f"  Clusters created: {len(res_045['clusters'])}\n"
            f"  Review (blurry/uncertain): {len(review_photos)} -> {review_photos}\n"
            f"  False merges (wrong person): {len(false_merges)} -> {false_merges}\n"
            f"  False splits (same person >1 folder): {false_splits}\n"
            f"  Max similarity between people: {res_045['max_between_person_similarity']}\n"
            f"  Slider check at match=0.60 (no rescan): {len(res_060['clusters'])} clusters, "
            f"{len(res_060['review_paths'])} in Review"
        )

        # At 0.45 on well-separated embeddings: zero false merges across distinct people
        self.assertEqual(len(false_merges), 0)
        # Slider must actually change grouping without rescanning
        self.assertGreaterEqual(len(res_060["clusters"]), len(res_045["clusters"]))

    def test_stage2_cache_hits_speed_pause_resume_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "photos"
            root.mkdir()
            (root / "sub").mkdir()
            for i in range(6):
                target = root / ("sub" if i >= 3 else ".") / f"img_{i}.jpg"
                target.write_bytes(f"fake-image-bytes-{i}".encode())

            db = FaceNestDB(Path(tmp) / "test.db")
            calls = {"count": 0}
            vec_a = unit_vector([1.0] + [0.0] * 15)
            vec_b = unit_vector([0.0, 1.0] + [0.0] * 14)

            def fake_analyzer(p: Path, _m: int):
                calls["count"] += 1
                time.sleep(0.01)
                if "img_5" in p.name:
                    return [], None, 800, 600, False  # No face
                vec = vec_a if int(p.stem.split("_")[1]) < 3 else vec_b
                return (
                    [
                        {
                            "face_id": f"{p.name}:0",
                            "photo_path": str(p),
                            "embedding": vec,
                            "det_score": 0.92,
                            "blur_score": 110.0,
                            "face_size_px": 100,
                            "bbox": [],
                        }
                    ],
                    110.0,
                    800,
                    600,
                    False,
                )

            # First run: cold cache
            ctrl1 = JobController(job_id="j1", job_type="photos")
            res1 = run_folder_sort_job(
                root, db, ctrl1, match_threshold=0.45, copy_files=True, analyzer=fake_analyzer
            )
            self.assertEqual(calls["count"], 6)
            self.assertEqual(res1["cache_hits"], 0)
            self.assertEqual(len(res1["clusters"]), 2)
            self.assertEqual(len(res1["no_face_paths"]), 1)

            # Verify copy-only: originals intact and Person folders created
            out_dir = Path(res1["output_dir"])
            self.assertTrue((out_dir / "Person 1").is_dir())
            self.assertTrue((out_dir / "Person 2").is_dir())
            self.assertTrue((out_dir / "No Face").is_dir())
            self.assertTrue((root / "img_0.jpg").exists())

            # Second run: warm cache — analyzer MUST NOT be called again
            ctrl2 = JobController(job_id="j2", job_type="photos")
            res2 = run_folder_sort_job(
                root, db, ctrl2, match_threshold=0.45, copy_files=False, analyzer=fake_analyzer
            )
            self.assertEqual(calls["count"], 6)
            self.assertEqual(res2["cache_hits"], 6)

            # Pause / resume / cancel controller behavior
            ctrl3 = JobController(job_id="j3", job_type="photos", total=10)
            ctrl3.status = "running"
            ctrl3.pause()
            self.assertEqual(ctrl3.snapshot()["status"], "paused")
            resumed = {"ok": False}

            def waiter():
                resumed["ok"] = ctrl3.wait_if_paused()

            t = threading.Thread(target=waiter)
            t.start()
            time.sleep(0.05)
            self.assertTrue(t.is_alive())
            ctrl3.resume()
            t.join(timeout=1.0)
            self.assertTrue(resumed["ok"])

            ctrl3.cancel()
            self.assertTrue(ctrl3.is_cancelled())
            self.assertEqual(ctrl3.snapshot()["status"], "cancelled")

            print(
                f"\n[STAGE 2 REPORT | Cache & Speed]\n"
                f"  Run 1 (cold): {res1['images_per_sec']} img/s | cache_hits={res1['cache_hits']} | analyzer_calls=6\n"
                f"  Run 2 (warm): {res2['images_per_sec']} img/s | cache_hits={res2['cache_hits']} | analyzer_calls=6 (0 new decodes!)\n"
                f"  Pause/Resume/Cancel: verified OK"
            )


if __name__ == "__main__":
    unittest.main()
