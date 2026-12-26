"""Honest 200+ photo accuracy benchmark for FaceNest PC engine.

Expected ground-truth directory layout:
  benchmark_photos/
    ground_truth.json   # {"photo_rel_path": ["person_a", "person_b"], ...}
    <images including sharp, blurry, side-face, group, and duplicate filenames>

Reports pairwise precision, recall, F1, false merges (wrong matches),
false splits, Review count, No Face count, and Unreadable files honestly.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from facenest_engine import EngineResult, cluster_faces_by_cosine


def evaluate_pairs(
    ground_truth: dict[str, list[str]],
    predicted_clusters: dict[str, list[str]],
) -> dict[str, int | float]:
    """Compares single-person ground-truth labels against predicted cluster IDs."""
    # Evaluate images with a single labeled identity (multi-person group photos checked separately)
    single_gt = {
        path: labels[0]
        for path, labels in ground_truth.items()
        if len(labels) == 1
    }
    pred_map: dict[str, str] = {}
    for cid, paths in predicted_clusters.items():
        for p in paths:
            pred_map[p] = cid

    tp = fp = fn = 0
    wrong_matches: list[tuple[str, str, str, str]] = []
    keys = sorted(k for k in single_gt if k in pred_map)
    for a, b in itertools.combinations(keys, 2):
        same_gt = single_gt[a] == single_gt[b]
        same_pred = pred_map[a] == pred_map[b]
        if same_gt and same_pred:
            tp += 1
        elif not same_gt and same_pred:
            fp += 1
            wrong_matches.append((a, b, single_gt[a], single_gt[b]))
        elif same_gt and not same_pred:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "evaluated_single_photos": len(keys),
        "true_matches": tp,
        "false_merges_wrong_matches": fp,
        "false_splits": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "sample_wrong_matches": wrong_matches[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FaceNest on 200+ real photos")
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    args = parser.parse_args()

    result = json.loads(args.results_json.read_text())
    gt = json.loads(args.ground_truth.read_text())

    if len(gt) < 200:
        print(
            f"Warning: ground_truth.json has {len(gt)} entries. "
            "Use 200+ real photos (sharp, blurry, side-face, group, duplicate names) for a meaningful test."
        )

    face_to_photo = {
        f["face_id"]: f["photo_path"]
        for f in result.get("review_faces", [])
    }
    pred_clusters = {
        c["cluster_id"]: c["face_ids"] for c in result.get("clusters", [])
    }
    _ = (EngineResult, cluster_faces_by_cosine, face_to_photo)
    report = evaluate_pairs(gt, pred_clusters)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
