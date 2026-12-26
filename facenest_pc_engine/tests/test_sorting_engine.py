import json
from pathlib import Path

import numpy as np
from facenest_engine import FaceRecord, cluster_embeddings, safe_copy, undo_last_sort, write_sorted_folders


def _unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=512)
    return vec / np.linalg.norm(vec)


def test_sharp_blurry_sideface_and_group_copy(tmp_path: Path):
    base_maya = _unit(1)
    base_arjun = _unit(2)

    src_dir = tmp_path / "originals"
    src_dir.mkdir()
    maya_sharp = src_dir / "maya_sharp.jpg"
    maya_blur = src_dir / "maya_blur.jpg"
    arjun_sharp = src_dir / "arjun_sharp.jpg"
    arjun_side = src_dir / "arjun_side.jpg"
    group_photo = src_dir / "group_trio.jpg"
    no_face = src_dir / "alpine.jpg"

    for p in [maya_sharp, maya_blur, arjun_sharp, arjun_side, group_photo, no_face]:
        p.write_bytes(b"test-jpeg")

    faces = [
        FaceRecord("m1", str(maya_sharp), [0, 0, 100, 100], 0.98, 320.0, 220.0, base_maya.tolist()),
        FaceRecord("m2", str(group_photo), [0, 0, 100, 100], 0.96, 280.0, 180.0, (base_maya + 0.08 * _unit(10)).tolist()),
        FaceRecord("m3", str(maya_blur), [0, 0, 100, 100], 0.65, 52.0, 110.0, (base_maya + 0.25 * _unit(11)).tolist()),
        FaceRecord("a1", str(arjun_sharp), [0, 0, 100, 100], 0.97, 305.0, 210.0, base_arjun.tolist()),
        FaceRecord("a2", str(arjun_side), [0, 0, 100, 100], 0.85, 250.0, 195.0, (base_arjun + 0.14 * _unit(12)).tolist()),
        FaceRecord("a3", str(group_photo), [0, 0, 100, 100], 0.97, 290.0, 185.0, (base_arjun + 0.07 * _unit(13)).tolist()),
    ]

    clusters, review = cluster_embeddings(faces, min_blur=120.0, min_det=0.72, sim_threshold=0.60)
    assert any(r.face_id == "m3" for r in review)
    assert len(clusters) == 2

    out_dir = tmp_path / "FaceNest_Sorted"
    write_sorted_folders(
        [maya_sharp, maya_blur, arjun_sharp, arjun_side, group_photo, no_face],
        clusters,
        review,
        out_dir,
        cluster_names={0: "Maya", 1: "Arjun"},
    )

    # Group photo must exist in BOTH matching person folders
    assert (out_dir / "Maya" / "group_trio.jpg").exists()
    assert (out_dir / "Arjun" / "group_trio.jpg").exists()
    assert (out_dir / "Review" / "maya_blur.jpg").exists()
    assert (out_dir / "No Face" / "alpine.jpg").exists()

    # Originals must never be moved or deleted
    for p in [maya_sharp, maya_blur, arjun_sharp, arjun_side, group_photo, no_face]:
        assert p.exists()


def test_undo_only_removes_copies(tmp_path: Path):
    src = tmp_path / "originals" / "portrait.jpg"
    src.parent.mkdir()
    src.write_bytes(b"original")
    journal = []
    dst = safe_copy(src, tmp_path / "FaceNest_Sorted" / "Maya", journal)
    journal_path = tmp_path / "journal.json"
    journal_path.write_text(json.dumps(journal))

    assert undo_last_sort(journal_path) == 1
    assert src.exists()
    assert not dst.exists()
