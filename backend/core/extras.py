"""Stage 6: Extras — selfie search, best shot per person, duplicate & blur finder,
single-person appearance video export, and merge/split/rename with SQLite undo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .db import FaceNestDB
from .sorter import cosine_sim, discover_photos, file_sha256, mean_unit, unit_vector
from .video_maker import build_slideshow_mp4


def find_person_by_embedding(
    query_embedding: Sequence[float],
    all_faces: Sequence[dict[str, Any]],
    threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Matches a single selfie embedding against cached/run faces by cosine similarity."""
    q = unit_vector(query_embedding)
    best_by_photo: dict[str, dict[str, Any]] = {}
    for f in all_faces:
        emb = f.get("embedding")
        if not emb:
            continue
        sim = cosine_sim(q, unit_vector(emb))
        if sim < threshold:
            continue
        p = str(f["photo_path"])
        prev = best_by_photo.get(p)
        if prev is None or sim > prev["similarity"]:
            best_by_photo[p] = {
                "photo_path": p,
                "face_id": f.get("face_id"),
                "similarity": round(sim, 4),
                "det_score": f.get("det_score", 0.0),
                "blur_score": f.get("blur_score", 0.0),
            }
    return sorted(best_by_photo.values(), key=lambda x: -x["similarity"])


def rank_best_shots_per_person(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Selects the sharpest, largest, highest-confidence shot for every person."""
    face_by_id = {f["face_id"]: f for f in payload.get("all_faces", [])}
    out = []
    for c in payload.get("clusters", []):
        candidates = []
        for fid in c.get("face_ids", []):
            f = face_by_id.get(fid)
            if not f:
                continue
            sharp = max(0.0, float(f.get("blur_score", 0.0)))
            det = max(0.0, float(f.get("det_score", 0.0)))
            size_px = max(0.0, float(f.get("face_size_px", 0.0)))
            # Balanced quality index favoring sharpness + clear confidence + face size
            quality = round((min(sharp, 250.0) / 250.0) * 0.45 + det * 0.35 + (min(size_px, 220.0) / 220.0) * 0.20, 4)
            candidates.append(
                {
                    "photo_path": f["photo_path"],
                    "face_id": fid,
                    "quality_score": quality,
                    "blur_score": round(sharp, 1),
                    "det_score": round(det, 3),
                    "face_size_px": int(size_px),
                }
            )
        candidates.sort(key=lambda x: -x["quality_score"])
        out.append(
            {
                "cluster_id": c["cluster_id"],
                "name": c["name"],
                "best_shot": candidates[0] if candidates else None,
                "ranked_count": len(candidates),
            }
        )
    return out


def find_exact_duplicates(folder: str | Path) -> list[dict[str, Any]]:
    """Finds byte-identical duplicate photos in a folder via SHA-256."""
    paths = discover_photos(Path(folder))
    by_hash: dict[str, list[str]] = {}
    for p in paths:
        try:
            digest = file_sha256(p)
        except Exception:
            continue
        by_hash.setdefault(digest, []).append(str(p))

    groups = []
    for digest, group_paths in by_hash.items():
        if len(group_paths) > 1:
            size_bytes = Path(group_paths[0]).stat().st_size if Path(group_paths[0]).exists() else 0
            groups.append(
                {
                    "sha256": digest,
                    "count": len(group_paths),
                    "wasted_bytes": size_bytes * (len(group_paths) - 1),
                    "paths": group_paths,
                }
            )
    groups.sort(key=lambda g: -g["wasted_bytes"])
    return groups


def find_blurry_items(payload: dict[str, Any], blur_threshold: float = 45.0) -> list[dict[str, Any]]:
    """Returns photos whose sharpest detected face falls below blur_threshold."""
    worst_by_photo: dict[str, float] = {}
    for f in payload.get("all_faces", []):
        p = str(f["photo_path"])
        score = float(f.get("blur_score", 0.0))
        if p not in worst_by_photo or score > worst_by_photo[p]:
            worst_by_photo[p] = score

    blurry = [
        {"photo_path": p, "blur_score": round(score, 1)}
        for p, score in worst_by_photo.items()
        if score < blur_threshold
    ]
    blurry.sort(key=lambda x: x["blur_score"])
    return blurry


def rename_cluster_with_undo(db: FaceNestDB, run_id: str, cluster_id: str, new_name: str) -> dict[str, Any]:
    cleaned = new_name.strip()
    if not cleaned:
        raise ValueError("New name cannot be empty.")
    run = db.get_run(run_id)
    if not run:
        raise KeyError(f"Run not found: {run_id}")
    payload = dict(run["payload"])
    clusters = [dict(c) for c in payload.get("clusters", [])]
    found = False
    for c in clusters:
        if c["cluster_id"] == cluster_id:
            c["name"] = cleaned
            c["is_named"] = True
            found = True
            break
    if not found:
        raise KeyError(f"Cluster not found: {cluster_id}")
    payload["clusters"] = clusters
    db.update_run_payload(run_id, payload, people_count=len(clusters), save_undo_label=f"Rename to {cleaned}")
    return payload


def merge_clusters_with_undo(
    db: FaceNestDB, run_id: str, target_id: str, source_id: str
) -> dict[str, Any]:
    if target_id == source_id:
        raise ValueError("Choose two different people to merge.")
    run = db.get_run(run_id)
    if not run:
        raise KeyError(f"Run not found: {run_id}")
    payload = dict(run["payload"])
    clusters = [dict(c) for c in payload.get("clusters", [])]
    target = next((c for c in clusters if c["cluster_id"] == target_id), None)
    source = next((c for c in clusters if c["cluster_id"] == source_id), None)
    if not target or not source:
        raise KeyError("One of the selected clusters was not found.")

    target["face_ids"] = list(dict.fromkeys(list(target["face_ids"]) + list(source["face_ids"])))
    target["photo_paths"] = list(dict.fromkeys(list(target["photo_paths"]) + list(source["photo_paths"])))
    target["photo_count"] = len(target["photo_paths"])
    # Recompute centroid from all_faces
    face_map = {f["face_id"]: f["embedding"] for f in payload.get("all_faces", [])}
    vecs = [face_map[fid] for fid in target["face_ids"] if fid in face_map]
    if vecs:
        target["centroid"] = [round(x, 6) for x in mean_unit(vecs)]

    updated = [c for c in clusters if c["cluster_id"] != source_id]
    payload["clusters"] = updated
    db.update_run_payload(
        run_id,
        payload,
        people_count=len(updated),
        save_undo_label=f"Merge {source['name']} into {target['name']}",
    )
    return payload


def split_face_with_undo(
    db: FaceNestDB, run_id: str, cluster_id: str, face_id: str
) -> dict[str, Any]:
    run = db.get_run(run_id)
    if not run:
        raise KeyError(f"Run not found: {run_id}")
    payload = dict(run["payload"])
    clusters = [dict(c) for c in payload.get("clusters", [])]
    target = next((c for c in clusters if c["cluster_id"] == cluster_id), None)
    if not target:
        raise KeyError(f"Cluster not found: {cluster_id}")
    if face_id not in target.get("face_ids", []):
        raise KeyError(f"Face not in cluster: {face_id}")
    if len(target["face_ids"]) <= 1:
        raise ValueError("Cannot split a person who only has 1 face.")

    face_map = {f["face_id"]: f for f in payload.get("all_faces", [])}
    moved_face = face_map.get(face_id)
    if not moved_face:
        raise KeyError(f"Face embedding not found: {face_id}")

    target["face_ids"] = [fid for fid in target["face_ids"] if fid != face_id]
    target["photo_paths"] = list(
        dict.fromkeys(face_map[fid]["photo_path"] for fid in target["face_ids"] if fid in face_map)
    )
    target["photo_count"] = len(target["photo_paths"])
    rem_vecs = [face_map[fid]["embedding"] for fid in target["face_ids"] if fid in face_map]
    if rem_vecs:
        target["centroid"] = [round(x, 6) for x in mean_unit(rem_vecs)]

    new_idx = len(clusters) + 1
    new_cluster = {
        "cluster_id": f"person_{new_idx}_{face_id[:4]}",
        "name": f"Person {new_idx}",
        "is_named": False,
        "face_ids": [face_id],
        "photo_paths": [moved_face["photo_path"]],
        "centroid": [round(x, 6) for x in unit_vector(moved_face["embedding"])],
        "photo_count": 1,
    }
    clusters.append(new_cluster)
    payload["clusters"] = clusters
    db.update_run_payload(
        run_id,
        payload,
        people_count=len(clusters),
        save_undo_label=f"Split face from {target['name']}",
    )
    return payload


def export_person_appearances_video(
    db: FaceNestDB,
    run_id: str,
    cluster_id: str,
    output_path: str | Path,
    *,
    seconds_per_image: float = 2.0,
    resolution: str = "1080p",
    fade_seconds: float = 0.35,
    music_path: str | Path | None = None,
) -> dict[str, Any]:
    run = db.get_run(run_id)
    if not run:
        raise KeyError(f"Run not found: {run_id}")
    cluster = next((c for c in run["payload"].get("clusters", []) if c["cluster_id"] == cluster_id), None)
    if not cluster:
        raise KeyError(f"Cluster not found: {cluster_id}")
    return build_slideshow_mp4(
        cluster["photo_paths"],
        output_path,
        seconds_per_image=seconds_per_image,
        resolution=resolution,
        fade_seconds=fade_seconds,
        music_path=music_path,
        db=db,
        title=f"{cluster['name']} — Appearances",
    )


def build_together_albums(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Groups photos where two or more distinct people appear together."""
    import itertools

    clusters = payload.get("clusters", [])
    photo_to_people: dict[str, set[str]] = {}
    name_by_id: dict[str, str] = {}
    for c in clusters:
        cid = str(c["cluster_id"])
        name_by_id[cid] = str(c["name"])
        for p in c.get("photo_paths", []):
            photo_to_people.setdefault(str(p), set()).add(cid)

    pair_to_photos: dict[tuple[str, str], list[str]] = {}
    for photo_path, people_set in photo_to_people.items():
        if len(people_set) < 2:
            continue
        for a, b in itertools.combinations(sorted(people_set), 2):
            pair_to_photos.setdefault((a, b), []).append(photo_path)

    albums = []
    for (a, b), paths in pair_to_photos.items():
        unique_paths = list(dict.fromkeys(paths))
        albums.append(
            {
                "album_id": f"{a}__{b}",
                "people_ids": [a, b],
                "title": f"{name_by_id.get(a, a)} & {name_by_id.get(b, b)}",
                "photo_count": len(unique_paths),
                "photo_paths": unique_paths,
            }
        )
    albums.sort(key=lambda x: (-x["photo_count"], x["title"]))
    return albums


def build_video_person_timeline(
    payload: dict[str, Any],
    fps: float = 25.0,
    max_gap_frames: int = 12,
) -> list[dict[str, Any]]:
    """Computes contiguous appearance intervals per person across extracted video frames."""
    import re

    safe_fps = max(0.1, float(fps))
    frame_re = re.compile(r"(\d+)")

    def extract_frame_index(photo_path: str) -> int | None:
        name = Path(photo_path).stem
        matches = frame_re.findall(name)
        return int(matches[-1]) if matches else None

    timelines: list[dict[str, Any]] = []
    for c in payload.get("clusters", []):
        indices = sorted(
            {idx for p in c.get("photo_paths", []) if (idx := extract_frame_index(p)) is not None}
        )
        if not indices:
            continue
        segments: list[dict[str, Any]] = []
        seg_start = indices[0]
        seg_end = indices[0]
        seg_frames = 1
        for idx in indices[1:]:
            if idx - seg_end <= max_gap_frames:
                seg_end = idx
                seg_frames += 1
            else:
                segments.append(
                    {
                        "start_frame": seg_start,
                        "end_frame": seg_end,
                        "start_seconds": round((seg_start - 1) / safe_fps, 2),
                        "end_seconds": round(seg_end / safe_fps, 2),
                        "frame_count": seg_frames,
                    }
                )
                seg_start = idx
                seg_end = idx
                seg_frames = 1
        segments.append(
            {
                "start_frame": seg_start,
                "end_frame": seg_end,
                "start_seconds": round((seg_start - 1) / safe_fps, 2),
                "end_seconds": round(seg_end / safe_fps, 2),
                "frame_count": seg_frames,
            }
        )
        total_sec = round(sum(s["end_seconds"] - s["start_seconds"] for s in segments), 2)
        timelines.append(
            {
                "cluster_id": c["cluster_id"],
                "name": c["name"],
                "total_frames_present": len(indices),
                "total_duration_seconds": total_sec,
                "segments": segments,
            }
        )
    timelines.sort(key=lambda t: -t["total_frames_present"])
    return timelines


def move_to_cleanup_trash(
    file_paths: Sequence[str | Path],
    trash_dir: str | Path,
) -> dict[str, Any]:
    """Reversibly moves flagged duplicate or blurry files into a reviewable trash folder."""
    import json
    import shutil
    import time

    tdir = Path(trash_dir).resolve()
    tdir.mkdir(parents=True, exist_ok=True)
    moved: list[dict[str, str]] = []
    for raw in file_paths:
        src = Path(raw).resolve()
        if not src.exists() or not src.is_file():
            continue
        dst = tdir / src.name
        if dst.exists():
            stem, suffix = dst.stem, dst.suffix
            idx = 1
            while dst.exists():
                dst = tdir / f"{stem} ({idx}){suffix}"
                idx += 1
        shutil.move(str(src), str(dst))
        moved.append({"original_path": str(src), "trash_path": str(dst)})

    manifest_path = tdir / f"restore_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json"
    manifest_path.write_text(json.dumps({"moved": moved}, indent=2))
    return {"moved_count": len(moved), "trash_dir": str(tdir), "manifest_path": str(manifest_path), "moved": moved}


def restore_from_cleanup_trash(manifest_path: str | Path) -> dict[str, Any]:
    """Restores files moved by move_to_cleanup_trash back to their original paths."""
    import json
    import shutil

    mp = Path(manifest_path).resolve()
    if not mp.exists() or not mp.is_file():
        raise FileNotFoundError(f"Restore manifest not found: {mp}")
    data = json.loads(mp.read_text())
    restored = 0
    for entry in data.get("moved", []):
        trash_p = Path(entry["trash_path"])
        orig_p = Path(entry["original_path"])
        if trash_p.exists() and not orig_p.exists():
            orig_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(trash_p), str(orig_p))
            restored += 1
    return {"restored_count": restored}

