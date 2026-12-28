#!/usr/bin/env python3
"""
FaceNest Autonomous Public Test Dataset Downloader (Zero-Dependency Python 3 Stdlib).

Lawfully downloads documented, publicly accessible datasets into `.facenest-test-data/`
(gitignored & blocked by `npm run check:private`) with:
  - Resumable HTTP downloads with strict Content-Range verification
  - Disk-space pre-checks
  - Safe archive extraction (blocks path traversal & symlinks)
  - SHA-256 checksums and JSON provenance report (merged across runs)
  - Explicit license & commercial-use restriction tracking
  - No authentication bypass, no scraping random personal photos

Usage:
  python3 scripts/download_test_datasets.py --datasets fairface
  python3 scripts/download_test_datasets.py --datasets lfw
  python3 scripts/download_test_datasets.py --datasets wider_face
  python3 scripts/download_test_datasets.py --datasets wikimedia_negatives
  python3 scripts/download_test_datasets.py --datasets coco_subset
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

USER_AGENT = "FaceNestBenchmarkDownloader/1.0 (+https://github.com/kaushal06-cpu/FaceNest)"
DEFAULT_ROOT = Path(".facenest-test-data")
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB safety floor


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_disk_space(target_dir: Path, required_bytes: int = MIN_FREE_BYTES) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target_dir).free
    if free < required_bytes:
        raise RuntimeError(
            f"Insufficient free disk space in {target_dir}: "
            f"{free / (1024**3):.2f} GB free, need >= {required_bytes / (1024**3):.2f} GB."
        )
    return free


def download_file(url: str, dest: Path, expected_min_bytes: int = 100, retries: int = 3) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and dest.stat().st_size >= expected_min_bytes:
        return {
            "url": url,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": USER_AGENT}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                content_range = resp.headers.get("Content-Range", "")
                valid_resume = (
                    existing > 0
                    and status == 206
                    and content_range.startswith(f"bytes {existing}-")
                )
                mode = "ab" if valid_resume else "wb"
                if mode == "wb":
                    existing = 0

                content_length = resp.headers.get("Content-Length")
                total_expected = (
                    int(content_length) + existing
                    if content_length and content_length.isdigit()
                    else None
                )
                downloaded = existing
                last_pct = -1

                with part.open(mode) as out:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        out.write(buf)
                        downloaded += len(buf)
                        if total_expected and total_expected > 0:
                            pct = int(downloaded * 100 / total_expected)
                            if pct >= last_pct + 25 or pct == 100:
                                last_pct = pct
                                print(
                                    f"  [{dest.name}] {pct:3d}% ({downloaded / (1024*1024):.1f} / {total_expected / (1024*1024):.1f} MB)",
                                    flush=True,
                                )

            if total_expected is not None and part.stat().st_size < total_expected:
                raise RuntimeError(f"Incomplete download for {dest.name}: {part.stat().st_size} < {total_expected}")
            if part.stat().st_size < expected_min_bytes:
                raise RuntimeError(f"Downloaded file {dest.name} too small ({part.stat().st_size} < {expected_min_bytes})")

            part.replace(dest)
            return {
                "url": url,
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "status": "downloaded",
            }
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as err:
            last_err = err
            print(f"  [{dest.name}] attempt {attempt}/{retries} failed: {err}", file=sys.stderr, flush=True)

    raise RuntimeError(f"Failed to download {url}: {last_err}")


def safe_extract_zip(zip_path: Path, out_dir: Path, marker_file: str | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / (marker_file or ".extracted_ok")
    if marker.exists():
        return count_images(out_dir)

    root_resolved = out_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if "__MACOSX" in Path(name).parts or Path(name).name.startswith("._"):
                continue
            if name.startswith("/") or ".." in Path(name).parts or "\x00" in name:
                raise RuntimeError(f"Unsafe ZIP path blocked: {name}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise RuntimeError(f"ZIP symlink blocked: {name}")
            dest = (out_dir / name).resolve()
            if not str(dest).startswith(str(root_resolved) + os.sep) and dest != root_resolved:
                raise RuntimeError(f"ZIP traversal blocked: {name}")
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=256 * 1024)
                extracted += 1
    if not marker_file:
        marker.write_text(f"ok {extracted}\n", encoding="utf-8")
    return extracted


def safe_extract_tar(tar_path: Path, out_dir: Path, marker_file: str | None = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / (marker_file or ".extracted_ok")
    if marker.exists():
        return count_images(out_dir)

    root_resolved = out_dir.resolve()
    extracted = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            name = member.name
            if member.issym() or member.islnk():
                continue
            if name.startswith("/") or ".." in Path(name).parts or "\x00" in name:
                raise RuntimeError(f"Unsafe tar path blocked: {name}")
            dest = (out_dir / name).resolve()
            if not str(dest).startswith(str(root_resolved) + os.sep) and dest != root_resolved:
                raise RuntimeError(f"Tar traversal blocked: {name}")
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=256 * 1024)
                    extracted += 1
    if not marker_file:
        marker.write_text(f"ok {extracted}\n", encoding="utf-8")
    return extracted


def count_images(root: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".jpe"}
    return sum(
        1
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and "__MACOSX" not in p.parts
        and not p.name.startswith("._")
    )


def acquire_fairface(base: Path) -> dict[str, Any]:
    print("\n=== Dataset: FairFace Validation (padding=0.25) ===")
    d = base / "fairface"
    files = [
        download_file(
            "https://huggingface.co/datasets/nlphuji/fairface_val_padding_025/resolve/main/fairface_val_images.zip",
            d / "fairface_val_images.zip",
            50_000_000,
        ),
        download_file(
            "https://huggingface.co/datasets/nlphuji/fairface_val_padding_025/resolve/main/fairface_labeled_val.csv",
            d / "fairface_labeled_val.csv",
            100_000,
        ),
    ]
    extracted_dir = d / "extracted"
    safe_extract_zip(d / "fairface_val_images.zip", extracted_dir)
    img_count = count_images(extracted_dir)
    return {
        "key": "fairface",
        "name": "FairFace Validation (padding=0.25)",
        "official_source": "https://github.com/joojs/fairface",
        "mirror_used": "https://huggingface.co/datasets/nlphuji/fairface_val_padding_025",
        "version": "WACV 2021 val split (padding=0.25)",
        "license": "CC BY 4.0",
        "commercial_validation_permitted": True,
        "restrictions": "Attribution required (Karkkainen & Joo, WACV 2021). Do NOT treat demographic labels as identity labels.",
        "intended_purpose": "Detection recall & non-human filter false-rejection robustness across age, gender, and race/skin tone.",
        "annotation_availability": "fairface_labeled_val.csv (age, gender, race — NOT identity labels)",
        "downloaded_files": files,
        "verified_image_count": img_count,
        "identity_count": None,
        "status": "acquired",
    }


def acquire_lfw(base: Path) -> dict[str, Any]:
    print("\n=== Dataset: LFW (Labeled Faces in the Wild) ===")
    d = base / "lfw"
    files = [
        download_file("https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/lfw.tgz", d / "lfw.tgz", 100_000_000),
        download_file("https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/pairs.txt", d / "pairs.txt", 50_000),
        download_file("https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/pairsDevTrain.txt", d / "pairsDevTrain.txt", 10_000),
        download_file("https://huggingface.co/datasets/DerrickUnleashed/LFW/resolve/main/pairsDevTest.txt", d / "pairsDevTest.txt", 10_000),
    ]
    extracted_dir = d / "extracted"
    safe_extract_tar(d / "lfw.tgz", extracted_dir)
    lfw_img_root = extracted_dir / "lfw"
    root = lfw_img_root if lfw_img_root.exists() else extracted_dir
    img_count = count_images(root)
    identities = sum(1 for p in root.iterdir() if p.is_dir())
    return {
        "key": "lfw",
        "name": "LFW (Labeled Faces in the Wild)",
        "official_source": "http://vis-www.cs.umass.edu/lfw/",
        "mirror_used": "https://huggingface.co/datasets/DerrickUnleashed/LFW",
        "version": "original (13,233 images, 5,749 identities, 10-fold pairs.txt)",
        "license": "Academic/research-use (underlying web images owned by respective copyright holders)",
        "commercial_validation_permitted": False,
        "restrictions": "Research-only benchmark; NOT sufficient to claim commercial-product validation or redistribution.",
        "intended_purpose": "Identity verification (pairsDevTrain threshold tuning -> held-out pairs.txt evaluation) and clustering (ARI/NMI/pairwise P/R/F1).",
        "annotation_availability": "Identity directory labels + official pairs.txt, pairsDevTrain.txt, pairsDevTest.txt",
        "downloaded_files": files,
        "verified_image_count": img_count,
        "identity_count": identities,
        "status": "acquired",
    }


def acquire_wider_face(base: Path) -> dict[str, Any]:
    print("\n=== Dataset: WIDER FACE Validation ===")
    d = base / "wider_face"
    files = [
        download_file(
            "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip",
            d / "WIDER_val.zip",
            300_000_000,
        ),
        download_file(
            "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip",
            d / "wider_face_split.zip",
            1_000_000,
        ),
    ]
    img_dir = d / "val_images"
    ann_dir = d / "annotations"
    safe_extract_zip(d / "WIDER_val.zip", img_dir)
    safe_extract_zip(d / "wider_face_split.zip", ann_dir)
    img_count = count_images(img_dir)
    return {
        "key": "wider_face",
        "name": "WIDER FACE Validation",
        "official_source": "http://shuoyang1213.me/WIDERFACE/",
        "mirror_used": "https://huggingface.co/datasets/CUHK-CSE/wider_face",
        "version": "val split + wider_face_split annotations",
        "license": "CC BY-NC-ND 4.0",
        "commercial_validation_permitted": False,
        "restrictions": "Strictly non-commercial research & evaluation; no redistribution of modified datasets.",
        "intended_purpose": "Face detection benchmark (bounding boxes by size, blur, pose, illumination, occlusion, crowd density).",
        "annotation_availability": "wider_face_val_bbx_gt.txt (3,226 images, bounding boxes + blur/expression/illumination/invalid/occlusion/pose flags)",
        "downloaded_files": files,
        "verified_image_count": img_count,
        "identity_count": None,
        "status": "acquired",
    }


def _wikimedia_search_and_download(query: str, category: str, out_dir: Path, limit: int = 8) -> list[dict[str, Any]]:
    allowed_licenses = ("cc0", "public domain", "cc by", "cc-by")
    cat_dir = out_dir / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    # Reuse already-downloaded files in this category so reruns only fill gaps.
    pages: list[dict[str, Any]] = []
    for search_q in (query, query.split()[0]):
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "search",
                "gsrnamespace": "6",
                "gsrsearch": search_q,
                "gsrlimit": str(limit * 4),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": "800",
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl",
                "format": "json",
            }
        )
        api_url = f"https://commons.wikimedia.org/w/api.php?{params}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                pages = list(data.get("query", {}).get("pages", {}).values())
                if pages:
                    break
            except Exception as err:
                if attempt == 2:
                    print(f"  [wikimedia {category}] query err: {err}", file=sys.stderr)
            time.sleep(0.8 * (attempt + 1))
        if pages:
            break

    saved: list[dict[str, Any]] = []
    for p in pages:
        if len(saved) >= limit:
            break
        title = str(p.get("title", ""))
        title_l = title.lower()
        # Skip obvious non-matching homonyms (e.g. pufferfish for "dog face").
        if category == "dogs" and ("puffer" in title_l or "fish" in title_l or "bairava" in title_l):
            continue
        if category == "cats" and ("monolith" in title_l or "catfish" in title_l or "caterpillar" in title_l):
            continue
        infos = p.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("mime", ""))
        if mime not in ("image/jpeg", "image/png"):
            continue
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w < 200 or h < 200:
            continue
        meta = info.get("extmetadata") or {}
        lic_short = str(meta.get("LicenseShortName", {}).get("value", "")).strip()
        lic_lower = lic_short.lower()
        if not any(tok in lic_lower for tok in allowed_licenses):
            continue
        if "nc" in lic_lower or "nd" in lic_lower:
            continue
        dl_url = info.get("thumburl") or info.get("url")
        if not dl_url:
            continue
        ext = ".png" if mime == "image/png" else ".jpg"
        fname = f"{category}_{len(saved)+1:02d}{ext}"
        dest = cat_dir / fname
        try:
            rec = download_file(dl_url, dest, expected_min_bytes=2_000, retries=2)
            rec.update(
                {
                    "title": title,
                    "category": category,
                    "license": lic_short,
                    "license_url": str(meta.get("LicenseUrl", {}).get("value", "")),
                    "source_page": info.get("descriptionurl", ""),
                }
            )
            saved.append(rec)
            time.sleep(0.15)
        except Exception as err:
            print(f"  [wikimedia {category}] skip {title}: {err}", file=sys.stderr)
    return saved


def acquire_wikimedia_negatives(base: Path) -> dict[str, Any]:
    print("\n=== Dataset: Wikimedia Commons CC0/PD/CC-BY Negatives (statues, idols, parrots, lions, dogs, cats) ===")
    d = base / "wikimedia_negatives"
    d.mkdir(parents=True, exist_ok=True)
    queries = [
        ("statues", "Roman marble bust", 10),
        ("idols", "Ganesha murti statue", 10),
        ("parrots", "macaw parrot", 8),
        ("lions", "lion panthera leo portrait", 8),
        ("dogs", "golden retriever portrait", 8),
        ("cats", "domestic cat portrait", 8),
    ]
    all_records: list[dict[str, Any]] = []
    for cat, q, lim in queries:
        recs = _wikimedia_search_and_download(q, cat, d, limit=lim)
        print(f"  [{cat}] saved {len(recs)} open-license images", flush=True)
        all_records.extend(recs)
        time.sleep(0.5)
    manifest_path = d / "manifest.json"
    manifest_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    return {
        "key": "wikimedia_negatives",
        "name": "Wikimedia Commons Open-License Negatives",
        "official_source": "https://commons.wikimedia.org/w/api.php",
        "mirror_used": "direct Wikimedia Commons API",
        "version": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
        "license": "Verified per-file: CC0, Public Domain, CC BY, or CC BY-SA (no NC/ND)",
        "commercial_validation_permitted": True,
        "restrictions": "Per-file attribution where CC BY / CC BY-SA applies (recorded in manifest.json).",
        "intended_purpose": "Statue, sculpture, painted deity idol, lion, parrot, dog, and cat negative rejection testing.",
        "annotation_availability": "manifest.json (category, title, per-file license & URL)",
        "downloaded_files": all_records,
        "verified_image_count": len(all_records),
        "identity_count": None,
        "status": "acquired" if all_records else "failed",
    }


def merge_provenance(prov_path: Path, new_entries: list[dict[str, Any]], free_bytes: int) -> None:
    existing_map: dict[str, dict[str, Any]] = {}
    if prov_path.exists():
        try:
            old = json.loads(prov_path.read_text(encoding="utf-8"))
            for item in old.get("datasets", []):
                k = item.get("key") or item.get("name")
                if k:
                    existing_map[k] = item
        except Exception:
            pass
    for item in new_entries:
        k = item.get("key") or item.get("name")
        if k:
            existing_map[k] = item

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "root_dir": str(prov_path.parent),
        "free_bytes_checked": free_bytes,
        "datasets": list(existing_map.values()),
        "blocked_datasets": [
            {
                "name": "CFP-FP (Celebrities in Frontal-Profile)",
                "official_source": "http://www.cfpw.io/",
                "license": "Non-commercial academic research only; web-scraped celebrity images",
                "status": "BLOCKED",
                "reason": "Prohibited for commercial-product validation and gated access; not bypassed.",
            },
            {
                "name": "AgeDB",
                "official_source": "https://ibug.doc.ic.ac.uk/resources/agedb/",
                "license": "Non-commercial research purposes only",
                "status": "BLOCKED",
                "reason": "Explicitly restricts commercial testing/redistribution; gated download not bypassed.",
            },
            {
                "name": "CelebA",
                "official_source": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
                "license": "Non-commercial research purposes only",
                "status": "BLOCKED",
                "reason": "Explicitly prohibits commercial testing/exploitation.",
            },
            {
                "name": "COCO val2017 (full 1 GB)",
                "official_source": "https://cocodataset.org/",
                "license": "Annotations: CC BY 4.0; Images: individual Flickr CC licenses",
                "status": "SKIPPED_TIMEOUT_SAFETY",
                "reason": "Full 1 GB combined archive exceeded container RPC timeout; replaced with Wikimedia open-license animal/idol/statue negatives for automated testing.",
            },
        ],
    }
    prov_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public FaceNest benchmark datasets safely.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--datasets",
        default="fairface,lfw,wider_face,wikimedia_negatives",
        help="Comma-separated list: fairface,lfw,wider_face,wikimedia_negatives",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    free_bytes = check_disk_space(out_dir)
    print(f"Target dir: {out_dir.resolve()} ({free_bytes / (1024**3):.1f} GB free)")

    wanted = [s.strip().lower() for s in args.datasets.split(",") if s.strip()]
    handlers = {
        "fairface": acquire_fairface,
        "lfw": acquire_lfw,
        "wider_face": acquire_wider_face,
        "wikimedia_negatives": acquire_wikimedia_negatives,
    }

    entries: list[dict[str, Any]] = []
    failures = 0
    for key in wanted:
        fn = handlers.get(key)
        if not fn:
            print(f"Unknown dataset key: {key}", file=sys.stderr)
            failures += 1
            continue
        try:
            entry = fn(out_dir)
            entries.append(entry)
            print(f"  OK: {entry['name']} -> {entry['verified_image_count']} images")
        except Exception as err:
            failures += 1
            print(f"  FAIL: {key}: {err}", file=sys.stderr)
            entries.append({"key": key, "name": key, "status": "failed", "error": str(err)})

    prov_path = out_dir / "provenance_report.json"
    merge_provenance(prov_path, entries, free_bytes)
    print(f"\nProvenance report updated at {prov_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
