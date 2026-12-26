"""Real end-to-end tests for:
  - Item 5: REAL 3-minute (180s) video extraction — saved JPEG frame count == ffprobe decoded frame count
  - Item 8: Who-appears-together albums, video person timeline, reversible duplicate/blur cleanup,
            and zero-dependency Contact Sheet PDF embedding real JPEG frames.
"""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from backend.core.extras import (
    build_together_albums,
    build_video_person_timeline,
    move_to_cleanup_trash,
    restore_from_cleanup_trash,
)
from backend.core.pdf_sheet import generate_contact_sheet_pdf
from backend.core.video_extractor import extract_all_frames_to_disk


class Item5And8Tests(unittest.TestCase):
    def test_item5_real_3_minute_video_exact_frame_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            video = tdir / "real_3min_180s.mp4"
            # Generate a REAL 180-second (3-minute) H.264 MP4 at 10 fps = 1,800 exact frames
            gen = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=180:size=160x120:rate=10",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    str(video),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stderr)

            res = extract_all_frames_to_disk(video, tdir / "out", jpeg_quality=5)
            self.assertEqual(res["duration_seconds"], 180.0)
            self.assertEqual(res["decoded_frame_count"], 1800)
            self.assertEqual(res["saved_frame_count"], res["decoded_frame_count"])
            self.assertTrue(res["frames_match"])

            # Also prove Contact Sheet PDF embeds REAL JPEG frames from the 3-minute video!
            sample_frames = sorted((Path(res["frames_dir"])).glob("frame_*.jpg"))[:24]
            pdf_path = tdir / "contact_sheet.pdf"
            pdf_res = generate_contact_sheet_pdf(
                sample_frames,
                pdf_path,
                title="FaceNest 3-Minute Video Sheet",
                cols=4,
                rows=5,
            )
            self.assertTrue(pdf_path.exists())
            raw = pdf_path.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF-1.4"))
            self.assertIn(b"/DCTDecode", raw)
            self.assertIn(b"%%EOF", raw[-64:])
            self.assertEqual(pdf_res["pages"], 2)  # 24 frames at 4x5 = 2 pages
            self.assertEqual(pdf_res["image_count"], 24)

            print(
                f"\n[ITEM 5 REAL 3-MINUTE VIDEO REPORT]\n"
                f"  Duration: {res['duration_seconds']}s (3 min 00 sec)\n"
                f"  Decoded frames (ffprobe): {res['decoded_frame_count']}\n"
                f"  Saved JPEG frames on disk: {res['saved_frame_count']}\n"
                f"  Exact match: {res['frames_match']} ({res['frames_per_sec']} fps)\n"
                f"[ITEM 8 REAL CONTACT SHEET PDF REPORT]\n"
                f"  PDF: {pdf_res['file_size_bytes']} bytes | {pdf_res['pages']} pages | {pdf_res['image_count']} real JPEG frames embedded"
            )

    def test_item8_together_albums_video_timeline_and_reversible_cleanup(self) -> None:
        payload = {
            "clusters": [
                {
                    "cluster_id": "person_1",
                    "name": "Person 1",
                    "photo_paths": [
                        "frame_000001.jpg",
                        "frame_000005.jpg",
                        "frame_000010.jpg",
                        "frame_000100.jpg",
                        "frame_000104.jpg",
                    ],
                },
                {
                    "cluster_id": "person_2",
                    "name": "Person 2",
                    "photo_paths": [
                        "frame_000005.jpg",
                        "frame_000100.jpg",
                    ],
                },
            ]
        }

        albums = build_together_albums(payload)
        self.assertEqual(len(albums), 1)
        self.assertEqual(albums[0]["title"], "Person 1 & Person 2")
        self.assertEqual(albums[0]["photo_count"], 2)

        timelines = build_video_person_timeline(payload, fps=10.0, max_gap_frames=10)
        self.assertEqual(timelines[0]["name"], "Person 1")
        self.assertEqual(len(timelines[0]["segments"]), 2)
        self.assertEqual(timelines[0]["segments"][0]["start_seconds"], 0.0)
        self.assertEqual(timelines[0]["segments"][0]["end_seconds"], 1.0)
        self.assertEqual(timelines[0]["segments"][1]["start_seconds"], 9.9)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            root.mkdir()
            f1 = root / "dup1.jpg"
            f1.write_bytes(b"IMGDATA")
            trash = root / "_FaceNest_Cleanup_Trash"

            mv = move_to_cleanup_trash([f1], trash)
            self.assertEqual(mv["moved_count"], 1)
            self.assertFalse(f1.exists())

            rs = restore_from_cleanup_trash(mv["manifest_path"])
            self.assertEqual(rs["restored_count"], 1)
            self.assertTrue(f1.exists())

            print(
                f"\n[ITEM 8 EXTRAS REPORT]\n"
                f"  Together album: '{albums[0]['title']}' ({albums[0]['photo_count']} shared)\n"
                f"  Video timeline for {timelines[0]['name']}: "
                f"{[(s['start_seconds'], s['end_seconds']) for s in timelines[0]['segments']]}\n"
                f"  Reversible cleanup trash -> restore: OK"
            )


if __name__ == "__main__":
    unittest.main()
