"""Stage 3 & 4 REAL FFmpeg verification tests."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from backend.core.db import FaceNestDB
from backend.core.video_extractor import extract_all_frames_to_disk, get_paged_frames, probe_video
from backend.core.video_maker import build_slideshow_mp4


class Stage3And4FFmpegTests(unittest.TestCase):
    def test_stage3_extract_every_frame_matches_decoded_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            video = tdir / "sample_75f.mp4"
            # Generate a real 3-second, 25fps H.264 MP4 (exactly 75 decoded frames)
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
                    "testsrc=duration=3:size=320x240:rate=25",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    str(video),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stderr)

            # Verify disk-space guard rejects an impossibly huge requirement
            with self.assertRaises(RuntimeError) as ctx:
                extract_all_frames_to_disk(
                    video,
                    tdir / "blocked_out",
                    min_free_override_bytes=10**18,
                )
            self.assertIn("disk space", str(ctx.exception).lower())

            # Extract EVERY frame to disk with SQLite history recording
            db = FaceNestDB(tdir / "fn.db")
            res = extract_all_frames_to_disk(video, tdir / "out", db=db)

            # Core Stage 3 proof: saved frames MUST equal ffprobe decoded frame count
            self.assertEqual(res["decoded_frame_count"], 75)
            self.assertEqual(res["saved_frame_count"], res["decoded_frame_count"])
            self.assertTrue(res["frames_match"])

            # Verify paged thumbnail helper returns exact slices without loading all at once
            page1 = get_paged_frames(res["frames_dir"], page=1, page_size=24)
            page4 = get_paged_frames(res["frames_dir"], page=4, page_size=24)
            self.assertEqual(page1["total_frames"], 75)
            self.assertEqual(len(page1["frames"]), 24)
            self.assertEqual(len(page4["frames"]), 3)
            self.assertEqual(page4["total_pages"], 4)

            print(
                f"\n[STAGE 3 REAL FFMPEG REPORT]\n"
                f"  Decoded frames (ffprobe): {res['decoded_frame_count']}\n"
                f"  Saved JPEG frames on disk: {res['saved_frame_count']}\n"
                f"  Exact match: {res['frames_match']} ({res['frames_per_sec']} fps)\n"
                f"  Disk guard check: passed (free {res['disk_check']['free_mb']} MB, blocked impossible 1EB request)\n"
                f"  Paged thumbnails: 4 pages (page 1 = {len(page1['frames'])}, page 4 = {len(page4['frames'])})"
            )

    def test_stage4_make_slideshow_mp4_with_fade_and_music(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            images = []
            for idx, color in enumerate(["0xC8462B", "0x17150F", "0xF6F3EE"], 1):
                img = tdir / f"slide_{idx}.png"
                p = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c={color}:s=640x480:d=0.1",
                        "-frames:v",
                        "1",
                        str(img),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p.returncode, 0, msg=p.stderr)
                images.append(img)

            # Generate real 4-second sine-wave audio track
            music = tdir / "tone.wav"
            mp = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=4",
                    str(music),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(mp.returncode, 0, msg=mp.stderr)

            out_mp4 = tdir / "slideshow.mp4"
            db = FaceNestDB(tdir / "fn.db")
            res = build_slideshow_mp4(
                images,
                out_mp4,
                seconds_per_image=1.5,
                resolution="720p",
                fade_seconds=0.4,
                music_path=music,
                fps=24,
                db=db,
                title="Test Editorial Reel",
            )
            self.assertTrue(out_mp4.exists())
            self.assertGreater(res["file_size_bytes"], 5000)

            # Inspect output with ffprobe
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,codec_name,width,height",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(out_mp4),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(probe.returncode, 0, msg=probe.stderr)
            info = json.loads(probe.stdout)
            codecs = {s["codec_type"]: s["codec_name"] for s in info["streams"]}
            vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
            dur = float(info["format"]["duration"])

            self.assertEqual(codecs.get("video"), "h264")
            self.assertEqual(codecs.get("audio"), "aac")
            self.assertEqual(vstream["width"], 1280)
            self.assertEqual(vstream["height"], 720)
            # 3 * 1.5 - 2 * 0.4 = 3.7s
            self.assertAlmostEqual(dur, 3.7, delta=0.25)

            print(
                f"\n[STAGE 4 REAL FFMPEG REPORT]\n"
                f"  Output MP4: {res['file_size_bytes']} bytes | {res['resolution']} | {dur:.2f}s\n"
                f"  Streams verified: video={codecs.get('video')}, audio={codecs.get('audio')}\n"
                f"  Expected duration with fade: {res['duration_seconds']}s (actual {dur:.2f}s)"
            )


if __name__ == "__main__":
    unittest.main()
