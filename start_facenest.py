#!/usr/bin/env python3
"""One-command startup for FaceNest offline PC app.

1. Checks Python, Node/npm, FFmpeg/ffprobe, and Python backend packages.
2. Installs missing Python/Node dependencies when possible (or clearly lists what is missing).
3. ALWAYS rebuilds the React UI (`npm run build`) before starting so you never run stale code.
4. Starts the FastAPI backend on http://127.0.0.1:8765 serving the built UI and opens your browser.

Usage:
  python3 start_facenest.py
  python3 start_facenest.py --skip-install
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_command(name: str) -> str | None:
    return shutil.which(name)


def check_python_module(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Check, build, and launch FaceNest offline PC app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print("=== FaceNest Startup Check ===")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    node_bin = check_command("node")
    npm_bin = check_command("npm")
    ffmpeg_bin = check_command("ffmpeg")
    ffprobe_bin = check_command("ffprobe")

    missing_system = []
    if not node_bin or not npm_bin:
        missing_system.append("Node.js + npm (https://nodejs.org)")
    if not ffmpeg_bin or not ffprobe_bin:
        missing_system.append("FFmpeg + ffprobe (https://ffmpeg.org)")

    print(f"Node.js: {node_bin or 'MISSING'}")
    print(f"npm:     {npm_bin or 'MISSING'}")
    print(f"FFmpeg:  {ffmpeg_bin or 'MISSING'}")
    print(f"ffprobe: {ffprobe_bin or 'MISSING'}")

    req_modules = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "pydantic": "pydantic",
        "insightface": "insightface",
        "onnxruntime": "onnxruntime",
        "cv2": "opencv-python",
        "numpy": "numpy",
        "PIL": "pillow",
    }
    missing_py = [pkg for mod, pkg in req_modules.items() if not check_python_module(mod)]

    if missing_py and not args.skip_install:
        print(f"\nInstalling missing Python packages: {', '.join(missing_py)}")
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "backend" / "requirements.txt")],
            cwd=str(ROOT),
            check=False,
        )
        if res.returncode != 0:
            print("Note: pip install finished with errors; missing packages will be shown in the UI.")
        missing_py = [pkg for mod, pkg in req_modules.items() if not check_python_module(mod)]

    if npm_bin and not (ROOT / "node_modules").exists() and not args.skip_install:
        print("\nInstalling Node packages (npm install)...")
        subprocess.run([npm_bin, "install"], cwd=str(ROOT), check=False)

    # Always rebuild the UI so the served app matches the latest source
    if npm_bin:
        print("\nRebuilding React UI (npm run build)...")
        build_res = subprocess.run([npm_bin, "run", "build"], cwd=str(ROOT), check=False)
        if build_res.returncode != 0:
            print("ERROR: UI build failed.")
            return 1
    else:
        print("ERROR: Node.js/npm is required to rebuild the UI.")
        return 1

    if missing_system:
        print("\nMissing system tools:", ", ".join(missing_system))
    if missing_py:
        print("Missing Python packages:", ", ".join(missing_py))
        if "fastapi" in missing_py or "uvicorn" in missing_py:
            print("\nCannot start backend without fastapi & uvicorn.")
            print("Install them with: pip install -r backend/requirements.txt")
            return 1

    url = f"http://127.0.0.1:{args.port}"
    print(f"\nStarting FaceNest at {url} (Press Ctrl+C to stop)...")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ],
        cwd=str(ROOT),
    )

    if not args.no_browser:
        def open_later():
            time.sleep(1.5)
            webbrowser.open(url)

        threading.Thread(target=open_later, daemon=True).start()

    try:
        while proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping FaceNest...")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except Exception:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
