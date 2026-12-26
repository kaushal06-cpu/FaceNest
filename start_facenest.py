#!/usr/bin/env python3
"""One-command launcher for FaceNest offline PC app.

Starts the FastAPI backend on http://127.0.0.1:8765 (serving the built React UI
from ./dist when present), opens your browser automatically, and shuts down
cleanly on Ctrl+C.

Usage:
  python3 start_facenest.py
  python3 start_facenest.py --dev   # runs Vite dev server + FastAPI together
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


def ensure_dist_built() -> bool:
    dist_index = ROOT / "dist" / "index.html"
    if dist_index.exists():
        return True
    npm = shutil.which("npm")
    if not npm:
        print("Note: npm not found; build the React UI first or pass --dev.")
        return False
    print("Building FaceNest React UI once for offline serving...")
    res = subprocess.run([npm, "run", "build"], cwd=str(ROOT), check=False)
    return res.returncode == 0 and dist_index.exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Start FaceNest offline PC app")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dev", action="store_true", help="Run Vite dev server alongside FastAPI")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    try:
        import uvicorn  # noqa: F401
        import fastapi  # noqa: F401
    except ImportError:
        print(
            "Missing backend packages. Install them once with:\n"
            "  pip install -r backend/requirements.txt"
        )
        return 1

    procs: list[subprocess.Popen] = []
    try:
        if args.dev:
            npm = shutil.which("npm")
            if not npm:
                print("npm not found on PATH.")
                return 1
            procs.append(subprocess.Popen([npm, "run", "dev"], cwd=str(ROOT)))
            open_url = "http://localhost:3000"
        else:
            ensure_dist_built()
            open_url = f"http://127.0.0.1:{args.port}"

        backend_cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ]
        procs.append(subprocess.Popen(backend_cmd, cwd=str(ROOT)))

        if not args.no_browser:
            def open_later():
                time.sleep(1.5)
                webbrowser.open(open_url)

            threading.Thread(target=open_later, daemon=True).start()

        print(f"FaceNest is running at {open_url} (API: http://127.0.0.1:{args.port}/api/health)")
        print("Press Ctrl+C to stop.")
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping FaceNest...")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=4)
            except Exception:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
