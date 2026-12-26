# FaceNest

FaceNest sorts photos, PDF pages, and video frames by person **directly inside your PC or phone browser** with no Python server required. Originals are never moved or deleted.

## Features

- **On-device Face Sorting (Browser AI)**
  - Bundled locally in `public/models/` (`det_500m.onnx` SCRFD detector + `w600k_mbf.onnx` MobileFaceNet ArcFace recognizer) and `public/ort/` (`onnxruntime-web` WASM + WebGPU).
  - Runs inside a dedicated Web Worker using **WebGPU** when supported by the browser, with automatic **WASM** fallback.
  - Per-file SHA-256 face embedding cache stored in **IndexedDB** so rescans are instant.
  - Live progress bar, active provider (`WebGPU`/`WASM`), `img/s` speed, cache hits, **ETA**, pause, resume, and cancel.
  - Adjustable cosine **match threshold slider** (regroups instantly without rescanning).
  - **Tap to rename**, **tap to merge**, **split** individual photos to a new person, **undo**, **ZIP per person**, and **Download all sorted (.zip)** (`PersonName/`, `Review/`, `No Face/`).
- **Rich Uploads & PDF Support**
  - Drag and drop photos, folders (`webkitdirectory` on PC browsers, multi-photo selection everywhere), PDFs, and videos.
  - Shows exact **counts and byte sizes** for Images, Videos, PDFs, and Unsupported files (with expandable list).
  - Renders every page of uploaded PDFs locally using bundled `pdfjs-dist` (`public/pdfjs/pdf.worker.min.mjs`) and sorts faces inside PDF pages right alongside photos.
- **Video Frame Extractor (Long-Video Safe)**
  - Choose **Every frame (0s → end)** or **N frames per second**, with the **expected frame count** calculated and displayed before starting.
  - Streams frames **one by one** directly into IndexedDB as extracted so memory stays flat even on 10-minute videos.
  - Configurable frame size limit (`480px`, `640px`, `960px`, or original).
  - Paged gallery (only current page Object URLs kept in RAM) + **full-screen viewer** (arrow keys, Escape, download frame).
  - Separate **Sort extracted frames by person** action that saves results to History with video FPS for timeline analysis.
- **Studio (Slideshow Maker)**
  - Live **Preview Player** (play/pause, timeline scrubber, optional audio preview) right above export.
  - Drag-and-drop photo import, drag-to-reorder shots (plus up/down arrow buttons), crossfade slider, resolution picker, and optional music track.
  - Exports and downloads **WebM** right in the browser (plus optional H.264 MP4 when the local accelerator is running).
- **Persistent Browser History (IndexedDB)**
  - Saves full runs (clusters, embeddings, thumbnails, photo blobs, undo stack) locally across browser reloads and restarts.
  - Reopen any run completely into Sort, Studio, and Extras.
  - Shows **storage used / quota**, cached counts, and **Clear all browser data** (inline confirmation).
- **Extras (All Working in Browser)**
  - **Find person by selfie** (runs local face models on your selfie and matches against active/reopened runs).
  - **Exact duplicate finder (SHA-256)** with JSON report download.
  - **Blur finder** using Laplacian variance scores with reversible **Exclude / Restore** in active run.
  - **Best shots ranking** & **Contact Sheet PDF** generator (works on picked photos or active/reopened runs).
  - **Who appears together** shared pair albums.
  - **Video person timeline** (timestamp ranges per person on sorted video runs).
  - **Merge, rename, undo & one-person highlight WebM reel** download.

## Setup & Offline Use

```bash
npm install
npm run dev
```

Open `http://localhost:3000` on PC or your local network IP on a phone. All ONNX models (`det_500m.onnx`, `w600k_mbf.onnx`), runtime WASM files, and the PDF.js worker are bundled inside `public/` and cached by the browser Cache API after first load for offline use.

### Optional Local Speed Boost (PC)

FaceNest works completely without Python. If you want optional native GPU/CPU acceleration and H.264 MP4 encoding via FFmpeg:

```bash
python3 start_facenest.py
```

When detected automatically, a subtle toggle appears on Sort and an MP4 export button appears in Studio.

## Android APK (`flutter_app/`)

The offline Flutter Android app in `flutter_app/` remains separate and builds via `.github/workflows/build-apk.yml` (no `INTERNET` permission added).

## Known Limits

- **HEIC/HEIF photos**: Supported where the browser natively decodes HEIC (e.g., iOS/macOS Safari). Some desktop Chrome/Linux builds cannot decode HEIC natively without conversion or the optional PC accelerator.
- **Large ZIP downloads & WebM speed**: Browser ZIP creation (PKZIP STORE) and WebM `MediaRecorder` run in real time inside browser memory/CPU limits. Very large archives (>400 video frames) are capped per ZIP batch to avoid crashing phone tabs.
- **Browser video "Every frame" mode**: Uses `requestVideoFrameCallback` in Chromium/Safari; speed depends on playback decode rate, so extracting every frame of a long high-FPS video takes roughly playback duration (FFmpeg on PC is much faster).
- **IndexedDB storage quota**: Browsers cap stored photo/frame blobs based on free disk space (shown in History & Sort). Use **Clear all data** to reclaim space anytime.
- **What requires Python/FFmpeg for peak results**: Native H.264 MP4 encoding, lossless frame-exact decoding of non-web codecs (e.g., MKV/AVI), and ultra-fast multi-core native SCRFD/ArcFace batching on thousands of high-res RAW/HEIC files.

## Changelog

- **v3.0 — Browser-First Offline Edition**
  - Bundled `det_500m.onnx`, `w600k_mbf.onnx`, `onnxruntime-web` WASM/WebGPU files, and `pdfjs-dist` worker locally under `public/`.
  - Added dedicated `faceWorker.ts` with WebGPU → WASM fallback, EXIF orientation decoding, SHA-256 IndexedDB cache, speed, ETA, pause/resume/cancel.
  - Added drag-and-drop, file category breakdown (images/videos/PDFs/unsupported), and real PDF page rendering & face sorting.
  - Upgraded Video tab with Every-frame / N-fps modes, expected count preview, IndexedDB frame streaming for long videos, full-screen viewer, and separate face sorting.
  - Added Studio live preview player, drag-to-reorder shots, crossfade WebM export, and active run loader.
  - Replaced SQLite-only History with full IndexedDB persistence, reopen after restart, storage estimate, and clear all data.
  - Made every Extras tool work in the browser on active & reopened runs, with clear disabled explanations.
  - Added tap-to-rename/merge/split, ZIP per person, and removed all "needs Python / FastAPI not running / start_facenest.py" UI copy.
  - Fixed React StrictMode Object URL revocation so thumbnails render cleanly after reopening saved runs from History, and kept the updated name visible in the rename input after renaming.
  - Updated README with features, setup, offline use, limits, and changelog.
- **v2.x — Browser Pickers & Clean Install**
  - Fixed `npm install` peer dependency conflict (`esbuild: ^0.27.0`).
  - Added browser file pickers across all tabs and fixed live `FileList` clearing bug in Extras PDF export.
