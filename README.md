# FaceNest

FaceNest sorts photos, PDF pages, and video frames by person **directly inside your PC or phone browser** with no Python server required. Originals are never moved or deleted.

## Features

- **On-device Face Sorting (Browser AI)**
  - Bundled locally in `public/models/` (`det_500m.onnx` SCRFD detector + `w600k_mbf.onnx` MobileFaceNet ArcFace recognizer) and `public/ort/` (`onnxruntime-web` WASM + WebGPU).
  - Runs inside a dedicated Web Worker using **WebGPU** when supported by the browser, with automatic **WASM** fallback.
  - Per-file SHA-256 face embedding cache stored in **IndexedDB** so rescans are instant.
  - Live progress bar, active provider (`WebGPU`/`WASM`), `img/s` speed, cache hits, **ETA**, pause, resume, and cancel.
  - Adjustable cosine **match threshold slider** (regroups instantly without rescanning).
  - **Automatic split-group merge suggestions**, **tap to rename**, **tap to merge**, **split** individual photos to a new person, **undo**, **ZIP per person**, and **Download all sorted (.zip)** (`PersonName/`, `Group photos/`, `Unclear/`, `No Face/`).
  - **Clear group-photo download choice** right before ZIP export: keep multi-person photos in `"Group photos"` only, or also copy them into each person's folder.
  - **Crowd / group mode**: adaptive overlapping multi-scale tiled detection (2×2 up to 4×4 + full-frame) with NMS deduplication supporting up to 2,000 faces per photo.
  - **Unclear gating & Review screen**: blurry or low-confidence faces that sit close to multiple people are routed to **`Unclear/`** instead of guessing. A dedicated **Review Unclear** panel shows both Unclear faces and uncertain assigned matches for one-tap assign, move, or split.
  - **Remembered people across sorts**: custom names (ignoring generic `"Person N"`) and their blended embeddings are stored in `localStorage` and matched one-to-one on future sorts, with per-person **Forget** and **Forget all** controls.
  - **Optional high-accuracy model (`w600k_r50`) with automatic fallback**: if the split `w600k_r50` part files are missing or fail to load, FaceNest automatically falls back to `w600k_mbf.onnx` and displays the real fallback reason (cache keys track the model actually used).
- **Rich Uploads & PDF Support**
  - Drag and drop photos, folders (`webkitdirectory` on PC browsers, multi-photo selection everywhere), PDFs, and videos.
  - Shows exact **counts and byte sizes** for Images, Videos, PDFs, and Unsupported files (with expandable list).
  - Renders every page of uploaded PDFs locally using bundled `pdfjs-dist` (`public/pdfjs/pdf.worker.min.mjs`) and sorts faces inside PDF pages right alongside photos.
- **Video Frame Extractor (WebCodecs + `ffmpeg.wasm` + Long-Video Safe)**
  - Uses **WebCodecs + `mp4box`** first for frame-accurate MP4/MOV/M4V extraction (seeking directly near the saved timestamp on resume), with `<video>` fallback and automatic self-hosted single-thread **`ffmpeg.wasm`** (`public/ffmpeg/`, copied via `prebuild`) when needed.
  - Surfaces the **real decoder/stderr error cause** (including the first WebCodecs/browser error if backup decoding also fails).
  - Defaults to **1 frame per second**. Before **Every frame (0s → end)**, shows estimated frames, storage, time, and ZIP parts.
  - Streams frames **one by one** directly into IndexedDB so memory stays flat on 1, 5, 10, 30, 60, and 90 minute videos.
  - **Pause, resume, cancel**, and **reload resume**: extracted frames and draft progress persist in IndexedDB across reloads. Videos up to 150 MB save the source blob for one-tap resume; larger files prompt you to re-pick the same file to continue from the saved timestamp.
  - Configurable frame size limit (`480px`, `640px`, `960px`, or original).
  - Paged gallery (only current page Object URLs kept in RAM), **batched ZIP export** (400 frames per part for very long runs), **full-screen viewer** (arrow keys, Escape, download frame), and **History save & reopen**.
  - Separate **Sort extracted frames by person** action that saves results to History with video FPS for timeline analysis.
- **Studio (Slideshow Maker + Audio Tools)**
  - Live **Preview Player** (play/pause, timeline scrubber, live audio preview) right above export.
  - Drag-and-drop photo import, drag-to-reorder shots (plus up/down arrow buttons), crossfade slider, resolution picker (`720p`, `1080p`, `vertical`), and **Pause / Resume / Cancel** progress panel.
  - **Three audio sources**:
    - 3 built-in royalty-free CC0 1.0 synthesized MP3 loops in `public/audio/` (*Warm Paper Morning*, *Quiet Courtyard*, *Sunlit Reel*).
    - **My audio file** (MP3, WAV, M4A, AAC, FLAC, OGG).
    - **Extract audio from my video** (decodes supported MP4/AAC or WebM/Opus video soundtracks directly into WAV via Web Audio API).
  - **Trim start / trim end**, **volume slider (0–100%)**, and **trimmed loop preview** applied to both preview playback and exported WebM.
  - Exports and downloads **WebM** right in the browser, **saves exports to History** for instant reopen/replay/download (plus optional H.264 MP4 when the local accelerator is running).
- **Persistent Browser History (IndexedDB v2)**
  - Saves sorted face runs (clusters, embeddings, thumbnails, photo blobs, undo stack), **video frame extraction sessions**, and **Studio WebM exports** across browser reloads and restarts.
  - Reopen any item straight back into Sort, Video, Studio, or Extras with one tap, rename, download ZIP/video (preserving `Group photos/` and `Unclear/` folders, with an optional checkbox to also copy group photos into each person folder), or delete.
  - Shows **storage used / quota**, item counts, and **Clear all browser data** (also clears remembered people and merge/split constraints).
- **Extras (All Working in Browser, with Clear Disabled Hints)**
  - **Find person by selfie** (runs local face models on your selfie and matches against active/reopened runs).
  - **Exact duplicate finder (SHA-256)** with JSON report download.
  - **Blur finder** using Laplacian variance scores with reversible **Exclude / Restore** in active run.
  - **Best shots ranking** & **Contact Sheet PDF** generator (works on picked photos or active/reopened runs).
  - **Who appears together** shared pair albums.
  - **Video person timeline** (timestamp ranges per person on sorted video runs).
  - **Merge (remembers merge constraint), rename (remembers person across sorts), undo & one-person highlight WebM reel** download.
  - Disabled buttons explain directly why they are unavailable (e.g., no photos/run loaded, fewer than 2 people, or missing video/image blobs).
- **PWA & Offline Support**
  - Installable Progressive Web App via `vite-plugin-pwa` with generated icons (`pwa-192x192.png`, `pwa-512x512.png`, `pwa-maskable-512x512.png`, `apple-touch-icon.png`) and offline caching for app shell, ONNX models, runtime WASM/MJS, PDF.js worker, and `public/audio/*.mp3`.

## Setup & Offline Use

```bash
npm ci
npm run lint
npm test
npm run build
npm run dev
```

Open `http://localhost:3000` on PC or your local network IP on a phone. All app assets, bundled fonts, `public/audio/*.mp3`, and available models/workers work offline after first load.

### Optional Local Speed Boost (PC)

FaceNest works completely without Python. If you want optional native GPU/CPU acceleration and H.264 MP4 encoding via FFmpeg:

```bash
python3 start_facenest.py
```

When detected automatically, a subtle toggle appears on Sort and an MP4 export button appears in Studio.

## Android APK (`flutter_app/`)

The offline Flutter Android app in `flutter_app/` remains separate and builds via `.github/workflows/build-apk.yml` (no `INTERNET` permission added).

## Known Limits

- **High-accuracy `w600k_r50` part files**: `public/models/w600k_r50/` currently contains only `manifest.json` in this workspace (the 4 `.part*` binary files are not present). Selecting high-accuracy mode automatically falls back to the standard `w600k_mbf.onnx` model and reports the real reason instead of crashing.
- **Binary model/WASM assets in Git**: Verify that `public/models/det_500m.onnx`, `public/models/w600k_mbf.onnx`, and `public/ort/*.wasm` are present in your clone/deployment for full on-device face recognition.
- **Crowd detection ceiling**: Tiled multi-scale detection merges up to 2,000 faces per photo in browser memory; accuracy on very tiny/occluded real crowd faces (< 20 px) depends on source resolution and lighting.
- **HEIC/HEIF photos**: Supported where the browser natively decodes HEIC (e.g., iOS/macOS Safari). Some desktop Chrome/Linux builds cannot decode HEIC natively without conversion or the optional PC accelerator.
- **Browser video codecs & memory**: WebCodecs accelerates MP4 (H.264/etc.) when the browser supports the codec; `ffmpeg.wasm` single-thread core handles additional formats locally at lower speed. Note that `ffmpeg.wasm` runs slower than native FFmpeg on 10–90 minute videos.
- **Large video draft resume**: Source video blobs larger than 150 MB are not duplicated into IndexedDB to avoid exhausting browser storage quota. Extracted frames and the timestamp checkpoint are still saved; re-pick the same file to resume.
- **Large ZIP downloads & WebM speed**: Browser ZIP creation (PKZIP STORE) runs in memory, so Video ZIP downloads are split into 400-frame parts. WebM `MediaRecorder` exports in real time.
- **IndexedDB storage quota**: Browsers cap stored photo/frame/video blobs based on free disk space (shown in History). Use **Clear all browser data** to reclaim space anytime.

## Changelog

- **v3.2 — Accuracy, Unclear Review, Crowds, Known People & Error Transparency**
  - Added automatic `w600k_r50` → `w600k_mbf.onnx` fallback with real error notices and accurate model-scoped IndexedDB cache keys.
  - Added **Crowd / group mode** with adaptive overlapping multi-scale tiling (`2×2` to `4×4` + full-frame) and NMS deduplication up to 2,000 faces per image.
  - Renamed the `Review` folder/label to **`Unclear`** across Sort, History, and ZIP exports; gated ambiguous blurry/low-confidence faces to `Unclear` instead of guessing.
  - Added dedicated **Review Unclear** panel (Unclear faces + uncertain assigned matches) and **Merge split groups (N)** suggestions in Sort.
  - Replaced group-photo checkbox with an explicit two-option download choice in Sort and added the group-photo copy option to History ZIP downloads.
  - Added **Remembered people** (`localStorage`) with one-to-one automatic name matching across sorts, Forget/Forget all controls, and Extras sync for Rename & Merge.
  - Captured real `ffmpeg.wasm` stderr logs and primary WebCodecs/`<video>` error causes in Video extraction, and resumed MP4 Pass 2 near the saved timestamp (`mp4file.seek(startT)`).
  - Added explicit disabled-button explanations in `ExtrasView` for PDF export, Rename, Merge, and highlight video download.
- **v3.1 — Completing `8f45b95` (WebCodecs, Audio Studio, Unified History & PWA)**
  - Added `vite-plugin-pwa` and `mp4box` to `package.json` and updated `package-lock.json` so `npm ci` passes cleanly.
  - Added `npm test` script and updated `.github/workflows/deploy-pages.yml` to run `npm ci`, `npm run lint`, `npm test`, and `npm run build`.
  - Fixed all TypeScript errors across `VideoExtractView`, `StudioView`, `HistoryView`, and `webCodecsExtractor`.
  - Connected `webCodecsExtractor.ts` in `VideoExtractView` with MP4 accurate probing, WebCodecs decoding with `<video>` fallback, pause/resume/cancel `ProgressPanel`, reload draft persistence & resume (with timestamp checkpoint), batched 400-frame ZIP exports, and History save/reopen.
  - Added 3 synthesized CC0 1.0 stereo MP3 loops under `public/audio/` and wired `royaltyFreeTracks.ts`, custom audio upload, and extract-audio-from-video in `StudioView`, with trim start/end, volume slider, and trimmed loop preview.
  - Saved Studio WebM exports in IndexedDB History for instant reopen, replay, rename, and download.
  - Preserved the `Group photos/` folder in History sorted ZIP downloads (matching SortView).
  - Generated missing PWA icons (`apple-touch-icon.png`, `pwa-192x192.png`, `pwa-512x512.png`, `pwa-maskable-512x512.png`) matching `public/icon.svg`.
- **v3.0 — Browser-First Offline Edition**
  - Bundled `det_500m.onnx`, `onnxruntime-web` files, and `pdfjs-dist` worker locally under `public/`.
  - Added dedicated `faceWorker.ts` with WebGPU → WASM fallback, EXIF orientation decoding, SHA-256 IndexedDB cache, speed, ETA, pause/resume/cancel.
  - Added drag-and-drop, file category breakdown, PDF page rendering & face sorting, Extras browser tools, and IndexedDB persistence.
- **v2.x — Browser Pickers & Clean Install**
  - Fixed `npm install` peer dependency conflict (`esbuild: ^0.27.0`).
  - Added browser file pickers across all tabs and fixed live `FileList` clearing bug in Extras PDF export.
