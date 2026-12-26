# FaceNest

FaceNest sorts photos, PDF pages, and video frames by person **directly inside your PC or phone browser** with no Python server required. Originals are never moved or deleted.

## Features

- **On-device Face Sorting (Browser AI)**
  - Bundled locally in `public/models/` (`det_500m.onnx` SCRFD detector + `w600k_mbf.onnx` MobileFaceNet ArcFace recognizer) and `public/ort/` (`onnxruntime-web` WASM + WebGPU).
  - Runs inside a dedicated Web Worker using **WebGPU** when supported by the browser, with automatic **WASM** fallback.
  - Per-file SHA-256 face embedding cache stored in **IndexedDB** so rescans are instant.
  - Live progress bar, active provider (`WebGPU`/`WASM`), `img/s` speed, cache hits, **ETA**, pause, resume, and cancel.
  - Adjustable cosine **match threshold slider** (regroups instantly without rescanning).
  - **Automatic split-group merge suggestions**, **tap to rename**, **tap to merge**, **split** individual photos to a new person, **undo**, **ZIP per person**, and **Download all sorted (.zip)** (`PersonName/`, `Group photos/`, `Review/`, `No Face/`).
  - **Clear group-photo download choice** right before ZIP export: keep multi-person photos in `"Group photos"` only, or also copy them into each person's folder.
  - **Crowd / group mode**: adaptive overlapping multi-scale tiled detection (2×2 up to 4×4 + full-frame) with NMS deduplication supporting up to 2,000 faces per photo.
  - **Review gating & review screen**: blurry or low-confidence faces that sit close to multiple people are routed to **`Review/`** instead of guessing. A dedicated **Review** panel shows both Review faces and uncertain assigned matches for one-tap assign, move, or split.
  - **Remembered people across sorts**: custom names (ignoring generic `"Person N"`) and their blended embeddings are stored in `localStorage` and matched one-to-one on future sorts, with per-person **Forget** and **Forget all** controls.
  - **Fast, non-blocking checkpointing**: uses a cached singleton IndexedDB connection and writes lightweight `sort_job_checkpoint` records every 10 items (or 2s) instead of rewriting all photo blobs on every photo.
  - **Mobile previews & stability**: Object URLs are keyed to run ID/count instead of object identity so rename, merge, split, and regroup never blank thumbnails on phones.
  - **Standard bundled model only**: removed the incomplete `w600k_r50` high-accuracy option (`manifest.json` without part files) so sorting always runs cleanly on `w600k_mbf.onnx`.
- **Rich Uploads & PDF Support**
  - Drag and drop photos, folders (`webkitdirectory` on PC browsers, multi-photo selection everywhere), PDFs, and videos.
  - Shows exact **counts and byte sizes** for Images, Videos, PDFs, and Unsupported files (with expandable list).
  - Renders every page of uploaded PDFs locally using bundled `pdfjs-dist` (`public/pdfjs/pdf.worker.min.mjs`) and sorts faces inside PDF pages right alongside photos.
- **Video Frame Extractor (WebCodecs + `ffmpeg.wasm` + OPFS Long-Video Safe)**
  - Uses **WebCodecs + `mp4box`** first for frame-accurate MP4/MOV/M4V extraction (seeking directly near the saved timestamp on resume), with `<video>` fallback and automatic self-hosted single-thread **`ffmpeg.wasm`** (`public/ffmpeg/`, copied via `prebuild`) when needed.
  - Copies picked videos into **Origin Private File System (OPFS)** in 4 MB chunks with live progress so History resumes from the last second without `"could not read"` errors on 10–90 minute videos.
  - Checks `navigator.storage.estimate()` first and shows a clear **storage warning** before copying when free space is tight.
  - Surfaces the **real decoder/stderr error cause** (including the first WebCodecs/browser error if backup decoding also fails).
  - Defaults to **1 frame per second**. Before **Every frame (0s → end)**, shows estimated frames, storage, time, and ZIP parts.
  - Streams frames **one by one** directly into IndexedDB so memory stays flat on 1, 5, 10, 30, 60, and 90 minute videos.
  - **Pause, resume, cancel**, and **reload resume**: extracted frames, draft progress, and OPFS source file keys persist across reloads.
  - Configurable frame size limit (`480px`, `640px`, `960px`, or original).
  - Paged gallery (only current page Object URLs kept in RAM), **batched ZIP export** (400 frames per part for very long runs), **full-screen viewer** (arrow keys, Escape, download frame), and **History save & reopen**.
  - Separate **Sort extracted frames by person** action that saves results to History with video FPS for timeline analysis.
- **Studio (Slideshow Maker + Audio Tools)**
  - **Reopened exports pinned at the top**: reopening a saved video from History switches directly to Studio and shows the playable video player and download button right at the top.
  - Live **Preview Player** (play/pause, timeline scrubber, live audio preview) right above export.
  - Drag-and-drop photo import, drag-to-reorder shots (plus up/down arrow buttons), crossfade slider, resolution picker (`720p`, `1080p`, `vertical`), and **Pause / Resume / Cancel** progress panel.
  - **Three audio sources**:
    - **15 built-in royalty-free CC0 1.0 stereo MP3 loops** in `public/audio/` with **category filters** (`All`, `Calm`, `Warm`, `Upbeat`, `Cinematic`, `Retro`, `Celebration`), **search**, **per-track Play/Stop preview**, and **licence links**.
    - **My audio file** (MP3, WAV, M4A, AAC, FLAC, OGG).
    - **Extract audio from my video** (decodes supported MP4/AAC or WebM/Opus video soundtracks directly into WAV via Web Audio API).
  - **Trim start / trim end**, **volume slider (0–100%)**, and **trimmed loop preview** applied to both preview playback and exported video.
  - Uses `AudioContext.decodeAudioData()` + `AudioBufferSourceNode` and prefers audio-capable MIME types (`video/mp4;codecs=avc1.42E01E,mp4a.40.2`, `video/mp4`, `video/webm;codecs=vp9,opus`, `video/webm;codecs=vp8,opus`, `video/webm`), saving `.mp4` or `.webm` to match the real output so exported videos play with sound on phones and PCs.
  - Saves exports to History for instant reopen/replay/download (plus optional H.264 MP4 when the local accelerator is running).
- **Persistent Browser History & Opt-In Cloud Backup**
  - Saves sorted face runs (clusters, embeddings, thumbnails, photo blobs, undo stack), **video frame extraction sessions** (with OPFS links), and **Studio exports** across browser reloads and restarts.
  - **Pull-to-refresh** on mobile (when scrolled to the top) refreshes the current view without leaving your active screen or losing progress.
  - **Opt-in Cloud Backup (Firebase Firestore)**: Google Sign-In, opt-in toggle, per-run **Back up**, **Sync people**, **Open on device**, per-backup **Delete**, and **Delete all cloud data**. Only metadata, cluster summaries, and face embeddings are uploaded—never raw photos or videos.
  - Reopen any item straight back into Sort, Video, Studio, or Extras with one tap, rename, download ZIP/video (preserving `Group photos/` and `Review/` folders, with an optional checkbox to also copy group photos into each person folder), or delete.
  - Shows **storage used / quota**, OPFS video usage, item counts, and **Clear all device data** (also clears OPFS videos, remembered people, and merge/split constraints).
- **Extras (Saved-Run Picker + All Tools Working in Browser)**
  - **Saved run picker** at the top of Extras lets you switch between any saved photo or video run right inside Extras.
  - **Find person by selfie** (runs local face models on your selfie and matches against active/reopened runs).
  - **Exact duplicate finder (SHA-256)** with **Scan saved run** (uses stored hashes with no re-picking required) plus folder/photo pickers and JSON report download.
  - **Blur finder** using Laplacian variance scores with reversible **Exclude / Restore** in active run.
  - **Best shots ranking** & **Contact Sheet PDF** generator (works on picked photos or active/reopened runs).
  - **Who appears together** shared pair albums.
  - **Video person timeline** (timestamp ranges per person on sorted video runs).
  - **Merge (remembers merge constraint), rename (remembers person across sorts), undo & one-person highlight reel** download (saves `.mp4` or `.webm` based on recorded MIME).
  - Disabled buttons explain directly why they are unavailable (e.g., no saved run selected, missing selfie, fewer than 2 people, or not a video run).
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

- **Model scope**: The incomplete `w600k_r50` option was removed because its 4 binary part files were not included; FaceNest uses `w600k_mbf.onnx` across all sorts.
- **Binary model/WASM assets in Git**: Verify that `public/models/det_500m.onnx`, `public/models/w600k_mbf.onnx`, and `public/ort/*.wasm` are present in your clone/deployment for full on-device face recognition.
- **Cloud backup scope**: Opt-in cloud backup syncs run metadata, clusters, remembered people, and face embeddings only—not original photos or videos—so reopening a cloud-only run on another device shows metadata/groups without raw local media files.
- **Crowd detection ceiling**: Tiled multi-scale detection merges up to 2,000 faces per photo in browser memory; accuracy on very tiny/occluded real crowd faces (< 20 px) depends on source resolution and lighting.
- **HEIC/HEIF photos**: Supported where the browser natively decodes HEIC (e.g., iOS/macOS Safari). Some desktop Chrome/Linux builds cannot decode HEIC natively without conversion or the optional PC accelerator.
- **Browser video codecs & memory**: WebCodecs accelerates MP4 (H.264/etc.) when the browser supports the codec; `ffmpeg.wasm` single-thread core handles additional formats locally at lower speed. Note that `ffmpeg.wasm` runs slower than native FFmpeg on 10–90 minute videos.
- **Phone `MediaRecorder` codec support**: Studio prefers MP4+AAC when the browser reports support and falls back to WebM+Opus; real-device audio playback should still be verified on target iOS Safari and Android Chrome versions.
- **OPFS storage quota**: Browsers cap OPFS and IndexedDB usage based on free device disk space (shown in History). Use **Clear all device data** to reclaim space anytime.

## Changelog

- **v3.3 — Speed, Review Folder, OPFS Video Resume, Cloud Backup, Audio Studio & Extras Picker**
  - Restored the **`Review/`** folder and UI label across Sort, History, and ZIP exports (replacing `Unclear/`).
  - Removed the broken `w600k_r50` high-accuracy checkbox and deleted its orphaned `manifest.json` so sorting always runs cleanly on `w600k_mbf.onnx`.
  - Fixed sorting slowdown & phone UI freezes by caching the IndexedDB connection as a singleton and storing lightweight throttled `sort_job_checkpoint` records (every 10 photos or ≥ 2s) instead of rewriting all photo Blobs per photo.
  - Stabilized Object URL lifetimes in Sort and Extras (keyed on run ID/count instead of object identity) and removed `loading="lazy"` on visible grids so sorted previews render reliably on phones.
  - Added **OPFS chunked video storage** (`src/utils/opfsStorage.ts`, 4 MB chunks) with pre-copy quota warnings so History resumes 10–90 minute videos from the last second without `"could not read"`.
  - Added **opt-in Firebase Cloud Backup** (Firestore security rules deployed) with Google Sign-In, opt-in toggle, per-run backup, sync people, reopen on device, per-backup delete, and delete all cloud data.
  - Added touch **pull-to-refresh** restoring the current screen without losing data, and ensured mobile layouts avoid horizontal overflow with comfortable tap targets.
  - Pinned the Studio exported video player card at the **top** of Studio and scrolled to top on History reopen; switched Studio audio export to `AudioContext.decodeAudioData()` + `AudioBufferSourceNode` with MP4/AAC and WebM/Opus MIME negotiation.
  - Expanded built-in royalty-free music library from 3 to **15 CC0 1.0 stereo MP3 loops** (`public/audio/*.mp3`) with search, category filters, per-track preview, and licence links.
  - Added a **saved run picker** and **Scan saved run** duplicate finder (using stored SHA-256 hashes) in Extras, plus explicit disabled reasons across all buttons.
- **v3.2 — Accuracy, Unclear Review, Crowds, Known People & Error Transparency**
  - Added automatic `w600k_r50` → `w600k_mbf.onnx` fallback with real error notices and accurate model-scoped IndexedDB cache keys.
  - Added **Crowd / group mode** with adaptive overlapping multi-scale tiling (`2×2` to `4×4` + full-frame) and NMS deduplication up to 2,000 faces per image.
  - Gated ambiguous blurry/low-confidence faces instead of guessing; added dedicated review panel and **Merge split groups (N)** suggestions in Sort.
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
