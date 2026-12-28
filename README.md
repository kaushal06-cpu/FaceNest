# FaceNest

FaceNest sorts photos, PDF pages, and video frames by person **directly inside your PC or phone browser** with no Python server required. Originals are never moved or deleted.

## Features

- **On-device Face Sorting (Browser AI)**
  - Bundled locally in `public/models/` (`det_500m.onnx` SCRFD detector + `w600k_mbf.onnx` MobileFaceNet ArcFace recognizer) and `public/ort/` (`onnxruntime-web` WASM + WebGPU).
  - Runs inside a dedicated Web Worker using **WebGPU only after a deterministic parity self-test matches CPU WASM results** (no `NaN`/drift/zero-collapse); otherwise falls back safely to verified CPU **WASM** with a clear notice.
  - Per-file SHA-256 face embedding cache stored in **IndexedDB** with strict validation (`isValidFaceCacheEntry`) so failed or corrupted scans are never cached or reused.
  - Live progress bar, active provider (`WebGPU`/`WASM`), `img/s` speed, cache hits, **ETA**, pause, resume, and cancel.
  - Adjustable cosine **match threshold slider** (regroups instantly without rescanning, default `0.34`).
  - **Automatic split-group merge suggestions + Merge all**, **tap to rename**, **tap to merge**, **split** individual photos to a new person, **Move all / Confirm all / Reject all** with one-click **undo**, **ZIP per person**, and **Download all sorted (.zip)** (`PersonName/`, `Group photos/`, `Others/`, `Review/`, `No Face/`).
  - **All people list beside Rename & Merge**: selecting any person displays a scrollable list of all sorted people right beside Rename, Merge, and ZIP export on both PC and phone.
  - **Group photos included by default**: multi-person photos are copied into each person's folder by default (with a clear toggle to keep them in `"Group photos"` only).
  - **Animal & idol geometry filtering**: 5-point landmark sanity checks (`isPlausibleHumanFaceDetection`) reject unlikely animal snouts, statues/idols, extreme aspect ratios, and wildly tilted detections before embedding.
  - **Faster average-link clustering & `"Others"` separation**: cached per-row best-neighbor indices speed up UPGMA grouping while keeping exact order-independent results and never mixing distinct people. `separateOthersFromClusters` keeps recurring people and clear solo portraits in named people folders while moving unnamed one-off background/small faces (`< 85 px` or from multi-face photos) into **`Others/`**.
  - **Consistent scan mode matrix & CPU thread budget**: `resolveScanSettings` handles all 16 combinations of **Fast scan**, **Retry close-up**, **Crowd mode**, and **Responsive / Fast** profile cleanly. Cross-origin isolation (`COOP`/`COEP`/`CORP`) is enabled by default in Vite dev/preview (`VITE_COOP_COEP !== '0'`) for WASM threads, and `computeWorkerAndThreadPlan` keeps `workers × threads < hardwareConcurrency` on multi-core devices.
  - **Crowd / group mode**: adaptive overlapping multi-scale tiled detection (2×2 up to 4×4 + full-frame) with NMS deduplication supporting up to 2,000 faces per photo.
  - **Review gating & review screen**: blurry or low-confidence faces that sit close to multiple people are routed to **`Review/`** instead of guessing. A dedicated **Review** panel shows both Review faces and uncertain assigned matches for one-tap assign, move, or split.
  - **Remembered people across sorts**: custom names (ignoring generic `"Person N"`) and their blended embeddings are stored in `localStorage` and matched one-to-one on future sorts, with per-person **Forget** and **Forget all** controls.
  - **Non-freezing phone folder loading & checkpointing**: files ingest in batches of 24 with yielding, and `thumbWorker.ts` generates compact JPEG thumbnails off the main thread for the visible slice only. Images decode and downscale once inside a worker (`decodeRgbaInWorker`), and **Sort** and **Find My People** share a `:v5` face cache (`sharedFaceCacheKey`) so nothing is scanned twice. Empty (`[]`) results are only cached or trusted when close-up, rotation, and crowd tile retries ran (`zeroFaceVerified: true`).
  - **Reload resume, separate buttons & instant Pause**: lightweight `sort_job_checkpoint` records persist continuously (every 4 items or 1.5s) with monotonic progress %. After reload with no files selected, **Sort** shows separate **Resume** and **Reselect** buttons and explains clearly if the browser lost file access. Service worker updates use `registerType: 'prompt'` (no unconditional `skipWaiting` auto-refresh). **Pause** reacts immediately (< 1s) in both Sort and Find My People.
  - **Plain wording, ranked list & bulk Find My People controls**: uses `"How sure should FaceNest be?"` (`Show more matches` / `Only sure matches`), **`Sure`**, **`Maybe`**, **`Not found`**, and **Save ZIP + list**. Supports **multiple reference photos of different ages** (uses max reference similarity so extra age photos never dilute scores), shows **all candidates in one score-ranked list** (with **By status** toggle, quality tags like `Blurry` / `Small face` / `Side angle`, and raw-score penalty notes), and shares Sort's **multi-worker pool** and **`:v5` face cache** (including parallel bounded-queue frame inference during 1/2/4 fps video searches). Includes **Confirm all** / **Reject all** on **Sure**, **Maybe**, and a single one-click **Confirm all matches** / **Reject all matches** covering both with one **Undo**. Find People saves to History immediately at scan start with reopen/resume and thumbnail fallbacks.
  - **Clipboard Paste (`Ctrl+V` + button) & streaming ZIP64 upload up to 100 GB**: every upload area across **Sort**, **Find People**, **Video**, **Studio**, and **Extras** (Selfie, Duplicate Finder, Blurry Photos, Photos-to-PDF) includes `Ctrl+V` paste + a **Paste** button for images (with plain-language browser-limit notes for video/PDF/ZIP). **Sort**, **Find People**, **Video**, **Studio**, and **Extras** also expose visible **Choose ZIP** controls backed by streaming ZIP/ZIP64 extraction in `zipWorker.ts` (never loading whole archives into RAM), free-storage checks (`navigator.storage.estimate()`), traversal/symlink/zip-bomb safety guards, and skipped-file counts.
  - **Mobile previews & stability**: Object URLs are keyed to run ID/count instead of object identity, and only photos with detected faces hold preview blobs in RAM during Find People scans.
- **Silent On-Device Automatic Learning (No `Learned` Tab)**
  - **100% local (`localStorage`)** — zero network calls, never uploads faces, never rewrites app code, and requires zero user steps.
  - Records confirm, reject, merge, move, rename, and split with **single actions at full weight (`1.0`)** and **bulk actions at lighter weight (`0.35`)**.
  - From uploads, uses only safe signals: two distinct faces in one photo are different people (cannot-link) and very high-confidence matches (`>= 0.72`) as provisional references.
  - Trains silently when the browser is idle (`requestIdleCallback` + `learnerWorker.ts`): fits a lightweight logistic scorer, a 16-bucket residual diagonal embedding adapter, and per-person thresholds.
  - Promotes a new model version **only if it scores strictly better on a held-out 20% split** (otherwise automatically rolls back), and purges learned data when its source run is deleted.
- **Rich Uploads & PDF Support**
  - Drag and drop photos, folders (`webkitdirectory` on PC browsers, multi-photo selection everywhere), PDFs, and videos.
  - Shows exact **counts and byte sizes** for Images, Videos, PDFs, and Unsupported files (with expandable list).
  - Renders every page of uploaded PDFs locally using bundled `pdfjs-dist` (`public/pdfjs/pdf.worker.min.mjs`) and sorts faces inside PDF pages right alongside photos.
- **Video Frame Extractor (WebCodecs + `ffmpeg.wasm` + Optional Local Copy)**
  - Uses **WebCodecs + `mp4box`** first for frame-accurate MP4/MOV/M4V extraction (seeking directly near the saved timestamp on resume), with hardened `<video>` fallback (`playsinline`, MIME normalization for `.mp4`/`.m4v`/`.mov`/`.webm`/`.3gp`, explicit `load()` and timeouts) and self-hosted single-thread **`ffmpeg.wasm`** (`public/ffmpeg/`, copied via `prebuild`).
  - **Optional private local copy (always visible on Android & iPhone)**: right below **Choose video** (and also in **Sort**), toggle *"Keep a private local copy (optional)"* with live free-space readout. Without a saved copy, refreshing or reopening from History asks you to **reselect the original file** and continues from the last extracted timestamp.
  - Checkpoints progress on the very first extracted frame, every 8 frames, and on `pagehide` so refresh never loses captured work.
  - Defaults to **1 frame per second**. Before **Every frame (0s → end)**, shows estimated frames, storage, time, and ZIP parts.
  - Streams frames **one by one** directly into IndexedDB so memory stays flat on long videos.
  - **Pause, resume, cancel**, and **reload resume**, plus paged gallery, **batched ZIP export** (400 frames per part), full-screen viewer, and **History save & reopen**.
  - Separate **Sort extracted frames by person** action that saves results to History with video FPS for timeline analysis.
- **Studio (Slideshow Maker + Fast Seekable MP4 + 40 CC0 Tracks)**
  - **Fast, seekable H.264/AAC MP4 export** via self-hosted `ffmpeg.wasm` (`-movflags +faststart`, `-r 15` on static slides / `25` with fade, `-g 30` keyframe every 2 seconds, `yuv420p`, letterboxed aspect preservation, trimmed looping audio with volume control). Automatically falls back to real-time browser `MediaRecorder` recording if `ffmpeg.wasm` fails.
  - **Resume after refresh**: saves `studio_draft` (title, timing, resolution, track/trim/volume/audio file up to 20 MB, selected order, and photos up to 40 MB) in IndexedDB.
  - **Reopened exports pinned at the top**: reopening a saved video from History switches directly to Studio and shows the playable video player and download button right at the top.
  - Live **Preview Player** (play/pause, timeline scrubber, live audio preview) right above export.
  - **Three audio sources**:
    - **40 built-in royalty-free CC0 1.0 stereo MP3 loops** in `public/audio/` with **category filters** (`All`, `Calm`, `Warm`, `Upbeat`, `Cinematic`, `Retro`, `Celebration`), **search**, **per-track Play/Stop preview** (comfortable mobile tap targets), and **licence links**.
    - **My audio file** (MP3, WAV, M4A, AAC, FLAC, OGG).
    - **Extract audio from my video** (decodes supported MP4/AAC or WebM/Opus video soundtracks directly into WAV via Web Audio API).
  - **Trim start / trim end**, **volume slider (0–100%)**, and **trimmed loop preview** applied to both preview playback and exported video.
  - Saves exports to History for instant reopen/replay/download (plus optional native H.264 MP4 when the local PC accelerator is running).
- **Persistent Browser History & Opt-In Cloud Backup**
  - Saves sorted face runs, **Find My People searches** (reopen, rename, delete, download matches CSV), **video frame extraction sessions**, **Studio exports**, and **in-progress drafts for Sort, Find My People, Video, Extras, and Studio** across browser reloads and restarts.
  - **Pull-to-refresh** on mobile (when scrolled to the top) refreshes the current view without leaving your active screen or losing progress.
  - **Cloud backup is strictly opt-in and off by default**: zero network calls or auth listeners are started until you enable it. This imported build ships with a safe zero-network Firebase stub because `firebase-applet-config.json` is not included in the repository; enable real Firebase provisioning to turn on account-private Google Sign-In + Firestore sync (metadata, clusters, and embeddings only — never raw photos or videos).
  - Reopen any item straight back into Sort, Find My People, Video, Studio, or Extras with one tap, rename, download ZIP/video/CSV (with group photos included in each person's folder by default, plus `Others/`), or delete.
- **Extras (Saved-Run Picker + All Tools + Draft Resume)**
  - **Resume after refresh**: restores `extras_draft` (thresholds, selected people, PDF title/files up to 25 MB, selfie up to 15 MB).
  - **Find person by selfie**: uses `matchSelfieEmbedding` matching against all indexed faces **and falls back to cluster centroids** when per-face records are absent, displaying `X people · Y indexed faces` so selfie search never silently reports 0 people.
  - **Exact duplicate finder (SHA-256)** with **Scan saved run** plus folder/photo pickers and JSON report download.
  - **Blur finder** using Laplacian variance scores with reversible **Exclude / Restore** in active run.
  - **Best shots ranking** & **Contact Sheet PDF** generator.
  - **Who appears together** shared pair albums, **Video person timeline**, **Merge / Rename / Undo** with an **always-visible scrollable People list** beside the controls, and **seekable MP4 one-person highlight reel** download (with WebM fallback).
- **PWA & Offline Support**
  - Installable Progressive Web App via `vite-plugin-pwa` with generated icons and offline caching (`facenest-offline-assets-v3`, audio cache `facenest-offline-audio-v2` with `maxEntries: 60`) dynamically covering all 40 `ROYALTY_FREE_TRACKS` audio files, ONNX runtime WASM/MJS, and PDF.js worker.

## Setup & Offline Use

```bash
npm install
npm run lint
npm test
npm run build
npm run dev
```

`npm run build` automatically runs `scripts/copy-ffmpeg-core.mjs` (`prebuild`) to copy both `ffmpeg-core.{js,wasm}` into `public/ffmpeg/` and `onnxruntime-web` `.wasm` runtimes into `public/ort/`.

### Cross-Origin Isolation (WASM Threads)

Vite `server.headers` and `preview.headers` send `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, and `Cross-Origin-Resource-Policy: same-origin` by default so browsers unlock `SharedArrayBuffer` and multi-threaded WASM. Set `VITE_COOP_COEP=0` to disable if embedding in a cross-origin iframe that forbids `require-corp`.

### Optional Local Speed Boost (PC)

FaceNest works completely without Python. If you want optional native GPU/CPU acceleration and H.264 MP4 encoding via FFmpeg:

```bash
python3 start_facenest.py
```

When detected automatically, a subtle toggle appears on Sort and an MP4 export button appears in Studio.

## Android APK (`flutter_app/`)

The offline Flutter Android app in `flutter_app/` remains separate and builds via `.github/workflows/build-apk.yml` (no `INTERNET` permission added).

## Built-In Audio Licences (40 Tracks)

All 40 bundled stereo MP3 loops under `public/audio/` are released under **[CC0 1.0 Universal (Public Domain Dedication)](https://creativecommons.org/publicdomain/zero/1.0/)**, with no attribution required:

- Calm: `quiet_courtyard.mp3`, `warm_paper_morning.mp3`, `soft_horizon.mp3`, `candlelight_piano.mp3`, `morning_tea_strings.mp3`, `morning_breeze.mp3`, `meadow_lullaby.mp3`, `still_water_harp.mp3`, `pine_ridge_dawn.mp3`
- Warm: `coastal_breeze.mp3`, `garden_vows.mp3`, `family_table.mp3`, `autumn_letters.mp3`, `ember_acoustic.mp3`, `quiet_epilogue.mp3`, `courtyard_tea_lute.mp3`, `sunday_bakery_rhodes.mp3`
- Upbeat: `sunlit_reel.mp3`, `weekend_postcard.mp3`, `golden_hour_drive.mp3`, `traveler_guitar.mp3`, `bicycle_postcard.mp3`, `summer_steps_marimba.mp3`
- Cinematic: `cinematic_atlas.mp3`, `paper_lanterns.mp3`, `wide_open_valley.mp3`, `lantern_harbor.mp3`, `harbor_horizon_strings.mp3`, `mountain_rail_score.mp3`
- Retro: `rainy_notebook_lofi.mp3`, `retro_polaroid.mp3`, `midnight_train.mp3`, `tape_deck_memories.mp3`, `vinyl_sunday.mp3`, `city_lights_synth.mp3`, `cassette_window_lofi.mp3`
- Celebration: `rooftop_confetti.mp3`, `birthday_sparkler.mp3`, `festival_drums.mp3`, `lantern_parade_beat.mp3`

## Historical 276-Photo Speed Benchmark (Node WASM)

Historical speed benchmark measured on an earlier 276-photo set using the bundled `det_500m.onnx` (dynamic `[1, 3, "?", "?"]` input) and `w600k_mbf.onnx` models (match threshold `0.34`, blur floor `15`, min face `36 px`). **This historical speed run does not cover private family/old-print albums, animal/idol filtering, or `.jfif` test cases** — run `npx tsx scripts/benchmark_real_photos.ts --dir <local-album-path>` locally to evaluate accuracy on your own albums without uploading or committing them:

| Run | Mode / Settings | Workers × Threads | Time | Speed | vs `2.9 img/s` | Total Faces | People | Others | Review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (reported) | Pre-Phase 1 | — | — | 2.90 img/s | 1.00× | — | — | — | — |
| Before (`v3.6`) | Responsive (`640 / 960 / det 0.42`) | 1w × 1t | 65.66 s | 4.20 img/s | 1.45× | 687 | 66 | 38 | 221 |
| Phase 1 | Desktop (`960 / 640`, worker decode) | 1w × 1t | 60.75 s | 4.54 img/s | 1.57× | 670 | 69 | 40 | 193 |
| Phase 1 | Phone-size (`640 / 480`) | 1w × 1t | 49.16 s | 5.61 img/s | 1.93× | 544 | 44 | 29 | 176 |
| Phase 1 | Desktop (`960 / 640`, `< 4 cores`) | 3w × 1t | **41.76 s** | **6.61 img/s** | **2.28×** | 670 | 69 | 40 | 193 |
| Phase 1 | Desktop Fast (`768 / 480`, `< 4 cores`) | 3w × 1t | **30.29 s** | **9.11 img/s** | **3.14×** | 607 | 53 | 28 | 200 |

Single-worker desktop breakdown (`60.75 s`): decode `8.30 s`, detection `24.37 s`, alignment `0.75 s`, recognition `26.57 s`, clustering `0.50 s`. Multi-worker (`3w × 1t`) produced identical face/person/Others/Review counts (`670 / 69 / 40 / 193`). All 276 photos decoded with `0` unreadable errors.

### Worker × Thread Matrix (32 Real Photos, 4-core Node WASM)

| Profile | Workers × Threads | Total Threads | Time | Speed | Faces |
| --- | --- | --- | --- | --- | --- |
| Responsive (`640/960`) | 1w × 1t | 1 | 11.79 s | 2.71 img/s | 57 |
| Desktop (`640/960`) | 2w × 1t | 2 | 7.56 s | 4.24 img/s | 57 |
| Desktop (`640/960`) | 3w × 1t | 3 | 7.67 s | 4.17 img/s | 57 |
| Desktop (`640/960`) | 4w × 1t | 4 | 4.80 s | 6.67 img/s | 57 |
| Desktop (`640/960`) | 1w × 2t | 2 | 9.57 s | 3.34 img/s | 57 |
| **Desktop (`640/960`)** | **2w × 2t** | **4** | **4.67 s** | **6.86 img/s** | **57** |
| Desktop (`640/960`) | 4w × 4t | 16 (oversubscribed) | 9.69 s | 3.30 img/s | 57 |
| Fast (`480/768`) | 3w × 1t | 3 | 4.18 s | 7.65 img/s | 51 |
| Fast scan (`320/640`) | 3w × 1t | 3 | 3.19 s | 10.03 img/s | 48 |

`2w × 2t` was the fastest full-resolution configuration while using half the ONNX model RAM of `4w × 1t`. `4w × 4t` was **2.08× slower** due to thread contention.

## Known Limits

- **Privacy warning & local benchmark**: personal test folders (such as `public/assets/aistudio/`, removed from the working tree) are blocked by `.gitignore`, `.githooks/pre-commit`, and `npm run check:private` (`scripts/check-private-paths.mjs`). To benchmark your own private photo folder locally without uploading or committing anything, run:
  ```bash
  npx tsx scripts/benchmark_real_photos.ts --dir "C:\Users\Admin\FaceNest-test-photos"
  ```
- **Bundled models**: Both `public/models/det_500m.onnx` (SCRFD detector, ~2.5 MB) and `public/models/w600k_mbf.onnx` (InsightFace ArcFace MobileFaceNet recognizer, ~13 MB, from `buffalo_sc.zip` v0.7) are bundled locally for offline face sorting.
- **Firebase config (`firebase-applet-config.json`)**: Not included in the repository. `src/firebase.ts` and `src/services/cloudBackup.ts` ship as zero-network stubs (`isFirebaseConfigured = false`) so builds succeed cleanly and zero cloud requests happen until you configure Firebase.
- **GitHub Pages lockfile**: `.github/workflows/deploy-pages.yml` uses `npm ci` against the committed `package-lock.json`.
- **Flutter SDK**: Building `flutter_app/` (`.github/workflows/build-apk.yml`) requires Flutter/Android SDK tooling (not bundled with the web build environment).
- **Crowd detection ceiling**: Tiled multi-scale detection merges up to 2,000 faces per photo in browser memory.
- **HEIC/HEIF photos**: Supported where the browser natively decodes HEIC (e.g., iOS/macOS Safari).
- **Browser video codecs & memory**: `ffmpeg.wasm` runs single-threaded inside the browser, so long high-resolution videos take longer than native FFmpeg.

## Real-Device Verification Checklist (Android & iPhone)

Please verify the following directly on a real Android phone (Chrome) and iPhone (Safari):

1. End-to-end face sorting on real portraits, group photos, animals, and idols — confirm `Others/` separates one-off background faces and `Review/` captures unsure/blurry faces.
2. Folder loading of 200+ photos stays responsive without UI freezing, with worker thumbnails appearing progressively as you scroll.
3. Reload resume in both **Sort** and **Find My People**, plus reopening, renaming, deleting, and downloading CSV from **History** for saved Find My People searches.
4. Multi-threaded WASM (`crossOriginIsolated === true`) speed difference between **Fast** and **Responsive**, and **Crowd mode** + **Retry close-up** combinations.
5. Video frame extraction with real MP4/MOV camera clips — including 10–90 minute clips — both with *Keep a private local copy* **off** (refresh → reselect → resume) and **on** (OPFS resume).
6. Studio seekable MP4 playback with sound, scrubbing/seeking, and download on iOS Safari and Android Chrome.
7. Extras selfie search against a real sorted run on a phone, plus duplicate finder, blur exclusion, contact sheet PDF, and highlight clip download.
8. Offline PWA install and offline playback of all 40 CC0 audio tracks.

## Changelog

- **v3.8 — Ranked Find People, Parallel Video Pool, Unified Paste/ZIP & Privacy Guards**
  - **Find People**: added a unified **Ranked list** layout (default, with **By status** toggle) displaying all candidates sorted high → low with quality tags (`Blurry`, `Small face`, `Side angle`, `Low confidence`) and rejection-penalty indicators (`Raw X% (penalized)`). Verified multi-age reference photos use max cosine similarity (`sortMatchesRanked` + unit test) so adding varied ages never lowers match scores.
  - **Parallel video search**: upgraded `FindPeopleView` 1/2/4 fps video scanning from sequential `await` inside `onFrame` to a bounded concurrent queue (`slots.length * 2` in-flight frames) sharing Sort's worker pool and `:v4` cache.
  - **Crowd tiling & GPU self-test**: extended `scripts/benchmark_accuracy_suite.ts` with explicit 250-face crowd tiling alongside 10/100/500/1200 (all 100.0% recall, 0 dupes). WebGPU runs deterministic detector + recognizer parity self-tests (`compareDetectorOutputTensors`) against CPU WASM before enabling, re-runs on CPU if GPU returns 0 faces where CPU finds faces, and blocks empty/corrupt cache entries.
  - **Paste & ZIP everywhere**: added `Ctrl+V`, **Paste**, browser clipboard limit note, and **Choose ZIP** to `FindBlurPanel` (Extras → Find blurry photos), and added visible **Choose ZIP** buttons to **Studio** and **Video** upload zones alongside **Sort**, **Find People**, and **Extras**.
  - **Private media guards**: verified `npm run check:private` and `.githooks/pre-commit` hooks; kept `scripts/benchmark_real_photos.ts` for offline PC benchmarking without committing photos.

- **v3.7 — Phase 1 Speed (2.28×–3.14×), Reload Resume, Safe ZIP Worker & On-Device Learning**
  - **Speed**: moved image decode/downscale into `thumbWorker.ts`, added shared `:v4` face cache across Sort & Find People, maximized `workers × threads < cores` via `computeWorkerAndThreadPlan`, enforced COOP/COEP/CORP in `vite.config.ts`, `public/_headers`, and `src/sw.ts` (for GitHub Pages), and skipped redundant `rot90` retries when `rot270` finds a clear face. Reached **6.61 img/s** (`41.76 s`, 2.28×) and **9.11 img/s** (`30.29 s`, 3.14×) on 276 real photos vs `2.9 img/s` baseline.
  - **Reliability & UX**: fixed Sort reload resume with **Show finished results** + **Reselect & resume** (`matchResumedItems`), made Pause react immediately (< 1s) in Sort & Find People, saved Find My People match previews + decisions to History for full reopen, added plain labels (`"How sure should FaceNest be?"`, `Sure`, `Maybe`, `Not found`, `Save ZIP + list`), added Confirm/Reject all on **Sure**, **Maybe**, and **All matches** with Undo.
  - **Safe ZIP worker**: added `zipSecurity.ts`, `zipWorker.ts`, and `zipWorkerClient.ts` across all 5 tabs (subfolders, skip unsupported count, path traversal/zip bomb/size guards, zero new npm dependencies).
  - **On-device learning**: added `localLearner.ts`, `learnerWorker.ts`, `learnerWorkerClient.ts`, and the **Learned** tab (`"What FaceNest learned"`) with single (`1.0`) vs bulk (`0.35`) feedback weights, optional reject reasons, hard cannot-link pairs, diverse per-person references (cap 12), provisional auto-examples (`>= 0.72`) overridden by user rejection, versioned scorer with automatic rollback, History delete cascade, and **Reset**.
  - Updated `npm test` to include `zipSecurity.test.ts` and `localLearner.test.ts` (current suite: **95/95 passing** with v5 cache, clustering, duplicate-rename, `.jfif`/`.jpe`, and animal/idol regression tests), and bumped mobile nav tap targets to `min-h-[44px]`.

- **v3.6 — `Others` Folder, Find My People History & Resume, Strict Thread Budget, Worker Thumbnails & 40 CC0 Tracks**
  - Added `separateOthersFromClusters` (`src/engine/facenestEngine.ts`) to move unnamed single-face background/small (`< 85 px`) detections into **`Others/`**, wired through `browserFaceClient.ts`, `SortedResultsBrowser.tsx`, `SortView.tsx`, and ZIP exports.
  - Added `resolveScanSettings` covering all 16 combinations of Fast scan, Retry close-up, Crowd mode, and Responsive/Fast profile, and replaced hardcoded `detScoreThreshold: 0.5` with the resolved threshold.
  - Enabled COOP/COEP/CORP headers by default in `vite.config.ts` (`VITE_COOP_COEP !== '0'`) and enforced `workers × threads < hardwareConcurrency` in `computeWorkerAndThreadPlan` and `faceWorker.ts`.
  - Added batched folder ingestion (24 files/chunk) and off-thread JPEG thumbnail generation (`src/workers/thumbWorker.ts` + `src/utils/thumbWorkerClient.ts`) for the visible slice only.
  - Added `find_draft` reload resume in **Find My People**, saved completed searches to **History** (`kind: 'find-people'`) with reopen, rename, delete, and matches CSV export, and persisted `speedProfile` / `preferWebGpu` in `sort_draft`.
  - Synthesized 10 additional CC0 1.0 stereo MP3 loops (**40 total**) under `public/audio/`, bumped `facenest-offline-audio-v2` `maxEntries` to `60`, and generated `package-lock.json` for `.github/workflows/deploy-pages.yml`.
  - Updated UI hairline borders and default `0.34` threshold across Sort, Video, and Extras, and verified `npm test` (`53/53` passing), 276-photo benchmark, and seekable `faststart` H.264/AAC MP4 export.
- **v3.5 — GPU Parity Self-Test, Cache Guard, Visible Local Copy on Phones, Extras People List & 30 CC0 Tracks**
  - Enabled WebGPU in `faceWorker.ts` **only after a deterministic parity self-test matches CPU WASM** (`compareProviderOutputs`); otherwise falls back cleanly to verified CPU WASM with notice.
  - Added strict face-cache validation (`isValidFaceCacheEntry`) on both read and write so failed, `NaN`, or zero-norm scans are never cached.
  - Tuned crowd tiling adaptively (`maxGrid: 3` on smaller/phone images, `1600 px` decode cap on low-RAM devices) and moved Sort progress panel directly beneath the **Sort faces** button.
  - Made the optional **Keep a private local copy** toggle always visible on Android & iPhone in both **Video** (outside preview) and **Sort**, with live storage readout and `pagehide` draft flushing.
  - Added a scrollable **All people** list directly beside **Rename**, **Merge**, and **Highlight video** in `ExtrasView.tsx`, with thumbnail fallbacks and quick **Keep / Fold** buttons, and upgraded highlight reel export to seekable MP4 (`ffmpeg.wasm`) with WebM fallback.
  - Optimized Studio MP4 encoding (`-r 15` on static slides, `-g` 2s keyframe interval for crisp seeking) and expanded CC0 1.0 audio library from **21 to 30 stereo MP3 loops**.
- **v3.4 — Build Fix, Animal/Idol Filter, Optional Video Copy, Full Draft Resume, Fast Seekable MP4 & 21 CC0 Tracks**
  - Fixed build with safe zero-network Firebase stubs (`src/firebase.ts`, `src/services/cloudBackup.ts`) and strict opt-in gating in `HistoryView.tsx`.
  - Extended `scripts/copy-ffmpeg-core.mjs` (`prebuild`) to copy both `ffmpeg-core.{js,wasm}` and `onnxruntime-web` `.wasm` files into `public/`.
  - Added 5-point landmark sanity filtering (`isPlausibleHumanFaceDetection`), cached row-best optimization in `clusterByAverageLink`, **Merge all (N)** suggested merges, default **group photos included in each person's folder**, and an always-visible **All people** list beside Rename & Merge in `SortView.tsx`.
  - Added broken preview image fallbacks in `SortView.tsx` and `ExtrasView.tsx`.
  - Fixed video playback MIME normalization and `<video>` timeouts/playsinline flags; made local OPFS video copy **optional (off by default)** with first-frame checkpointing and clear reselect-to-resume prompt.
  - Added `extras_draft` and `studio_draft` persistence in IndexedDB so Sort, Video, Extras, and Studio all resume after refresh.
  - Fixed Extras selfie search using `matchSelfieEmbedding` (with cluster centroid fallback and visible `X people · Y indexed faces` counter).
  - Added `renderBrowserSlideshowMp4Ffmpeg` for fast, non-real-time, seekable H.264/AAC MP4 export (`-movflags +faststart`) with automatic WebM fallback.
  - Generated 18 additional stereo MP3 loops under `public/audio/` (**21 real CC0 1.0 MP3 files total**) and updated `PWAControls.tsx` offline cache dynamically (`facenest-offline-assets-v3`).
  - Added unit tests covering all 21 on-disk MP3s, animal/idol geometry rejection, selfie centroid fallback, rename/merge/split, and clustering order independence.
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
