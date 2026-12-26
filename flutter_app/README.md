# FaceNest Phone App (Stage 1 — Android first, then iOS)

100% offline Flutter application inside `flutter_app/`. No Python, no server, no localhost, and **no `INTERNET` permission** in the final merged Android manifest (`tools:node="remove"`).

## Stage 1 Scope (Implemented)
1. **Permissions & Media Picker**: Proper Android 13/14 granular permissions (`READ_MEDIA_IMAGES`, `READ_MEDIA_VIDEO`, `READ_MEDIA_VISUAL_USER_SELECTED`) and iOS Photos permissions. Browse photo albums with real thumbnails, tap into any album with **Select All** and count, or pick a video from the **Videos** tab.
2. **On-Device Face Pipeline**:
   - Detection + 5-point landmarks + head pose: bundled offline ML Kit Face Detection (`google_mlkit_face_detection`).
   - EXIF orientation fix, 5-point least-squares similarity alignment to `112×112`, Laplacian blur scoring, and NCHW tensor prep executed in a background Dart `Isolate`.
   - Embeddings: MobileFaceNet (`w600k_mbf.onnx`) via ONNX Runtime (`FaceEmbedder` interface also supports plugging in a TFLite runner).
   - Grouping: Cosine similarity clustering (`0.45` default, live regroup slider), group photos copied to every matching person, blurry/small/steep-pose/low-confidence faces → **Review**, zero faces → **No Face**, unreadable files reported clearly.
3. **Copy-Only Album Saving**: Writes copies into `Pictures/FaceNest/Person 1`, `Person 2`, `Review`, `No Face` on Android (or `FaceNest - <Album>` on iOS). Originals are never moved, modified, or deleted. FaceNest output albums are excluded from scans.
4. **Background Progress, Cancel & SQLite Cache**: Live progress bar, processed/total, cache hit count, ETA, cooperative cancel button, and per-photo SQLite cache (`facenest_cache.db`) keyed by asset ID, modified time, size, and model version so rescans are fast.

## Build the Installable APK (on your PC with Flutter + Android SDK)

```bash
cd flutter_app

# 1. Fetch official MobileFaceNet ONNX model once (on PC, not on phone)
chmod +x scripts/fetch_models.sh
./scripts/fetch_models.sh

# 2. Fetch Flutter packages
flutter pub get

# 3. Run unit tests
flutter test

# 4. Build installable Android APK (strictly offline)
flutter build apk --release
# Output: build/app/outputs/flutter-apk/app-release.apk
```

Install on a connected Android phone:
```bash
adb install build/app/outputs/flutter-apk/app-release.apk
```

## Stage 2 (Waiting for Your Approval)
Full video frame extraction with free-storage check, grouping video frames by person, video slideshow from selected photos, run history, and Light default + Dark (`#0A0A0B` + amber `#D99B26`) theme toggle.
