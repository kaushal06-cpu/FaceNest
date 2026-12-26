# Offline MobileFaceNet Model

FaceNest does not bundle fake weights and never downloads models at runtime.
Place one of the following real ONNX models in this folder **before** running
`flutter build apk --release`:

- `w600k_mbf.onnx` (recommended — InsightFace ArcFace MobileFaceNet, ~13 MB, 112x112 NCHW RGB, 512-d embedding)
- `mobilefacenet.onnx` (compatible 112x112 NCHW RGB ONNX export)

Or fetch `w600k_mbf.onnx` once on your computer (not on the phone):

```bash
chmod +x scripts/fetch_models.sh
./scripts/fetch_models.sh
```

Once placed in `flutter_app/assets/models/`, Flutter bundles it inside the APK
so the app runs 100% offline with zero `INTERNET` permission.

> Note: Face detection + 5-point landmarks run offline via the bundled Android
> ML Kit Face Detection native library (`com.google.mlkit:face-detection`).
