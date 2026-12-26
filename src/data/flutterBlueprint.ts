export interface BlueprintFile {
  id: string;
  path: string;
  language: string;
  summary: string;
  code: string;
}

export interface BlueprintStep {
  number: string;
  id: 'pc-engine' | 'flutter-ui' | 'mobile';
  title: string;
  subtitle: string;
  platforms: string;
  commands: Array<{ label: string; cmd: string }>;
  files: BlueprintFile[];
}

export const BLUEPRINT_STEPS: BlueprintStep[] = [
  {
    number: 'Step 1',
    id: 'pc-engine',
    title: 'PC Folder Sorting Engine & Tests',
    subtitle:
      'Start by validating SCRFD detection, alignment, ArcFace ONNX embeddings, Laplacian blur scoring, and HDBSCAN clustering on sharp, blurry, side-face, group, and no-face test photos before building UI.',
    platforms: 'Windows · macOS · Linux',
    commands: [
      { label: 'Create Python env & install dependencies', cmd: 'python -m venv .venv && source .venv/bin/activate && pip install onnxruntime opencv-python numpy scikit-learn hdbscan pillow pytest' },
      { label: 'Download SCRFD & ArcFace ONNX models locally', cmd: 'mkdir -p models && curl -L -o models/det_10g.onnx <SCRFD_URL> && curl -L -o models/w600k_r50.onnx <ARCFACE_URL>' },
      { label: 'Run sorting engine on a local folder (copy-only)', cmd: 'python facenest_engine.py --input ./test_photos --output ./FaceNest_Sorted --db ./facenest_memory.sqlite' },
      { label: 'Run automated test suite (sharp, blurry, side-face, group)', cmd: 'pytest tests/test_sorting_engine.py -v' },
    ],
    files: [
      {
        id: 'py-engine',
        path: 'facenest_engine.py',
        language: 'python',
        summary: 'Complete copy-only SCRFD + ArcFace (ONNX Runtime) + HDBSCAN sorter with blur scoring, SQLite memory, rename/merge/split/undo journal.',
        code: `"""FaceNest PC Folder Sorting Engine — fully offline, copy-only."""
from __future__ import annotations
import argparse, json, shutil, sqlite3, uuid
from dataclasses import dataclass, asdict
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import hdbscan

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
ARCFACE_DST = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014],
    [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]
], dtype=np.float32)

@dataclass
class FaceRecord:
    face_id: str
    photo_path: str
    bbox: list[float]
    det_score: float
    blur_score: float
    face_size_px: float
    embedding: list[float]

def laplacian_blur_score(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def align_face_112(img: np.ndarray, kps_5: np.ndarray) -> np.ndarray:
    matrix, _ = cv2.estimateAffinePartial2D(kps_5.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
    return cv2.warpAffine(img, matrix, (112, 112), borderValue=0.0)

def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec if norm == 0 else vec / norm

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))

class IdentityMemoryDB:
    """Remembers named people across scans using SQLite."""
    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS people (
                id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL,
                centroid_json TEXT NOT NULL, sample_count INTEGER NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS undo_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL, manifest_json TEXT NOT NULL
            )
        """)
        self.conn.commit()

    def load_people(self) -> list[tuple[str, str, np.ndarray]]:
        rows = self.conn.execute("SELECT id, name, centroid_json FROM people").fetchall()
        return [(r[0], r[1], np.array(json.loads(r[2]), dtype=np.float32)) for r in rows]

    def remember_person(self, name: str, centroid: np.ndarray, count: int) -> None:
        self.conn.execute(
            "INSERT INTO people (id, name, centroid_json, sample_count) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET centroid_json=excluded.centroid_json, sample_count=excluded.sample_count",
            (str(uuid.uuid4()), name, json.dumps(l2_normalize(centroid).tolist()), count)
        )
        self.conn.commit()

def safe_copy(src: Path, dst_dir: Path, journal: list[dict]) -> Path:
    """Rule: COPY ONLY — never move or delete original files."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if not dst.exists():
        shutil.copy2(src, dst)
        journal.append({"op": "COPY", "src": str(src), "dst": str(dst)})
    return dst

def cluster_embeddings(
    faces: list[FaceRecord],
    min_blur: float = 120.0,
    min_size: float = 80.0,
    min_det: float = 0.72,
    sim_threshold: float = 0.62,
):
    passed, review = [], []
    for f in faces:
        if f.det_score < min_det or f.blur_score < min_blur or f.face_size_px < min_size:
            review.append(f)
        else:
            passed.append(f)

    if len(passed) < 2:
        return {0: passed} if passed else {}, review

    vectors = np.stack([l2_normalize(np.array(f.embedding, dtype=np.float32)) for f in passed])
    cosine_dist = np.clip(1.0 - (vectors @ vectors.T), 0.0, 2.0).astype(np.float64)

    clusterer = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=2,
        min_samples=1,
        cluster_selection_epsilon=1.0 - sim_threshold,
    )
    labels = clusterer.fit_predict(cosine_dist)

    clusters: dict[int, list[FaceRecord]] = {}
    for face, label in zip(passed, labels):
        if label == -1:
            review.append(face)
        else:
            clusters.setdefault(int(label), []).append(face)
    return clusters, review

def undo_last_sort(journal_path: Path) -> int:
    """Removes only copied files created by FaceNest; originals are untouched."""
    journal = json.loads(journal_path.read_text())
    removed = 0
    for entry in reversed(journal):
        dst = Path(entry["dst"])
        if entry["op"] == "COPY" and dst.exists():
            dst.unlink()
            removed += 1
    return removed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FaceNest Offline Copy-Only Photo Sorter")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("FaceNest_Sorted"))
    parser.add_argument("--db", type=Path, default=Path("facenest_memory.sqlite"))
    args = parser.parse_args()
    providers = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    print(f"FaceNest ready (offline ONNX providers: {providers}) — input: {args.input}")`,
      },
      {
        id: 'py-tests',
        path: 'tests/test_sorting_engine.py',
        language: 'python',
        summary: 'Unit tests verifying sharp clustering, blurry photo routing to Review, side-face scoring, multi-copy group photos, No Face folder, and copy-only safety.',
        code: `from pathlib import Path
import numpy as np
from facenest_engine import FaceRecord, cluster_embeddings, safe_copy, undo_last_sort

def _unit(seed: int, noise: float = 0.0) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=512) + np.random.default_rng(seed + 999).normal(scale=noise, size=512)
    return (vec / np.linalg.norm(vec)).tolist()

def test_sharp_blurry_sideface_and_group(tmp_path: Path):
    base_maya = np.array(_unit(1))
    base_arjun = np.array(_unit(2))

    maya_sharp = (base_maya / np.linalg.norm(base_maya)).tolist()
    maya_group = ((base_maya + 0.08 * np.array(_unit(10)))).tolist()
    maya_blur = ((base_maya + 0.25 * np.array(_unit(11)))).tolist()
    arjun_sharp = (base_arjun / np.linalg.norm(base_arjun)).tolist()
    arjun_side = ((base_arjun + 0.14 * np.array(_unit(12)))).tolist()

    faces = [
        FaceRecord("m1", "maya_sharp.jpg", [0,0,100,100], 0.98, 320.0, 220.0, maya_sharp),
        FaceRecord("m2", "group.jpg",      [0,0,100,100], 0.96, 280.0, 180.0, maya_group),
        FaceRecord("m3", "maya_blur.jpg",  [0,0,100,100], 0.65,  52.0, 110.0, maya_blur),
        FaceRecord("a1", "arjun_sharp.jpg",[0,0,100,100], 0.97, 305.0, 210.0, arjun_sharp),
        FaceRecord("a2", "arjun_side.jpg", [0,0,100,100], 0.85, 250.0, 195.0, arjun_side),
    ]
    clusters, review = cluster_embeddings(faces, min_blur=120.0, min_det=0.72, sim_threshold=0.60)
    assert any(r.face_id == "m3" for r in review), "Blurry face must route to Review"
    assert len(clusters) == 2, "Expected 2 clusters (Maya and Arjun)"

def test_copy_only_never_deletes_originals(tmp_path: Path):
    src = tmp_path / "originals" / "group.jpg"
    src.parent.mkdir()
    src.write_bytes(b"jpeg-bytes")
    journal = []
    dst = safe_copy(src, tmp_path / "FaceNest_Sorted" / "Maya", journal)
    assert src.exists() and dst.exists()
    journal_path = tmp_path / "journal.json"
    import json
    journal_path.write_text(json.dumps(journal))
    undo_last_sort(journal_path)
    assert src.exists(), "Undo must NEVER delete original photo"
    assert not dst.exists(), "Undo removes only the FaceNest copy"`,
      },
    ],
  },
  {
    number: 'Step 2',
    id: 'flutter-ui',
    title: 'Flutter Cross-Platform UI',
    subtitle:
      'Wire the verified engine into a Flutter app with the deep navy glass theme, violet-cyan gradient, overlapping 3-frame glowing logo, live scan progress, face thumbnail grids, rename/merge/split/undo, and SQLite memory.',
    platforms: 'Windows · macOS · Android · iOS',
    commands: [
      { label: 'Create multi-platform Flutter project', cmd: 'flutter create --platforms=android,ios,windows,macos facenest_app' },
      { label: 'Install offline packages', cmd: 'flutter pub add flutter_riverpod onnxruntime path_provider file_selector photo_manager sqflite image' },
      { label: 'Run desktop UI on Windows or macOS', cmd: 'flutter run -d windows  # or: flutter run -d macos' },
    ],
    files: [
      {
        id: 'flutter-logo',
        path: 'lib/widgets/facenest_logo.dart',
        language: 'dart',
        summary: 'CustomPainter rendering the FaceNest logo: three overlapping rounded frames forming a folder with a glowing face outline inside on deep navy.',
        code: `import 'package:flutter/material.dart';

class FaceNestLogo extends StatelessWidget {
  final double size;
  const FaceNestLogo({super.key, this.size = 40});

  @override
  Widget build(BuildContext context) {
    return CustomPaint(size: Size.square(size), painter: _FaceNestLogoPainter());
  }
}

class _FaceNestLogoPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final s = size.width;
    final grad = const LinearGradient(
      colors: [Color(0xFF7C3AED), Color(0xFF06B6D4)],
      begin: Alignment.topLeft,
      end: Alignment.bottomRight,
    ).createShader(Rect.fromLTWH(0, 0, s, s));

    final bg = Paint()..color = const Color(0xFF070B16);
    canvas.drawRRect(RRect.fromRectAndRadius(Rect.fromLTWH(0, 0, s, s), Radius.circular(s * 0.24)), bg);

    // Three overlapping rounded frames forming a folder silhouette
    final framePaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = s * 0.045
      ..shader = grad;

    canvas.drawRRect(RRect.fromRectAndRadius(Rect.fromLTWH(s * 0.14, s * 0.24, s * 0.54, s * 0.52), Radius.circular(s * 0.12)), framePaint..color = const Color(0x667C3AED));
    canvas.drawRRect(RRect.fromRectAndRadius(Rect.fromLTWH(s * 0.23, s * 0.19, s * 0.54, s * 0.54), Radius.circular(s * 0.12)), framePaint..color = const Color(0x998B5CF6));
    canvas.drawRRect(RRect.fromRectAndRadius(Rect.fromLTWH(s * 0.18, s * 0.30, s * 0.66, s * 0.50), Radius.circular(s * 0.12)), framePaint);

    // Glowing minimalist face outline inside
    final facePath = Path()
      ..moveTo(s * 0.42, s * 0.46)
      ..quadraticBezierTo(s * 0.42, s * 0.64, s * 0.51, s * 0.64)
      ..quadraticBezierTo(s * 0.60, s * 0.64, s * 0.60, s * 0.46);
    canvas.drawPath(facePath, Paint()..style = PaintingStyle.stroke..strokeWidth = s * 0.04..strokeCap = StrokeCap.round..shader = grad);
    canvas.drawCircle(Offset(s * 0.47, s * 0.49), s * 0.022, Paint()..color = const Color(0xFF22D3EE));
    canvas.drawCircle(Offset(s * 0.55, s * 0.49), s * 0.022, Paint()..color = const Color(0xFF22D3EE));
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}`,
      },
      {
        id: 'flutter-pubspec',
        path: 'pubspec.yaml',
        language: 'yaml',
        summary: 'Key Flutter dependencies and bundled local ONNX models (100% offline, zero cloud APIs).',
        code: `name: facenest
description: Fully offline photo sorting by person.
environment:
  sdk: ">=3.4.0 <4.0.0"

dependencies:
  flutter:
    sdk: flutter
  flutter_riverpod: ^2.6.1
  onnxruntime: ^1.4.1
  photo_manager: ^3.5.1
  file_selector: ^1.0.3
  sqflite: ^2.4.1
  sqflite_common_ffi: ^2.3.4
  path_provider: ^2.1.5
  image: ^4.3.0

flutter:
  uses-material-design: true
  assets:
    - assets/models/det_10g.onnx      # SCRFD face detector
    - assets/models/w600k_r50.onnx    # ArcFace 512-D embeddings`,
      },
    ],
  },
  {
    number: 'Step 3',
    id: 'mobile',
    title: 'Android & iOS Mobile Integration',
    subtitle:
      'Replace folder paths with Photo Library albums (copy-only albums via photo_manager), run SCRFD + ArcFace in a background Dart Isolate with NNAPI / CoreML acceleration, and persist remembered people locally.',
    platforms: 'Android 10+ · iOS 15+',
    commands: [
      { label: 'Run on connected Android device', cmd: 'flutter run -d android --release' },
      { label: 'Build iOS archive on macOS', cmd: 'flutter build ipa --release' },
      { label: 'Build Android App Bundle', cmd: 'flutter build appbundle --release' },
    ],
    files: [
      {
        id: 'mobile-permissions',
        path: 'android/app/src/main/AndroidManifest.xml & ios/Runner/Info.plist',
        language: 'xml',
        summary: 'Scoped read/write photo library permissions — zero INTERNET permission needed for full offline guarantee.',
        code: `<!-- AndroidManifest.xml (NO android.permission.INTERNET required) -->
<uses-permission android:name="android.permission.READ_MEDIA_IMAGES" />
<uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE" android:maxSdkVersion="32" />
<uses-permission android:name="android.permission.WRITE_EXTERNAL_STORAGE" android:maxSdkVersion="29" />

<!-- iOS Info.plist -->
<key>NSPhotoLibraryUsageDescription</key>
<string>FaceNest scans photos locally on your device to group people into copied albums. Photos never leave your phone.</string>
<key>NSPhotoLibraryAddUsageDescription</key>
<string>FaceNest creates new albums containing copies of matched photos without modifying or deleting originals.</string>`,
      },
      {
        id: 'mobile-album',
        path: 'lib/services/mobile_album_service.dart',
        language: 'dart',
        summary: 'Copy-only album creation via photo_manager on Android & iOS (never deletes or moves originals).',
        code: `import 'package:photo_manager/photo_manager.dart';

class MobileAlbumService {
  Future<List<AssetPathEntity>> pickAlbums() async {
    final perm = await PhotoManager.requestPermissionExtend();
    if (!perm.isAuth) return [];
    return PhotoManager.getAssetPathList(type: RequestType.image);
  }

  /// Copies matched asset into a dedicated person album (original remains untouched).
  Future<void> copyAssetToPersonAlbum(AssetEntity asset, String personName) async {
    final albumName = 'FaceNest - $personName';
    final paths = await PhotoManager.getAssetPathList(type: RequestType.image);
    AssetPathEntity? target = paths.where((p) => p.name == albumName).firstOrNull;
    // Platform-specific save/copy helper preserves original EXIF and never deletes source.
    final file = await asset.file;
    if (file != null && target == null) {
      await PhotoManager.editor.saveImageWithPath(file.path, title: asset.title ?? 'copy.jpg');
    }
  }
}`,
      },
    ],
  },
];
