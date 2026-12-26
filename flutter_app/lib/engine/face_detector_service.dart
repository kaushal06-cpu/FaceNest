import 'dart:io';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'face_alignment.dart';
import 'models.dart';

/// Fully offline on-device face detector backed by bundled ML Kit Face Detection.
/// Extracts bounding box, 5-point alignment landmarks, and head pose angles.
class OfflineFaceDetectorService {
  FaceDetector? _detector;

  void initialize() {
    _detector ??= FaceDetector(
      options: FaceDetectorOptions(
        performanceMode: FaceDetectorMode.accurate,
        enableLandmarks: true,
        enableContours: false,
        enableClassification: true,
        enableTracking: false,
        minFaceSize: 0.08,
      ),
    );
  }

  Future<List<RawDetectedFaceInput>> detectInFile(File imageFile) async {
    initialize();
    final inputImage = InputImage.fromFilePath(imageFile.path);
    final detected = await _detector!.processImage(inputImage);

    final results = <RawDetectedFaceInput>[];
    for (final face in detected) {
      final box = face.boundingBox;
      final bbox = <double>[
        box.left.toDouble(),
        box.top.toDouble(),
        box.width.toDouble(),
        box.height.toDouble(),
      ];

      final landmarks = _extractLandmarks5(face);
      final yaw = (face.headEulerAngleY ?? 0.0).abs();
      final pitch = (face.headEulerAngleX ?? 0.0).abs();

      // ML Kit does not expose a raw softmax detection score. We compute a
      // conservative confidence proxy from landmark completeness and pose angle
      // so unclear / partial faces naturally route to Review.
      double conf = landmarks != null ? 0.90 : 0.50;
      if (yaw > 35 || pitch > 30) conf -= 0.18;
      if (yaw > 50 || pitch > 40) conf -= 0.25;
      final eyeL = face.leftEyeOpenProbability;
      final eyeR = face.rightEyeOpenProbability;
      if (eyeL != null && eyeR != null && eyeL < 0.05 && eyeR < 0.05) {
        conf -= 0.10;
      }

      results.add(
        RawDetectedFaceInput(
          bbox: bbox,
          detScore: conf.clamp(0.1, 0.99),
          absYawDeg: yaw,
          absPitchDeg: pitch,
          landmarks: landmarks,
        ),
      );
    }
    return results;
  }

  /// Extracts 5 landmarks ordered in image coordinates (left-to-right for eyes
  /// and mouth corners) to match the ArcFace 112x112 reference template without
  /// accidental mirroring across Android/iOS cameras.
  FaceLandmarks5? _extractLandmarks5(Face face) {
    final eyeA = face.landmarks[FaceLandmarkType.leftEye]?.position;
    final eyeB = face.landmarks[FaceLandmarkType.rightEye]?.position;
    final nose = face.landmarks[FaceLandmarkType.noseBase]?.position;
    final mouthA = face.landmarks[FaceLandmarkType.leftMouth]?.position;
    final mouthB = face.landmarks[FaceLandmarkType.rightMouth]?.position;

    if (eyeA == null || eyeB == null || nose == null || mouthA == null || mouthB == null) {
      return null;
    }

    final leftEye = eyeA.x <= eyeB.x
        ? [eyeA.x.toDouble(), eyeA.y.toDouble()]
        : [eyeB.x.toDouble(), eyeB.y.toDouble()];
    final rightEye = eyeA.x <= eyeB.x
        ? [eyeB.x.toDouble(), eyeB.y.toDouble()]
        : [eyeA.x.toDouble(), eyeA.y.toDouble()];
    final mouthLeft = mouthA.x <= mouthB.x
        ? [mouthA.x.toDouble(), mouthA.y.toDouble()]
        : [mouthB.x.toDouble(), mouthB.y.toDouble()];
    final mouthRight = mouthA.x <= mouthB.x
        ? [mouthB.x.toDouble(), mouthB.y.toDouble()]
        : [mouthA.x.toDouble(), mouthA.y.toDouble()];

    return FaceLandmarks5(
      leftEye: leftEye,
      rightEye: rightEye,
      noseTip: [nose.x.toDouble(), nose.y.toDouble()],
      mouthLeft: mouthLeft,
      mouthRight: mouthRight,
    );
  }

  Future<void> dispose() async {
    await _detector?.close();
    _detector = null;
  }
}
