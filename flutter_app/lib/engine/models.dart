import 'dart:typed_data';

/// Five facial landmarks in pixel coordinates of the upright (EXIF-baked) photo:
/// leftEye, rightEye, noseTip, mouthLeft, mouthRight.
class FaceLandmarks5 {
  final List<double> leftEye; // [x, y]
  final List<double> rightEye;
  final List<double> noseTip;
  final List<double> mouthLeft;
  final List<double> mouthRight;

  const FaceLandmarks5({
    required this.leftEye,
    required this.rightEye,
    required this.noseTip,
    required this.mouthLeft,
    required this.mouthRight,
  });

  List<List<double>> asList() =>
      [leftEye, rightEye, noseTip, mouthLeft, mouthRight];

  Map<String, dynamic> toJson() => {
        'le': leftEye,
        're': rightEye,
        'no': noseTip,
        'ml': mouthLeft,
        'mr': mouthRight,
      };
}

/// Detected + aligned face embedding stored in the SQLite cache.
class FaceItem {
  final String id;
  final String assetId;
  final String sourcePath;
  final String fileName;
  final double detScore;
  final double blurScore;
  final double faceSizePx;
  final double absYawDeg;
  final double absPitchDeg;
  final List<double> embedding;
  final List<double> bbox; // [left, top, width, height]

  const FaceItem({
    required this.id,
    required this.assetId,
    required this.sourcePath,
    required this.fileName,
    required this.detScore,
    required this.blurScore,
    required this.faceSizePx,
    required this.embedding,
    required this.bbox,
    this.absYawDeg = 0.0,
    this.absPitchDeg = 0.0,
  });

  /// Encodes the embedding as compact little-endian Float32 bytes for SQLite.
  Uint8List embeddingToBytes() {
    final data = Float32List.fromList(embedding);
    return data.buffer.asUint8List();
  }

  static List<double> embeddingFromBytes(Uint8List bytes) {
    final aligned = Uint8List.fromList(bytes);
    final floats = Float32List.view(aligned.buffer);
    return floats.map((e) => e.toDouble()).toList(growable: false);
  }
}

class PhotoScanRecord {
  final String assetId;
  final String sourcePath;
  final String fileName;
  final int modifiedSeconds;
  final int byteSize;
  final List<FaceItem> faces;
  final bool unreadable;
  final String? errorMessage;

  const PhotoScanRecord({
    required this.assetId,
    required this.sourcePath,
    required this.fileName,
    required this.modifiedSeconds,
    required this.byteSize,
    required this.faces,
    this.unreadable = false,
    this.errorMessage,
  });
}

class PersonGroup {
  final String id;
  final String name;
  final List<String> assetIds;
  final List<FaceItem> faces;
  final List<double> centroid;

  const PersonGroup({
    required this.id,
    required this.name,
    required this.assetIds,
    required this.faces,
    required this.centroid,
  });
}

class ClusterOutcome {
  final List<PersonGroup> people;
  final List<PhotoScanRecord> reviewPhotos;
  final List<PhotoScanRecord> noFacePhotos;
  final List<PhotoScanRecord> unreadablePhotos;
  final Map<String, PhotoScanRecord> recordsById;
  final double threshold;

  const ClusterOutcome({
    required this.people,
    required this.reviewPhotos,
    required this.noFacePhotos,
    required this.unreadablePhotos,
    required this.recordsById,
    required this.threshold,
  });

  int get totalPhotos => recordsById.length;
}

enum ScanPhase {
  idle,
  preparing,
  scanning,
  clustering,
  completed,
  cancelled,
  failed,
}

class ScanProgress {
  final ScanPhase phase;
  final int processed;
  final int total;
  final int cacheHits;
  final int failedCount;
  final String currentFile;
  final double elapsedSeconds;
  final double? etaSeconds;
  final String? message;

  const ScanProgress({
    required this.phase,
    required this.processed,
    required this.total,
    this.cacheHits = 0,
    this.failedCount = 0,
    this.currentFile = '',
    this.elapsedSeconds = 0,
    this.etaSeconds,
    this.message,
  });

  double get fraction => total == 0 ? 0 : (processed / total).clamp(0.0, 1.0);
}

class SaveOutcome {
  final Map<String, int> savedPerAlbum;
  final List<String> failedFiles;
  final int totalCopiesWritten;

  const SaveOutcome({
    required this.savedPerAlbum,
    required this.failedFiles,
    required this.totalCopiesWritten,
  });
}

class ModelAvailability {
  final bool ready;
  final String? modelPath;
  final String? modelFormat; // 'onnx'
  final String message;

  const ModelAvailability({
    required this.ready,
    required this.message,
    this.modelPath,
    this.modelFormat,
  });
}
