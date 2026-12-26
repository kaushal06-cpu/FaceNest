import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/services.dart' show rootBundle;
import 'package:onnxruntime/onnxruntime.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'clustering_engine.dart';
import 'models.dart';

/// Abstraction so a TFLite MobileFaceNet runner can be plugged in alongside ONNX
/// without changing the scanner, cache, or clustering layers.
abstract class FaceEmbedder {
  String get modelVersion;
  bool get isReady;
  Future<ModelAvailability> checkAvailability();
  Future<void> load();
  Future<List<double>> embedNchw112(Float32List nchwTensor);
  void dispose();
}

/// Offline MobileFaceNet embedder powered by ONNX Runtime (`w600k_mbf.onnx`).
/// Input:  [1, 3, 112, 112] float32 RGB normalized with (px - 127.5) / 128.0
/// Output: L2-normalized 512-d float vector.
///
/// Strictly refuses to generate fake embeddings when model weights are absent.
class OnnxMobileFaceNetEmbedder implements FaceEmbedder {
  static const List<String> _assetCandidates = [
    'assets/models/w600k_mbf.onnx',
    'assets/models/mobilefacenet.onnx',
  ];

  static const String _modelVersionTag = 'mbf-onnx-v1';

  OrtSession? _session;
  String? _inputName;
  String? _loadedFromPath;
  bool _envInitialized = false;

  @override
  String get modelVersion => _modelVersionTag;

  @override
  bool get isReady => _session != null && _inputName != null;

  @override
  Future<ModelAvailability> checkAvailability() async {
    // 1. Check bundled Flutter assets first (offline inside APK/IPA).
    for (final assetPath in _assetCandidates) {
      try {
        await rootBundle.load(assetPath);
        return ModelAvailability(
          ready: true,
          modelPath: assetPath,
          modelFormat: 'onnx',
          message: 'Bundled MobileFaceNet ready ($assetPath).',
        );
      } catch (_) {
        // Not bundled under this name; keep checking.
      }
    }

    // 2. Check app support directory (for manual sideloading during testing).
    try {
      final supportDir = await getApplicationSupportDirectory();
      for (final fileName in ['w600k_mbf.onnx', 'mobilefacenet.onnx']) {
        final candidate = File(p.join(supportDir.path, 'models', fileName));
        if (await candidate.exists() && await candidate.length() > 1024 * 1024) {
          return ModelAvailability(
            ready: true,
            modelPath: candidate.path,
            modelFormat: 'onnx',
            message: 'Local MobileFaceNet ready ($fileName).',
          );
        }
      }
    } catch (_) {
      // Ignore directory probe issues.
    }

    return const ModelAvailability(
      ready: false,
      message:
          'MobileFaceNet model missing. Place w600k_mbf.onnx (or mobilefacenet.onnx) '
          'in flutter_app/assets/models/ before building the APK, or sideload it into '
          'app support/models/. See flutter_app/assets/models/README.md.',
    );
  }

  @override
  Future<void> load() async {
    if (isReady) return;
    final availability = await checkAvailability();
    if (!availability.ready || availability.modelPath == null) {
      throw StateError(availability.message);
    }

    if (!_envInitialized) {
      OrtEnv.instance.init();
      _envInitialized = true;
    }

    final sessionOptions = OrtSessionOptions()
      ..setIntraOpNumThreads(2)
      ..setSessionGraphOptimizationLevel(GraphOptimizationLevel.ortEnableAll);

    final path = availability.modelPath!;
    if (path.startsWith('assets/')) {
      final raw = await rootBundle.load(path);
      final bytes = raw.buffer.asUint8List(raw.offsetInBytes, raw.lengthInBytes);
      _session = OrtSession.fromBuffer(bytes, sessionOptions);
    } else {
      _session = OrtSession.fromFile(File(path), sessionOptions);
    }

    if (_session!.inputNames.isEmpty) {
      dispose();
      throw StateError('ONNX model $path exposes no input tensors.');
    }
    _inputName = _session!.inputNames.first;
    _loadedFromPath = path;
  }

  String? get loadedFromPath => _loadedFromPath;

  @override
  Future<List<double>> embedNchw112(Float32List nchwTensor) async {
    if (!isReady) {
      await load();
    }
    final expectedLength = 1 * 3 * 112 * 112;
    if (nchwTensor.length != expectedLength) {
      throw ArgumentError(
        'Expected $expectedLength floats for [1,3,112,112], got ${nchwTensor.length}.',
      );
    }

    final inputOrt = OrtValueTensor.createTensorWithDataList(
      nchwTensor,
      const [1, 3, 112, 112],
    );
    final runOptions = OrtRunOptions();
    List<OrtValue?>? outputs;

    try {
      outputs = _session!.run(runOptions, {_inputName!: inputOrt});
      if (outputs.isEmpty || outputs.first == null) {
        throw StateError('MobileFaceNet returned an empty output tensor.');
      }
      final rawValue = outputs.first!.value;
      final flattened = _flattenDoubles(rawValue);
      if (flattened.isEmpty) {
        throw StateError('MobileFaceNet output vector was empty.');
      }
      return l2Normalize(flattened);
    } finally {
      inputOrt.release();
      runOptions.release();
      if (outputs != null) {
        for (final v in outputs) {
          v?.release();
        }
      }
    }
  }

  List<double> _flattenDoubles(dynamic value) {
    final out = <double>[];
    void walk(dynamic node) {
      if (node is num) {
        out.add(node.toDouble());
      } else if (node is List) {
        for (final item in node) {
          walk(item);
        }
      }
    }

    walk(value);
    return out;
  }

  @override
  void dispose() {
    _session?.release();
    _session = null;
    _inputName = null;
    _loadedFromPath = null;
    if (_envInitialized) {
      OrtEnv.instance.release();
      _envInitialized = false;
    }
  }
}
