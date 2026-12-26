import 'dart:async';
import 'dart:isolate';
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'package:photo_manager/photo_manager.dart';
import 'clustering_engine.dart';
import 'face_alignment.dart';
import 'face_detector_service.dart';
import 'mobilefacenet_embedder.dart';
import 'models.dart';
import 'scan_cache_db.dart';

class _ClusterRequest {
  final List<PhotoScanRecord> records;
  final double threshold;

  const _ClusterRequest({required this.records, required this.threshold});
}

ClusterOutcome _runClusterInIsolate(_ClusterRequest req) {
  return clusterPhotoRecords(
    records: req.records,
    similarityThreshold: req.threshold,
  );
}

/// Coordinates offline scanning of user-selected photos with:
/// - SQLite caching (rescans skip unchanged photos immediately)
/// - Background isolate decoding, EXIF baking, 5-point alignment, and blur scoring
/// - Native offline ML Kit face detection + MobileFaceNet ONNX embeddings
/// - Cooperative cancellation and live progress/ETA updates
class ScanController extends ChangeNotifier {
  final OfflineFaceDetectorService _detector;
  final FaceEmbedder _embedder;
  final ScanCacheDb _cache;

  bool _cancelRequested = false;
  bool _scanning = false;
  ScanProgress _progress = const ScanProgress(
    phase: ScanPhase.idle,
    processed: 0,
    total: 0,
  );
  ClusterOutcome? _lastOutcome;
  List<PhotoScanRecord> _lastRecords = const [];
  ModelAvailability _modelStatus = const ModelAvailability(
    ready: false,
    message: 'Checking local MobileFaceNet model...',
  );

  ScanController({
    OfflineFaceDetectorService? detector,
    FaceEmbedder? embedder,
    ScanCacheDb? cache,
  })  : _detector = detector ?? OfflineFaceDetectorService(),
        _embedder = embedder ?? OnnxMobileFaceNetEmbedder(),
        _cache = cache ?? ScanCacheDb();

  bool get isScanning => _scanning;
  ScanProgress get progress => _progress;
  ClusterOutcome? get lastOutcome => _lastOutcome;
  ModelAvailability get modelStatus => _modelStatus;

  Future<ModelAvailability> checkModel() async {
    _modelStatus = await _embedder.checkAvailability();
    notifyListeners();
    return _modelStatus;
  }

  Future<int> getCachedPhotoCount() => _cache.cachedPhotoCount();

  Future<void> clearCache() async {
    await _cache.clearAll();
    notifyListeners();
  }

  void cancelScan() {
    if (!_scanning) return;
    _cancelRequested = true;
    _progress = ScanProgress(
      phase: _progress.phase,
      processed: _progress.processed,
      total: _progress.total,
      cacheHits: _progress.cacheHits,
      failedCount: _progress.failedCount,
      currentFile: _progress.currentFile,
      elapsedSeconds: _progress.elapsedSeconds,
      etaSeconds: _progress.etaSeconds,
      message: 'Cancelling after current photo...',
    );
    notifyListeners();
  }

  Future<ClusterOutcome?> scanSelectedAssets({
    required List<AssetEntity> assets,
    double similarityThreshold = 0.45,
  }) async {
    if (_scanning || assets.isEmpty) return null;

    _scanning = true;
    _cancelRequested = false;
    _lastOutcome = null;
    final stopwatch = Stopwatch()..start();

    _emit(
      ScanProgress(
        phase: ScanPhase.preparing,
        processed: 0,
        total: assets.length,
        message: 'Loading offline face models...',
      ),
    );

    try {
      final availability = await checkModel();
      if (!availability.ready) {
        _emit(
          ScanProgress(
            phase: ScanPhase.failed,
            processed: 0,
            total: assets.length,
            message: availability.message,
          ),
        );
        return null;
      }

      await _embedder.load();
      _detector.initialize();

      final records = <PhotoScanRecord>[];
      var cacheHits = 0;
      var failedCount = 0;
      var newDecodedCount = 0;
      var decodeElapsedSec = 0.0;

      for (var i = 0; i < assets.length; i++) {
        if (_cancelRequested) {
          _emit(
            ScanProgress(
              phase: ScanPhase.cancelled,
              processed: i,
              total: assets.length,
              cacheHits: cacheHits,
              failedCount: failedCount,
              elapsedSeconds: stopwatch.elapsedMilliseconds / 1000.0,
              message: 'Scan cancelled. ${records.length} scanned photos are cached.',
            ),
          );
          return null;
        }

        final asset = assets[i];
        final displayName = asset.title ?? 'photo_${i + 1}.jpg';
        final modSeconds = asset.modifiedDateSecond ??
            (asset.modifiedDateTime.millisecondsSinceEpoch ~/ 1000);

        final eta = newDecodedCount >= 2 && (assets.length - i) > 0
            ? (decodeElapsedSec / newDecodedCount) * (assets.length - i)
            : null;

        _emit(
          ScanProgress(
            phase: ScanPhase.scanning,
            processed: i,
            total: assets.length,
            cacheHits: cacheHits,
            failedCount: failedCount,
            currentFile: displayName,
            elapsedSeconds: stopwatch.elapsedMilliseconds / 1000.0,
            etaSeconds: eta,
            message: 'Scanning ${i + 1} of ${assets.length}',
          ),
        );

        // Give the UI thread a frame slice to repaint progress & accept cancel taps.
        await Future<void>.delayed(const Duration(milliseconds: 1));

        final file = await asset.originFile;
        if (file == null || !await file.exists()) {
          failedCount++;
          records.add(
            PhotoScanRecord(
              assetId: asset.id,
              sourcePath: '',
              fileName: displayName,
              modifiedSeconds: modSeconds,
              byteSize: 0,
              faces: const [],
              unreadable: true,
              errorMessage: 'Original file could not be accessed.',
            ),
          );
          continue;
        }

        final byteSize = await file.length();
        final cached = await _cache.getCachedRecord(
          assetId: asset.id,
          modifiedSeconds: modSeconds,
          byteSize: byteSize,
          modelVersion: _embedder.modelVersion,
        );

        if (cached != null) {
          cacheHits++;
          if (cached.unreadable) failedCount++;
          records.add(cached);
          continue;
        }

        final itemTimer = Stopwatch()..start();
        try {
          final detected = await _detector.detectInFile(file);
          if (_cancelRequested) continue;

          final faceItems = <FaceItem>[];
          if (detected.isNotEmpty) {
            final bytes = await file.readAsBytes();
            final prepared = await Isolate.run(
              () => prepareFaceCropsInIsolate(
                PrepareFacesRequest(fileBytes: bytes, faces: detected),
              ),
            );

            for (var fi = 0; fi < prepared.length; fi++) {
              if (_cancelRequested) break;
              final crop = prepared[fi];
              final embedding = await _embedder.embedNchw112(crop.nchwTensor);
              final idSeed = '${asset.id}:$fi:${crop.bbox.join(",")}';
              final faceId = sha1.convert(idSeed.codeUnits).toString().substring(0, 16);

              faceItems.add(
                FaceItem(
                  id: faceId,
                  assetId: asset.id,
                  sourcePath: file.path,
                  fileName: p.basename(file.path),
                  detScore: crop.detScore,
                  blurScore: crop.blurScore,
                  faceSizePx: crop.faceSizePx,
                  absYawDeg: crop.absYawDeg,
                  absPitchDeg: crop.absPitchDeg,
                  bbox: crop.bbox,
                  embedding: embedding,
                ),
              );
            }
          }

          if (_cancelRequested) continue;

          final rec = PhotoScanRecord(
            assetId: asset.id,
            sourcePath: file.path,
            fileName: p.basename(file.path),
            modifiedSeconds: modSeconds,
            byteSize: byteSize,
            faces: faceItems,
          );
          await _cache.putRecord(rec, _embedder.modelVersion);
          records.add(rec);
        } catch (err) {
          failedCount++;
          final rec = PhotoScanRecord(
            assetId: asset.id,
            sourcePath: file.path,
            fileName: p.basename(file.path),
            modifiedSeconds: modSeconds,
            byteSize: byteSize,
            faces: const [],
            unreadable: true,
            errorMessage: err.toString(),
          );
          await _cache.putRecord(rec, _embedder.modelVersion);
          records.add(rec);
        } finally {
          itemTimer.stop();
          newDecodedCount++;
          decodeElapsedSec += itemTimer.elapsedMilliseconds / 1000.0;
        }
      }

      if (_cancelRequested) {
        _emit(
          ScanProgress(
            phase: ScanPhase.cancelled,
            processed: records.length,
            total: assets.length,
            cacheHits: cacheHits,
            failedCount: failedCount,
            elapsedSeconds: stopwatch.elapsedMilliseconds / 1000.0,
            message: 'Scan cancelled. ${records.length} scanned photos are cached.',
          ),
        );
        return null;
      }

      _emit(
        ScanProgress(
          phase: ScanPhase.clustering,
          processed: assets.length,
          total: assets.length,
          cacheHits: cacheHits,
          failedCount: failedCount,
          elapsedSeconds: stopwatch.elapsedMilliseconds / 1000.0,
          message: 'Grouping faces by person...',
        ),
      );

      _lastRecords = records;
      final outcome = await Isolate.run(
        () => _runClusterInIsolate(
          _ClusterRequest(records: records, threshold: similarityThreshold),
        ),
      );
      _lastOutcome = outcome;

      _emit(
        ScanProgress(
          phase: ScanPhase.completed,
          processed: assets.length,
          total: assets.length,
          cacheHits: cacheHits,
          failedCount: failedCount,
          elapsedSeconds: stopwatch.elapsedMilliseconds / 1000.0,
          message:
              'Done: ${outcome.people.length} people, ${outcome.reviewPhotos.length} Review, '
              '${outcome.noFacePhotos.length} No Face ($cacheHits from cache).',
        ),
      );
      return outcome;
    } catch (err) {
      _emit(
        ScanProgress(
          phase: ScanPhase.failed,
          processed: _progress.processed,
          total: assets.length,
          elapsedSeconds: stopwatch.elapsedMilliseconds / 1000.0,
          message: 'Scan failed: $err',
        ),
      );
      return null;
    } finally {
      stopwatch.stop();
      _scanning = false;
      notifyListeners();
    }
  }

  /// Regroups the last scanned photos immediately without re-running detection.
  Future<ClusterOutcome?> regroup(double newThreshold) async {
    if (_lastRecords.isEmpty) return null;
    final outcome = await Isolate.run(
      () => _runClusterInIsolate(
        _ClusterRequest(records: _lastRecords, threshold: newThreshold),
      ),
    );
    _lastOutcome = outcome;
    notifyListeners();
    return outcome;
  }

  void _emit(ScanProgress next) {
    _progress = next;
    notifyListeners();
  }

  @override
  void dispose() {
    _cancelRequested = true;
    _detector.dispose();
    _embedder.dispose();
    _cache.close();
    super.dispose();
  }
}
