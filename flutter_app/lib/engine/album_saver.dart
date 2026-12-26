import 'dart:io';
import 'package:photo_manager/photo_manager.dart';
import 'clustering_engine.dart';
import 'models.dart';

/// Saves sorted photo copies into real device albums:
///   - Android: `Pictures/FaceNest/Person 1`, `Person 2`, `Review`, `No Face`
///   - iOS: Photos albums named `FaceNest - Person 1`, `Review`, `No Face`
///
/// Strictly copy-only: originals are never moved, modified, or deleted.
class AlbumSaver {
  static const String androidRootFolder = 'Pictures/FaceNest';
  static const String iosAlbumPrefix = 'FaceNest';

  /// Excludes albums created by FaceNest so rescans never duplicate sorted copies.
  static bool isFaceNestOutputAlbum(AssetPathEntity album) {
    final lower = album.name.trim().toLowerCase();
    return lower == 'facenest' ||
        lower.startsWith('facenest -') ||
        lower.startsWith('facenest_');
  }

  Future<SaveOutcome> saveClusterOutcome({
    required ClusterOutcome outcome,
    void Function(String albumName, int saved, int total)? onProgress,
  }) async {
    final jobs = <MapEntry<String, List<PhotoScanRecord>>>[];

    for (final person in outcome.people) {
      final list = person.assetIds
          .map((id) => outcome.recordsById[id])
          .whereType<PhotoScanRecord>()
          .toList();
      if (list.isNotEmpty) {
        jobs.add(MapEntry(person.name, list));
      }
    }
    if (outcome.reviewPhotos.isNotEmpty) {
      jobs.add(MapEntry('Review', outcome.reviewPhotos));
    }
    if (outcome.noFacePhotos.isNotEmpty) {
      jobs.add(MapEntry('No Face', outcome.noFacePhotos));
    }

    final totalFiles = jobs.fold<int>(0, (acc, e) => acc + e.value.length);
    var savedTotal = 0;
    final savedPerAlbum = <String, int>{};
    final failedFiles = <String>[];

    for (final entry in jobs) {
      final albumName = entry.key;
      final photos = entry.value;
      final usedNames = <String>{};
      var albumSaved = 0;

      AssetPathEntity? iosAlbum;
      if (Platform.isIOS) {
        final targetName = '$iosAlbumPrefix - $albumName';
        iosAlbum = await PhotoManager.editor.darwin.createAlbum(targetName);
      }

      for (final rec in photos) {
        onProgress?.call(albumName, savedTotal, totalFiles);
        if (rec.sourcePath.isEmpty) {
          failedFiles.add(rec.fileName);
          continue;
        }
        final srcFile = File(rec.sourcePath);
        if (!await srcFile.exists()) {
          failedFiles.add(rec.fileName);
          continue;
        }

        final safeName = uniqueFileName(rec.fileName, usedNames);

        try {
          if (Platform.isAndroid) {
            await PhotoManager.editor.saveImageWithPath(
              srcFile.path,
              title: safeName,
              relativePath: '$androidRootFolder/$albumName',
            );
            albumSaved++;
            savedTotal++;
          } else if (Platform.isIOS) {
            final savedAsset = await PhotoManager.editor.saveImageWithPath(
              srcFile.path,
              title: safeName,
            );
            if (iosAlbum != null) {
              await PhotoManager.editor.copyAssetToPath(
                asset: savedAsset,
                pathEntity: iosAlbum,
              );
            }
            albumSaved++;
            savedTotal++;
          } else {
            // Desktop fallback copy without deleting originals.
            failedFiles.add(rec.fileName);
          }
        } catch (_) {
          failedFiles.add(rec.fileName);
        }
      }

      savedPerAlbum[albumName] = albumSaved;
      onProgress?.call(albumName, savedTotal, totalFiles);
    }

    return SaveOutcome(
      savedPerAlbum: savedPerAlbum,
      failedFiles: failedFiles,
      totalCopiesWritten: savedTotal,
    );
  }
}
