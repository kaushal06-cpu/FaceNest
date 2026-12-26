import 'dart:typed_data';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:sqflite/sqflite.dart';
import 'models.dart';

/// Persistent local SQLite cache storing face embeddings per photo so rescans
/// skip unchanged images completely (no re-decoding or re-running inference).
class ScanCacheDb {
  static const int _schemaVersion = 1;
  static const String _dbName = 'facenest_cache.db';

  Database? _db;

  Future<Database> _open() async {
    if (_db != null) return _db!;
    final supportDir = await getApplicationSupportDirectory();
    final dbPath = p.join(supportDir.path, _dbName);
    _db = await openDatabase(
      dbPath,
      version: _schemaVersion,
      onCreate: (db, version) async {
        await db.execute('''
          CREATE TABLE photo_cache (
            asset_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            file_name TEXT NOT NULL,
            modified_seconds INTEGER NOT NULL,
            byte_size INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            unreadable INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            scanned_at INTEGER NOT NULL
          )
        ''');
        await db.execute('''
          CREATE TABLE face_cache (
            face_id TEXT PRIMARY KEY,
            asset_id TEXT NOT NULL,
            det_score REAL NOT NULL,
            blur_score REAL NOT NULL,
            face_size_px REAL NOT NULL,
            abs_yaw_deg REAL NOT NULL,
            abs_pitch_deg REAL NOT NULL,
            bbox_l REAL NOT NULL,
            bbox_t REAL NOT NULL,
            bbox_w REAL NOT NULL,
            bbox_h REAL NOT NULL,
            embedding BLOB NOT NULL,
            FOREIGN KEY (asset_id) REFERENCES photo_cache(asset_id) ON DELETE CASCADE
          )
        ''');
        await db.execute(
          'CREATE INDEX idx_face_cache_asset ON face_cache(asset_id)',
        );
      },
      onConfigure: (db) async {
        await db.execute('PRAGMA foreign_keys = ON');
      },
    );
    return _db!;
  }

  Future<PhotoScanRecord?> getCachedRecord({
    required String assetId,
    required int modifiedSeconds,
    required int byteSize,
    required String modelVersion,
  }) async {
    final db = await _open();
    final rows = await db.query(
      'photo_cache',
      where:
          'asset_id = ? AND modified_seconds = ? AND byte_size = ? AND model_version = ?',
      whereArgs: [assetId, modifiedSeconds, byteSize, modelVersion],
      limit: 1,
    );
    if (rows.isEmpty) return null;

    final photo = rows.first;
    final faceRows = await db.query(
      'face_cache',
      where: 'asset_id = ?',
      whereArgs: [assetId],
    );

    final faces = faceRows.map((fr) {
      final rawBlob = fr['embedding'] as Uint8List;
      return FaceItem(
        id: fr['face_id'] as String,
        assetId: assetId,
        sourcePath: photo['source_path'] as String,
        fileName: photo['file_name'] as String,
        detScore: (fr['det_score'] as num).toDouble(),
        blurScore: (fr['blur_score'] as num).toDouble(),
        faceSizePx: (fr['face_size_px'] as num).toDouble(),
        absYawDeg: (fr['abs_yaw_deg'] as num).toDouble(),
        absPitchDeg: (fr['abs_pitch_deg'] as num).toDouble(),
        bbox: [
          (fr['bbox_l'] as num).toDouble(),
          (fr['bbox_t'] as num).toDouble(),
          (fr['bbox_w'] as num).toDouble(),
          (fr['bbox_h'] as num).toDouble(),
        ],
        embedding: FaceItem.embeddingFromBytes(rawBlob),
      );
    }).toList(growable: false);

    return PhotoScanRecord(
      assetId: assetId,
      sourcePath: photo['source_path'] as String,
      fileName: photo['file_name'] as String,
      modifiedSeconds: modifiedSeconds,
      byteSize: byteSize,
      faces: faces,
      unreadable: (photo['unreadable'] as int) == 1,
      errorMessage: photo['error_message'] as String?,
    );
  }

  Future<void> putRecord(PhotoScanRecord record, String modelVersion) async {
    final db = await _open();
    await db.transaction((txn) async {
      await txn.delete('face_cache', where: 'asset_id = ?', whereArgs: [record.assetId]);
      await txn.insert(
        'photo_cache',
        {
          'asset_id': record.assetId,
          'source_path': record.sourcePath,
          'file_name': record.fileName,
          'modified_seconds': record.modifiedSeconds,
          'byte_size': record.byteSize,
          'model_version': modelVersion,
          'unreadable': record.unreadable ? 1 : 0,
          'error_message': record.errorMessage,
          'scanned_at': DateTime.now().millisecondsSinceEpoch,
        },
        conflictAlgorithm: ConflictAlgorithm.replace,
      );

      for (final f in record.faces) {
        await txn.insert(
          'face_cache',
          {
            'face_id': f.id,
            'asset_id': record.assetId,
            'det_score': f.detScore,
            'blur_score': f.blurScore,
            'face_size_px': f.faceSizePx,
            'abs_yaw_deg': f.absYawDeg,
            'abs_pitch_deg': f.absPitchDeg,
            'bbox_l': f.bbox[0],
            'bbox_t': f.bbox[1],
            'bbox_w': f.bbox[2],
            'bbox_h': f.bbox[3],
            'embedding': f.embeddingToBytes(),
          },
          conflictAlgorithm: ConflictAlgorithm.replace,
        );
      }
    });
  }

  Future<int> cachedPhotoCount() async {
    final db = await _open();
    final res = await db.rawQuery('SELECT COUNT(*) AS cnt FROM photo_cache');
    return Sqflite.firstIntValue(res) ?? 0;
  }

  Future<void> clearAll() async {
    final db = await _open();
    await db.transaction((txn) async {
      await txn.delete('face_cache');
      await txn.delete('photo_cache');
    });
  }

  Future<void> close() async {
    await _db?.close();
    _db = null;
  }
}
