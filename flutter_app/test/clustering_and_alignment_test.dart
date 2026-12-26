import 'dart:math' as math;
import 'package:flutter_test/flutter_test.dart';
import 'package:facenest/engine/clustering_engine.dart';
import 'package:facenest/engine/face_alignment.dart';
import 'package:facenest/engine/models.dart';

void main() {
  group('Face alignment similarity transform', () {
    test('recovers identity transform for template landmarks', () {
      final t = estimateSimilarityTransform(
        arcFaceTemplate112,
        arcFaceTemplate112,
      );
      expect(t[0], closeTo(1.0, 1e-6)); // a = cos(0)*s
      expect(t[1], closeTo(0.0, 1e-6)); // b = sin(0)*s
      expect(t[2], closeTo(0.0, 1e-6)); // tx
      expect(t[3], closeTo(0.0, 1e-6)); // ty
    });

    test('recovers scale, rotation, and translation accurately', () {
      const scale = 2.0;
      const angle = 0.25;
      const tx = 40.0;
      const ty = -18.0;
      final cosA = math.cos(angle) * scale;
      final sinA = math.sin(angle) * scale;

      final dst = arcFaceTemplate112.map((pt) {
        final x = pt[0];
        final y = pt[1];
        return [cosA * x - sinA * y + tx, sinA * x + cosA * y + ty];
      }).toList();

      final t = estimateSimilarityTransform(arcFaceTemplate112, dst);
      expect(t[0], closeTo(cosA, 1e-6));
      expect(t[1], closeTo(sinA, 1e-6));
      expect(t[2], closeTo(tx, 1e-6));
      expect(t[3], closeTo(ty, 1e-6));
    });
  });

  group('Clustering, Review, No Face, and group photos', () {
    List<double> basis(int idx, int dim) {
      final v = List<double>.filled(dim, 0.0);
      v[idx] = 1.0;
      return v;
    }

    test('routes clear faces, group photos, uncertain faces, no-face, and unreadable files', () {
      final p1Vec = basis(0, 8);
      final p2Vec = basis(1, 8);
      final unknownBlurVec = basis(2, 8);

      final records = [
        PhotoScanRecord(
          assetId: 'a1',
          sourcePath: '/p/a1.jpg',
          fileName: 'a1.jpg',
          modifiedSeconds: 100,
          byteSize: 1000,
          faces: [
            FaceItem(
              id: 'f1',
              assetId: 'a1',
              sourcePath: '/p/a1.jpg',
              fileName: 'a1.jpg',
              detScore: 0.92,
              blurScore: 140,
              faceSizePx: 140,
              bbox: const [0, 0, 140, 140],
              embedding: p1Vec,
            ),
          ],
        ),
        PhotoScanRecord(
          assetId: 'group1',
          sourcePath: '/p/group1.jpg',
          fileName: 'group1.jpg',
          modifiedSeconds: 101,
          byteSize: 1200,
          faces: [
            FaceItem(
              id: 'fg1',
              assetId: 'group1',
              sourcePath: '/p/group1.jpg',
              fileName: 'group1.jpg',
              detScore: 0.90,
              blurScore: 130,
              faceSizePx: 110,
              bbox: const [0, 0, 110, 110],
              embedding: p1Vec,
            ),
            FaceItem(
              id: 'fg2',
              assetId: 'group1',
              sourcePath: '/p/group1.jpg',
              fileName: 'group1.jpg',
              detScore: 0.89,
              blurScore: 128,
              faceSizePx: 110,
              bbox: const [120, 0, 110, 110],
              embedding: p2Vec,
            ),
          ],
        ),
        PhotoScanRecord(
          assetId: 'blur1',
          sourcePath: '/p/blur1.jpg',
          fileName: 'blur1.jpg',
          modifiedSeconds: 102,
          byteSize: 800,
          faces: [
            FaceItem(
              id: 'fb1',
              assetId: 'blur1',
              sourcePath: '/p/blur1.jpg',
              fileName: 'blur1.jpg',
              detScore: 0.72,
              blurScore: 22, // blurry -> Review
              faceSizePx: 90,
              bbox: const [0, 0, 90, 90],
              embedding: unknownBlurVec,
            ),
          ],
        ),
        const PhotoScanRecord(
          assetId: 'landscape',
          sourcePath: '/p/landscape.jpg',
          fileName: 'landscape.jpg',
          modifiedSeconds: 103,
          byteSize: 900,
          faces: [],
        ),
        const PhotoScanRecord(
          assetId: 'broken',
          sourcePath: '/p/broken.jpg',
          fileName: 'broken.jpg',
          modifiedSeconds: 104,
          byteSize: 0,
          faces: [],
          unreadable: true,
          errorMessage: 'Corrupt JPEG header',
        ),
      ];

      final outcome = clusterPhotoRecords(records: records, similarityThreshold: 0.45);
      expect(outcome.people.length, 2);
      expect(outcome.people[0].name, 'Person 1');
      expect(outcome.people[0].assetIds.toSet(), {'a1', 'group1'});
      expect(outcome.people[1].name, 'Person 2');
      expect(outcome.people[1].assetIds.toSet(), {'group1'});
      expect(outcome.reviewPhotos.map((e) => e.assetId), ['blur1']);
      expect(outcome.noFacePhotos.map((e) => e.assetId), ['landscape']);
      expect(outcome.unreadablePhotos.map((e) => e.assetId), ['broken']);
    });

    test('uniqueFileName prevents overwriting duplicate filenames', () {
      final used = <String>{};
      expect(uniqueFileName('IMG_001.jpg', used), 'IMG_001.jpg');
      expect(uniqueFileName('IMG_001.jpg', used), 'IMG_001 (1).jpg');
      expect(uniqueFileName('img_001.JPG', used), 'img_001 (2).JPG');
    });
  });
}
