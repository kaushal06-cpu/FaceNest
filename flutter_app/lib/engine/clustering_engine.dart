import 'dart:io';
import 'dart:math' as math;
import 'package:path/path.dart' as p;
import 'models.dart';

List<double> l2Normalize(List<double> v) {
  double sumSq = 0;
  for (final x in v) {
    sumSq += x * x;
  }
  final norm = math.sqrt(sumSq);
  if (norm == 0) return List<double>.filled(v.length, 0);
  return v.map((x) => x / norm).toList(growable: false);
}

double cosineSimilarity(List<double> a, List<double> b) {
  final n = math.min(a.length, b.length);
  if (n == 0) return 0;
  double dot = 0, na = 0, nb = 0;
  for (var i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  final denom = math.sqrt(na) * math.sqrt(nb);
  return denom == 0 ? 0 : (dot / denom).clamp(-1.0, 1.0);
}

List<double> meanEmbedding(List<List<double>> vectors) {
  if (vectors.isEmpty) return const [];
  final dim = vectors.first.length;
  final acc = List<double>.filled(dim, 0);
  for (final v in vectors) {
    for (var i = 0; i < dim; i++) {
      acc[i] += v[i];
    }
  }
  return l2Normalize(acc);
}

/// Evaluates whether a face is reliable enough to seed a new person cluster.
/// Blurry, tiny, steep-angle, or low-confidence faces are marked uncertain and
/// routed to Review instead of creating bad clusters.
bool isClearFace(
  FaceItem face, {
  double minDetScore = 0.60,
  double minBlurScore = 65.0,
  double minFaceSizePx = 56.0,
  double maxAbsYawDeg = 42.0,
  double maxAbsPitchDeg = 35.0,
}) {
  return face.detScore >= minDetScore &&
      face.blurScore >= minBlurScore &&
      face.faceSizePx >= minFaceSizePx &&
      face.absYawDeg <= maxAbsYawDeg &&
      face.absPitchDeg <= maxAbsPitchDeg;
}

/// Clusters scanned photo records into:
/// - `Person 1`, `Person 2`, ... (a person seen once still gets an album)
/// - `Review` (photos containing unclear/blurry/tiny/side faces that couldn't
///   confidently join an existing person)
/// - `No Face` (readable photos with zero detected faces)
/// - `unreadablePhotos` (corrupt/unsupported files reported honestly)
///
/// Group photos appear in EVERY matching person's album (deduplicated per person).
ClusterOutcome clusterPhotoRecords({
  required List<PhotoScanRecord> records,
  double similarityThreshold = 0.45,
  double weakMatchThreshold = 0.35,
  double minDetScore = 0.60,
  double minBlurScore = 65.0,
  double minFaceSizePx = 56.0,
  double maxAbsYawDeg = 42.0,
  double maxAbsPitchDeg = 35.0,
}) {
  final recordsById = <String, PhotoScanRecord>{};
  final clearFaces = <FaceItem>[];
  final uncertainFaces = <FaceItem>[];
  final noFacePhotos = <PhotoScanRecord>[];
  final unreadablePhotos = <PhotoScanRecord>[];

  for (final rec in records) {
    recordsById[rec.assetId] = rec;
    if (rec.unreadable) {
      unreadablePhotos.add(rec);
      continue;
    }
    if (rec.faces.isEmpty) {
      noFacePhotos.add(rec);
      continue;
    }
    for (final f in rec.faces) {
      if (isClearFace(
        f,
        minDetScore: minDetScore,
        minBlurScore: minBlurScore,
        minFaceSizePx: minFaceSizePx,
        maxAbsYawDeg: maxAbsYawDeg,
        maxAbsPitchDeg: maxAbsPitchDeg,
      )) {
        clearFaces.add(f);
      } else {
        uncertainFaces.add(f);
      }
    }
  }

  // Sharpest, largest, highest-confidence faces seed clusters first.
  clearFaces.sort((a, b) {
    final scoreA = a.detScore * math.min(a.blurScore, 200.0) * math.min(a.faceSizePx, 240.0);
    final scoreB = b.detScore * math.min(b.blurScore, 200.0) * math.min(b.faceSizePx, 240.0);
    return scoreB.compareTo(scoreA);
  });

  final buckets = <List<FaceItem>>[];
  final centroids = <List<double>>[];

  for (final face in clearFaces) {
    final vec = l2Normalize(face.embedding);
    var bestIdx = -1;
    var bestSim = -1.0;
    for (var i = 0; i < centroids.length; i++) {
      final sim = cosineSimilarity(vec, centroids[i]);
      if (sim > bestSim) {
        bestSim = sim;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestSim >= similarityThreshold) {
      buckets[bestIdx].add(face);
      centroids[bestIdx] = meanEmbedding(buckets[bestIdx].map((e) => e.embedding).toList());
    } else {
      buckets.add([face]);
      centroids.add(vec);
    }
  }

  // Uncertain faces may ONLY join an existing strong cluster if they clearly match;
  // otherwise their photo is placed in Review.
  final reviewAssetIds = <String>{};
  for (final face in uncertainFaces) {
    final vec = l2Normalize(face.embedding);
    var bestIdx = -1;
    var bestSim = -1.0;
    for (var i = 0; i < centroids.length; i++) {
      final sim = cosineSimilarity(vec, centroids[i]);
      if (sim > bestSim) {
        bestSim = sim;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestSim >= math.max(similarityThreshold, weakMatchThreshold)) {
      buckets[bestIdx].add(face);
    } else {
      reviewAssetIds.add(face.assetId);
    }
  }

  final people = <PersonGroup>[];
  for (var i = 0; i < buckets.length; i++) {
    final seenAssets = <String>{};
    final orderedAssets = <String>[];
    for (final f in buckets[i]) {
      if (seenAssets.add(f.assetId)) {
        orderedAssets.add(f.assetId);
      }
    }
    people.add(
      PersonGroup(
        id: 'person-${i + 1}',
        name: 'Person ${i + 1}',
        assetIds: orderedAssets,
        faces: buckets[i],
        centroid: centroids[i],
      ),
    );
  }

  // Sort albums with the most photos first, keeping deterministic numbering.
  people.sort((a, b) => b.assetIds.length.compareTo(a.assetIds.length));
  final numbered = <PersonGroup>[];
  for (var i = 0; i < people.length; i++) {
    final g = people[i];
    numbered.add(
      PersonGroup(
        id: 'person-${i + 1}',
        name: 'Person ${i + 1}',
        assetIds: g.assetIds,
        faces: g.faces,
        centroid: g.centroid,
      ),
    );
  }

  final reviewPhotos = reviewAssetIds
      .map((id) => recordsById[id])
      .whereType<PhotoScanRecord>()
      .toList();

  return ClusterOutcome(
    people: numbered,
    reviewPhotos: reviewPhotos,
    noFacePhotos: noFacePhotos,
    unreadablePhotos: unreadablePhotos,
    recordsById: recordsById,
    threshold: similarityThreshold,
  );
}

/// Never skips duplicate filenames: appends ' (1)', ' (2)', etc.
Future<String> copyWithoutOverwriting(String sourcePath, String destinationDir) async {
  final dir = Directory(destinationDir);
  if (!await dir.exists()) {
    await dir.create(recursive: true);
  }
  final name = p.basename(sourcePath);
  final stem = p.basenameWithoutExtension(name);
  final ext = p.extension(name);

  var candidate = p.join(destinationDir, name);
  var index = 1;
  while (await File(candidate).exists()) {
    candidate = p.join(destinationDir, '$stem ($index)$ext');
    index++;
  }
  await File(sourcePath).copy(candidate);
  return candidate;
}

/// Ensures unique filenames inside a target MediaStore album folder.
String uniqueFileName(String originalName, Set<String> usedLower) {
  final cleanBase = originalName.trim().isEmpty ? 'photo.jpg' : originalName.trim();
  final stem = p.basenameWithoutExtension(cleanBase);
  final ext = p.extension(cleanBase).isEmpty ? '.jpg' : p.extension(cleanBase);

  var candidate = '$stem$ext';
  var idx = 1;
  while (usedLower.contains(candidate.toLowerCase())) {
    candidate = '$stem ($idx)$ext';
    idx++;
  }
  usedLower.add(candidate.toLowerCase());
  return candidate;
}
