import 'dart:io';
import 'dart:math' as math;
import 'package:path/path.dart' as p;

class FaceItem {
  final String id;
  final String sourcePath;
  final double detScore;
  final double blurScore;
  final double faceSizePx;
  final List<double> embedding;

  const FaceItem({
    required this.id,
    required this.sourcePath,
    required this.detScore,
    required this.blurScore,
    required this.faceSizePx,
    required this.embedding,
  });
}

class PersonGroup {
  final String id;
  final String name;
  final bool isNamed;
  final List<String> faceIds;
  final List<double> centroid;

  const PersonGroup({
    required this.id,
    required this.name,
    required this.isNamed,
    required this.faceIds,
    required this.centroid,
  });

  PersonGroup copyWith({
    String? name,
    bool? isNamed,
    List<String>? faceIds,
    List<double>? centroid,
  }) =>
      PersonGroup(
        id: id,
        name: name ?? this.name,
        isNamed: isNamed ?? this.isNamed,
        faceIds: faceIds ?? this.faceIds,
        centroid: centroid ?? this.centroid,
      );
}

class ClusterOutcome {
  final List<PersonGroup> people;
  final List<FaceItem> review;

  const ClusterOutcome({required this.people, required this.review});
}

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

/// Clusters confident, sharp faces by cosine similarity.
/// A person seen once still receives their own folder.
ClusterOutcome clusterByCosine({
  required List<FaceItem> faces,
  double similarityThreshold = 0.45,
  double minDetScore = 0.60,
  double minBlurScore = 75.0,
  double minFaceSizePx = 56.0,
}) {
  final good = <FaceItem>[];
  final review = <FaceItem>[];

  for (final f in faces) {
    if (f.detScore < minDetScore || f.blurScore < minBlurScore || f.faceSizePx < minFaceSizePx) {
      review.add(f);
    } else {
      good.add(f);
    }
  }

  good.sort((a, b) => b.detScore.compareTo(a.detScore));

  final buckets = <List<FaceItem>>[];
  final centroids = <List<double>>[];

  for (final face in good) {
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

  final people = <PersonGroup>[];
  for (var i = 0; i < buckets.length; i++) {
    people.add(PersonGroup(
      id: 'person-${i + 1}',
      name: 'Person ${i + 1}',
      isNamed: false,
      faceIds: buckets[i].map((e) => e.id).toList(),
      centroid: centroids[i],
    ));
  }
  return ClusterOutcome(people: people, review: review);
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

/// Recursively finds JPG, PNG, WEBP, and HEIC images while excluding outputDir.
Future<List<String>> discoverFolderImages(String inputDir, String outputDir) async {
  const allowed = {'.jpg', '.jpeg', '.png', '.webp', '.heic', '.heif'};
  final outPrefix = p.normalize(p.absolute(outputDir)) + p.separator;
  final files = <String>[];

  await for (final entity in Directory(inputDir).list(recursive: true, followLinks: false)) {
    if (entity is! File) continue;
    final abs = p.normalize(p.absolute(entity.path));
    if (abs.startsWith(outPrefix)) continue;
    if (allowed.contains(p.extension(abs).toLowerCase())) {
      files.add(abs);
    }
  }
  files.sort();
  return files;
}
