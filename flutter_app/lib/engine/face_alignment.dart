import 'dart:math' as math;
import 'dart:typed_data';
import 'package:image/image.dart' as img;
import 'models.dart';

/// Standard 112x112 ArcFace / MobileFaceNet 5-point reference coordinates.
const List<List<double>> arcFaceTemplate112 = [
  [38.2946, 51.6963], // left eye
  [73.5318, 51.5014], // right eye
  [56.0252, 71.7366], // nose tip
  [41.5493, 92.3655], // mouth left
  [70.7299, 92.2041], // mouth right
];

/// Closed-form 2D similarity transform (scale + rotation + translation)
/// mapping [src] points to [dst] points in a least-squares sense.
///
/// Returns `[a, b, tx, ty]` representing:
///   x' =  a * x - b * y + tx
///   y' =  b * x + a * y + ty
List<double> estimateSimilarityTransform(
  List<List<double>> src,
  List<List<double>> dst,
) {
  final n = math.min(src.length, dst.length);
  if (n < 2) {
    throw ArgumentError('At least 2 landmark points are required for alignment.');
  }

  double srcMeanX = 0, srcMeanY = 0, dstMeanX = 0, dstMeanY = 0;
  for (var i = 0; i < n; i++) {
    srcMeanX += src[i][0];
    srcMeanY += src[i][1];
    dstMeanX += dst[i][0];
    dstMeanY += dst[i][1];
  }
  srcMeanX /= n;
  srcMeanY /= n;
  dstMeanX /= n;
  dstMeanY /= n;

  double varSrc = 0;
  double numA = 0;
  double numB = 0;

  for (var i = 0; i < n; i++) {
    final sx = src[i][0] - srcMeanX;
    final sy = src[i][1] - srcMeanY;
    final dx = dst[i][0] - dstMeanX;
    final dy = dst[i][1] - dstMeanY;

    varSrc += sx * sx + sy * sy;
    numA += sx * dx + sy * dy;
    numB += sx * dy - sy * dx;
  }

  if (varSrc < 1e-9) {
    return [1.0, 0.0, dstMeanX - srcMeanX, dstMeanY - srcMeanY];
  }

  final a = numA / varSrc;
  final b = numB / varSrc;
  final tx = dstMeanX - (a * srcMeanX - b * srcMeanY);
  final ty = dstMeanY - (b * srcMeanX + a * srcMeanY);
  return [a, b, tx, ty];
}

/// Applies the inverse of `[a, b, tx, ty]` with bilinear sampling to produce
/// a cropped, aligned [outputSize] x [outputSize] RGB image for MobileFaceNet.
img.Image alignFaceTo112(
  img.Image uprightSource,
  FaceLandmarks5 landmarks, {
  int outputSize = 112,
}) {
  final scaleFactor = outputSize / 112.0;
  final dst = arcFaceTemplate112
      .map((pt) => [pt[0] * scaleFactor, pt[1] * scaleFactor])
      .toList(growable: false);
  final t = estimateSimilarityTransform(landmarks.asList(), dst);
  final a = t[0];
  final b = t[1];
  final tx = t[2];
  final ty = t[3];
  final det = a * a + b * b;

  final out = img.Image(width: outputSize, height: outputSize, numChannels: 3);
  final maxX = uprightSource.width - 1;
  final maxY = uprightSource.height - 1;

  if (det < 1e-12 || maxX < 1 || maxY < 1) {
    return out;
  }

  for (var dy = 0; dy < outputSize; dy++) {
    final ry = dy - ty;
    for (var dx = 0; dx < outputSize; dx++) {
      final rx = dx - tx;
      final sx = (a * rx + b * ry) / det;
      final sy = (-b * rx + a * ry) / det;

      if (sx < 0 || sy < 0 || sx >= maxX || sy >= maxY) {
        out.setPixelRgb(dx, dy, 0, 0, 0);
        continue;
      }

      final x0 = sx.floor();
      final y0 = sy.floor();
      final x1 = x0 + 1;
      final y1 = y0 + 1;
      final fx = sx - x0;
      final fy = sy - y0;

      final p00 = uprightSource.getPixel(x0, y0);
      final p10 = uprightSource.getPixel(x1, y0);
      final p01 = uprightSource.getPixel(x0, y1);
      final p11 = uprightSource.getPixel(x1, y1);

      final w00 = (1 - fx) * (1 - fy);
      final w10 = fx * (1 - fy);
      final w01 = (1 - fx) * fy;
      final w11 = fx * fy;

      final r = (p00.r * w00 + p10.r * w10 + p01.r * w01 + p11.r * w11).round().clamp(0, 255);
      final g = (p00.g * w00 + p10.g * w10 + p01.g * w01 + p11.g * w11).round().clamp(0, 255);
      final bl = (p00.b * w00 + p10.b * w10 + p01.b * w01 + p11.b * w11).round().clamp(0, 255);

      out.setPixelRgb(dx, dy, r, g, bl);
    }
  }

  return out;
}

/// Computes variance of the 3x3 discrete Laplacian on a grayscale aligned crop.
/// Higher values indicate sharper faces; blurry faces typically fall below 70.
double computeBlurScore(img.Image faceCrop) {
  final w = faceCrop.width;
  final h = faceCrop.height;
  if (w < 3 || h < 3) return 0.0;

  final gray = Float32List(w * h);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final p = faceCrop.getPixel(x, y);
      gray[y * w + x] = 0.299 * p.r + 0.587 * p.g + 0.114 * p.b;
    }
  }

  double sum = 0.0;
  double sumSq = 0.0;
  var count = 0;
  for (var y = 1; y < h - 1; y++) {
    for (var x = 1; x < w - 1; x++) {
      final c = gray[y * w + x];
      final lap = gray[(y - 1) * w + x] +
          gray[(y + 1) * w + x] +
          gray[y * w + (x - 1)] +
          gray[y * w + (x + 1)] -
          4.0 * c;
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count == 0) return 0.0;
  final mean = sum / count;
  return math.max(0.0, (sumSq / count) - (mean * mean));
}

/// Builds an NCHW `[1, 3, H, W]` Float32 tensor normalized with `(px - 127.5) / 128.0`
/// as expected by InsightFace MobileFaceNet (`w600k_mbf.onnx`).
Float32List imageToNchwFloat32(img.Image aligned112) {
  final h = aligned112.height;
  final w = aligned112.width;
  final plane = h * w;
  final tensor = Float32List(3 * plane);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final p = aligned112.getPixel(x, y);
      final idx = y * w + x;
      tensor[idx] = (p.r - 127.5) / 128.0;
      tensor[plane + idx] = (p.g - 127.5) / 128.0;
      tensor[2 * plane + idx] = (p.b - 127.5) / 128.0;
    }
  }
  return tensor;
}

/// Builds an NHWC `[1, H, W, 3]` Float32 tensor for optional TFLite MobileFaceNet models.
Float32List imageToNhwcFloat32(img.Image aligned112) {
  final h = aligned112.height;
  final w = aligned112.width;
  final tensor = Float32List(3 * h * w);
  var i = 0;
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final p = aligned112.getPixel(x, y);
      tensor[i++] = (p.r - 127.5) / 128.0;
      tensor[i++] = (p.g - 127.5) / 128.0;
      tensor[i++] = (p.b - 127.5) / 128.0;
    }
  }
  return tensor;
}

/// Fallback square crop when a detector does not return all 5 landmarks.
img.Image cropFaceFallback(img.Image upright, List<double> bbox, {int outputSize = 112}) {
  final x = bbox[0].floor().clamp(0, upright.width - 1);
  final y = bbox[1].floor().clamp(0, upright.height - 1);
  final w = bbox[2].round().clamp(1, upright.width - x);
  final h = bbox[3].round().clamp(1, upright.height - y);
  final cropped = img.copyCrop(upright, x: x, y: y, width: w, height: h);
  return img.copyResize(
    cropped,
    width: outputSize,
    height: outputSize,
    interpolation: img.Interpolation.linear,
  );
}

/// Helper executed inside a background Isolate: decodes JPEG/PNG/WEBP bytes,
/// applies EXIF orientation, aligns every detected face to 112x112, computes
/// blur score, and returns tensors ready for on-device MobileFaceNet inference.
class RawDetectedFaceInput {
  final List<double> bbox; // [l, t, w, h] in upright image coords
  final double detScore;
  final double absYawDeg;
  final double absPitchDeg;
  final FaceLandmarks5? landmarks;

  const RawDetectedFaceInput({
    required this.bbox,
    required this.detScore,
    required this.absYawDeg,
    required this.absPitchDeg,
    this.landmarks,
  });
}

class PreparedFaceCrop {
  final Float32List nchwTensor;
  final double blurScore;
  final double faceSizePx;
  final double detScore;
  final double absYawDeg;
  final double absPitchDeg;
  final List<double> bbox;

  const PreparedFaceCrop({
    required this.nchwTensor,
    required this.blurScore,
    required this.faceSizePx,
    required this.detScore,
    required this.absYawDeg,
    required this.absPitchDeg,
    required this.bbox,
  });
}

class PrepareFacesRequest {
  final Uint8List fileBytes;
  final List<RawDetectedFaceInput> faces;

  const PrepareFacesRequest({required this.fileBytes, required this.faces});
}

/// Pure function suitable for `Isolate.run(...)`.
List<PreparedFaceCrop> prepareFaceCropsInIsolate(PrepareFacesRequest req) {
  final decoded = img.decodeImage(req.fileBytes);
  if (decoded == null) {
    throw const FormatException('Could not decode image bytes.');
  }
  final upright = img.bakeOrientation(decoded);
  final crops = <PreparedFaceCrop>[];

  for (final raw in req.faces) {
    final aligned = raw.landmarks != null
        ? alignFaceTo112(upright, raw.landmarks!)
        : cropFaceFallback(upright, raw.bbox);
    final blur = computeBlurScore(aligned);
    final tensor = imageToNchwFloat32(aligned);
    crops.add(
      PreparedFaceCrop(
        nchwTensor: tensor,
        blurScore: blur,
        faceSizePx: math.min(raw.bbox[2], raw.bbox[3]),
        detScore: raw.detScore,
        absYawDeg: raw.absYawDeg,
        absPitchDeg: raw.absPitchDeg,
        bbox: raw.bbox,
      ),
    );
  }
  return crops;
}
