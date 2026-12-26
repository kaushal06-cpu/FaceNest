import 'package:flutter/material.dart';

/// Flat single-color vector mark: three uneven strokes woven into a nest
/// around a simple oval face. Clean and legible at 24px.
class FaceNestLogo extends StatelessWidget {
  final double size;
  final Color color;

  const FaceNestLogo({
    super.key,
    this.size = 24,
    this.color = const Color(0xFFF2EFE9),
  });

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      size: Size.square(size),
      painter: _NestMarkPainter(color),
    );
  }
}

class _NestMarkPainter extends CustomPainter {
  final Color color;
  _NestMarkPainter(this.color);

  @override
  void paint(Canvas canvas, Size size) {
    final s = size.width / 24.0;
    final stroke = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.75 * s
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    // Three uneven woven nest strokes
    final s1 = Path()
      ..moveTo(3.0 * s, 11.5 * s)
      ..cubicTo(3.5 * s, 18.8 * s, 10.0 * s, 21.6 * s, 17.8 * s, 19.2 * s)
      ..cubicTo(20.4 * s, 18.3 * s, 21.4 * s, 15.8 * s, 21.0 * s, 13.0 * s);
    canvas.drawPath(s1, stroke);

    final s2 = Path()
      ..moveTo(20.2 * s, 10.2 * s)
      ..cubicTo(19.6 * s, 4.4 * s, 13.4 * s, 2.2 * s, 7.2 * s, 4.4 * s)
      ..cubicTo(4.2 * s, 5.4 * s, 2.8 * s, 8.2 * s, 3.6 * s, 11.2 * s);
    canvas.drawPath(s2, stroke);

    final s3 = Path()
      ..moveTo(5.6 * s, 16.6 * s)
      ..cubicTo(8.8 * s, 19.2 * s, 15.4 * s, 18.8 * s, 18.8 * s, 15.0 * s)
      ..cubicTo(20.2 * s, 13.4 * s, 20.6 * s, 11.4 * s, 19.8 * s, 9.6 * s);
    canvas.drawPath(s3, stroke..strokeWidth = 1.35 * s);

    // Simple centered oval face
    canvas.drawOval(
      Rect.fromCenter(center: Offset(12.0 * s, 11.4 * s), width: 7.4 * s, height: 9.2 * s),
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.6 * s,
    );
  }

  @override
  bool shouldRepaint(covariant _NestMarkPainter oldDelegate) => oldDelegate.color != color;
}
