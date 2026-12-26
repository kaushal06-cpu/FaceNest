import 'package:flutter/material.dart';

class FaceNestColors {
  static const background = Color(0xFF0A0A0B);
  static const surface = Color(0xFF141416);
  static const surfaceElevated = Color(0xFF1B1B1E);
  static const border = Color(0xFF26262A);
  static const textPrimary = Color(0xFFF2EFE9); // Warm ivory
  static const textMuted = Color(0xFF9A968F);
  static const accent = Color(0xFFD99B26); // Single amber accent
  static const danger = Color(0xFFB85450);
}

ThemeData buildFaceNestTheme() {
  return ThemeData(
    brightness: Brightness.dark,
    scaffoldBackgroundColor: FaceNestColors.background,
    fontFamily: 'DMSans',
    colorScheme: const ColorScheme.dark(
      surface: FaceNestColors.surface,
      primary: FaceNestColors.accent,
      onPrimary: Color(0xFF0A0A0B),
      onSurface: FaceNestColors.textPrimary,
      outline: FaceNestColors.border,
      error: FaceNestColors.danger,
    ),
    dividerColor: FaceNestColors.border,
    cardTheme: const CardThemeData(
      color: FaceNestColors.surface,
      elevation: 0,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(10)),
        side: BorderSide(color: FaceNestColors.border, width: 1),
      ),
    ),
    appBarTheme: const AppBarTheme(
      backgroundColor: FaceNestColors.background,
      foregroundColor: FaceNestColors.textPrimary,
      elevation: 0,
      centerTitle: false,
      surfaceTintColor: Colors.transparent,
    ),
    sliderTheme: const SliderThemeData(
      activeTrackColor: FaceNestColors.accent,
      inactiveTrackColor: FaceNestColors.border,
      thumbColor: FaceNestColors.accent,
      overlayColor: Color(0x1FD99B26),
    ),
  );
}
