import 'package:flutter/material.dart';
import 'screens/home_screen.dart';
import 'theme/facenest_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FaceNestApp());
}

class FaceNestApp extends StatelessWidget {
  const FaceNestApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'FaceNest',
      debugShowCheckedModeBanner: false,
      theme: buildFaceNestTheme(),
      home: const HomeScreen(),
    );
  }
}
