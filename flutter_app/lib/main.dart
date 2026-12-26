import 'package:flutter/material.dart';
import 'engine/scan_controller.dart';
import 'screens/home_screen.dart';
import 'theme/facenest_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FaceNestApp());
}

class FaceNestApp extends StatefulWidget {
  const FaceNestApp({super.key});

  @override
  State<FaceNestApp> createState() => _FaceNestAppState();
}

class _FaceNestAppState extends State<FaceNestApp> {
  final ScanController _scanController = ScanController();

  @override
  void initState() {
    super.initState();
    _scanController.checkModel();
  }

  @override
  void dispose() {
    _scanController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'FaceNest',
      debugShowCheckedModeBanner: false,
      theme: buildFaceNestTheme(),
      home: HomeScreen(controller: _scanController),
    );
  }
}
