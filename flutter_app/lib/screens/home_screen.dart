import 'dart:io';
import 'package:file_selector/file_selector.dart';
import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import '../engine/clustering_engine.dart';
import '../theme/facenest_theme.dart';
import '../widgets/facenest_logo.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  String? _selectedFolder;
  List<String> _discoveredFiles = const [];
  List<AssetPathEntity> _albums = const [];
  String? _statusMessage;
  bool _busy = false;
  double _similarityThreshold = 0.45;

  bool get _isDesktop =>
      Platform.isWindows || Platform.isMacOS || Platform.isLinux;

  @override
  void initState() {
    super.initState();
    if (!_isDesktop) {
      _loadAlbums();
    }
  }

  Future<void> _loadAlbums() async {
    final perm = await PhotoManager.requestPermissionExtend();
    if (!perm.isAuth) {
      setState(() => _statusMessage = 'Photo library permission is required.');
      return;
    }
    final list = await PhotoManager.getAssetPathList(type: RequestType.image);
    setState(() => _albums = list);
  }

  /// PC rule: one folder picker scans every image including subfolders,
  /// excluding the output folder, with no per-file selection.
  Future<void> _pickDesktopFolder() async {
    final dir = await getDirectoryPath(confirmButtonText: 'Scan folder');
    if (dir == null) return;
    setState(() {
      _busy = true;
      _selectedFolder = dir;
      _statusMessage = 'Reading folder and subfolders...';
    });
    final outputDir = '$dir${Platform.pathSeparator}FaceNest_Sorted';
    final files = await discoverFolderImages(dir, outputDir);
    setState(() {
      _discoveredFiles = files;
      _busy = false;
      _statusMessage = 'Found ${files.length} images (output folder excluded).';
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            FaceNestLogo(size: 24),
            SizedBox(width: 10),
            Text(
              'FaceNest',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
            ),
          ],
        ),
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: FaceNestColors.border),
        ),
      ),
      body: Padding(
        padding: const EdgeInsets.all(24),
        child: _isDesktop ? _buildDesktopPicker() : _buildMobileAlbums(),
      ),
    );
  }

  Widget _buildDesktopPicker() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text(
          'Choose a folder to sort',
          style: TextStyle(fontSize: 28, fontWeight: FontWeight.w600),
        ),
        const SizedBox(height: 8),
        const Text(
          'Scans every JPG, PNG, WEBP, and HEIC image inside the folder and subfolders. Originals are never moved or deleted.',
          style: TextStyle(fontSize: 15, color: FaceNestColors.textMuted),
        ),
        const SizedBox(height: 24),
        Row(
          children: [
            FilledButton(
              onPressed: _busy ? null : _pickDesktopFolder,
              style: FilledButton.styleFrom(
                backgroundColor: FaceNestColors.accent,
                foregroundColor: FaceNestColors.background,
                padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 14),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
              ),
              child: const Text('Choose folder'),
            ),
            const SizedBox(width: 24),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Match threshold: ${_similarityThreshold.toStringAsFixed(2)}',
                    style: const TextStyle(fontSize: 13, color: FaceNestColors.textMuted),
                  ),
                  Slider(
                    value: _similarityThreshold,
                    min: 0.30,
                    max: 0.75,
                    onChanged: (v) => setState(() => _similarityThreshold = v),
                  ),
                ],
              ),
            ),
          ],
        ),
        if (_statusMessage != null) ...[
          const SizedBox(height: 16),
          Text(_statusMessage!, style: const TextStyle(color: FaceNestColors.textPrimary)),
        ],
        if (_selectedFolder != null) ...[
          const SizedBox(height: 8),
          Text(
            '$_selectedFolder  (${_discoveredFiles.length} images)',
            style: const TextStyle(fontSize: 13, color: FaceNestColors.textMuted),
          ),
        ],
      ],
    );
  }

  Widget _buildMobileAlbums() {
    if (_albums.isEmpty) {
      return Center(
        child: Text(
          _statusMessage ?? 'No photo albums found on this device.',
          style: const TextStyle(color: FaceNestColors.textMuted),
        ),
      );
    }
    return ListView.separated(
      itemCount: _albums.length,
      separatorBuilder: (_, __) => const Divider(height: 1, color: FaceNestColors.border),
      itemBuilder: (context, index) {
        final album = _albums[index];
        return FutureBuilder<int>(
          future: album.assetCountAsync,
          builder: (context, snap) => ListTile(
            contentPadding: const EdgeInsets.symmetric(vertical: 8),
            title: Text(album.name),
            subtitle: Text('${snap.data ?? 0} photos'),
            trailing: TextButton(
              onPressed: () => Navigator.of(context).push(
                MaterialPageRoute(
                  builder: (_) => AlbumSelectionScreen(album: album, scanWholeOnOpen: true),
                ),
              ),
              child: const Text('Scan whole album'),
            ),
            onTap: () => Navigator.of(context).push(
              MaterialPageRoute(builder: (_) => AlbumSelectionScreen(album: album)),
            ),
          ),
        );
      },
    );
  }
}

class AlbumSelectionScreen extends StatefulWidget {
  final AssetPathEntity album;
  final bool scanWholeOnOpen;

  const AlbumSelectionScreen({
    super.key,
    required this.album,
    this.scanWholeOnOpen = false,
  });

  @override
  State<AlbumSelectionScreen> createState() => _AlbumSelectionScreenState();
}

class _AlbumSelectionScreenState extends State<AlbumSelectionScreen> {
  List<AssetEntity> _assets = const [];
  final Set<String> _selectedIds = {};

  @override
  void initState() {
    super.initState();
    _loadAssets();
  }

  Future<void> _loadAssets() async {
    final count = await widget.album.assetCountAsync;
    final list = await widget.album.getAssetListRange(start: 0, end: count);
    setState(() {
      _assets = list;
      if (widget.scanWholeOnOpen) {
        _selectedIds.addAll(list.map((e) => e.id));
      }
    });
  }

  void _toggleSelectAll() {
    setState(() {
      if (_selectedIds.length == _assets.length) {
        _selectedIds.clear();
      } else {
        _selectedIds.addAll(_assets.map((e) => e.id));
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final allSelected = _assets.isNotEmpty && _selectedIds.length == _assets.length;
    return Scaffold(
      appBar: AppBar(
        title: Text('${widget.album.name} (${_selectedIds.length}/${_assets.length})'),
        actions: [
          TextButton(
            onPressed: _toggleSelectAll,
            child: Text(allSelected ? 'Clear' : 'Select All'),
          ),
        ],
      ),
      body: GridView.builder(
        padding: const EdgeInsets.all(12),
        gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
          crossAxisCount: 3,
          crossAxisSpacing: 6,
          mainAxisSpacing: 6,
        ),
        itemCount: _assets.length,
        itemBuilder: (context, idx) {
          final asset = _assets[idx];
          final selected = _selectedIds.contains(asset.id);
          return GestureDetector(
            onTap: () => setState(() {
              if (selected) {
                _selectedIds.remove(asset.id);
              } else {
                _selectedIds.add(asset.id);
              }
            }),
            child: Container(
              decoration: BoxDecoration(
                color: FaceNestColors.surface,
                border: Border.all(
                  color: selected ? FaceNestColors.accent : FaceNestColors.border,
                  width: selected ? 2 : 1,
                ),
                borderRadius: BorderRadius.circular(6),
              ),
              alignment: Alignment.center,
              child: Text(
                selected ? 'Selected' : (asset.title ?? 'Photo'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(fontSize: 11, color: FaceNestColors.textMuted),
              ),
            ),
          );
        },
      ),
      bottomNavigationBar: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: FilledButton(
            onPressed: _selectedIds.isEmpty ? null : () {},
            style: FilledButton.styleFrom(
              backgroundColor: FaceNestColors.accent,
              foregroundColor: FaceNestColors.background,
              padding: const EdgeInsets.symmetric(vertical: 14),
            ),
            child: Text('Scan ${_selectedIds.length} selected'),
          ),
        ),
      ),
    );
  }
}
