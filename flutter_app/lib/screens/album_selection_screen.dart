import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import 'package:photo_manager_image_provider/photo_manager_image_provider.dart';
import '../engine/scan_controller.dart';
import '../theme/facenest_theme.dart';
import 'scan_progress_screen.dart';

class AlbumSelectionScreen extends StatefulWidget {
  final AssetPathEntity album;
  final ScanController controller;
  final bool selectAllOnOpen;

  const AlbumSelectionScreen({
    super.key,
    required this.album,
    required this.controller,
    this.selectAllOnOpen = false,
  });

  @override
  State<AlbumSelectionScreen> createState() => _AlbumSelectionScreenState();
}

class _AlbumSelectionScreenState extends State<AlbumSelectionScreen> {
  List<AssetEntity> _assets = const [];
  final Set<String> _selectedIds = {};
  bool _loading = true;
  double _threshold = 0.45;

  @override
  void initState() {
    super.initState();
    _loadAssets();
  }

  Future<void> _loadAssets() async {
    final count = await widget.album.assetCountAsync;
    final list = await widget.album.getAssetListRange(start: 0, end: count);
    if (!mounted) return;
    setState(() {
      _assets = list;
      if (widget.selectAllOnOpen) {
        _selectedIds.addAll(list.map((e) => e.id));
      }
      _loading = false;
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

  void _startScan() {
    final chosen = _assets
        .where((a) => _selectedIds.contains(a.id))
        .toList(growable: false);
    if (chosen.isEmpty) return;

    Navigator.of(context).push(
      MaterialPageRoute(
        builder: (_) => ScanProgressScreen(
          controller: widget.controller,
          assets: chosen,
          similarityThreshold: _threshold,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final allSelected = _assets.isNotEmpty && _selectedIds.length == _assets.length;
    final modelReady = widget.controller.modelStatus.ready;

    return Scaffold(
      appBar: AppBar(
        title: Text('${widget.album.name} (${_selectedIds.length}/${_assets.length})'),
        actions: [
          TextButton(
            onPressed: _assets.isEmpty ? null : _toggleSelectAll,
            child: Text(
              allSelected ? 'Clear' : 'Select All',
              style: const TextStyle(color: FaceNestColors.accent),
            ),
          ),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: FaceNestColors.border),
        ),
      ),
      body: _loading
          ? const Center(
              child: CircularProgressIndicator(color: FaceNestColors.accent),
            )
          : GridView.builder(
              padding: const EdgeInsets.all(10),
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
                        width: selected ? 2.5 : 1,
                      ),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    clipBehavior: Clip.antiAlias,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        AssetEntityImage(
                          asset,
                          isOriginal: false,
                          thumbnailSize: const ThumbnailSize.square(240),
                          fit: BoxFit.cover,
                        ),
                        if (selected)
                          Positioned(
                            top: 6,
                            right: 6,
                            child: Container(
                              width: 22,
                              height: 22,
                              decoration: const BoxDecoration(
                                color: FaceNestColors.accent,
                                shape: BoxShape.circle,
                              ),
                              child: const Icon(
                                Icons.check,
                                size: 14,
                                color: FaceNestColors.background,
                              ),
                            ),
                          ),
                      ],
                    ),
                  ),
                );
              },
            ),
      bottomNavigationBar: SafeArea(
        child: Container(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 14),
          decoration: const BoxDecoration(
            color: FaceNestColors.surface,
            border: Border(top: BorderSide(color: FaceNestColors.border)),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Row(
                children: [
                  const Text(
                    'Match threshold',
                    style: TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                  ),
                  Expanded(
                    child: Slider(
                      value: _threshold,
                      min: 0.30,
                      max: 0.75,
                      onChanged: (v) => setState(() => _threshold = v),
                    ),
                  ),
                  Text(
                    _threshold.toStringAsFixed(2),
                    style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                  ),
                ],
              ),
              SizedBox(
                width: double.infinity,
                child: FilledButton(
                  onPressed: (_selectedIds.isEmpty || !modelReady) ? null : _startScan,
                  style: FilledButton.styleFrom(
                    backgroundColor: FaceNestColors.accent,
                    foregroundColor: FaceNestColors.background,
                    padding: const EdgeInsets.symmetric(vertical: 14),
                  ),
                  child: Text(
                    modelReady
                        ? 'Scan ${_selectedIds.length} selected'
                        : 'MobileFaceNet model required',
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
