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
  final bool isLimitedAccess;
  final VoidCallback? onSelectMore;

  const AlbumSelectionScreen({
    super.key,
    required this.album,
    required this.controller,
    this.selectAllOnOpen = false,
    this.isLimitedAccess = false,
    this.onSelectMore,
  });

  @override
  State<AlbumSelectionScreen> createState() => _AlbumSelectionScreenState();
}

class _AlbumSelectionScreenState extends State<AlbumSelectionScreen> {
  static const int _pageSize = 60;
  static const int _collectChunkSize = 100;

  final ScrollController _scrollController = ScrollController();
  final List<AssetEntity> _assets = [];
  final Set<String> _selectedIds = {};
  final Set<String> _deselectedIds = {};

  int _totalCount = 0;
  int _nextPage = 0;
  bool _selectAllMode = false;
  bool _initialLoading = true;
  bool _loadingMore = false;
  bool _hasMore = true;
  bool _collectingForScan = false;
  String? _initialError;
  String? _pageError;
  String? _collectError;
  String? _collectStatus;
  double _threshold = 0.45;

  @override
  void initState() {
    super.initState();
    _selectAllMode = widget.selectAllOnOpen;
    _scrollController.addListener(_onScroll);
    _loadInitial();
  }

  @override
  void dispose() {
    _scrollController.removeListener(_onScroll);
    _scrollController.dispose();
    super.dispose();
  }

  void _onScroll() {
    if (!_hasMore || _loadingMore || _initialLoading || _collectingForScan) return;
    final pos = _scrollController.position;
    if (pos.pixels >= pos.maxScrollExtent - 400) {
      _loadNextPage();
    }
  }

  int get _selectedCount {
    if (_selectAllMode) {
      final remaining = _totalCount - _deselectedIds.length;
      return remaining < 0 ? 0 : remaining;
    }
    return _selectedIds.length;
  }

  bool get _isAllSelected => _totalCount > 0 && _selectedCount == _totalCount;

  bool _isAssetSelected(String id) {
    return _selectAllMode ? !_deselectedIds.contains(id) : _selectedIds.contains(id);
  }

  Future<void> _loadInitial() async {
    setState(() {
      _initialLoading = true;
      _initialError = null;
      _pageError = null;
      _assets.clear();
      _nextPage = 0;
      _hasMore = true;
    });

    try {
      final count = await widget.album.assetCountAsync;
      final firstPage = count == 0
          ? const <AssetEntity>[]
          : await widget.album.getAssetListPaged(page: 0, size: _pageSize);
      if (!mounted) return;
      setState(() {
        _totalCount = count;
        _assets.addAll(firstPage);
        _nextPage = 1;
        _hasMore = _assets.length < _totalCount && firstPage.isNotEmpty;
        _initialLoading = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _initialLoading = false;
        _initialError = 'Could not load photos from "${widget.album.name}": $err';
      });
    }
  }

  Future<void> _loadNextPage() async {
    if (_loadingMore || !_hasMore) return;
    setState(() {
      _loadingMore = true;
      _pageError = null;
    });

    try {
      final pageItems = await widget.album.getAssetListPaged(
        page: _nextPage,
        size: _pageSize,
      );
      if (!mounted) return;
      setState(() {
        _assets.addAll(pageItems);
        _nextPage++;
        _hasMore = _assets.length < _totalCount && pageItems.isNotEmpty;
        _loadingMore = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _loadingMore = false;
        _pageError = 'Could not load more photos: $err';
      });
    }
  }

  void _toggleAsset(String id) {
    setState(() {
      if (_selectAllMode) {
        if (_deselectedIds.contains(id)) {
          _deselectedIds.remove(id);
        } else {
          _deselectedIds.add(id);
        }
      } else {
        if (_selectedIds.contains(id)) {
          _selectedIds.remove(id);
        } else {
          _selectedIds.add(id);
        }
      }
    });
  }

  /// Toggles Select All across the ENTIRE album (_totalCount), not only loaded pages.
  void _toggleSelectAll() {
    setState(() {
      if (_isAllSelected) {
        _selectAllMode = false;
        _selectedIds.clear();
        _deselectedIds.clear();
      } else {
        _selectAllMode = true;
        _selectedIds.clear();
        _deselectedIds.clear();
      }
    });
  }

  Future<void> _startScan() async {
    if (_selectedCount == 0 || _collectingForScan) return;

    List<AssetEntity> chosen;
    if (_selectAllMode && _assets.length < _totalCount) {
      setState(() {
        _collectingForScan = true;
        _collectError = null;
        _pageError = null;
        _collectStatus = 'Collecting all $_selectedCount photos from "${widget.album.name}"...';
      });

      try {
        final all = <AssetEntity>[];
        var page = 0;
        while (all.length < _totalCount) {
          final batch = await widget.album.getAssetListPaged(
            page: page,
            size: _collectChunkSize,
          );
          if (batch.isEmpty) break;
          all.addAll(batch);
          page++;
          if (!mounted) return;
          setState(() {
            _collectStatus = 'Collecting photos (${all.length} / $_totalCount)...';
          });
        }
        chosen = all
            .where((a) => !_deselectedIds.contains(a.id))
            .toList(growable: false);
      } catch (err) {
        if (!mounted) return;
        setState(() {
          _collectingForScan = false;
          _collectStatus = null;
          _collectError = 'Could not load remaining photos for Select All: $err';
        });
        return;
      } finally {
        if (mounted) {
          setState(() {
            _collectingForScan = false;
            _collectStatus = null;
          });
        }
      }
    } else if (_selectAllMode) {
      chosen = _assets
          .where((a) => !_deselectedIds.contains(a.id))
          .toList(growable: false);
    } else {
      chosen = _assets
          .where((a) => _selectedIds.contains(a.id))
          .toList(growable: false);
    }

    if (!mounted || chosen.isEmpty) return;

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
    final modelReady = widget.controller.modelStatus.ready;
    final selectedCount = _selectedCount;

    return Scaffold(
      appBar: AppBar(
        title: Text(
          _initialLoading
              ? widget.album.name
              : '${widget.album.name} ($selectedCount/$_totalCount)',
        ),
        actions: [
          TextButton(
            onPressed: (_totalCount == 0 || _initialLoading || _collectingForScan)
                ? null
                : _toggleSelectAll,
            child: Text(
              _isAllSelected ? 'Clear' : 'Select All',
              style: const TextStyle(color: FaceNestColors.accent),
            ),
          ),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: FaceNestColors.border),
        ),
      ),
      body: _buildBody(),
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
              if (_collectStatus != null)
                Padding(
                  padding: const EdgeInsets.only(bottom: 8),
                  child: Row(
                    children: [
                      const SizedBox(
                        width: 14,
                        height: 14,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: FaceNestColors.accent,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          _collectStatus!,
                          style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                        ),
                      ),
                    ],
                  ),
                ),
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
                      onChanged: _collectingForScan
                          ? null
                          : (v) => setState(() => _threshold = v),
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
                  onPressed: (selectedCount == 0 || !modelReady || _collectingForScan || _initialLoading)
                      ? null
                      : _startScan,
                  style: FilledButton.styleFrom(
                    backgroundColor: FaceNestColors.accent,
                    foregroundColor: FaceNestColors.background,
                    padding: const EdgeInsets.symmetric(vertical: 14),
                  ),
                  child: Text(
                    !modelReady
                        ? 'MobileFaceNet model required'
                        : _collectingForScan
                            ? 'Preparing photos...'
                            : 'Scan $selectedCount selected',
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildBody() {
    if (_initialLoading) {
      return const Center(
        child: CircularProgressIndicator(color: FaceNestColors.accent),
      );
    }

    if (_initialError != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.error_outline, color: FaceNestColors.accent, size: 32),
              const SizedBox(height: 12),
              Text(
                _initialError!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: FaceNestColors.textPrimary, fontSize: 13),
              ),
              const SizedBox(height: 16),
              FilledButton(
                onPressed: _loadInitial,
                style: FilledButton.styleFrom(
                  backgroundColor: FaceNestColors.accent,
                  foregroundColor: FaceNestColors.background,
                ),
                child: const Text('Retry'),
              ),
            ],
          ),
        ),
      );
    }

    if (_assets.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.photo_library_outlined, color: FaceNestColors.textMuted, size: 32),
              const SizedBox(height: 12),
              Text(
                widget.isLimitedAccess
                    ? 'No selected photos in "${widget.album.name}". Tap "Select more" to allow more photos.'
                    : 'No photos found in "${widget.album.name}".',
                textAlign: TextAlign.center,
                style: const TextStyle(color: FaceNestColors.textMuted, fontSize: 13),
              ),
              const SizedBox(height: 16),
              Wrap(
                spacing: 10,
                children: [
                  if (widget.isLimitedAccess && widget.onSelectMore != null)
                    FilledButton(
                      onPressed: widget.onSelectMore,
                      style: FilledButton.styleFrom(
                        backgroundColor: FaceNestColors.accent,
                        foregroundColor: FaceNestColors.background,
                      ),
                      child: const Text('Select more'),
                    ),
                  OutlinedButton(
                    onPressed: _loadInitial,
                    child: const Text('Refresh'),
                  ),
                ],
              ),
            ],
          ),
        ),
      );
    }

    return Column(
      children: [
        Expanded(
          child: GridView.builder(
            controller: _scrollController,
            padding: const EdgeInsets.all(10),
            gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
              crossAxisCount: 3,
              crossAxisSpacing: 6,
              mainAxisSpacing: 6,
            ),
            itemCount: _assets.length,
            itemBuilder: (context, idx) {
              final asset = _assets[idx];
              final selected = _isAssetSelected(asset.id);
              return GestureDetector(
                onTap: () => _toggleAsset(asset.id),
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
                        errorBuilder: (_, __, ___) => const Center(
                          child: Icon(
                            Icons.broken_image_outlined,
                            color: FaceNestColors.textMuted,
                            size: 20,
                          ),
                        ),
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
        ),
        if (_loadingMore)
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 10),
            child: CircularProgressIndicator(color: FaceNestColors.accent, strokeWidth: 2),
          ),
        if (_collectError != null)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    _collectError!,
                    style: const TextStyle(fontSize: 12, color: FaceNestColors.danger),
                  ),
                ),
                TextButton(
                  onPressed: _startScan,
                  child: const Text('Retry', style: TextStyle(color: FaceNestColors.accent)),
                ),
              ],
            ),
          )
        else if (_pageError != null)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    _pageError!,
                    style: const TextStyle(fontSize: 12, color: FaceNestColors.danger),
                  ),
                ),
                TextButton(
                  onPressed: _loadNextPage,
                  child: const Text('Retry', style: TextStyle(color: FaceNestColors.accent)),
                ),
              ],
            ),
          )
        else if (_hasMore && !_loadingMore)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 6),
            child: TextButton(
              onPressed: _loadNextPage,
              child: Text(
                'Load more (${_assets.length} of $_totalCount loaded)',
                style: const TextStyle(fontSize: 12, color: FaceNestColors.accent),
              ),
            ),
          ),
      ],
    );
  }
}
