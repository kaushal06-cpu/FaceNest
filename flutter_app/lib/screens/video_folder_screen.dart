import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import 'package:photo_manager_image_provider/photo_manager_image_provider.dart';
import '../theme/facenest_theme.dart';

/// Displays every video in a device folder, loaded in pages with no hard cap.
/// Does NOT perform video frame extraction (separate task).
class VideoFolderScreen extends StatefulWidget {
  final AssetPathEntity folder;
  final AssetEntity? selectedVideo;
  final bool isLimitedAccess;
  final VoidCallback? onSelectMore;

  const VideoFolderScreen({
    super.key,
    required this.folder,
    this.selectedVideo,
    this.isLimitedAccess = false,
    this.onSelectMore,
  });

  @override
  State<VideoFolderScreen> createState() => _VideoFolderScreenState();
}

class _VideoFolderScreenState extends State<VideoFolderScreen> {
  static const int _pageSize = 60;

  final ScrollController _scrollController = ScrollController();
  final List<AssetEntity> _videos = [];
  int _totalCount = 0;
  int _nextPage = 0;
  bool _initialLoading = true;
  bool _loadingMore = false;
  bool _hasMore = true;
  String? _initialError;
  String? _pageError;
  AssetEntity? _selected;

  @override
  void initState() {
    super.initState();
    _selected = widget.selectedVideo;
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
    if (!_hasMore || _loadingMore || _initialLoading) return;
    final pos = _scrollController.position;
    if (pos.pixels >= pos.maxScrollExtent - 400) {
      _loadNextPage();
    }
  }

  Future<void> _loadInitial() async {
    setState(() {
      _initialLoading = true;
      _initialError = null;
      _pageError = null;
      _videos.clear();
      _nextPage = 0;
      _hasMore = true;
    });

    try {
      final total = await widget.folder.assetCountAsync;
      final pageItems = total == 0
          ? const <AssetEntity>[]
          : await widget.folder.getAssetListPaged(page: 0, size: _pageSize);
      if (!mounted) return;
      setState(() {
        _totalCount = total;
        _videos.addAll(pageItems);
        _nextPage = 1;
        _hasMore = _videos.length < _totalCount && pageItems.isNotEmpty;
        _initialLoading = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _initialLoading = false;
        _initialError = 'Could not load videos from "${widget.folder.name}": $err';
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
      final pageItems = await widget.folder.getAssetListPaged(
        page: _nextPage,
        size: _pageSize,
      );
      if (!mounted) return;
      setState(() {
        _videos.addAll(pageItems);
        _nextPage++;
        _hasMore = _videos.length < _totalCount && pageItems.isNotEmpty;
        _loadingMore = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _loadingMore = false;
        _pageError = 'Could not load more videos: $err';
      });
    }
  }

  String _formatDuration(int seconds) {
    final m = seconds ~/ 60;
    final s = seconds % 60;
    return '$m:${s.toString().padLeft(2, '0')}';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text(
          _initialLoading
              ? widget.folder.name
              : '${widget.folder.name} ($_totalCount)',
        ),
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: FaceNestColors.border),
        ),
      ),
      body: _buildBody(),
      bottomNavigationBar: _selected != null
          ? SafeArea(
              child: Container(
                padding: const EdgeInsets.fromLTRB(16, 12, 16, 14),
                decoration: const BoxDecoration(
                  color: FaceNestColors.surface,
                  border: Border(top: BorderSide(color: FaceNestColors.border)),
                ),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '${_selected!.title ?? "Video"} · ${_formatDuration(_selected!.duration)} · '
                      '${_selected!.width}×${_selected!.height}',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                    ),
                    const SizedBox(height: 10),
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton(
                        onPressed: () => Navigator.of(context).pop(_selected),
                        style: FilledButton.styleFrom(
                          backgroundColor: FaceNestColors.accent,
                          foregroundColor: FaceNestColors.background,
                          padding: const EdgeInsets.symmetric(vertical: 14),
                        ),
                        child: const Text('Use selected video'),
                      ),
                    ),
                  ],
                ),
              ),
            )
          : null,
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

    if (_videos.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.video_library_outlined, color: FaceNestColors.textMuted, size: 32),
              const SizedBox(height: 12),
              Text(
                widget.isLimitedAccess
                    ? 'No selected videos in "${widget.folder.name}". Tap "Select more" to add videos.'
                    : 'No videos found in "${widget.folder.name}".',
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
            itemCount: _videos.length,
            itemBuilder: (context, idx) {
              final video = _videos[idx];
              final isSelected = _selected?.id == video.id;
              return GestureDetector(
                onTap: () => setState(() => _selected = video),
                child: Container(
                  decoration: BoxDecoration(
                    color: FaceNestColors.surface,
                    border: Border.all(
                      color: isSelected ? FaceNestColors.accent : FaceNestColors.border,
                      width: isSelected ? 2.5 : 1,
                    ),
                    borderRadius: BorderRadius.circular(6),
                  ),
                  clipBehavior: Clip.antiAlias,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      AssetEntityImage(
                        video,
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
                      Positioned(
                        right: 4,
                        bottom: 4,
                        child: Container(
                          padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                          decoration: BoxDecoration(
                            color: const Color(0xCC0A0A0B),
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: Text(
                            _formatDuration(video.duration),
                            style: const TextStyle(
                              fontSize: 10,
                              color: FaceNestColors.textPrimary,
                            ),
                          ),
                        ),
                      ),
                      if (isSelected)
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
        if (_pageError != null)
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
                'Load more (${_videos.length} of $_totalCount loaded)',
                style: const TextStyle(fontSize: 12, color: FaceNestColors.accent),
              ),
            ),
          ),
      ],
    );
  }
}
