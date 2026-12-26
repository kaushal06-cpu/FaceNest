import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import 'package:photo_manager_image_provider/photo_manager_image_provider.dart';
import '../engine/album_saver.dart';
import '../engine/scan_controller.dart';
import '../theme/facenest_theme.dart';
import '../widgets/facenest_logo.dart';
import 'album_selection_screen.dart';

class HomeScreen extends StatefulWidget {
  final ScanController controller;

  const HomeScreen({super.key, required this.controller});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  PermissionState? _permission;
  bool _loading = true;
  List<AssetPathEntity> _albums = const [];
  List<AssetEntity> _videos = const [];
  AssetEntity? _selectedVideo;
  int _cachedCount = 0;
  String? _statusMessage;
  int _tabIndex = 0; // 0 = Photo albums, 1 = Videos

  @override
  void initState() {
    super.initState();
    widget.controller.addListener(_onControllerChanged);
    _requestPermissionAndLoad();
  }

  @override
  void dispose() {
    widget.controller.removeListener(_onControllerChanged);
    super.dispose();
  }

  void _onControllerChanged() {
    if (mounted) setState(() {});
  }

  Future<void> _requestPermissionAndLoad() async {
    setState(() {
      _loading = true;
      _statusMessage = null;
    });

    final perm = await PhotoManager.requestPermissionExtend(
      requestOption: const PermissionRequestOption(
        androidPermission: AndroidPermission(
          type: RequestType.common,
          mediaLocation: false,
        ),
      ),
    );

    if (!mounted) return;
    setState(() => _permission = perm);

    if (!perm.hasAccess) {
      setState(() {
        _loading = false;
        _statusMessage = perm == PermissionState.denied
            ? 'Photo and video permission is required to scan your albums offline.'
            : 'Access is turned off. Open system settings to allow FaceNest to read photos.';
      });
      return;
    }

    await _loadMedia();
  }

  Future<void> _loadMedia() async {
    setState(() => _loading = true);
    try {
      final albumPaths = await PhotoManager.getAssetPathList(
        type: RequestType.image,
        filterOption: FilterOptionGroup(
          orders: [
            const OrderOption(type: OrderOptionType.createDate, asc: false),
          ],
        ),
      );
      final filtered = albumPaths
          .where((a) => !AlbumSaver.isFaceNestOutputAlbum(a))
          .toList(growable: false);

      final videoPaths = await PhotoManager.getAssetPathList(
        type: RequestType.video,
        onlyAll: true,
      );
      List<AssetEntity> recentVideos = const [];
      if (videoPaths.isNotEmpty) {
        final vCount = await videoPaths.first.assetCountAsync;
        recentVideos = await videoPaths.first.getAssetListRange(
          start: 0,
          end: vCount > 120 ? 120 : vCount,
        );
      }

      final cached = await widget.controller.getCachedPhotoCount();

      if (!mounted) return;
      setState(() {
        _albums = filtered;
        _videos = recentVideos;
        _cachedCount = cached;
        _loading = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _statusMessage = 'Could not read device media: $err';
      });
    }
  }

  Future<void> _manageLimitedAccess() async {
    await PhotoManager.presentLimited();
    await _loadMedia();
  }

  String _formatDuration(int seconds) {
    final m = seconds ~/ 60;
    final s = seconds % 60;
    return '$m:${s.toString().padLeft(2, '0')}';
  }

  @override
  Widget build(BuildContext context) {
    final model = widget.controller.modelStatus;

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
        actions: [
          if (_permission?.hasAccess == true && _cachedCount > 0)
            PopupMenuButton<String>(
              icon: const Icon(Icons.more_vert, size: 20),
              onSelected: (value) async {
                if (value == 'clear_cache') {
                  await widget.controller.clearCache();
                  final count = await widget.controller.getCachedPhotoCount();
                  if (!mounted) return;
                  setState(() => _cachedCount = count);
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(content: Text('Scan cache cleared.')),
                  );
                } else if (value == 'refresh') {
                  await _loadMedia();
                }
              },
              itemBuilder: (_) => [
                const PopupMenuItem(value: 'refresh', child: Text('Refresh albums')),
                PopupMenuItem(
                  value: 'clear_cache',
                  child: Text('Clear cache ($_cachedCount cached)'),
                ),
              ],
            ),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: FaceNestColors.border),
        ),
      ),
      body: Column(
        children: [
          if (!model.ready)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              decoration: const BoxDecoration(
                color: FaceNestColors.surface,
                border: Border(
                  bottom: BorderSide(color: FaceNestColors.border),
                ),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(
                    Icons.warning_amber_rounded,
                    color: FaceNestColors.accent,
                    size: 18,
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      model.message,
                      style: const TextStyle(
                        fontSize: 12,
                        color: FaceNestColors.textPrimary,
                        height: 1.35,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          if (_permission == PermissionState.limited)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              decoration: const BoxDecoration(
                color: FaceNestColors.surfaceElevated,
                border: Border(bottom: BorderSide(color: FaceNestColors.border)),
              ),
              child: Row(
                children: [
                  const Expanded(
                    child: Text(
                      'Limited photo access active.',
                      style: TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                    ),
                  ),
                  TextButton(
                    onPressed: _manageLimitedAccess,
                    child: const Text('Select more'),
                  ),
                ],
              ),
            ),
          Expanded(child: _buildBody()),
        ],
      ),
      bottomNavigationBar: _permission?.hasAccess == true
          ? NavigationBar(
              backgroundColor: FaceNestColors.surface,
              indicatorColor: const Color(0x26D99B26),
              selectedIndex: _tabIndex,
              onDestinationSelected: (i) => setState(() => _tabIndex = i),
              destinations: const [
                NavigationDestination(
                  icon: Icon(Icons.photo_album_outlined),
                  selectedIcon: Icon(Icons.photo_album, color: FaceNestColors.accent),
                  label: 'Albums',
                ),
                NavigationDestination(
                  icon: Icon(Icons.video_library_outlined),
                  selectedIcon: Icon(Icons.video_library, color: FaceNestColors.accent),
                  label: 'Videos',
                ),
              ],
            )
          : null,
    );
  }

  Widget _buildBody() {
    if (_loading) {
      return const Center(
        child: CircularProgressIndicator(color: FaceNestColors.accent),
      );
    }

    if (_permission == null || !_permission!.hasAccess) {
      return Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Allow photo access',
              style: TextStyle(fontSize: 26, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 10),
            Text(
              _statusMessage ??
                  'FaceNest works completely offline on your phone. It only reads the photos or videos you choose and never moves or deletes originals.',
              style: const TextStyle(
                fontSize: 14,
                color: FaceNestColors.textMuted,
                height: 1.5,
              ),
            ),
            const SizedBox(height: 24),
            Row(
              children: [
                FilledButton(
                  onPressed: _requestPermissionAndLoad,
                  style: FilledButton.styleFrom(
                    backgroundColor: FaceNestColors.accent,
                    foregroundColor: FaceNestColors.background,
                    padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 13),
                  ),
                  child: const Text('Grant permission'),
                ),
                const SizedBox(width: 12),
                OutlinedButton(
                  onPressed: PhotoManager.openSetting,
                  style: OutlinedButton.styleFrom(
                    foregroundColor: FaceNestColors.textPrimary,
                    side: const BorderSide(color: FaceNestColors.border),
                    padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 13),
                  ),
                  child: const Text('Open settings'),
                ),
              ],
            ),
          ],
        ),
      );
    }

    return _tabIndex == 0 ? _buildAlbumsList() : _buildVideoPicker();
  }

  Widget _buildAlbumsList() {
    if (_albums.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            _statusMessage ?? 'No photo albums found on this device.',
            textAlign: TextAlign.center,
            style: const TextStyle(color: FaceNestColors.textMuted),
          ),
        ),
      );
    }

    return RefreshIndicator(
      color: FaceNestColors.accent,
      onRefresh: _loadMedia,
      child: ListView.separated(
        padding: const EdgeInsets.all(16),
        itemCount: _albums.length + 1,
        separatorBuilder: (_, __) => const SizedBox(height: 10),
        itemBuilder: (context, index) {
          if (index == 0) {
            return Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Text(
                '${_albums.length} albums · Offline on-device · $_cachedCount cached',
                style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
              ),
            );
          }

          final album = _albums[index - 1];
          return FutureBuilder<_AlbumPreviewData>(
            future: _loadAlbumPreview(album),
            builder: (context, snap) {
              final count = snap.data?.count ?? 0;
              final cover = snap.data?.cover;
              return Card(
                child: InkWell(
                  borderRadius: BorderRadius.circular(10),
                  onTap: () => Navigator.of(context).push(
                    MaterialPageRoute(
                      builder: (_) => AlbumSelectionScreen(
                        album: album,
                        controller: widget.controller,
                      ),
                    ),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Row(
                      children: [
                        ClipRRect(
                          borderRadius: BorderRadius.circular(6),
                          child: Container(
                            width: 60,
                            height: 60,
                            color: FaceNestColors.surfaceElevated,
                            child: cover == null
                                ? const Icon(Icons.photo_outlined, color: FaceNestColors.textMuted)
                                : AssetEntityImage(
                                    cover,
                                    isOriginal: false,
                                    thumbnailSize: const ThumbnailSize.square(180),
                                    fit: BoxFit.cover,
                                  ),
                          ),
                        ),
                        const SizedBox(width: 14),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                album.name,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  fontSize: 15,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              const SizedBox(height: 3),
                              Text(
                                '$count photos',
                                style: const TextStyle(
                                  fontSize: 12,
                                  color: FaceNestColors.textMuted,
                                ),
                              ),
                            ],
                          ),
                        ),
                        TextButton(
                          onPressed: count == 0
                              ? null
                              : () => Navigator.of(context).push(
                                    MaterialPageRoute(
                                      builder: (_) => AlbumSelectionScreen(
                                        album: album,
                                        controller: widget.controller,
                                        selectAllOnOpen: true,
                                      ),
                                    ),
                                  ),
                          child: const Text(
                            'Select All',
                            style: TextStyle(color: FaceNestColors.accent, fontSize: 12),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              );
            },
          );
        },
      ),
    );
  }

  Future<_AlbumPreviewData> _loadAlbumPreview(AssetPathEntity album) async {
    final count = await album.assetCountAsync;
    AssetEntity? cover;
    if (count > 0) {
      final first = await album.getAssetListRange(start: 0, end: 1);
      if (first.isNotEmpty) cover = first.first;
    }
    return _AlbumPreviewData(count: count, cover: cover);
  }

  Widget _buildVideoPicker() {
    if (_videos.isEmpty) {
      return const Center(
        child: Text(
          'No videos found on this device.',
          style: TextStyle(color: FaceNestColors.textMuted),
        ),
      );
    }

    return Column(
      children: [
        if (_selectedVideo != null)
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(14),
            decoration: const BoxDecoration(
              color: FaceNestColors.surface,
              border: Border(bottom: BorderSide(color: FaceNestColors.border)),
            ),
            child: Row(
              children: [
                const Icon(Icons.check_circle, color: FaceNestColors.accent, size: 18),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(
                    'Selected: ${_selectedVideo!.title ?? "Video"} '
                    '(${_formatDuration(_selectedVideo!.duration)} · '
                    '${_selectedVideo!.width}×${_selectedVideo!.height}). '
                    'Full frame extraction will unlock in Stage 2 after your approval.',
                    style: const TextStyle(fontSize: 12, height: 1.35),
                  ),
                ),
              ],
            ),
          ),
        Expanded(
          child: GridView.builder(
            padding: const EdgeInsets.all(12),
            gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
              crossAxisCount: 3,
              crossAxisSpacing: 6,
              mainAxisSpacing: 6,
            ),
            itemCount: _videos.length,
            itemBuilder: (context, idx) {
              final video = _videos[idx];
              final selected = _selectedVideo?.id == video.id;
              return GestureDetector(
                onTap: () => setState(() => _selectedVideo = video),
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
                        video,
                        isOriginal: false,
                        thumbnailSize: const ThumbnailSize.square(240),
                        fit: BoxFit.cover,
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
                            style: const TextStyle(fontSize: 10, color: FaceNestColors.textPrimary),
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
      ],
    );
  }
}

class _AlbumPreviewData {
  final int count;
  final AssetEntity? cover;

  const _AlbumPreviewData({required this.count, required this.cover});
}
