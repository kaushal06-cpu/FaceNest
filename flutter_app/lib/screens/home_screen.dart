import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import 'package:photo_manager_image_provider/photo_manager_image_provider.dart';
import '../engine/album_saver.dart';
import '../engine/media_permission_helper.dart';
import '../engine/scan_controller.dart';
import '../theme/facenest_theme.dart';
import '../widgets/facenest_logo.dart';
import 'album_selection_screen.dart';
import 'video_folder_screen.dart';

class HomeScreen extends StatefulWidget {
  final ScanController controller;

  const HomeScreen({super.key, required this.controller});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> with WidgetsBindingObserver {
  MediaAccessSummary _access = const MediaAccessSummary(
    images: PermissionState.notDetermined,
    videos: PermissionState.notDetermined,
  );

  bool _loading = true;
  bool _loadingImages = false;
  bool _loadingVideos = false;
  bool _refreshingAfterResume = false;

  List<AssetPathEntity> _imageAlbums = const [];
  List<AssetPathEntity> _videoFolders = const [];
  final Map<String, _FolderPreview> _imagePreviews = {};
  final Map<String, _FolderPreview> _videoPreviews = {};

  AssetEntity? _selectedVideo;
  int _cachedCount = 0;

  String? _permissionError;
  String? _imageError;
  String? _videoError;

  int _tabIndex = 0; // 0 = Image albums, 1 = Video folders

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    widget.controller.addListener(_onControllerChanged);
    _initPermissionsAndLoad();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    widget.controller.removeListener(_onControllerChanged);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // Re-check permissions when user returns from system Settings.
    if (state == AppLifecycleState.resumed && !_refreshingAfterResume && !_loading) {
      _recheckOnResume();
    }
  }

  void _onControllerChanged() {
    if (mounted) setState(() {});
  }

  Future<void> _recheckOnResume() async {
    _refreshingAfterResume = true;
    try {
      final latest = await MediaPermissionHelper.checkPermissions();
      if (!mounted) return;
      final changed = latest.images != _access.images || latest.videos != _access.videos;
      setState(() => _access = latest);
      if (changed) {
        await Future.wait([
          if (latest.hasImages) _loadImageAlbums(),
          if (latest.hasVideos) _loadVideoFolders(),
        ]);
      }
    } finally {
      _refreshingAfterResume = false;
    }
  }

  Future<void> _initPermissionsAndLoad() async {
    setState(() {
      _loading = true;
      _permissionError = null;
    });

    final res = await MediaPermissionHelper.requestPermissions();
    if (!mounted) return;

    setState(() {
      _access = res.summary;
      _permissionError = res.error;
      _loading = false;
    });

    await Future.wait([
      if (res.summary.hasImages) _loadImageAlbums(),
      if (res.summary.hasVideos) _loadVideoFolders(),
      _loadCachedCount(),
    ]);
  }

  Future<void> _requestForTab(RequestType type) async {
    setState(() {
      _permissionError = null;
      if (type == RequestType.image) _imageError = null;
      if (type == RequestType.video) _videoError = null;
    });

    final res = await MediaPermissionHelper.requestPermissions(only: type);
    if (!mounted) return;
    setState(() {
      _access = res.summary;
      _permissionError = res.error;
    });

    if (type == RequestType.image && res.summary.hasImages) {
      await _loadImageAlbums();
    } else if (type == RequestType.video && res.summary.hasVideos) {
      await _loadVideoFolders();
    }
  }

  Future<void> _manageLimitedAccess(RequestType type) async {
    final err = await MediaPermissionHelper.presentLimitedSafely(type);
    if (!mounted) return;
    if (err != null) {
      setState(() {
        if (type == RequestType.image) {
          _imageError = err;
        } else {
          _videoError = err;
        }
      });
      return;
    }

    final latest = await MediaPermissionHelper.checkPermissions();
    if (!mounted) return;
    setState(() => _access = latest);
    if (type == RequestType.image && latest.hasImages) {
      await _loadImageAlbums();
    } else if (type == RequestType.video && latest.hasVideos) {
      await _loadVideoFolders();
    }
  }

  Future<void> _openSettings() async {
    final err = await MediaPermissionHelper.openSettingsSafely();
    if (!mounted || err == null) return;
    setState(() => _permissionError = err);
  }

  Future<void> _loadCachedCount() async {
    try {
      final count = await widget.controller.getCachedPhotoCount();
      if (mounted) setState(() => _cachedCount = count);
    } catch (_) {
      // Cache count is informational only.
    }
  }

  Future<void> _loadImageAlbums() async {
    setState(() {
      _loadingImages = true;
      _imageError = null;
    });
    try {
      final paths = await PhotoManager.getAssetPathList(
        type: RequestType.image,
        hasAll: true,
        filterOption: FilterOptionGroup(
          orders: [
            const OrderOption(type: OrderOptionType.createDate, asc: false),
          ],
        ),
      );
      final filtered = paths
          .where((a) => !AlbumSaver.isFaceNestOutputAlbum(a))
          .toList(growable: false);

      final previews = <String, _FolderPreview>{};
      for (final album in filtered) {
        previews[album.id] = await _fetchFolderPreview(album);
      }

      if (!mounted) return;
      setState(() {
        _imageAlbums = filtered;
        _imagePreviews
          ..clear()
          ..addAll(previews);
        _loadingImages = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _loadingImages = false;
        _imageError = 'Could not read image folders: $err';
      });
    }
  }

  Future<void> _loadVideoFolders() async {
    setState(() {
      _loadingVideos = true;
      _videoError = null;
    });
    try {
      // Real video folders (NOT onlyAll: true, NO 120-item limit).
      final paths = await PhotoManager.getAssetPathList(
        type: RequestType.video,
        hasAll: true,
        filterOption: FilterOptionGroup(
          orders: [
            const OrderOption(type: OrderOptionType.createDate, asc: false),
          ],
        ),
      );

      final previews = <String, _FolderPreview>{};
      for (final folder in paths) {
        previews[folder.id] = await _fetchFolderPreview(folder);
      }

      if (!mounted) return;
      setState(() {
        _videoFolders = paths;
        _videoPreviews
          ..clear()
          ..addAll(previews);
        _loadingVideos = false;
      });
    } catch (err) {
      if (!mounted) return;
      setState(() {
        _loadingVideos = false;
        _videoError = 'Could not read video folders: $err';
      });
    }
  }

  Future<_FolderPreview> _fetchFolderPreview(AssetPathEntity folder) async {
    try {
      final count = await folder.assetCountAsync;
      AssetEntity? cover;
      if (count > 0) {
        final first = await folder.getAssetListPaged(page: 0, size: 1);
        if (first.isNotEmpty) cover = first.first;
      }
      return _FolderPreview(count: count, cover: cover);
    } catch (err) {
      return _FolderPreview(count: null, cover: null, error: err.toString());
    }
  }

  Future<void> _openVideoFolder(AssetPathEntity folder) async {
    final chosen = await Navigator.of(context).push<AssetEntity>(
      MaterialPageRoute(
        builder: (_) => VideoFolderScreen(
          folder: folder,
          selectedVideo: _selectedVideo,
          isLimitedAccess: _access.isVideosLimited,
          onSelectMore: () => _manageLimitedAccess(RequestType.video),
        ),
      ),
    );
    if (!mounted || chosen == null) return;
    setState(() => _selectedVideo = chosen);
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
          PopupMenuButton<String>(
            icon: const Icon(Icons.more_vert, size: 20),
            onSelected: (value) async {
              if (value == 'refresh') {
                await Future.wait([
                  if (_access.hasImages) _loadImageAlbums(),
                  if (_access.hasVideos) _loadVideoFolders(),
                  _loadCachedCount(),
                ]);
              } else if (value == 'clear_cache') {
                final messenger = ScaffoldMessenger.of(context);
                await widget.controller.clearCache();
                await _loadCachedCount();
                if (!mounted) return;
                messenger.showSnackBar(
                  const SnackBar(content: Text('Scan cache cleared.')),
                );
              } else if (value == 'settings') {
                await _openSettings();
              }
            },
            itemBuilder: (_) => [
              const PopupMenuItem(value: 'refresh', child: Text('Refresh folders')),
              const PopupMenuItem(value: 'settings', child: Text('App permissions')),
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
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              decoration: const BoxDecoration(
                color: FaceNestColors.surface,
                border: Border(bottom: BorderSide(color: FaceNestColors.border)),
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
          if (_permissionError != null)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              decoration: const BoxDecoration(
                color: FaceNestColors.surfaceElevated,
                border: Border(bottom: BorderSide(color: FaceNestColors.border)),
              ),
              child: Row(
                children: [
                  Expanded(
                    child: Text(
                      _permissionError!,
                      style: const TextStyle(fontSize: 12, color: FaceNestColors.danger),
                    ),
                  ),
                  TextButton(
                    onPressed: _openSettings,
                    child: const Text('Settings'),
                  ),
                ],
              ),
            ),
          Expanded(
            child: _loading
                ? const Center(
                    child: CircularProgressIndicator(color: FaceNestColors.accent),
                  )
                : (_tabIndex == 0 ? _buildImagesTab() : _buildVideosTab()),
          ),
        ],
      ),
      bottomNavigationBar: NavigationBar(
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
      ),
    );
  }

  Widget _buildPermissionCard({
    required String title,
    required String stateLabel,
    required String message,
    required RequestType type,
    required bool showSelectMore,
  }) {
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              stateLabel.toUpperCase(),
              style: const TextStyle(
                fontSize: 11,
                letterSpacing: 1.2,
                color: FaceNestColors.accent,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              title,
              style: const TextStyle(fontSize: 24, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 10),
            Text(
              message,
              style: const TextStyle(
                fontSize: 14,
                color: FaceNestColors.textMuted,
                height: 1.5,
              ),
            ),
            const SizedBox(height: 22),
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [
                FilledButton(
                  onPressed: () => _requestForTab(type),
                  style: FilledButton.styleFrom(
                    backgroundColor: FaceNestColors.accent,
                    foregroundColor: FaceNestColors.background,
                    padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 13),
                  ),
                  child: Text(type == RequestType.image ? 'Grant photo access' : 'Grant video access'),
                ),
                if (showSelectMore)
                  OutlinedButton(
                    onPressed: () => _manageLimitedAccess(type),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: FaceNestColors.textPrimary,
                      side: const BorderSide(color: FaceNestColors.border),
                      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
                    ),
                    child: const Text('Select more'),
                  ),
                OutlinedButton(
                  onPressed: _openSettings,
                  style: OutlinedButton.styleFrom(
                    foregroundColor: FaceNestColors.textPrimary,
                    side: const BorderSide(color: FaceNestColors.border),
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
                  ),
                  child: const Text('Open settings'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildLimitedBanner({
    required String label,
    required RequestType type,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      decoration: const BoxDecoration(
        color: FaceNestColors.surfaceElevated,
        border: Border(bottom: BorderSide(color: FaceNestColors.border)),
      ),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
            ),
          ),
          TextButton(
            onPressed: () => _manageLimitedAccess(type),
            child: const Text('Select more', style: TextStyle(color: FaceNestColors.accent)),
          ),
          TextButton(
            onPressed: _openSettings,
            child: const Text('Settings'),
          ),
        ],
      ),
    );
  }

  Widget _buildErrorOrEmptyState({
    required IconData icon,
    required String message,
    required VoidCallback onRetry,
    bool showSelectMore = false,
    RequestType? selectMoreType,
  }) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, color: FaceNestColors.textMuted, size: 32),
            const SizedBox(height: 12),
            Text(
              message,
              textAlign: TextAlign.center,
              style: const TextStyle(color: FaceNestColors.textPrimary, fontSize: 13, height: 1.45),
            ),
            const SizedBox(height: 16),
            Wrap(
              spacing: 10,
              runSpacing: 10,
              alignment: WrapAlignment.center,
              children: [
                FilledButton(
                  onPressed: onRetry,
                  style: FilledButton.styleFrom(
                    backgroundColor: FaceNestColors.accent,
                    foregroundColor: FaceNestColors.background,
                  ),
                  child: const Text('Retry'),
                ),
                if (showSelectMore && selectMoreType != null)
                  OutlinedButton(
                    onPressed: () => _manageLimitedAccess(selectMoreType),
                    child: const Text('Select more'),
                  ),
                OutlinedButton(
                  onPressed: _openSettings,
                  child: const Text('Open settings'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildImagesTab() {
    if (!_access.hasImages) {
      return _buildPermissionCard(
        title: 'Photo access needed',
        stateLabel: MediaAccessSummary.labelFor(_access.images),
        message: _access.describeMissingForImages(),
        type: RequestType.image,
        showSelectMore: _access.isImagesLimited,
      );
    }

    return Column(
      children: [
        if (_access.isImagesLimited)
          _buildLimitedBanner(
            label: 'Limited photo access — showing only chosen photos.',
            type: RequestType.image,
          ),
        Expanded(child: _buildAlbumsBody()),
      ],
    );
  }

  Widget _buildAlbumsBody() {
    if (_loadingImages) {
      return const Center(
        child: CircularProgressIndicator(color: FaceNestColors.accent),
      );
    }
    if (_imageError != null && _imageAlbums.isEmpty) {
      return _buildErrorOrEmptyState(
        icon: Icons.error_outline,
        message: _imageError!,
        onRetry: _loadImageAlbums,
        showSelectMore: _access.isImagesLimited,
        selectMoreType: RequestType.image,
      );
    }
    if (_imageAlbums.isEmpty) {
      return _buildErrorOrEmptyState(
        icon: Icons.photo_album_outlined,
        message: _access.isImagesLimited
            ? 'No photos are currently selected. Tap "Select more" to choose photos or open Settings for full access.'
            : 'No image folders found on this device. Tap Retry after adding photos or verify media permissions.',
        onRetry: _loadImageAlbums,
        showSelectMore: _access.isImagesLimited,
        selectMoreType: RequestType.image,
      );
    }

    return RefreshIndicator(
      color: FaceNestColors.accent,
      onRefresh: _loadImageAlbums,
      child: ListView.separated(
        padding: const EdgeInsets.all(16),
        itemCount: _imageAlbums.length + 1 + (_imageError != null ? 1 : 0),
        separatorBuilder: (_, __) => const SizedBox(height: 10),
        itemBuilder: (context, index) {
          if (index == 0) {
            return Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Text(
                '${_imageAlbums.length} image folders · '
                '${MediaAccessSummary.labelFor(_access.images)} · '
                '$_cachedCount cached',
                style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
              ),
            );
          }
          if (_imageError != null && index == 1) {
            return Text(
              _imageError!,
              style: const TextStyle(fontSize: 12, color: FaceNestColors.danger),
            );
          }

          final albumIdx = index - 1 - (_imageError != null ? 1 : 0);
          final album = _imageAlbums[albumIdx];
          final preview = _imagePreviews[album.id];
          final count = preview?.count;
          final cover = preview?.cover;

          return Card(
            child: InkWell(
              borderRadius: BorderRadius.circular(10),
              onTap: () => Navigator.of(context).push(
                MaterialPageRoute(
                  builder: (_) => AlbumSelectionScreen(
                    album: album,
                    controller: widget.controller,
                    isLimitedAccess: _access.isImagesLimited,
                    onSelectMore: () => _manageLimitedAccess(RequestType.image),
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
                                errorBuilder: (_, __, ___) => const Icon(
                                  Icons.broken_image_outlined,
                                  color: FaceNestColors.textMuted,
                                ),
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
                            count != null
                                ? '$count photos'
                                : (preview?.error != null ? 'Count unavailable' : 'Loading...'),
                            style: const TextStyle(
                              fontSize: 12,
                              color: FaceNestColors.textMuted,
                            ),
                          ),
                        ],
                      ),
                    ),
                    TextButton(
                      // Only disable when explicitly known to be empty (count == 0).
                      onPressed: count == 0
                          ? null
                          : () => Navigator.of(context).push(
                                MaterialPageRoute(
                                  builder: (_) => AlbumSelectionScreen(
                                    album: album,
                                    controller: widget.controller,
                                    selectAllOnOpen: true,
                                    isLimitedAccess: _access.isImagesLimited,
                                    onSelectMore: () => _manageLimitedAccess(RequestType.image),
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
      ),
    );
  }

  Widget _buildVideosTab() {
    if (!_access.hasVideos) {
      return _buildPermissionCard(
        title: 'Video access needed',
        stateLabel: MediaAccessSummary.labelFor(_access.videos),
        message: _access.describeMissingForVideos(),
        type: RequestType.video,
        showSelectMore: _access.isVideosLimited,
      );
    }

    return Column(
      children: [
        if (_access.isVideosLimited)
          _buildLimitedBanner(
            label: 'Limited video access — showing only chosen videos.',
            type: RequestType.video,
          ),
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
                    '${_selectedVideo!.width}×${_selectedVideo!.height})',
                    style: const TextStyle(fontSize: 12, height: 1.35),
                  ),
                ),
              ],
            ),
          ),
        Expanded(child: _buildVideoFoldersBody()),
      ],
    );
  }

  Widget _buildVideoFoldersBody() {
    if (_loadingVideos) {
      return const Center(
        child: CircularProgressIndicator(color: FaceNestColors.accent),
      );
    }
    if (_videoError != null && _videoFolders.isEmpty) {
      return _buildErrorOrEmptyState(
        icon: Icons.error_outline,
        message: _videoError!,
        onRetry: _loadVideoFolders,
        showSelectMore: _access.isVideosLimited,
        selectMoreType: RequestType.video,
      );
    }
    if (_videoFolders.isEmpty) {
      return _buildErrorOrEmptyState(
        icon: Icons.video_library_outlined,
        message: _access.isVideosLimited
            ? 'No videos are currently selected. Tap "Select more" to choose videos or open Settings for full access.'
            : 'No video folders found on this device. Tap Retry after adding videos or verify media permissions.',
        onRetry: _loadVideoFolders,
        showSelectMore: _access.isVideosLimited,
        selectMoreType: RequestType.video,
      );
    }

    return RefreshIndicator(
      color: FaceNestColors.accent,
      onRefresh: _loadVideoFolders,
      child: ListView.separated(
        padding: const EdgeInsets.all(16),
        itemCount: _videoFolders.length + 1 + (_videoError != null ? 1 : 0),
        separatorBuilder: (_, __) => const SizedBox(height: 10),
        itemBuilder: (context, index) {
          if (index == 0) {
            return Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Text(
                '${_videoFolders.length} video folders · ${MediaAccessSummary.labelFor(_access.videos)}',
                style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
              ),
            );
          }
          if (_videoError != null && index == 1) {
            return Text(
              _videoError!,
              style: const TextStyle(fontSize: 12, color: FaceNestColors.danger),
            );
          }

          final fIdx = index - 1 - (_videoError != null ? 1 : 0);
          final folder = _videoFolders[fIdx];
          final preview = _videoPreviews[folder.id];
          final count = preview?.count;
          final cover = preview?.cover;

          return Card(
            child: InkWell(
              borderRadius: BorderRadius.circular(10),
              onTap: () => _openVideoFolder(folder),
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
                            ? const Icon(Icons.videocam_outlined, color: FaceNestColors.textMuted)
                            : Stack(
                                fit: StackFit.expand,
                                children: [
                                  AssetEntityImage(
                                    cover,
                                    isOriginal: false,
                                    thumbnailSize: const ThumbnailSize.square(180),
                                    fit: BoxFit.cover,
                                    errorBuilder: (_, __, ___) => const Icon(
                                      Icons.videocam_outlined,
                                      color: FaceNestColors.textMuted,
                                    ),
                                  ),
                                  const Positioned(
                                    right: 4,
                                    bottom: 4,
                                    child: Icon(
                                      Icons.play_circle_fill,
                                      size: 16,
                                      color: FaceNestColors.textPrimary,
                                    ),
                                  ),
                                ],
                              ),
                      ),
                    ),
                    const SizedBox(width: 14),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            folder.name,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                              fontSize: 15,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                          const SizedBox(height: 3),
                          Text(
                            count != null
                                ? '$count videos'
                                : (preview?.error != null ? 'Count unavailable' : 'Loading...'),
                            style: const TextStyle(
                              fontSize: 12,
                              color: FaceNestColors.textMuted,
                            ),
                          ),
                        ],
                      ),
                    ),
                    const Icon(Icons.chevron_right, color: FaceNestColors.textMuted, size: 20),
                  ],
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

class _FolderPreview {
  final int? count;
  final AssetEntity? cover;
  final String? error;

  const _FolderPreview({
    required this.count,
    required this.cover,
    this.error,
  });
}
