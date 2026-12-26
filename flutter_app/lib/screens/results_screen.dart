import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import 'package:photo_manager_image_provider/photo_manager_image_provider.dart';
import '../engine/album_saver.dart';
import '../engine/models.dart';
import '../engine/scan_controller.dart';
import '../theme/facenest_theme.dart';

class ResultsScreen extends StatefulWidget {
  final ScanController controller;
  final ClusterOutcome initialOutcome;
  final Map<String, AssetEntity> assetsById;

  const ResultsScreen({
    super.key,
    required this.controller,
    required this.initialOutcome,
    required this.assetsById,
  });

  @override
  State<ResultsScreen> createState() => _ResultsScreenState();
}

class _ResultsScreenState extends State<ResultsScreen> {
  late ClusterOutcome _outcome;
  late double _threshold;
  bool _saving = false;
  String? _saveStatus;
  SaveOutcome? _savedOutcome;

  @override
  void initState() {
    super.initState();
    _outcome = widget.initialOutcome;
    _threshold = widget.initialOutcome.threshold;
  }

  Future<void> _regroup(double newThreshold) async {
    setState(() => _threshold = newThreshold);
    final updated = await widget.controller.regroup(newThreshold);
    if (!mounted || updated == null) return;
    setState(() => _outcome = updated);
  }

  Future<void> _saveAlbums() async {
    setState(() {
      _saving = true;
      _saveStatus = 'Copying photos into new albums...';
      _savedOutcome = null;
    });

    final saver = AlbumSaver();
    final result = await saver.saveClusterOutcome(
      outcome: _outcome,
      onProgress: (albumName, saved, total) {
        if (!mounted) return;
        setState(() => _saveStatus = 'Saving $albumName ($saved / $total)...');
      },
    );

    if (!mounted) return;
    setState(() {
      _saving = false;
      _savedOutcome = result;
      _saveStatus =
          'Saved ${result.totalCopiesWritten} copies across ${result.savedPerAlbum.length} albums. '
          'Originals were not moved or deleted.';
    });
  }

  @override
  Widget build(BuildContext context) {
    final buckets = <_BucketView>[
      for (final p in _outcome.people)
        _BucketView(name: p.name, assetIds: p.assetIds),
      if (_outcome.reviewPhotos.isNotEmpty)
        _BucketView(
          name: 'Review',
          assetIds: _outcome.reviewPhotos.map((r) => r.assetId).toList(),
        ),
      if (_outcome.noFacePhotos.isNotEmpty)
        _BucketView(
          name: 'No Face',
          assetIds: _outcome.noFacePhotos.map((r) => r.assetId).toList(),
        ),
    ];

    return Scaffold(
      appBar: AppBar(
        title: Text('${_outcome.people.length} people found'),
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: FaceNestColors.border),
        ),
      ),
      body: Column(
        children: [
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
            decoration: const BoxDecoration(
              color: FaceNestColors.surface,
              border: Border(bottom: BorderSide(color: FaceNestColors.border)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Text(
                      'Regroup threshold',
                      style: TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                    ),
                    Expanded(
                      child: Slider(
                        value: _threshold,
                        min: 0.30,
                        max: 0.75,
                        onChangeEnd: _regroup,
                        onChanged: (v) => setState(() => _threshold = v),
                      ),
                    ),
                    Text(
                      _threshold.toStringAsFixed(2),
                      style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                    ),
                  ],
                ),
                Text(
                  '${_outcome.totalPhotos} scanned · ${_outcome.reviewPhotos.length} Review · '
                  '${_outcome.noFacePhotos.length} No Face'
                  '${_outcome.unreadablePhotos.isNotEmpty ? " · ${_outcome.unreadablePhotos.length} unreadable" : ""}',
                  style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                ),
                if (_saveStatus != null) ...[
                  const SizedBox(height: 6),
                  Text(
                    _saveStatus!,
                    style: const TextStyle(fontSize: 12, color: FaceNestColors.accent),
                  ),
                ],
              ],
            ),
          ),
          Expanded(
            child: ListView.separated(
              padding: const EdgeInsets.all(16),
              itemCount: buckets.length + (_outcome.unreadablePhotos.isNotEmpty ? 1 : 0),
              separatorBuilder: (_, __) => const SizedBox(height: 12),
              itemBuilder: (context, idx) {
                if (idx == buckets.length) {
                  return Card(
                    child: Padding(
                      padding: const EdgeInsets.all(14),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Unreadable files (${_outcome.unreadablePhotos.length})',
                            style: const TextStyle(
                              fontWeight: FontWeight.w600,
                              color: FaceNestColors.danger,
                            ),
                          ),
                          const SizedBox(height: 6),
                          for (final u in _outcome.unreadablePhotos.take(10))
                            Text(
                              '• ${u.fileName}${u.errorMessage != null ? " (${u.errorMessage})" : ""}',
                              style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                            ),
                        ],
                      ),
                    ),
                  );
                }

                final b = buckets[idx];
                final previewAssets = b.assetIds
                    .take(4)
                    .map((id) => widget.assetsById[id])
                    .whereType<AssetEntity>()
                    .toList();

                return Card(
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            Text(
                              b.name,
                              style: const TextStyle(
                                fontSize: 16,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                            Text(
                              '${b.assetIds.length} photos',
                              style: const TextStyle(
                                fontSize: 12,
                                color: FaceNestColors.textMuted,
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 10),
                        SizedBox(
                          height: 76,
                          child: ListView.separated(
                            scrollDirection: Axis.horizontal,
                            itemCount: previewAssets.length,
                            separatorBuilder: (_, __) => const SizedBox(width: 6),
                            itemBuilder: (_, pIdx) => ClipRRect(
                              borderRadius: BorderRadius.circular(6),
                              child: SizedBox(
                                width: 76,
                                height: 76,
                                child: AssetEntityImage(
                                  previewAssets[pIdx],
                                  isOriginal: false,
                                  thumbnailSize: const ThumbnailSize.square(200),
                                  fit: BoxFit.cover,
                                ),
                              ),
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
      ),
      bottomNavigationBar: SafeArea(
        child: Container(
          padding: const EdgeInsets.all(16),
          decoration: const BoxDecoration(
            color: FaceNestColors.surface,
            border: Border(top: BorderSide(color: FaceNestColors.border)),
          ),
          child: SizedBox(
            width: double.infinity,
            child: FilledButton(
              onPressed: (_saving || buckets.isEmpty) ? null : _saveAlbums,
              style: FilledButton.styleFrom(
                backgroundColor: FaceNestColors.accent,
                foregroundColor: FaceNestColors.background,
                padding: const EdgeInsets.symmetric(vertical: 14),
              ),
              child: Text(
                _saving
                    ? 'Saving albums...'
                    : _savedOutcome != null
                        ? 'Save again as copies'
                        : 'Save as albums (copy only)',
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _BucketView {
  final String name;
  final List<String> assetIds;

  const _BucketView({required this.name, required this.assetIds});
}
