import 'package:flutter/material.dart';
import 'package:photo_manager/photo_manager.dart';
import '../engine/models.dart';
import '../engine/scan_controller.dart';
import '../theme/facenest_theme.dart';
import 'results_screen.dart';

class ScanProgressScreen extends StatefulWidget {
  final ScanController controller;
  final List<AssetEntity> assets;
  final double similarityThreshold;

  const ScanProgressScreen({
    super.key,
    required this.controller,
    required this.assets,
    required this.similarityThreshold,
  });

  @override
  State<ScanProgressScreen> createState() => _ScanProgressScreenState();
}

class _ScanProgressScreenState extends State<ScanProgressScreen> {
  late final Map<String, AssetEntity> _assetsById;

  @override
  void initState() {
    super.initState();
    _assetsById = {for (final a in widget.assets) a.id: a};
    widget.controller.addListener(_onUpdate);
    WidgetsBinding.instance.addPostFrameCallback((_) => _run());
  }

  @override
  void dispose() {
    widget.controller.removeListener(_onUpdate);
    super.dispose();
  }

  void _onUpdate() {
    if (mounted) setState(() {});
  }

  Future<void> _run() async {
    final outcome = await widget.controller.scanSelectedAssets(
      assets: widget.assets,
      similarityThreshold: widget.similarityThreshold,
    );
    if (!mounted) return;
    if (outcome != null) {
      Navigator.of(context).pushReplacement(
        MaterialPageRoute(
          builder: (_) => ResultsScreen(
            controller: widget.controller,
            initialOutcome: outcome,
            assetsById: _assetsById,
          ),
        ),
      );
    }
  }

  String _formatSeconds(double sec) {
    final total = sec.round();
    final m = total ~/ 60;
    final s = total % 60;
    return m > 0 ? '${m}m ${s}s' : '${s}s';
  }

  @override
  Widget build(BuildContext context) {
    final p = widget.controller.progress;
    final active = p.phase == ScanPhase.preparing ||
        p.phase == ScanPhase.scanning ||
        p.phase == ScanPhase.clustering;

    return PopScope(
      canPop: !active,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && active) {
          widget.controller.cancelScan();
        }
      },
      child: Scaffold(
        appBar: AppBar(
          title: const Text('Scanning offline'),
          automaticallyImplyLeading: !active,
          bottom: PreferredSize(
            preferredSize: const Size.fromHeight(1),
            child: Container(height: 1, color: FaceNestColors.border),
          ),
        ),
        body: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                p.message ?? 'Preparing...',
                style: const TextStyle(fontSize: 22, fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 18),
              ClipRRect(
                borderRadius: BorderRadius.circular(4),
                child: LinearProgressIndicator(
                  minHeight: 8,
                  value: p.phase == ScanPhase.preparing ? null : p.fraction,
                  backgroundColor: FaceNestColors.border,
                  valueColor: const AlwaysStoppedAnimation(FaceNestColors.accent),
                ),
              ),
              const SizedBox(height: 16),
              Wrap(
                spacing: 24,
                runSpacing: 12,
                children: [
                  _Stat(label: 'Progress', value: '${p.processed} / ${p.total}'),
                  _Stat(label: 'From cache', value: '${p.cacheHits}'),
                  _Stat(label: 'Unreadable', value: '${p.failedCount}'),
                  _Stat(label: 'Elapsed', value: _formatSeconds(p.elapsedSeconds)),
                  if (p.etaSeconds != null)
                    _Stat(label: 'ETA', value: _formatSeconds(p.etaSeconds!)),
                ],
              ),
              if (p.currentFile.isNotEmpty) ...[
                const SizedBox(height: 18),
                Text(
                  p.currentFile,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
                ),
              ],
              const Spacer(),
              const Text(
                'Processing happens locally in the background. Originals are never moved or deleted.',
                style: TextStyle(fontSize: 12, color: FaceNestColors.textMuted),
              ),
              const SizedBox(height: 14),
              SizedBox(
                width: double.infinity,
                child: active
                    ? OutlinedButton(
                        onPressed: widget.controller.cancelScan,
                        style: OutlinedButton.styleFrom(
                          foregroundColor: FaceNestColors.textPrimary,
                          side: const BorderSide(color: FaceNestColors.border),
                          padding: const EdgeInsets.symmetric(vertical: 14),
                        ),
                        child: const Text('Cancel scan'),
                      )
                    : FilledButton(
                        onPressed: () => Navigator.of(context).pop(),
                        style: FilledButton.styleFrom(
                          backgroundColor: FaceNestColors.accent,
                          foregroundColor: FaceNestColors.background,
                          padding: const EdgeInsets.symmetric(vertical: 14),
                        ),
                        child: const Text('Back to album'),
                      ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _Stat extends StatelessWidget {
  final String label;
  final String value;

  const _Stat({required this.label, required this.value});

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          label.toUpperCase(),
          style: const TextStyle(
            fontSize: 10,
            letterSpacing: 1.0,
            color: FaceNestColors.textMuted,
          ),
        ),
        const SizedBox(height: 2),
        Text(
          value,
          style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
        ),
      ],
    );
  }
}
