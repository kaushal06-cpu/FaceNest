import 'package:flutter_test/flutter_test.dart';
import 'package:photo_manager/photo_manager.dart';
import 'package:facenest/engine/media_permission_helper.dart';

void main() {
  group('MediaAccessSummary permission messaging', () {
    test('reports full access cleanly for both photos and videos', () {
      const s = MediaAccessSummary(
        images: PermissionState.authorized,
        videos: PermissionState.authorized,
      );
      expect(s.hasImages, isTrue);
      expect(s.hasVideos, isTrue);
      expect(s.isImagesFull, isTrue);
      expect(s.isVideosFull, isTrue);
      expect(s.isImagesLimited, isFalse);
      expect(s.isVideosLimited, isFalse);
      expect(s.describeMissingForImages(), isEmpty);
      expect(s.describeMissingForVideos(), isEmpty);
    });

    test('keeps image access working when videos are denied (Android 13+)', () {
      const s = MediaAccessSummary(
        images: PermissionState.authorized,
        videos: PermissionState.denied,
      );
      expect(s.hasImages, isTrue);
      expect(s.hasVideos, isFalse);
      expect(s.describeMissingForImages(), isEmpty);
      expect(s.describeMissingForVideos(), contains('Video access is missing'));
    });

    test('explains limited access clearly (Android 14+)', () {
      const s = MediaAccessSummary(
        images: PermissionState.limited,
        videos: PermissionState.limited,
      );
      expect(s.hasImages, isTrue);
      expect(s.hasVideos, isTrue);
      expect(s.isImagesLimited, isTrue);
      expect(s.isVideosLimited, isTrue);
      expect(s.describeMissingForImages(), contains('Select more'));
      expect(s.describeMissingForVideos(), contains('Select more'));
    });

    test('explains denied access clearly for Android 12/13/14+', () {
      const s = MediaAccessSummary(
        images: PermissionState.denied,
        videos: PermissionState.denied,
      );
      expect(s.hasAnyAccess, isFalse);
      expect(s.describeMissingForImages(), contains('Android 12'));
      expect(s.describeMissingForImages(), contains('Android 13+'));
      expect(s.describeMissingForImages(), contains('Android 14+'));
    });
  });
}
