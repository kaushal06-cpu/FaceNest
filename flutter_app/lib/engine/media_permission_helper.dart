import 'package:photo_manager/photo_manager.dart';

/// Tracks photo and video permissions independently so Android 13/14+ users
/// who allow only photos or only videos never get locked out of the other tab.
class MediaAccessSummary {
  final PermissionState images;
  final PermissionState videos;

  const MediaAccessSummary({
    required this.images,
    required this.videos,
  });

  bool get hasImages => images.hasAccess;
  bool get hasVideos => videos.hasAccess;
  bool get hasAnyAccess => hasImages || hasVideos;

  bool get isImagesFull => images.isAuth;
  bool get isVideosFull => videos.isAuth;

  bool get isImagesLimited => images == PermissionState.limited;
  bool get isVideosLimited => videos == PermissionState.limited;

  static String labelFor(PermissionState state) {
    switch (state) {
      case PermissionState.authorized:
        return 'Full access';
      case PermissionState.limited:
        return 'Limited (selected only)';
      case PermissionState.denied:
        return 'Denied';
      case PermissionState.restricted:
        return 'Restricted by device';
      case PermissionState.notDetermined:
        return 'Not granted yet';
    }
  }

  /// Plain-language explanation of what is missing for the active tab.
  /// Works cleanly across Android 12 (single storage permission),
  /// Android 13 (separate Photos and Videos), and Android 14+ (partial access).
  String describeMissingForImages() {
    if (isImagesFull) return '';
    if (isImagesLimited) {
      return 'Limited photo access is active. FaceNest can only see the photos you chose. '
          'Tap "Select more" to include more photos or open Settings to allow full photo access.';
    }
    if (images == PermissionState.restricted) {
      return 'Photo access is blocked by device policy or parental controls.';
    }
    return 'Photo access is missing. On Android 12 allow Storage; on Android 13+ allow '
        '"Photos and videos" (or choose specific photos on Android 14+).';
  }

  String describeMissingForVideos() {
    if (isVideosFull) return '';
    if (isVideosLimited) {
      return 'Limited video access is active. FaceNest can only see the videos you chose. '
          'Tap "Select more" to include more videos or open Settings to allow full video access.';
    }
    if (videos == PermissionState.restricted) {
      return 'Video access is blocked by device policy or parental controls.';
    }
    return 'Video access is missing. On Android 12 allow Storage; on Android 13+ allow '
        'Video access in system permissions (or select specific videos on Android 14+).';
  }
}

class MediaPermissionHelper {
  static const PermissionRequestOption _imageOption = PermissionRequestOption(
    androidPermission: AndroidPermission(
      type: RequestType.image,
      mediaLocation: false,
    ),
  );

  static const PermissionRequestOption _videoOption = PermissionRequestOption(
    androidPermission: AndroidPermission(
      type: RequestType.video,
      mediaLocation: false,
    ),
  );

  static PermissionRequestOption _optionFor(RequestType type) {
    if (type == RequestType.video) return _videoOption;
    return _imageOption;
  }

  /// Reads current OS permission state without triggering a permission prompt.
  static Future<MediaAccessSummary> checkPermissions() async {
    PermissionState images = PermissionState.denied;
    PermissionState videos = PermissionState.denied;
    try {
      images = await PhotoManager.getPermissionState(requestOption: _imageOption);
    } catch (_) {
      images = PermissionState.denied;
    }
    try {
      videos = await PhotoManager.getPermissionState(requestOption: _videoOption);
    } catch (_) {
      videos = PermissionState.denied;
    }
    return MediaAccessSummary(images: images, videos: videos);
  }

  /// Requests image and/or video permissions independently with safe error handling.
  /// Never throws an unhandled PlatformException.
  static Future<({MediaAccessSummary summary, String? error})> requestPermissions({
    RequestType? only,
  }) async {
    String? firstError;
    PermissionState images = PermissionState.denied;
    PermissionState videos = PermissionState.denied;

    if (only == null || only == RequestType.image) {
      try {
        images = await PhotoManager.requestPermissionExtend(requestOption: _imageOption);
      } catch (err) {
        firstError ??= 'Could not request photo permission: $err';
      }
    } else {
      try {
        images = await PhotoManager.getPermissionState(requestOption: _imageOption);
      } catch (_) {}
    }

    if (only == null || only == RequestType.video) {
      try {
        videos = await PhotoManager.requestPermissionExtend(requestOption: _videoOption);
      } catch (err) {
        firstError ??= 'Could not request video permission: $err';
      }
    } else {
      try {
        videos = await PhotoManager.getPermissionState(requestOption: _videoOption);
      } catch (_) {}
    }

    return (
      summary: MediaAccessSummary(images: images, videos: videos),
      error: firstError,
    );
  }

  /// Opens the Android 14+ / iOS limited-selection picker safely.
  /// Returns an error message instead of silently failing when unsupported.
  static Future<String?> presentLimitedSafely(RequestType type) async {
    try {
      final state = await PhotoManager.getPermissionState(
        requestOption: _optionFor(type),
      );
      if (state.isAuth) {
        return 'Full access is already granted.';
      }
      await PhotoManager.presentLimited(type: type);
      return null;
    } catch (err) {
      return 'Could not open the selected-media picker ($err). Use "Open settings" instead.';
    }
  }

  static Future<String?> openSettingsSafely() async {
    try {
      await PhotoManager.openSetting();
      return null;
    } catch (err) {
      return 'Could not open app settings: $err';
    }
  }
}
