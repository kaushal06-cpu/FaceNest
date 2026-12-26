import type { EngineImportResult, ScannedLocalFile } from '../types/facenest';

interface ReviewViewProps {
  localFiles: ScannedLocalFile[];
  engineResult: EngineImportResult | null;
}

export function ReviewView({ localFiles, engineResult }: ReviewViewProps) {
  const localUnreadable = localFiles.filter((f) => f.status === 'unreadable');
  const localHeic = localFiles.filter((f) => f.status === 'needs-native-heic');
  const localDuplicates = localFiles.filter((f) => f.isDuplicateFilename);

  const engineReview = engineResult?.review_faces ?? [];
  const engineNoFace = engineResult?.no_face_paths ?? [];
  const engineUnreadable = engineResult?.unreadable_files ?? [];

  const isEmpty =
    localUnreadable.length === 0 &&
    localHeic.length === 0 &&
    localDuplicates.length === 0 &&
    engineReview.length === 0 &&
    engineNoFace.length === 0 &&
    engineUnreadable.length === 0;

  return (
    <div className="space-y-8 max-w-4xl">
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold text-[#F2EFE9]">Review and issues</h1>
        <p className="text-sm text-[#9A968F]">
          Blurry or uncertain faces, photos with no faces, unreadable files, and duplicate filenames kept safely.
        </p>
      </div>

      {isEmpty ? (
        <section className="fn-surface rounded-lg p-8 text-sm text-[#9A968F]">
          Nothing flagged yet. Choose a folder or open an engine results JSON file in Scan.
        </section>
      ) : (
        <div className="space-y-6">
          {engineReview.length > 0 && (
            <section className="fn-surface rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-medium text-[#F2EFE9] tabular-nums">
                Review faces ({engineReview.length})
              </h2>
              <ul className="divide-y divide-[#26262A]">
                {engineReview.map((f) => (
                  <li key={f.face_id} className="py-2.5 flex flex-col sm:flex-row sm:justify-between gap-1 text-xs">
                    <span className="text-[#F2EFE9] truncate">{f.photo_path}</span>
                    <span className="text-[#9A968F] tabular-nums shrink-0">
                      Conf {Math.round(f.det_score * 100)}% · Sharpness {Math.round(f.blur_score)} · Size {Math.round(f.face_size_px)}px
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {engineNoFace.length > 0 && (
            <section className="fn-surface rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-medium text-[#F2EFE9] tabular-nums">
                No Face ({engineNoFace.length})
              </h2>
              <ul className="divide-y divide-[#26262A] text-xs text-[#9A968F]">
                {engineNoFace.map((path) => (
                  <li key={path} className="py-2 truncate">{path}</li>
                ))}
              </ul>
            </section>
          )}

          {(engineUnreadable.length > 0 || localUnreadable.length > 0) && (
            <section className="fn-surface rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-medium text-[#F2EFE9] tabular-nums">
                Unreadable files ({engineUnreadable.length + localUnreadable.length})
              </h2>
              <ul className="divide-y divide-[#26262A] text-xs">
                {engineUnreadable.map((u) => (
                  <li key={u.path} className="py-2 flex flex-col sm:flex-row sm:justify-between gap-1">
                    <span className="text-[#F2EFE9] truncate">{u.path}</span>
                    <span className="text-[#E07A76] shrink-0">{u.reason}</span>
                  </li>
                ))}
                {localUnreadable.map((f) => (
                  <li key={f.id} className="py-2 flex flex-col sm:flex-row sm:justify-between gap-1">
                    <span className="text-[#F2EFE9] truncate">{f.relativePath}</span>
                    <span className="text-[#E07A76] shrink-0">{f.errorReason ?? 'Could not decode'}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {localDuplicates.length > 0 && (
            <section className="fn-surface rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-medium text-[#F2EFE9] tabular-nums">
                Duplicate filenames preserved ({localDuplicates.length})
              </h2>
              <ul className="divide-y divide-[#26262A] text-xs">
                {localDuplicates.map((f) => (
                  <li key={f.id} className="py-2 flex flex-col sm:flex-row sm:justify-between gap-1">
                    <span className="text-[#9A968F] truncate">{f.relativePath}</span>
                    <span className="text-[#D99B26] shrink-0">Saved as {f.plannedCopyName}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}

          {localHeic.length > 0 && (
            <section className="fn-surface rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-medium text-[#F2EFE9] tabular-nums">
                HEIC files ({localHeic.length})
              </h2>
              <p className="text-xs text-[#9A968F]">
                Most browsers cannot decode HEIC pixels natively. The local Python engine (pillow-heif) and Flutter app read and rotate HEIC photos directly.
              </p>
              <ul className="divide-y divide-[#26262A] text-xs text-[#9A968F]">
                {localHeic.map((f) => (
                  <li key={f.id} className="py-2 truncate">{f.relativePath}</li>
                ))}
              </ul>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
