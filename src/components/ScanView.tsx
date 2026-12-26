import { useRef } from 'react';
import { FolderOpen, Upload, X } from 'lucide-react';
import type { EngineImportResult, ScannedLocalFile } from '../types/facenest';

interface ScanViewProps {
  localFiles: ScannedLocalFile[];
  rootFolderName: string | null;
  excludedCount: number;
  isReading: boolean;
  readDone: number;
  readTotal: number;
  onPickFolder: (files: FileList) => void;
  onImportEngineJson: (file: File) => void;
  onClearFolder: () => void;
  engineResult: EngineImportResult | null;
  onOpenFolders: () => void;
  importError: string | null;
}

export function ScanView({
  localFiles,
  rootFolderName,
  excludedCount,
  isReading,
  readDone,
  readTotal,
  onPickFolder,
  onImportEngineJson,
  onClearFolder,
  engineResult,
  onOpenFolders,
  importError,
}: ScanViewProps) {
  const folderRef = useRef<HTMLInputElement>(null);
  const jsonRef = useRef<HTMLInputElement>(null);

  const duplicateCount = localFiles.filter((f) => f.isDuplicateFilename).length;
  const unreadableCount = localFiles.filter((f) => f.status === 'unreadable').length;
  const heicCount = localFiles.filter((f) => f.status === 'needs-native-heic').length;

  const progressPct = readTotal > 0 ? Math.round((readDone / readTotal) * 100) : 0;

  return (
    <div className="space-y-10">
      {/* Primary action block */}
      <section className="space-y-5 max-w-2xl">
        <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-[#F2EFE9] [text-wrap:balance]">
          Sort photos by person, offline
        </h1>
        <p className="text-[15px] leading-relaxed text-[#9A968F]">
          Pick one folder on your computer to scan every JPG, PNG, WEBP, and HEIC image inside it and its subfolders. FaceNest copies matches into one folder per person and never moves or deletes originals.
        </p>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <input
            ref={folderRef}
            type="file"
            multiple
            webkitdirectory=""
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onPickFolder(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <input
            ref={jsonRef}
            type="file"
            accept=".json,application/json"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                onImportEngineJson(file);
                e.target.value = '';
              }
            }}
          />

          <button
            type="button"
            onClick={() => folderRef.current?.click()}
            disabled={isReading}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-medium bg-[#D99B26] text-[#0A0A0B] hover:bg-[#E5A935] fn-transition cursor-pointer whitespace-nowrap disabled:opacity-50"
          >
            <FolderOpen className="w-4 h-4" />
            Choose folder
          </button>

          <button
            type="button"
            onClick={() => jsonRef.current?.click()}
            disabled={isReading}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium text-[#F2EFE9] bg-[#141416] hover:bg-[#1A1A1E] border border-[#26262A] fn-transition cursor-pointer whitespace-nowrap disabled:opacity-50"
          >
            <Upload className="w-4 h-4 text-[#9A968F]" />
            Open engine results JSON
          </button>
        </div>

        <p className="text-xs leading-relaxed text-[#9A968F] pt-1">
          This browser view reads real folder files, EXIF orientation, blur scores, unreadable files, and duplicate filenames. Face detection and embeddings (SCRFD and ArcFace via ONNX Runtime) run locally in the PC engine and Flutter app with no fake data or simulated progress.
        </p>

        {importError && (
          <p role="alert" className="text-sm text-[#E07A76]">
            {importError}
          </p>
        )}
      </section>

      {/* Real reading progress (only visible when genuinely decoding user files) */}
      {isReading && (
        <section className="fn-surface rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between text-sm tabular-nums">
            <span className="text-[#F2EFE9]">
              Reading files in {rootFolderName ?? 'folder'}
            </span>
            <span className="text-[#9A968F]">
              {readDone} of {readTotal} ({progressPct}%)
            </span>
          </div>
          <div
            className="h-1.5 rounded-sm bg-[#26262A] overflow-hidden"
            role="progressbar"
            aria-valuenow={progressPct}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Folder reading progress"
          >
            <div
              className="h-full bg-[#D99B26] origin-left fn-transition"
              style={{ transform: `scaleX(${readTotal > 0 ? readDone / readTotal : 0})` }}
            />
          </div>
        </section>
      )}

      {/* Loaded PC engine results summary */}
      {engineResult && (
        <section className="fn-surface rounded-lg p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="space-y-1">
            <p className="text-sm font-medium text-[#F2EFE9]">
              Engine results loaded from {engineResult.input_dir}
            </p>
            <p className="text-xs text-[#9A968F] tabular-nums">
              {engineResult.clusters.length} people
              <span aria-hidden="true"> · </span>
              {engineResult.review_faces.length} in Review
              <span aria-hidden="true"> · </span>
              {engineResult.no_face_paths.length} in No Face
              <span aria-hidden="true"> · </span>
              {engineResult.unreadable_files.length} unreadable
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenFolders}
            className="text-sm font-medium text-[#D99B26] hover:text-[#E5A935] fn-transition cursor-pointer whitespace-nowrap self-start sm:self-auto"
          >
            View folders
          </button>
        </section>
      )}

      {/* Real scanned folder summary + large photo grid */}
      {localFiles.length > 0 && (
        <section className="space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3 border-b border-[#26262A] pb-4">
            <div className="space-y-1">
              <h2 className="text-lg font-medium text-[#F2EFE9]">
                {rootFolderName ?? 'Selected folder'}
              </h2>
              <p className="text-xs text-[#9A968F] tabular-nums">
                {localFiles.length} supported images
                <span aria-hidden="true"> · </span>
                {duplicateCount} duplicate filenames renamed safely
                {heicCount > 0 && (
                  <>
                    <span aria-hidden="true"> · </span>
                    {heicCount} HEIC (decoded by native engine)
                  </>
                )}
                {unreadableCount > 0 && (
                  <>
                    <span aria-hidden="true"> · </span>
                    {unreadableCount} unreadable
                  </>
                )}
                {excludedCount > 0 && (
                  <>
                    <span aria-hidden="true"> · </span>
                    {excludedCount} excluded inside FaceNest_Sorted
                  </>
                )}
              </p>
            </div>
            <button
              type="button"
              onClick={onClearFolder}
              className="inline-flex items-center gap-1.5 text-xs text-[#9A968F] hover:text-[#F2EFE9] fn-transition cursor-pointer self-start sm:self-auto"
            >
              <X className="w-3.5 h-3.5" />
              Clear folder
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-5">
            {localFiles.map((file) => (
              <article key={file.id} className="space-y-2.5">
                <div className="aspect-square rounded-lg overflow-hidden bg-[#141416] border border-[#26262A] flex items-center justify-center">
                  {file.previewUrl ? (
                    <img
                      src={file.previewUrl}
                      alt={file.filename}
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <span className="text-xs text-[#9A968F] px-3 text-center">
                      {file.status === 'needs-native-heic'
                        ? 'HEIC preview runs in native app'
                        : 'Unreadable file'}
                    </span>
                  )}
                </div>
                <div className="space-y-0.5 min-w-0">
                  <p className="text-xs font-medium text-[#F2EFE9] truncate" title={file.relativePath}>
                    {file.plannedCopyName}
                  </p>
                  <p className="text-[11px] text-[#9A968F] tabular-nums truncate">
                    {file.status === 'unreadable' && (file.errorReason ?? 'Could not decode image')}
                    {file.status === 'needs-native-heic' && `HEIC · ${Math.round(file.sizeBytes / 1024)} KB`}
                    {file.status === 'ok' && (
                      <>
                        {file.blurScore !== undefined ? `Sharpness ${Math.round(file.blurScore)}` : ''}
                        {file.exifOrientation > 1 ? ` · EXIF ${file.exifOrientation}` : ''}
                        {file.isDuplicateFilename ? ' · Duplicate kept' : ''}
                      </>
                    )}
                  </p>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
