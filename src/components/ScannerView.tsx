import { useRef, useState } from 'react';
import {
  Check,
  FolderOpen,
  ImagePlus,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react';
import { PIPELINE_STAGES } from '../data/sampleLibrary';
import type {
  PhotoItem,
  PipelineStageId,
  ScanResult,
  ScanThresholds,
} from '../types/facenest';

interface ScannerViewProps {
  photos: PhotoItem[];
  thresholds: ScanThresholds;
  onChangeThresholds: (next: ScanThresholds) => void;
  pipelineStage: PipelineStageId;
  stageProgress: number;
  isScanning: boolean;
  onRunScan: () => void;
  onUploadFiles: (files: FileList) => void;
  onResetSample: () => void;
  onClearLibrary: () => void;
  scanResult: ScanResult | null;
  onOpenPeople: () => void;
  rememberedCount: number;
}

const CATEGORY_LABEL: Record<PhotoItem['category'], string> = {
  sharp: 'Sharp',
  blurry: 'Blurry',
  'side-face': 'Side face',
  group: 'Group',
  'no-face': 'No face',
  custom: 'Uploaded',
};

export function ScannerView({
  photos,
  thresholds,
  onChangeThresholds,
  pipelineStage,
  stageProgress,
  isScanning,
  onRunScan,
  onUploadFiles,
  onResetSample,
  onClearLibrary,
  scanResult,
  onOpenPeople,
  rememberedCount,
}: ScannerViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [showThresholds, setShowThresholds] = useState(false);

  const stageOrder = PIPELINE_STAGES.map((s) => s.id);
  const currentIdx =
    pipelineStage === 'done'
      ? stageOrder.length
      : pipelineStage === 'idle'
        ? -1
        : stageOrder.indexOf(pipelineStage);

  const totalFaces = photos.reduce((sum, p) => sum + p.faces.length, 0);

  return (
    <div className="space-y-6 animate-fn-enter">
      {/* Main action & live scan progress card */}
      <section className="glass-panel rounded-2xl p-6 sm:p-7">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
          <div className="max-w-2xl space-y-2.5">
            <h1 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-white [text-wrap:balance]">
              Sort photos by person, completely offline
            </h1>
            <p className="text-sm sm:text-[15px] leading-relaxed text-slate-300">
              FaceNest scans your folder, detects faces with SCRFD, aligns and scores blur and size,
              generates ArcFace embeddings via ONNX Runtime, clusters with HDBSCAN, and copies matches
              into person folders without ever moving or deleting originals.
            </p>
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 pt-1 text-xs text-slate-400 tabular-nums">
              <span className="inline-flex items-center gap-1.5 text-cyan-300">
                <ShieldCheck className="w-3.5 h-3.5" />
                Copy-only safety
              </span>
              <span aria-hidden="true">·</span>
              <span>{photos.length} photos queued</span>
              <span aria-hidden="true">·</span>
              <span>{totalFaces} detected faces</span>
              <span aria-hidden="true">·</span>
              <span>{rememberedCount} remembered people</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  onUploadFiles(e.target.files);
                  e.target.value = '';
                }
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isScanning}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-medium text-slate-100 bg-slate-800/80 hover:bg-slate-700/80 border border-slate-600/50 transition-colors cursor-pointer whitespace-nowrap shrink-0 disabled:opacity-50"
            >
              <FolderOpen className="w-4 h-4 text-cyan-300" />
              Add Local Photos
            </button>
            <button
              type="button"
              onClick={onRunScan}
              disabled={isScanning || photos.length === 0}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold text-white fn-gradient-bg hover:opacity-95 transition-opacity shadow-lg shadow-violet-950/50 cursor-pointer whitespace-nowrap shrink-0 disabled:opacity-45"
            >
              <Play className="w-4 h-4 fill-current" />
              {isScanning ? 'Scanning...' : scanResult ? 'Re-scan Folder' : 'Run Scan'}
            </button>
          </div>
        </div>

        {/* Live progress bar & 6-stage pipeline */}
        <div className="mt-6 pt-5 border-t border-white/10">
          <div className="flex items-center justify-between text-xs mb-2.5">
            <span className="text-slate-300 font-medium">
              {pipelineStage === 'idle' && 'Pipeline ready — click Run Scan to sort photos'}
              {pipelineStage === 'done' && 'Scan complete — copied folders are ready to inspect'}
              {isScanning &&
                `Running stage: ${PIPELINE_STAGES.find((s) => s.id === pipelineStage)?.title ?? ''}`}
            </span>
            <span className="font-mono text-slate-300 tabular-nums">{Math.round(stageProgress)}%</span>
          </div>

          <div
            className="h-2 rounded-full bg-slate-800/90 overflow-hidden"
            role="progressbar"
            aria-valuenow={Math.round(stageProgress)}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Scan pipeline progress"
          >
            <div
              className="h-full fn-gradient-bg transition-transform duration-300 ease-out origin-left"
              style={{ transform: `scaleX(${Math.max(0, Math.min(1, stageProgress / 100))})` }}
            />
          </div>

          <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-2.5 mt-4">
            {PIPELINE_STAGES.map((stage, idx) => {
              const done = currentIdx > idx;
              const active = currentIdx === idx;
              return (
                <div
                  key={stage.id}
                  className={`rounded-xl px-3 py-2.5 border transition-colors ${
                    active
                      ? 'bg-violet-500/15 border-violet-400/50 text-white'
                      : done
                        ? 'bg-cyan-500/10 border-cyan-400/30 text-cyan-100'
                        : 'bg-slate-900/50 border-white/10 text-slate-400'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs font-medium">
                    <span className="truncate">{stage.title}</span>
                    {done && <Check className="w-3.5 h-3.5 text-cyan-300 shrink-0" />}
                  </div>
                  <p className="text-[11px] leading-snug mt-1 text-slate-400">
                    {stage.detail}
                  </p>
                </div>
              );
            })}
          </div>
        </div>

        {/* Summary result strip when a scan finishes */}
        {scanResult && (
          <div className="mt-5 pt-4 border-t border-white/10 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm tabular-nums">
              <span className="text-slate-200">
                <strong className="font-semibold text-white">{scanResult.clusters.length}</strong> person folders
              </span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="text-amber-300">
                <strong className="font-semibold">{scanResult.reviewItems.length}</strong> in Review
              </span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="text-slate-300">
                <strong className="font-semibold text-white">{scanResult.noFacePhotoIds.length}</strong> in No Face
              </span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="text-cyan-300">
                <strong className="font-semibold">{scanResult.groupPhotoCopies}</strong> group copies
              </span>
            </div>
            <button
              type="button"
              onClick={onOpenPeople}
              className="text-sm font-medium text-cyan-300 hover:text-cyan-200 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              Open Sorted Folders →
            </button>
          </div>
        )}
      </section>

      {/* Quality & clustering controls (collapsible to stay uncluttered) */}
      <section className="glass-panel rounded-2xl px-6 py-4">
        <div className="flex items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-300 tabular-nums">
            <span className="font-medium text-white">Sorting thresholds</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span>Confidence ≥ {Math.round(thresholds.minDetConfidence * 100)}%</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span>Sharpness ≥ {thresholds.minBlurScore}</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span>Face size ≥ {thresholds.minFaceSizePx}px</span>
            <span aria-hidden="true" className="text-slate-600">·</span>
            <span>Cosine ≥ {thresholds.similarityThreshold.toFixed(2)}</span>
          </div>
          <button
            type="button"
            onClick={() => setShowThresholds((prev) => !prev)}
            aria-expanded={showThresholds}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-slate-800/70 hover:bg-slate-700/70 border border-white/10 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            {showThresholds ? 'Hide Controls' : 'Tune Engine'}
          </button>
        </div>

        {showThresholds && (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5 mt-5 pt-4 border-t border-white/10">
            <label className="space-y-1.5 text-xs">
              <div className="flex justify-between text-slate-300">
                <span>Min detection confidence</span>
                <span className="font-mono tabular-nums text-cyan-300">
                  {Math.round(thresholds.minDetConfidence * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.4}
                max={0.95}
                step={0.02}
                value={thresholds.minDetConfidence}
                onChange={(e) =>
                  onChangeThresholds({ ...thresholds, minDetConfidence: Number(e.target.value) })
                }
                className="w-full accent-violet-500 cursor-pointer"
              />
            </label>

            <label className="space-y-1.5 text-xs">
              <div className="flex justify-between text-slate-300">
                <span>Min sharpness (Laplacian)</span>
                <span className="font-mono tabular-nums text-cyan-300">
                  {thresholds.minBlurScore}
                </span>
              </div>
              <input
                type="range"
                min={30}
                max={280}
                step={10}
                value={thresholds.minBlurScore}
                onChange={(e) =>
                  onChangeThresholds({ ...thresholds, minBlurScore: Number(e.target.value) })
                }
                className="w-full accent-violet-500 cursor-pointer"
              />
            </label>

            <label className="space-y-1.5 text-xs">
              <div className="flex justify-between text-slate-300">
                <span>Min face size (px)</span>
                <span className="font-mono tabular-nums text-cyan-300">
                  {thresholds.minFaceSizePx}px
                </span>
              </div>
              <input
                type="range"
                min={40}
                max={200}
                step={10}
                value={thresholds.minFaceSizePx}
                onChange={(e) =>
                  onChangeThresholds({ ...thresholds, minFaceSizePx: Number(e.target.value) })
                }
                className="w-full accent-violet-500 cursor-pointer"
              />
            </label>

            <label className="space-y-1.5 text-xs">
              <div className="flex justify-between text-slate-300">
                <span>Cosine match threshold</span>
                <span className="font-mono tabular-nums text-cyan-300">
                  {thresholds.similarityThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.45}
                max={0.85}
                step={0.01}
                value={thresholds.similarityThreshold}
                onChange={(e) =>
                  onChangeThresholds({ ...thresholds, similarityThreshold: Number(e.target.value) })
                }
                className="w-full accent-cyan-400 cursor-pointer"
              />
            </label>
          </div>
        )}
      </section>

      {/* Source album / test photo batch */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="font-display text-lg font-semibold text-white">
              Source Folder Test Set
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Includes sharp, blurry, side-face, multi-person group, and no-face photos. Originals are never modified.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onResetSample}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-300 hover:text-white bg-slate-900/60 border border-white/10 transition-colors cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restore Test Set
            </button>
            {photos.length > 0 && (
              <button
                type="button"
                onClick={onClearLibrary}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-400 hover:text-rose-300 bg-slate-900/60 border border-white/10 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Clear
              </button>
            )}
          </div>
        </div>

        {photos.length === 0 ? (
          <div className="glass-panel rounded-2xl p-12 text-center space-y-3">
            <ImagePlus className="w-8 h-8 text-slate-400 mx-auto" />
            <h3 className="font-display text-base font-semibold text-white">No photos in queue</h3>
            <p className="text-sm text-slate-400 max-w-md mx-auto">
              Add photos from your computer to test live blur scoring, or restore the built-in test set covering sharp, blurry, side-face, group, and no-face cases.
            </p>
            <div className="flex items-center justify-center gap-3 pt-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="px-4 py-2 rounded-xl text-sm font-medium text-white fn-gradient-bg cursor-pointer"
              >
                Add Local Photos
              </button>
              <button
                type="button"
                onClick={onResetSample}
                className="px-4 py-2 rounded-xl text-sm font-medium text-slate-200 bg-slate-800/80 border border-white/10 cursor-pointer"
              >
                Restore Test Set
              </button>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {photos.map((photo) => {
              const bestBlur =
                photo.faces.length > 0
                  ? Math.round(Math.max(...photo.faces.map((f) => f.blurScore)))
                  : null;
              const lowestConf =
                photo.faces.length > 0
                  ? Math.round(Math.min(...photo.faces.map((f) => f.detConfidence)) * 100)
                  : null;
              return (
                <article
                  key={photo.id}
                  className="glass-panel rounded-2xl overflow-hidden flex flex-col"
                >
                  <div className="relative aspect-[4/3] bg-slate-900 overflow-hidden">
                    <img
                      src={photo.src}
                      alt={photo.filename}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-cover"
                    />
                    {/* Exact object-cover projected SCRFD detection bounding boxes */}
                    {photo.faces.map((face) => {
                      const lowQuality =
                        face.blurScore < thresholds.minBlurScore ||
                        face.detConfidence < thresholds.minDetConfidence ||
                        face.faceSizePx < thresholds.minFaceSizePx;
                      const containerRatio = 4 / 3;
                      const imageRatio = photo.width / Math.max(1, photo.height);
                      let leftPct = face.box.x * 100;
                      let topPct = face.box.y * 100;
                      let widthPct = face.box.w * 100;
                      let heightPct = face.box.h * 100;
                      if (imageRatio < containerRatio) {
                        // Top and bottom cropped equally by object-cover
                        const scale = containerRatio / imageRatio;
                        const cropOffsetY = (1 - 1 / scale) / 2;
                        topPct = (face.box.y - cropOffsetY) * scale * 100;
                        heightPct = face.box.h * scale * 100;
                      } else if (imageRatio > containerRatio) {
                        const scale = imageRatio / containerRatio;
                        const cropOffsetX = (1 - 1 / scale) / 2;
                        leftPct = (face.box.x - cropOffsetX) * scale * 100;
                        widthPct = face.box.w * scale * 100;
                      }
                      return (
                        <div
                          key={face.id}
                          className={`absolute rounded-lg border-2 pointer-events-none transition-colors ${
                            lowQuality
                              ? 'border-amber-400/90 shadow-[0_0_12px_rgba(251,191,36,0.3)]'
                              : 'border-cyan-400/90 shadow-[0_0_12px_rgba(34,211,238,0.28)]'
                          }`}
                          style={{
                            left: `${leftPct}%`,
                            top: `${topPct}%`,
                            width: `${widthPct}%`,
                            height: `${heightPct}%`,
                          }}
                          aria-hidden="true"
                        />
                      );
                    })}
                    <div className="absolute inset-x-0 bottom-0 h-16 bg-gradient-to-t from-black/80 via-black/35 to-transparent pointer-events-none" />
                    <div className="absolute bottom-2.5 left-3 right-3 flex items-center justify-between text-xs text-slate-100 font-medium">
                      <span>{CATEGORY_LABEL[photo.category]}</span>
                      <span className="font-mono tabular-nums text-slate-200">
                        {photo.faces.length} {photo.faces.length === 1 ? 'face' : 'faces'}
                      </span>
                    </div>
                  </div>
                  <div className="p-3.5 space-y-1">
                    <p className="text-sm font-medium text-white truncate">{photo.filename}</p>
                    <p className="text-xs text-slate-400 tabular-nums">
                      {photo.faces.length === 0 ? (
                        'No faces detected · routes to No Face'
                      ) : (
                        <>
                          Blur {bestBlur}
                          <span aria-hidden="true"> · </span>
                          Conf {lowestConf}%
                          {photo.faces.length === 1 && photo.faces[0].yawDeg >= 45 && (
                            <>
                              <span aria-hidden="true"> · </span>
                              Yaw {photo.faces[0].yawDeg}°
                            </>
                          )}
                        </>
                      )}
                    </p>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
