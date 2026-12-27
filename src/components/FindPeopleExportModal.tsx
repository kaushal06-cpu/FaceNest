import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  FolderOpen,
  Images,
  Loader2,
  Upload,
  X,
} from 'lucide-react';
import {
  extractVideoFramesAtTimestamps,
  formatBytes,
  isImageFile,
  isPdfFile,
  isVideoFile,
  sanitizeFilename,
  triggerBlobDownload,
} from '../utils/browserMedia';
import {
  getFindSourceBlob,
  getFindSourceMetasForHistory,
  sha256Blob,
} from '../utils/facenestDb';
import {
  buildFindExportCsv,
  buildFindExportManifest,
  buildSingleZipPartBlob,
  buildStandaloneCsvFromItems,
  computeZipPartPlan,
  getDefaultZipLimits,
  matchReselectedFilesSafely,
  type FindExportMatchItem,
  type FindExportPlannedEntry,
  type FindZipPart,
  type ReselectMismatch,
  type SourceMetaRecord,
} from '../utils/findPeopleExport';
import { formatTimecode } from '../utils/findPeopleEngine';
import { renderPdfToPages } from '../utils/pdfRender';
import { expandZipFiles } from '../utils/zipWorkerClient';

interface FindPeopleExportModalProps {
  title: string;
  historyId?: string | null;
  items: FindExportMatchItem[];
  memoryBlobs?: Map<string, Blob>;
  defaultIncludePossible?: boolean;
  onIncludePossibleChange?: (next: boolean) => void;
  onClose: () => void;
  onNotice?: (message: string) => void;
}

export function FindPeopleExportModal({
  title,
  historyId,
  items,
  memoryBlobs,
  defaultIncludePossible = false,
  onIncludePossibleChange,
  onClose,
  onNotice,
}: FindPeopleExportModalProps) {
  const [includePossible, setIncludePossible] = useState(defaultIncludePossible);
  const [loadingSaved, setLoadingSaved] = useState(Boolean(historyId));
  const [savedMetas, setSavedMetas] = useState<Map<string, SourceMetaRecord>>(new Map());
  const [reselectedBlobs, setReselectedBlobs] = useState<Map<string, Blob>>(new Map());
  const [allowPartialDownload, setAllowPartialDownload] = useState(false);

  const [isMatching, setIsMatching] = useState(false);
  const [matchStatus, setMatchStatus] = useState<string | null>(null);
  const [reselectSummary, setReselectSummary] = useState<{
    matched: number;
    stillMissing: number;
    mismatches: ReselectMismatch[];
    errors: string[];
  } | null>(null);

  const [isBuilding, setIsBuilding] = useState(false);
  const [buildProgress, setBuildProgress] = useState<{
    partIndex: number;
    totalParts: number;
    doneInPart: number;
    totalInPart: number;
    currentName: string;
  } | null>(null);
  const [downloadedParts, setDownloadedParts] = useState<Set<number>>(new Set());
  const [activePartsPlan, setActivePartsPlan] = useState<FindZipPart[] | null>(null);
  const [activeCsvText, setActiveCsvText] = useState<string>('');
  const [modalError, setModalError] = useState<string | null>(null);

  const cancelRef = useRef(false);
  const filesInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const zipInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    if (!historyId) {
      setLoadingSaved(false);
      setSavedMetas(new Map());
      return;
    }
    setLoadingSaved(true);
    void getFindSourceMetasForHistory(historyId)
      .then((metas) => {
        if (!cancelled) setSavedMetas(metas);
      })
      .catch(() => {
        if (!cancelled) setSavedMetas(new Map());
      })
      .finally(() => {
        if (!cancelled) setLoadingSaved(false);
      });
    return () => {
      cancelled = true;
    };
  }, [historyId]);

  const baseFilename = useMemo(
    () => `${sanitizeFilename(title, 'FaceNest_Find_People')}`,
    [title]
  );

  const manifest = useMemo(
    () =>
      buildFindExportManifest(items, {
        includePossible,
        memoryBlobs,
        reselectedBlobs,
        savedMetas,
      }),
    [items, includePossible, memoryBlobs, reselectedBlobs, savedMetas]
  );

  const zipLimits = useMemo(() => getDefaultZipLimits(), []);

  const previewParts = useMemo(
    () => computeZipPartPlan(manifest.availableEntries, baseFilename, zipLimits),
    [manifest.availableEntries, baseFilename, zipLimits]
  );

  const hasMissing = manifest.missingEntries.length > 0;
  const canDownloadZip =
    !loadingSaved &&
    !isMatching &&
    !isBuilding &&
    manifest.availableEntries.length > 0 &&
    (!hasMissing || allowPartialDownload);

  const handleTogglePossible = (next: boolean) => {
    setIncludePossible(next);
    setAllowPartialDownload(false);
    setActivePartsPlan(null);
    setDownloadedParts(new Set());
    onIncludePossibleChange?.(next);
  };

  const resolveBlobForEntry = async (entry: FindExportPlannedEntry): Promise<Blob | null> => {
    const sid = entry.source.sourceId;
    const mem = memoryBlobs?.get(sid);
    if (mem && mem.size > 0) return mem;
    const resel = reselectedBlobs.get(sid);
    if (resel && resel.size > 0) return resel;
    if (historyId) {
      const rec = await getFindSourceBlob(historyId, sid);
      if (rec && rec.isOriginal && rec.blob && rec.blob.size > 0) {
        return rec.blob;
      }
    }
    return null;
  };

  const handleReselectFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setModalError(null);
    setReselectSummary(null);
    cancelRef.current = false;
    setIsMatching(true);
    setMatchStatus('Preparing selected files...');

    try {
      const rawFiles = Array.from(fileList);
      let workingFiles = rawFiles;
      if (rawFiles.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
        const expanded = await expandZipFiles(rawFiles, ['images', 'pdfs', 'videos'], (p) => {
          setMatchStatus(`Unpacking ${p.zipName} (${p.done}/${Math.max(1, p.total)}): ${p.currentName}`);
        });
        workingFiles = expanded.files;
      }

      if (cancelRef.current) {
        setMatchStatus('Reselection cancelled.');
        return;
      }

      const result = await matchReselectedFilesSafely(manifest.missingSources, workingFiles, {
        sha256File: sha256Blob,
        isImageFile,
        isPdfFile,
        isVideoFile,
        onStatus: (msg) => setMatchStatus(msg),
        shouldCancel: () => cancelRef.current,
        renderPdfPages: async (file, pageNumbers, onProgress, shouldCancel) => {
          const pages = await renderPdfToPages(file, {
            scale: 1.5,
            maxDim: 1800,
            pageNumbers,
            onProgress,
            shouldCancel,
          });
          const map = new Map<number, Blob>();
          for (const p of pages) map.set(p.pageNumber, p.blob);
          return map;
        },
        extractVideoFrames: async (file, timestampsSeconds, onProgress, shouldCancel) =>
          extractVideoFramesAtTimestamps(file, timestampsSeconds, {
            maxEdge: 1280,
            jpegQuality: 0.86,
            onProgress,
            shouldCancel,
          }),
      });

      if (result.matchedBlobs.size > 0) {
        setReselectedBlobs((prev) => {
          const next = new Map(prev);
          for (const [k, v] of result.matchedBlobs.entries()) {
            next.set(k, v);
          }
          return next;
        });
      }

      setReselectSummary({
        matched: result.matchedSourceIds.length,
        stillMissing: result.stillMissingCount,
        mismatches: result.rejectedMismatches,
        errors: result.errors,
      });
      setActivePartsPlan(null);
      setDownloadedParts(new Set());
    } catch (err) {
      setModalError(err instanceof Error ? err.message : 'Could not match reselected files.');
    } finally {
      setIsMatching(false);
      setMatchStatus(null);
    }
  };

  const handleDownloadCsvOnly = () => {
    const csv = buildStandaloneCsvFromItems(items, includePossible);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const filename = `${baseFilename}_matches.csv`;
    triggerBlobDownload(blob, filename);
    onNotice?.(`Downloaded ${manifest.includedEntries.length} match row(s) as ${filename}.`);
  };

  const buildAndDownloadSinglePart = async (part: FindZipPart, csvText: string) => {
    const res = await buildSingleZipPartBlob(part, csvText, resolveBlobForEntry, {
      onProgress: (p) => setBuildProgress(p),
      shouldCancel: () => cancelRef.current,
    });
    if (res.addedCount === 0) {
      throw new Error(
        `No image files could be read for ${part.filename}. Refusing to download a CSV-only ZIP.`
      );
    }
    triggerBlobDownload(res.blob, part.filename);
    setDownloadedParts((prev) => new Set(prev).add(part.partIndex));
    return res;
  };

  const handleStartZipDownload = async () => {
    if (!canDownloadZip) return;
    setModalError(null);
    cancelRef.current = false;
    setIsBuilding(true);
    setDownloadedParts(new Set());

    const parts = computeZipPartPlan(manifest.availableEntries, baseFilename, zipLimits);
    const partByEntryKey = new Map<string, string>();
    for (const p of parts) {
      for (const e of p.entries) partByEntryKey.set(e.key, p.filename);
    }
    const csvText = buildFindExportCsv(manifest.includedEntries, {
      partByEntryKey: parts.length > 1 ? partByEntryKey : undefined,
    });
    setActivePartsPlan(parts);
    setActiveCsvText(csvText);

    try {
      let totalAdded = 0;
      let totalSkipped = 0;
      if (parts.length === 1) {
        const res = await buildAndDownloadSinglePart(parts[0], csvText);
        totalAdded += res.addedCount;
        totalSkipped += res.skippedMissingCount;
        onNotice?.(
          `Downloaded ${parts[0].filename} (${totalAdded} image(s) + matches.csv` +
            (totalSkipped > 0 ? `, ${totalSkipped} unavailable` : '') +
            `).`
        );
      } else if (zipLimits.isPhone) {
        // On phones, download Part 1 now and let user tap each remaining part so mobile browsers never block or freeze.
        const res = await buildAndDownloadSinglePart(parts[0], csvText);
        totalAdded += res.addedCount;
        totalSkipped += res.skippedMissingCount;
        onNotice?.(
          `Downloaded part 1 of ${parts.length} (${totalAdded} image(s)). Tap the remaining part buttons below.`
        );
      } else {
        for (let i = 0; i < parts.length; i++) {
          if (cancelRef.current) throw new Error('ZIP export cancelled.');
          const res = await buildAndDownloadSinglePart(parts[i], csvText);
          totalAdded += res.addedCount;
          totalSkipped += res.skippedMissingCount;
          if (i < parts.length - 1) {
            await new Promise((r) => setTimeout(r, 600));
          }
        }
        onNotice?.(
          `Downloaded ${parts.length} ZIP parts (${totalAdded} image(s) + matches.csv in each part` +
            (totalSkipped > 0 ? `, ${totalSkipped} unavailable` : '') +
            `).`
        );
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'ZIP export failed.';
      if (msg.toLowerCase().includes('cancelled')) {
        setModalError('Download cancelled. Any already-downloaded parts remain saved.');
      } else {
        setModalError(msg);
      }
    } finally {
      setIsBuilding(false);
      setBuildProgress(null);
    }
  };

  const handleRetrySinglePart = async (part: FindZipPart) => {
    if (isBuilding) return;
    setModalError(null);
    cancelRef.current = false;
    setIsBuilding(true);
    try {
      const csvText =
        activeCsvText ||
        buildFindExportCsv(manifest.includedEntries);
      await buildAndDownloadSinglePart(part, csvText);
    } catch (err) {
      setModalError(err instanceof Error ? err.message : `Could not build ${part.filename}.`);
    } finally {
      setIsBuilding(false);
      setBuildProgress(null);
    }
  };

  const handleCancelActive = () => {
    cancelRef.current = true;
  };

  const overallPct = buildProgress
    ? Math.min(
        100,
        Math.round(
          ((buildProgress.partIndex - 1 + buildProgress.doneInPart / Math.max(1, buildProgress.totalInPart)) /
            Math.max(1, buildProgress.totalParts)) *
            100
        )
      )
    : 0;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/60 backdrop-blur-[2px] flex items-center justify-center p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label="Download Find People matches"
    >
      <div className="fn-card w-full max-w-2xl max-h-[92vh] overflow-y-auto shadow-2xl border border-[var(--fn-border)] p-5 sm:p-6 space-y-5">
        <div className="flex items-start justify-between gap-3 border-b border-[var(--fn-border)] pb-4">
          <div className="min-w-0">
            <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
              Download images (ZIP)
            </p>
            <h2 className="fn-serif text-2xl sm:text-3xl font-medium truncate mt-0.5">{title}</h2>
            <p className="text-xs text-[var(--fn-muted)] mt-1">
              One folder per person with original photos, matched PDF pages, and video frames. <code className="font-mono">matches.csv</code> is included inside the ZIP. Rejected matches are left out.
            </p>
          </div>
          <button
            type="button"
            disabled={isBuilding || isMatching}
            onClick={onClose}
            aria-label="Close download dialog"
            className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer disabled:opacity-40 shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <label className="flex items-start gap-2.5 text-xs cursor-pointer bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3">
          <input
            type="checkbox"
            checked={includePossible}
            disabled={isBuilding || isMatching}
            onChange={(e) => handleTogglePossible(e.target.checked)}
            className="mt-0.5 accent-[var(--fn-accent)]"
          />
          <span>
            <span className="font-medium block">
              Include &ldquo;Possible&rdquo; matches in their own <code className="font-mono">Possible/</code> subfolder
            </span>
            <span className="text-[var(--fn-muted)] tabular-nums">
              {manifest.possibleIncludedCount + manifest.possibleExcludedCount} possible match(es) available ·{' '}
              {manifest.rejectedExcludedCount} rejected match(es) always excluded
            </span>
          </span>
        </label>

        {loadingSaved ? (
          <div className="flex items-center gap-2 text-xs text-[var(--fn-muted)] py-4">
            <Loader2 className="w-4 h-4 animate-spin" />
            Checking saved original files on this device...
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs tabular-nums">
            <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3">
              <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Images in ZIP</p>
              <p className="fn-serif text-2xl font-medium mt-0.5">{manifest.availableEntries.length}</p>
              <p className="text-[10px] text-[var(--fn-muted)]">
                of {manifest.includedEntries.length} matched
              </p>
            </div>
            <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3">
              <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Total size</p>
              <p className="fn-serif text-2xl font-medium mt-0.5">{formatBytes(manifest.estimatedBytes)}</p>
              <p className="text-[10px] text-[var(--fn-muted)]">
                {previewParts.length <= 1
                  ? '1 ZIP file'
                  : `${previewParts.length} ZIP parts`}
              </p>
            </div>
            <div className="bg-[var(--fn-surface)] border border-[var(--fn-border)] p-3">
              <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Folders &amp; types</p>
              <p className="fn-serif text-2xl font-medium mt-0.5">{manifest.peopleCount}</p>
              <p className="text-[10px] text-[var(--fn-muted)]">
                {manifest.photosCount} img · {manifest.pdfPagesCount} pdf · {manifest.videoFramesCount} vid
              </p>
            </div>
            <div
              className={`border p-3 ${
                hasMissing
                  ? 'bg-amber-500/10 border-amber-500/60'
                  : 'bg-[var(--fn-surface)] border-[var(--fn-border)]'
              }`}
            >
              <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Missing files</p>
              <p className={`fn-serif text-2xl font-medium mt-0.5 ${hasMissing ? 'text-amber-700 dark:text-amber-400' : 'text-[#2E7D4F]'}`}>
                {manifest.missingEntries.length}
              </p>
              <p className="text-[10px] text-[var(--fn-muted)]">
                {hasMissing ? `${manifest.missingSources.length} source file(s)` : 'All ready'}
              </p>
            </div>
          </div>
        )}

        {!loadingSaved && previewParts.length > 1 && (
          <p className="text-[11px] text-[var(--fn-muted)]">
            Large export detected — FaceNest will split this into <strong>{previewParts.length} ZIP parts</strong> (max{' '}
            {formatBytes(zipLimits.maxPartBytes)} / {zipLimits.maxFilesPerPart} files per part) so phones do not freeze or refresh.{' '}
            <code className="font-mono">matches.csv</code> is included in every part.
          </p>
        )}

        {!loadingSaved && !hasMissing && manifest.includedEntries.length > 0 && (
          <div className="flex items-center gap-2 text-xs text-[#2E7D4F] bg-[#2E7D4F]/10 border border-[#2E7D4F]/30 px-3 py-2">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>
              All {manifest.includedEntries.length} matched file(s) are ready with original quality and{' '}
              <code className="font-mono">matches.csv</code>.
            </span>
          </div>
        )}

        {!loadingSaved && hasMissing && (
          <div className="border border-amber-500/60 bg-amber-500/10 p-4 space-y-3">
            <div className="flex items-start gap-2.5 text-xs">
              <AlertTriangle className="w-4 h-4 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-medium text-[var(--fn-ink)]">
                  {manifest.missingSources.length} original file(s) are not saved in this browser ({manifest.missingEntries.length} matched folder entr{manifest.missingEntries.length === 1 ? 'y' : 'ies'}).
                </p>
                <p className="text-[var(--fn-muted)]">
                  Reselect the original photos, folder, PDFs, videos, or ZIP so FaceNest can match them safely by hash/size. Never silently skips missing images.
                </p>
              </div>
            </div>

            <div className="max-h-32 overflow-y-auto border border-[var(--fn-border)] bg-[var(--fn-bg)] divide-y divide-[var(--fn-border)] text-[11px]">
              {manifest.missingSources.slice(0, 60).map((ms) => (
                <div key={ms.source.sourceId} className="px-2.5 py-1.5 flex items-center justify-between gap-2">
                  <span className="truncate font-medium">
                    {ms.source.sourceKind === 'pdf-page'
                      ? `${ms.source.containerFileName || ms.source.fileName} (p.${ms.source.pageNumber ?? '?'})`
                      : ms.source.sourceKind === 'video-frame'
                        ? `${ms.source.videoFileName || ms.source.containerFileName || ms.source.fileName} (${formatTimecode(ms.source.timestampSeconds ?? 0)})`
                        : ms.source.fileName}
                  </span>
                  <span className="text-[var(--fn-muted)] shrink-0">
                    {ms.affectedPeople.join(', ')}
                  </span>
                </div>
              ))}
              {manifest.missingSources.length > 60 && (
                <div className="px-2.5 py-1.5 text-[var(--fn-muted)]">
                  ...and {manifest.missingSources.length - 60} more missing file(s).
                </div>
              )}
            </div>

            <input
              ref={filesInputRef}
              type="file"
              multiple
              accept="image/*,.heic,.heif,.pdf,application/pdf,video/*,.mp4,.mov,.mkv,.webm,.m4v"
              className="hidden"
              onChange={(e) => {
                void handleReselectFiles(e.target.files);
                e.target.value = '';
              }}
            />
            <input
              ref={folderInputRef}
              type="file"
              multiple
              webkitdirectory=""
              className="hidden"
              onChange={(e) => {
                void handleReselectFiles(e.target.files);
                e.target.value = '';
              }}
            />
            <input
              ref={zipInputRef}
              type="file"
              multiple
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => {
                void handleReselectFiles(e.target.files);
                e.target.value = '';
              }}
            />

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={isMatching || isBuilding}
                onClick={() => filesInputRef.current?.click()}
                className="px-3 py-2 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <Images className="w-3.5 h-3.5" /> Reselect files
              </button>
              <button
                type="button"
                disabled={isMatching || isBuilding}
                onClick={() => folderInputRef.current?.click()}
                className="px-3 py-2 border border-[var(--fn-border)] bg-[var(--fn-bg)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <FolderOpen className="w-3.5 h-3.5" /> Reselect folder
              </button>
              <button
                type="button"
                disabled={isMatching || isBuilding}
                onClick={() => zipInputRef.current?.click()}
                className="px-3 py-2 border border-[var(--fn-border)] bg-[var(--fn-bg)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <Upload className="w-3.5 h-3.5" /> Reselect ZIP
              </button>
              {isMatching && (
                <button
                  type="button"
                  onClick={handleCancelActive}
                  className="px-3 py-2 border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
                >
                  Cancel
                </button>
              )}
            </div>

            {isMatching && matchStatus && (
              <p className="text-[11px] text-[var(--fn-muted)] inline-flex items-center gap-1.5">
                <Loader2 className="w-3.5 h-3.5 animate-spin" /> {matchStatus}
              </p>
            )}

            {reselectSummary && (
              <div className="text-[11px] space-y-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] p-2.5">
                <p className="font-medium">
                  Matched {reselectSummary.matched} missing file(s)
                  {reselectSummary.stillMissing > 0 ? ` · ${reselectSummary.stillMissing} still missing` : ' · All found!'}
                </p>
                {reselectSummary.mismatches.map((mm, idx) => (
                  <p key={idx} className="text-amber-700 dark:text-amber-400">
                    Skipped {mm.fileName}: {mm.reason}
                  </p>
                ))}
                {reselectSummary.errors.map((er, idx) => (
                  <p key={idx} className="text-[var(--fn-accent)]">{er}</p>
                ))}
              </div>
            )}

            {manifest.availableEntries.length > 0 && (
              <label className="flex items-start gap-2 text-[11px] cursor-pointer pt-1">
                <input
                  type="checkbox"
                  checked={allowPartialDownload}
                  onChange={(e) => setAllowPartialDownload(e.target.checked)}
                  className="mt-0.5 accent-[var(--fn-accent)]"
                />
                <span>
                  Download only the <strong>{manifest.availableEntries.length}</strong> available image(s) + CSV and skip{' '}
                  <strong>{manifest.missingEntries.length}</strong> missing file(s).
                </span>
              </label>
            )}
          </div>
        )}

        {isBuilding && buildProgress && (
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3.5 space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs tabular-nums">
              <span className="font-medium">
                {buildProgress.totalParts > 1
                  ? `Building part ${buildProgress.partIndex} of ${buildProgress.totalParts}`
                  : 'Building ZIP'}
                {' '}· {buildProgress.doneInPart}/{buildProgress.totalInPart}
              </span>
              <span className="text-[var(--fn-accent)] font-medium">{overallPct}%</span>
            </div>
            <div className="w-full h-1.5 bg-[var(--fn-border)] overflow-hidden">
              <div
                className="h-full bg-[var(--fn-accent)] transition-all duration-150"
                style={{ width: `${overallPct}%` }}
              />
            </div>
            <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--fn-muted)]">
              <span className="truncate">{buildProgress.currentName}</span>
              <button
                type="button"
                onClick={handleCancelActive}
                className="text-[var(--fn-accent)] font-medium cursor-pointer shrink-0"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {activePartsPlan && activePartsPlan.length > 1 && (
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3.5 space-y-2">
            <p className="text-xs font-medium">ZIP parts ({downloadedParts.size}/{activePartsPlan.length} downloaded)</p>
            <div className="flex flex-wrap gap-2">
              {activePartsPlan.map((part) => {
                const done = downloadedParts.has(part.partIndex);
                return (
                  <button
                    key={part.partIndex}
                    type="button"
                    disabled={isBuilding}
                    onClick={() => void handleRetrySinglePart(part)}
                    className={`px-3 py-1.5 text-xs font-medium border inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40 tabular-nums ${
                      done
                        ? 'border-[#2E7D4F]/50 text-[#2E7D4F] bg-[var(--fn-bg)]'
                        : 'border-[var(--fn-accent)] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                    }`}
                  >
                    <Download className="w-3 h-3" />
                    Part {part.partIndex}/{part.totalParts} ({part.entries.length} · {formatBytes(part.estimatedBytes)})
                    {done ? ' ✓' : ''}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {modalError && (
          <div className="border border-[var(--fn-accent)]/50 bg-[var(--fn-surface)] text-[var(--fn-accent)] px-3.5 py-2.5 text-xs">
            {modalError}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2.5 pt-2 border-t border-[var(--fn-border)]">
          <button
            type="button"
            disabled={manifest.includedEntries.length === 0 || isBuilding}
            onClick={handleDownloadCsvOnly}
            className="px-4 py-2.5 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            Download CSV
          </button>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={isBuilding || isMatching ? handleCancelActive : onClose}
              className="px-4 py-2.5 min-h-[42px] border border-[var(--fn-border)] text-xs font-medium cursor-pointer"
            >
              {isBuilding || isMatching ? 'Cancel' : 'Close'}
            </button>
            <button
              type="button"
              disabled={!canDownloadZip}
              onClick={() => void handleStartZipDownload()}
              className="px-4 py-2.5 min-h-[42px] bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40 tabular-nums"
            >
              {isBuilding ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
              {manifest.availableEntries.length === 0
                ? 'Download images (ZIP)'
                : previewParts.length > 1
                  ? `Download ${manifest.availableEntries.length} images (${previewParts.length} ZIP parts)`
                  : hasMissing
                    ? `Download ${manifest.availableEntries.length} available (ZIP)`
                    : `Download images (${manifest.availableEntries.length} · ZIP)`}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
