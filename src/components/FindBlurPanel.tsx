import { useEffect, useMemo, useRef, useState, type ChangeEvent, type ClipboardEvent } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  ClipboardPaste,
  EyeOff,
  FileArchive,
  FolderOpen,
  Images,
  RotateCcw,
  ScanSearch,
  Square,
  X,
} from 'lucide-react';
import type { EngineImportResult } from '../types/facenest';
import type { StoredBrowserRun } from '../utils/facenestDb';
import { isImageFile, measureWholePhotoBlurScore } from '../utils/browserMedia';
import {
  buildUnsupportedPasteNote,
  extractFilesFromClipboardEvent,
  markPasteZoneActive,
  readFilesFromClipboardButton,
  registerPasteZone,
} from '../utils/clipboardUpload';
import { expandZipFiles, formatZipExpandSummary } from '../utils/zipWorkerClient';
import { findBlurryPhotosWithWholeScores, type BlurryPhotoItem } from '../utils/scrfdMath';
import { ProgressiveThumb } from './ProgressiveThumb';

interface FindBlurPanelProps {
  activeResult: EngineImportResult | null;
  activeBrowserRun: StoredBrowserRun | null;
  blurThreshold: number;
  onBlurThresholdChange: (next: number) => void;
  resolveThumbUrl: (photoPath: string) => string;
  onExcludeSelectedFromRun: (photoPaths: string[]) => void;
  canRestoreBlurry: boolean;
  onRestoreBlurry: () => void;
  onNotice: (msg: string | null) => void;
  onError: (msg: string | null) => void;
}

interface StandaloneItem {
  id: string;
  name: string;
  blob: Blob;
  url: string;
}

function clampThreshold(n: number): number {
  if (!Number.isFinite(n)) return 75;
  return Math.max(10, Math.min(250, Math.round(n / 5) * 5));
}

function describeThreshold(value: number): string {
  if (value <= 35) return 'Very blurry only';
  if (value <= 85) return 'Balanced';
  if (value <= 140) return 'Strict — catches soft photos';
  return 'Very strict — flags slight softness';
}

export function FindBlurPanel({
  activeResult,
  activeBrowserRun,
  blurThreshold,
  onBlurThresholdChange,
  resolveThumbUrl,
  onExcludeSelectedFromRun,
  canRestoreBlurry,
  onRestoreBlurry,
  onNotice,
  onError,
}: FindBlurPanelProps) {
  const [sourceMode, setSourceMode] = useState<'run' | 'files'>('run');
  const [standaloneItems, setStandaloneItems] = useState<StandaloneItem[]>([]);
  const [wholeScores, setWholeScores] = useState<Map<string, number>>(() => new Map());
  const [hasScanned, setHasScanned] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [unreadableCount, setUnreadableCount] = useState(0);
  const [selectedPaths, setSelectedPaths] = useState<Set<string>>(() => new Set());
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const [brokenThumbs, setBrokenThumbs] = useState<Set<string>>(() => new Set());

  const cancelRef = useRef(false);
  const runIdRef = useRef<string | null>(null);
  const standaloneUrlsRef = useRef<string[]>([]);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);

  const safeThreshold = clampThreshold(blurThreshold);

  // Reset scan state when switching active saved run
  useEffect(() => {
    const currentId = activeBrowserRun?.id ?? null;
    if (runIdRef.current !== currentId) {
      runIdRef.current = currentId;
      if (sourceMode === 'run') {
        cancelRef.current = true;
        setWholeScores(new Map());
        setHasScanned(false);
        setSelectedPaths(new Set());
        setLightboxIndex(null);
        setUnreadableCount(0);
        setBrokenThumbs(new Set());
      }
    }
  }, [activeBrowserRun?.id, sourceMode]);

  useEffect(() => {
    return () => {
      cancelRef.current = true;
      for (const u of standaloneUrlsRef.current) URL.revokeObjectURL(u);
      standaloneUrlsRef.current = [];
    };
  }, []);

  const standaloneUrlMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const it of standaloneItems) map.set(it.id, it.url);
    return map;
  }, [standaloneItems]);

  const itemNameMap = useMemo(() => {
    const map = new Map<string, string>();
    if (sourceMode === 'files') {
      for (const it of standaloneItems) map.set(it.id, it.name);
    } else if (activeBrowserRun) {
      for (const it of activeBrowserRun.items) map.set(it.id, it.name);
    }
    return map;
  }, [sourceMode, standaloneItems, activeBrowserRun]);

  const allPhotoPaths = useMemo(() => {
    if (sourceMode === 'files') {
      return standaloneItems.map((it) => it.id);
    }
    const set = new Set<string>();
    for (const it of activeBrowserRun?.items ?? []) set.add(it.id);
    for (const f of activeResult?.all_faces ?? []) set.add(f.photo_path);
    for (const p of activeResult?.no_face_paths ?? []) set.add(p);
    return Array.from(set);
  }, [sourceMode, standaloneItems, activeBrowserRun, activeResult]);

  const itemBlobMap = useMemo(() => {
    const map = new Map<string, { blob: Blob; mimeType?: string; isPreviewable?: boolean; previewError?: string }>();
    if (sourceMode === 'files') {
      for (const it of standaloneItems) {
        map.set(it.id, { blob: it.blob, mimeType: it.blob.type, isPreviewable: true });
      }
    } else if (activeBrowserRun) {
      for (const it of activeBrowserRun.items) {
        map.set(it.id, {
          blob: it.blob,
          mimeType: it.mimeType,
          isPreviewable: it.isPreviewable,
          previewError: it.previewError,
        });
      }
    }
    return map;
  }, [sourceMode, standaloneItems, activeBrowserRun]);

  const getPreviewUrl = (photoPath: string): string => {
    if (sourceMode === 'files') return standaloneUrlMap.get(photoPath) ?? '';
    return resolveThumbUrl(photoPath);
  };

  const getDisplayName = (photoPath: string): string => {
    const found = itemNameMap.get(photoPath);
    if (found) return found;
    const parts = photoPath.split(/[\\/]/);
    return parts[parts.length - 1] || photoPath;
  };

  // Live-filtered list reacts instantly to the sensitivity slider without re-scanning
  const blurryItems: BlurryPhotoItem[] = useMemo(() => {
    if (!hasScanned) return [];
    const effectiveResult = sourceMode === 'run' ? activeResult : null;
    return findBlurryPhotosWithWholeScores(allPhotoPaths, effectiveResult, wholeScores, safeThreshold);
  }, [hasScanned, sourceMode, activeResult, allPhotoPaths, wholeScores, safeThreshold]);

  // Keep selected set pruned to currently visible blurry items when threshold lowers
  useEffect(() => {
    const visible = new Set(blurryItems.map((b) => b.photo_path));
    setSelectedPaths((prev) => {
      if (prev.size === 0) return prev;
      let changed = false;
      const next = new Set<string>();
      for (const p of prev) {
        if (visible.has(p)) next.add(p);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [blurryItems]);

  // Clamp lightbox index if list shrinks
  useEffect(() => {
    if (lightboxIndex === null) return;
    if (blurryItems.length === 0) {
      setLightboxIndex(null);
    } else if (lightboxIndex >= blurryItems.length) {
      setLightboxIndex(blurryItems.length - 1);
    }
  }, [blurryItems.length, lightboxIndex]);

  // Keyboard navigation in full-screen viewer
  useEffect(() => {
    if (lightboxIndex === null) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setLightboxIndex(null);
      } else if (e.key === 'ArrowLeft') {
        setLightboxIndex((idx) => (idx === null ? null : (idx - 1 + blurryItems.length) % blurryItems.length));
      } else if (e.key === 'ArrowRight') {
        setLightboxIndex((idx) => (idx === null ? null : (idx + 1) % blurryItems.length));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightboxIndex, blurryItems.length]);

  const scanBlobsForWholeBlur = async (
    mode: 'run' | 'files',
    entries: Array<{ id: string; blob: Blob | null }>,
    resultForCount: EngineImportResult | null
  ) => {
    cancelRef.current = false;
    onError(null);
    onNotice(null);
    setSourceMode(mode);
    setScanning(true);
    setSelectedPaths(new Set());
    setLightboxIndex(null);
    setUnreadableCount(0);
    setBrokenThumbs(new Set());

    const nextWhole = new Map<string, number>();
    let failed = 0;
    const total = entries.length;
    setProgress({ done: 0, total });

    const facePhotoCount = new Set((resultForCount?.all_faces ?? []).map((f) => f.photo_path)).size;

    try {
      for (let i = 0; i < total; i++) {
        if (cancelRef.current) break;
        const entry = entries[i];
        if (entry.blob && entry.blob.size > 0) {
          try {
            const score = await measureWholePhotoBlurScore(entry.blob, 320);
            if (Number.isFinite(score)) {
              nextWhole.set(entry.id, score);
            } else {
              failed += 1;
            }
          } catch {
            failed += 1;
          }
        }
        // Throttle React progress updates to keep phone UI smooth
        if (i === total - 1 || i % 4 === 0) {
          setProgress({ done: i + 1, total });
          if (i % 12 === 0 || i === total - 1) {
            setWholeScores(new Map(nextWhole));
          }
          await new Promise((r) => window.setTimeout(r, 0));
        }
      }

      setWholeScores(nextWhole);
      setUnreadableCount(failed);
      setHasScanned(true);

      const allIds = entries.map((e) => e.id);
      if (mode === 'run') {
        for (const f of resultForCount?.all_faces ?? []) allIds.push(f.photo_path);
        for (const p of resultForCount?.no_face_paths ?? []) allIds.push(p);
      }
      const found = findBlurryPhotosWithWholeScores(allIds, resultForCount, nextWhole, safeThreshold);
      const noFaceBlurry = found.filter((x) => !x.has_face).length;
      const checkedNote =
        total > 0
          ? `Checked ${nextWhole.size} whole photo(s)${facePhotoCount > 0 && mode === 'run' ? ` and ${facePhotoCount} with faces` : ''}`
          : `Checked ${facePhotoCount} photo(s) with face scores (no local blobs in this run to measure whole-photo blur)`;
      onNotice(
        `${cancelRef.current ? 'Stopped early. ' : ''}${checkedNote}: found ${found.length} blurry photo(s) below ${safeThreshold}${noFaceBlurry > 0 ? ` (${noFaceBlurry} with no detected face)` : ''}. Originals are never deleted.`
      );
    } finally {
      setScanning(false);
    }
  };

  const handleScanActiveRun = () => {
    if (!activeBrowserRun && !activeResult) {
      onError('Sort a photo folder first, reopen a run from History, or choose photos below.');
      return;
    }
    const entries = (activeBrowserRun?.items ?? []).map((it) => ({
      id: it.id,
      blob: it.isPreviewable === false ? null : it.blob,
    }));
    void scanBlobsForWholeBlur('run', entries, activeResult);
  };

  const loadStandaloneFiles = async (rawFiles: File[]) => {
    let working = rawFiles;
    let zipSummary: string | null = null;
    if (rawFiles.some((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip')) {
      onNotice('Opening ZIP safely on your device...');
      try {
        const expanded = await expandZipFiles(rawFiles, ['images'], (p) => {
          onNotice(`Unpacking ${p.zipName} (${p.done}/${Math.max(1, p.total)}): ${p.currentName}`);
        });
        working = expanded.files;
        zipSummary = formatZipExpandSummary(expanded);
      } catch (err) {
        onError(err instanceof Error ? err.message : 'Could not open ZIP file.');
        return;
      }
    }
    const images = working.filter(isImageFile);
    if (images.length === 0) {
      onError(`${zipSummary ? `${zipSummary} ` : ''}No supported images found in your selection.`);
      return;
    }
    for (const u of standaloneUrlsRef.current) URL.revokeObjectURL(u);
    const created: StandaloneItem[] = images.map((f, idx) => ({
      id: `blur_${Date.now()}_${idx}_${f.name}`,
      name: f.name,
      blob: f,
      url: URL.createObjectURL(f),
    }));
    standaloneUrlsRef.current = created.map((c) => c.url);
    setStandaloneItems(created);
    if (zipSummary) onNotice(zipSummary);
    void scanBlobsForWholeBlur(
      'files',
      created.map((c) => ({ id: c.id, blob: c.blob })),
      null
    );
  };

  const handleStandaloneFiles = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
    if (files.length > 0) void loadStandaloneFiles(files);
  };

  const handleBlurPaste = (e: ClipboardEvent<HTMLElement>) => {
    const pasted = extractFilesFromClipboardEvent(e, 'pasted_blur');
    if (pasted.length === 0) return;
    e.preventDefault();
    void loadStandaloneFiles(pasted);
  };

  const pasteBlurRef = useRef(loadStandaloneFiles);
  pasteBlurRef.current = loadStandaloneFiles;
  useEffect(() => registerPasteZone('extras', 'blur', (files) => void pasteBlurRef.current(files), false), []);

  const allSelected = blurryItems.length > 0 && selectedPaths.size === blurryItems.length;

  const toggleSelectAll = () => {
    if (allSelected) {
      setSelectedPaths(new Set());
    } else {
      setSelectedPaths(new Set(blurryItems.map((b) => b.photo_path)));
    }
  };

  const toggleOne = (photoPath: string) => {
    setSelectedPaths((prev) => {
      const next = new Set(prev);
      if (next.has(photoPath)) next.delete(photoPath);
      else next.add(photoPath);
      return next;
    });
  };

  const handleExcludeSelected = () => {
    if (!activeBrowserRun || sourceMode !== 'run' || selectedPaths.size === 0) return;
    onExcludeSelectedFromRun(Array.from(selectedPaths));
    setSelectedPaths(new Set());
    setLightboxIndex(null);
  };

  const activeLightboxItem = lightboxIndex !== null ? blurryItems[lightboxIndex] ?? null : null;
  const activeLightboxUrl = activeLightboxItem ? getPreviewUrl(activeLightboxItem.photo_path) : '';
  const activeLightboxSelected = activeLightboxItem ? selectedPaths.has(activeLightboxItem.photo_path) : false;

  const canScanRun = Boolean(activeBrowserRun || activeResult);
  const runPhotoCount = activeBrowserRun?.items.length ?? allPhotoPaths.length;

  return (
    <section
      tabIndex={0}
      onMouseEnter={() => markPasteZoneActive('extras', 'blur')}
      onFocus={() => markPasteZoneActive('extras', 'blur')}
      onClick={() => markPasteZoneActive('extras', 'blur')}
      onPaste={handleBlurPaste}
      className="fn-card p-6 space-y-5 lg:col-span-2 focus:outline-none focus:ring-1 focus:ring-[var(--fn-accent)]"
    >
      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="sr-only"
        aria-label="Choose folder to check for blur"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={handleStandaloneFiles}
      />
      <input
        ref={photosInputRef}
        type="file"
        accept="image/*,.jfif,.jpe,.zip,application/zip"
        multiple
        className="sr-only"
        aria-label="Choose photos or ZIP to check for blur"
        onChange={handleStandaloneFiles}
      />

      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <ScanSearch className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Find blurry photos</h2>
          </div>
          <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
            Checks whole-photo sharpness as well as face sharpness so photos with no detected face are included. Originals are never deleted.
          </p>
        </div>
        {canRestoreBlurry && (
          <button
            type="button"
            onClick={onRestoreBlurry}
            className="px-3.5 py-2 min-h-[40px] border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer self-start"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Restore excluded blurry
          </button>
        )}
      </div>

      {/* Controls row */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={!canScanRun || scanning}
          onClick={handleScanActiveRun}
          className="px-4 py-2 min-h-[42px] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
        >
          <ScanSearch className="w-3.5 h-3.5" />
          {scanning && sourceMode === 'run'
            ? `Checking ${progress.done}/${progress.total}...`
            : `Check active run${canScanRun ? ` (${runPhotoCount})` : ''}`}
        </button>
        <button
          type="button"
          disabled={scanning}
          onClick={() => folderInputRef.current?.click()}
          className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
        >
          <FolderOpen className="w-3.5 h-3.5" /> Choose folder
        </button>
        <button
          type="button"
          disabled={scanning}
          onClick={() => photosInputRef.current?.click()}
          className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
        >
          <Images className="w-3.5 h-3.5" /> Choose photos
        </button>
        <button
          type="button"
          disabled={scanning}
          onClick={() => photosInputRef.current?.click()}
          className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
        >
          <FileArchive className="w-3.5 h-3.5" /> Choose ZIP
        </button>
        <button
          type="button"
          disabled={scanning}
          onClick={async () => {
            const res = await readFilesFromClipboardButton(['images', 'zips'], 'pasted_blur', {
              onFallbackPick: () => photosInputRef.current?.click(),
            });
            if (res.files.length > 0) void loadStandaloneFiles(res.files);
            else if (res.notice) onNotice(res.notice);
          }}
          className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
        >
          <ClipboardPaste className="w-3.5 h-3.5" /> Paste
        </button>
        {scanning && (
          <button
            type="button"
            onClick={() => {
              cancelRef.current = true;
            }}
            className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Square className="w-3 h-3" /> Stop
          </button>
        )}
      </div>
      <p className="text-[11px] text-[var(--fn-muted)]">
        {buildUnsupportedPasteNote(['images', 'zips'])}
      </p>

      {/* Progress bar during whole-photo scan */}
      {scanning && progress.total > 0 && (
        <div className="space-y-1.5">
          <div className="w-full h-1.5 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden">
            <div
              className="h-full bg-[var(--fn-accent)] transition-[width] duration-150"
              style={{ width: `${Math.min(100, Math.round((progress.done / progress.total) * 100))}%` }}
            />
          </div>
          <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
            Measuring whole-photo sharpness: {progress.done} of {progress.total} photo(s)
          </p>
        </div>
      )}

      {/* Sensitivity slider */}
      <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-4 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor="fn-blur-sensitivity" className="font-medium">
            Sensitivity slider
          </label>
          <span className="tabular-nums text-[var(--fn-ink)] font-medium">
            Below {safeThreshold} · <span className="text-[var(--fn-muted)] font-normal">{describeThreshold(safeThreshold)}</span>
          </span>
        </div>
        <input
          id="fn-blur-sensitivity"
          type="range"
          min={10}
          max={250}
          step={5}
          value={safeThreshold}
          onChange={(e) => onBlurThresholdChange(clampThreshold(Number(e.target.value)))}
          className="w-full fn-range"
        />
        <div className="flex justify-between text-[10px] text-[var(--fn-muted)]">
          <span>10 (only very blurry)</span>
          <span>75 (default)</span>
          <span>250 (strict)</span>
        </div>
      </div>

      {/* Results toolbar */}
      {hasScanned && (
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1 border-t border-[var(--fn-border)]">
          <div className="text-xs space-y-0.5">
            <p className="font-medium tabular-nums">
              {blurryItems.length === 0
                ? `No blurry photos below ${safeThreshold}`
                : `${blurryItems.length} blurry photo(s) below ${safeThreshold}`}
              {selectedPaths.size > 0 && (
                <span className="text-[var(--fn-accent)]"> · {selectedPaths.size} selected</span>
              )}
            </p>
            <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
              {sourceMode === 'files'
                ? `Scanned ${wholeScores.size} chosen photo(s)`
                : `Active run · ${wholeScores.size} whole photo(s) measured`}
              {unreadableCount > 0 ? ` · ${unreadableCount} unreadable skipped` : ''}
            </p>
          </div>
          {blurryItems.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={toggleSelectAll}
                className="px-3.5 py-2 min-h-[40px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <Check className="w-3.5 h-3.5" />
                {allSelected ? 'Clear selection' : `Select All (${blurryItems.length})`}
              </button>
              {sourceMode === 'run' && activeBrowserRun && selectedPaths.size > 0 && (
                <button
                  type="button"
                  onClick={handleExcludeSelected}
                  className="px-3.5 py-2 min-h-[40px] bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <EyeOff className="w-3.5 h-3.5" />
                  Exclude selected ({selectedPaths.size})
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {/* Thumbnail grid */}
      {hasScanned && blurryItems.length > 0 && (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
          {blurryItems.map((item, idx) => {
            const url = getPreviewUrl(item.photo_path);
            const name = getDisplayName(item.photo_path);
            const isSelected = selectedPaths.has(item.photo_path);
            return (
              <div
                key={item.photo_path}
                className={`border bg-[var(--fn-surface)] flex flex-col transition-colors ${
                  isSelected ? 'border-[var(--fn-accent)] ring-1 ring-[var(--fn-accent)]' : 'border-[var(--fn-border)]'
                }`}
              >
                <div className="relative aspect-square bg-black/5 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setLightboxIndex(idx)}
                    className="w-full h-full block cursor-pointer focus:outline-none"
                    aria-label={`Open ${name} full screen (blur score ${item.blur_score.toFixed(1)})`}
                  >
                    {(() => {
                      const meta = itemBlobMap.get(item.photo_path);
                      const validUrl = url && !brokenThumbs.has(url) ? url : null;
                      return (
                        <ProgressiveThumb
                          src={meta?.isPreviewable === false ? null : validUrl}
                          blob={meta?.blob ?? null}
                          name={name}
                          mimeType={meta?.mimeType}
                          knownError={meta?.isPreviewable === false ? meta.previewError : null}
                          compact
                          eager={idx < 12}
                        />
                      );
                    })()}
                  </button>

                  {/* Select checkbox overlay */}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleOne(item.photo_path);
                    }}
                    aria-pressed={isSelected}
                    aria-label={isSelected ? `Deselect ${name}` : `Select ${name}`}
                    className="absolute top-1.5 left-1.5 w-8 h-8 flex items-center justify-center cursor-pointer"
                  >
                    <span
                      className={`w-5 h-5 border flex items-center justify-center shadow-sm ${
                        isSelected
                          ? 'bg-[var(--fn-accent)] border-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                          : 'bg-[var(--fn-card)]/90 border-[var(--fn-ink)]/50'
                      }`}
                    >
                      {isSelected && <Check className="w-3.5 h-3.5" />}
                    </span>
                  </button>

                  {/* Score & basis badges */}
                  <span className="pointer-events-none absolute bottom-1.5 left-1.5 px-1.5 py-0.5 bg-black/75 text-white text-[10px] font-medium tabular-nums">
                    Score {item.blur_score.toFixed(0)}
                  </span>
                  <span className="pointer-events-none absolute bottom-1.5 right-1.5 px-1.5 py-0.5 bg-[var(--fn-card)]/90 text-[var(--fn-ink)] text-[10px] font-medium">
                    {item.has_face ? 'Face' : 'No face'}
                  </span>
                </div>
                <div className="p-2 flex items-center justify-between gap-1 min-w-0">
                  <p className="text-[11px] font-medium truncate" title={name}>
                    {name}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {!hasScanned && !scanning && (
        <p className="text-xs text-[var(--fn-muted)]">
          Tap <strong>Check active run</strong> to scan every photo in the loaded run (including photos with no detected face), or pick any folder/photos to inspect blur scores directly.
        </p>
      )}

      {/* Full-screen viewer */}
      {activeLightboxItem && lightboxIndex !== null && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Full-screen preview of ${getDisplayName(activeLightboxItem.photo_path)}`}
          className="fixed inset-0 z-50 bg-black/92 text-white flex flex-col"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-white/15">
            <div className="min-w-0 flex-1">
              <p className="text-sm font-medium truncate">
                {getDisplayName(activeLightboxItem.photo_path)}
              </p>
              <p className="text-[11px] text-white/75 tabular-nums">
                {lightboxIndex + 1} / {blurryItems.length} · Score {activeLightboxItem.blur_score.toFixed(1)}
                {activeLightboxItem.has_face
                  ? ` (face ${activeLightboxItem.face_blur_score?.toFixed(1) ?? '—'}${activeLightboxItem.whole_blur_score !== null ? `, whole photo ${activeLightboxItem.whole_blur_score.toFixed(1)}` : ''})`
                  : ' (whole photo · no detected face)'}
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => toggleOne(activeLightboxItem.photo_path)}
                className={`px-3 py-2 min-h-[40px] text-xs font-medium border inline-flex items-center gap-1.5 cursor-pointer ${
                  activeLightboxSelected
                    ? 'bg-[var(--fn-accent)] border-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                    : 'border-white/30 text-white hover:border-white'
                }`}
              >
                <Check className="w-3.5 h-3.5" />
                {activeLightboxSelected ? 'Selected' : 'Select'}
              </button>
              <button
                type="button"
                onClick={() => setLightboxIndex(null)}
                aria-label="Close full-screen preview"
                className="w-10 h-10 border border-white/30 hover:border-white flex items-center justify-center cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="relative flex-1 min-h-0 flex items-center justify-center p-4">
            {activeLightboxUrl ? (
              <img
                src={activeLightboxUrl}
                alt={getDisplayName(activeLightboxItem.photo_path)}
                className="max-w-full max-h-full object-contain select-none"
              />
            ) : (
              <p className="text-sm text-white/70">Full-resolution preview unavailable for this item.</p>
            )}

            {blurryItems.length > 1 && (
              <>
                <button
                  type="button"
                  onClick={() =>
                    setLightboxIndex((lightboxIndex - 1 + blurryItems.length) % blurryItems.length)
                  }
                  aria-label="Previous blurry photo"
                  className="absolute left-3 top-1/2 -translate-y-1/2 w-11 h-11 bg-black/60 border border-white/30 hover:border-white flex items-center justify-center cursor-pointer"
                >
                  <ChevronLeft className="w-5 h-5" />
                </button>
                <button
                  type="button"
                  onClick={() => setLightboxIndex((lightboxIndex + 1) % blurryItems.length)}
                  aria-label="Next blurry photo"
                  className="absolute right-3 top-1/2 -translate-y-1/2 w-11 h-11 bg-black/60 border border-white/30 hover:border-white flex items-center justify-center cursor-pointer"
                >
                  <ChevronRight className="w-5 h-5" />
                </button>
              </>
            )}
          </div>

          <div className="px-4 py-2.5 border-t border-white/15 flex flex-wrap items-center justify-between gap-2 text-[11px] text-white/75">
            <span>Originals are never deleted. Excluding only hides items from this run view.</span>
            <span className="tabular-nums">Threshold: below {safeThreshold}</span>
          </div>
        </div>
      )}
    </section>
  );
}
