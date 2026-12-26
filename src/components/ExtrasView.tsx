import { useRef, useState, type ChangeEvent } from 'react';
import {
  Clock,
  Copy,
  Download,
  FileText,
  Film,
  FolderOpen,
  GitMerge,
  Images,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  Users,
} from 'lucide-react';
import { backendApi, mediaDownloadUrl, mediaUrl } from '../api/backendClient';
import type { BackendHealth, EngineImportResult } from '../types/facenest';
import {
  findBrowserDuplicates,
  formatBytes,
  generateBrowserContactSheetPdf,
  isImageFile,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
  type BrowserDuplicateGroup,
} from '../utils/browserMedia';

interface ExtrasViewProps {
  health: BackendHealth | null;
  activeRunId: string | null;
  activeResult: EngineImportResult | null;
  undoDepth: number;
  onResultUpdated: (result: EngineImportResult, runId: string, undoDepth: number) => void;
}

export function ExtrasView({
  health,
  activeRunId,
  activeResult,
  undoDepth,
  onResultUpdated,
}: ExtrasViewProps) {
  const [selfieFile, setSelfieFile] = useState<File | null>(null);
  const [selfieThreshold, setSelfieThreshold] = useState(0.45);
  const [selfieMatches, setSelfieMatches] = useState<
    Array<{ photo_path: string; similarity: number }>
  >([]);
  const [bestShots, setBestShots] = useState<
    Array<{
      cluster_id: string;
      name: string;
      best_shot: { photo_path: string; quality_score: number; blur_score: number; det_score: number } | null;
    }>
  >([]);

  const [browserDupGroups, setBrowserDupGroups] = useState<BrowserDuplicateGroup[]>([]);
  const [dupCountScanned, setDupCountScanned] = useState(0);
  const [blurThreshold, setBlurThreshold] = useState(45);
  const [blurry, setBlurry] = useState<Array<{ photo_path: string; blur_score: number }>>([]);
  const [lastManifest, setLastManifest] = useState<string | null>(null);

  const [pdfFiles, setPdfFiles] = useState<File[]>([]);
  const [pdfTitle, setPdfTitle] = useState('FaceNest Contact Sheet');
  const [pdfBusy, setPdfBusy] = useState(false);

  const [togetherAlbums, setTogetherAlbums] = useState<
    Array<{ album_id: string; title: string; photo_count: number; photo_paths: string[] }>
  >([]);
  const [timelineFps, setTimelineFps] = useState(25);
  const [timelines, setTimelines] = useState<
    Array<{
      cluster_id: string;
      name: string;
      total_frames_present: number;
      total_duration_seconds: number;
      segments: Array<{
        start_frame: number;
        end_frame: number;
        start_seconds: number;
        end_seconds: number;
        frame_count: number;
      }>;
    }>
  >([]);

  const [mergeTarget, setMergeTarget] = useState('');
  const [mergeSource, setMergeSource] = useState('');
  const [selectedPersonId, setSelectedPersonId] = useState('');
  const [renameText, setRenameText] = useState('');
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const selfieInputRef = useRef<HTMLInputElement | null>(null);
  const dupFolderRef = useRef<HTMLInputElement | null>(null);
  const dupPhotosRef = useRef<HTMLInputElement | null>(null);
  const pdfPhotosRef = useRef<HTMLInputElement | null>(null);

  const backendOnline = Boolean(health?.ok);
  const clusters = activeResult?.clusters ?? [];

  const handleSelfiePicked = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] ?? null;
    e.currentTarget.value = '';
    if (!f) return;
    setError(null);
    setSelfieFile(f);
    if (!backendOnline || !activeRunId) {
      setNotice(
        `Selected selfie "${f.name}". Matching faces requires the local Python backend and a completed sort run.`
      );
    }
  };

  const handleSelfieSearch = async () => {
    if (!selfieFile) {
      setError('Choose a selfie image first.');
      return;
    }
    if (!backendOnline || !activeRunId) {
      setError('Selfie face matching requires the local Python backend and an active sort run.');
      return;
    }
    setError(null);
    setNotice(null);
    try {
      const res = await backendApi.selfieSearch(activeRunId, selfieFile, selfieThreshold);
      setSelfieMatches(res.matches);
      setNotice(res.message ?? `Found ${res.matches.length} matching photo(s).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Selfie search failed.');
    }
  };

  const runBrowserDuplicates = async (files: File[]) => {
    if (files.length === 0) return;
    setError(null);
    setNotice(null);
    const images = files.filter(isImageFile);
    if (images.length === 0) {
      setError('No supported images found in your selection.');
      return;
    }
    try {
      const groups = await findBrowserDuplicates(images);
      setDupCountScanned(images.length);
      setBrowserDupGroups(groups);
      setNotice(
        `Scanned ${images.length} photo(s) in the browser: found ${groups.length} exact duplicate group(s).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Duplicate scan failed.');
    }
  };

  const handleDownloadDuplicateReport = () => {
    const report = browserDupGroups.map((g) => ({
      sha256: g.sha256,
      count: g.count,
      wasted_bytes: g.wastedBytes,
      files: g.files.map((f) => f.name),
    }));
    triggerBlobDownload(
      new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
      'facenest_duplicates_report.json'
    );
    setNotice('Downloaded duplicate report JSON.');
  };

  const handleMoveBlurry = async () => {
    if (blurry.length === 0 || !activeResult?.input_dir) return;
    setError(null);
    try {
      const res = await backendApi.cleanupMove(
        blurry.map((b) => b.photo_path),
        `${activeResult.input_dir}/_FaceNest_Cleanup_Trash`
      );
      setLastManifest(res.manifest_path);
      setNotice(`Moved ${res.moved_count} blurry photo(s) to reversible Trash folder.`);
      setBlurry([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Blur cleanup failed.');
    }
  };

  const handleRestoreCleanup = async () => {
    if (!lastManifest) return;
    setError(null);
    try {
      const res = await backendApi.cleanupRestore(lastManifest);
      setNotice(`Restored ${res.restored_count} file(s) back to their original locations.`);
      setLastManifest(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Restore failed.');
    }
  };

  const handlePdfFilesPicked = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    e.currentTarget.value = '';
    if (files.length === 0) return;
    const imgs = files.filter(isImageFile);
    if (imgs.length === 0) {
      setError('No supported images found for the PDF.');
      return;
    }
    setError(null);
    setPdfFiles(imgs);
    setNotice(`Selected ${imgs.length} photo(s) for Contact Sheet PDF.`);
  };

  const handleContactSheetPdf = async () => {
    setError(null);
    setNotice(null);
    const safeName = `${sanitizeFilename(pdfTitle || 'facenest_contact_sheet', 'facenest_contact_sheet')}.pdf`;

    if (pdfFiles.length > 0) {
      setPdfBusy(true);
      try {
        const out = await generateBrowserContactSheetPdf(pdfFiles, pdfTitle.trim() || 'FaceNest Contact Sheet', 4, 5);
        triggerBlobDownload(out.blob, safeName);
        setNotice(`Generated & downloaded ${out.pages}-page PDF (${out.imageCount} images) right in the browser.`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Browser PDF generation failed.');
      } finally {
        setPdfBusy(false);
      }
      return;
    }

    if (backendOnline && activeResult) {
      const imagePaths = selectedPersonId
        ? activeResult.clusters.find((x) => x.cluster_id === selectedPersonId)?.photo_paths ?? []
        : activeResult.clusters.flatMap((c) => c.photo_paths ?? []).slice(0, 200);
      if (imagePaths.length === 0) {
        setError('No images available. Use Choose photos for PDF first.');
        return;
      }
      setPdfBusy(true);
      try {
        const savePath = `${activeResult.output_dir}/${safeName}`;
        const out = await backendApi.contactSheetPdf({
          image_paths: imagePaths,
          output_path: savePath,
          title: pdfTitle.trim() || 'FaceNest Contact Sheet',
          cols: 4,
          rows: 5,
        });
        triggerUrlDownload(mediaDownloadUrl(out.output_path), safeName);
        setNotice(`Downloaded ${out.pages}-page PDF (${out.image_count} images).`);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Backend PDF generation failed.');
      } finally {
        setPdfBusy(false);
      }
      return;
    }

    setError('Click "Choose photos for PDF" first to build a downloadable contact sheet in the browser.');
  };

  const handleUndo = async () => {
    if (!activeRunId) return;
    setError(null);
    try {
      const res = await backendApi.undoRun(activeRunId);
      if (res.ok && res.payload) {
        onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth ?? 0);
        setNotice(`Undid: ${res.undone_action ?? 'last action'}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Undo failed.');
    }
  };

  return (
    <div className="space-y-10">
      <input
        ref={selfieInputRef}
        type="file"
        accept="image/*"
        className="sr-only"
        aria-label="Choose selfie input"
        onChange={handleSelfiePicked}
      />
      <input
        ref={dupFolderRef}
        type="file"
        multiple
        className="sr-only"
        aria-label="Choose duplicate folder input"
        {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void runBrowserDuplicates(files);
        }}
      />
      <input
        ref={dupPhotosRef}
        type="file"
        accept="image/*"
        multiple
        className="sr-only"
        aria-label="Choose duplicate photos input"
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.currentTarget.value = '';
          void runBrowserDuplicates(files);
        }}
      />
      <input
        ref={pdfPhotosRef}
        type="file"
        accept="image/*"
        multiple
        className="sr-only"
        aria-label="Choose PDF photos input"
        onChange={handlePdfFilesPicked}
      />

      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            05 / Tools &amp; Extras
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Find, clean, print, and curate.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Exact duplicate detection (SHA-256) and Contact Sheet PDFs run right in your browser with downloads. Face-embedding tools (selfie match, best shots, together albums, video timelines, highlight reels) use the local Python backend.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 self-start">
          {lastManifest && backendOnline && (
            <button
              type="button"
              onClick={handleRestoreCleanup}
              className="px-3.5 py-2 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Restore trashed files
            </button>
          )}
          {activeRunId && backendOnline && undoDepth > 0 && (
            <button
              type="button"
              onClick={handleUndo}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Undo ({undoDepth})
            </button>
          )}
        </div>
      </section>

      {error && (
        <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-sm">
          {error}
        </div>
      )}
      {notice && (
        <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-4 py-3 text-sm">
          {notice}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Selfie Search */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Search className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Find person by selfie</h2>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => selfieInputRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-3.5 h-3.5" /> Choose selfie
            </button>
            {selfieFile && <span className="text-xs text-[var(--fn-muted)] truncate max-w-[200px]">{selfieFile.name}</span>}
          </div>
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2 text-xs">
              <span className="text-[var(--fn-muted)]">Match</span>
              <input
                type="range"
                min={0.3}
                max={0.8}
                step={0.01}
                value={selfieThreshold}
                onChange={(e) => setSelfieThreshold(Number(e.target.value))}
                className="w-24 fn-range"
              />
              <span className="tabular-nums">{selfieThreshold.toFixed(2)}</span>
            </div>
            <button
              type="button"
              disabled={!backendOnline || !activeRunId || !selfieFile}
              onClick={handleSelfieSearch}
              className="px-4 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium disabled:opacity-40 cursor-pointer"
            >
              Search
            </button>
          </div>
          {!backendOnline && (
            <p className="text-[11px] text-[var(--fn-muted)]">
              Face matching requires the local Python backend and a sorted run.
            </p>
          )}
          {selfieMatches.length > 0 && (
            <div className="grid grid-cols-4 gap-2 pt-2">
              {selfieMatches.slice(0, 8).map((m) => (
                <div key={m.photo_path} className="border border-[var(--fn-border)] p-1">
                  <img src={mediaUrl(m.photo_path)} alt="" className="aspect-square object-cover w-full" />
                  <p className="text-[10px] tabular-nums text-center mt-1">{(m.similarity * 100).toFixed(0)}%</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Duplicate & Blur Cleanup (works in browser via SHA-256!) */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Copy className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Duplicate &amp; blur finder</h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => dupFolderRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <FolderOpen className="w-3.5 h-3.5" /> Choose folder
            </button>
            <button
              type="button"
              onClick={() => dupPhotosRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-3.5 h-3.5" /> Choose photos
            </button>
          </div>
          <div className="flex items-center gap-2 text-xs pt-1">
            <span className="text-[var(--fn-muted)]">Blur &lt;</span>
            <input
              type="number"
              value={blurThreshold}
              onChange={(e) => setBlurThreshold(Number(e.target.value))}
              className="w-16 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1.5 text-xs tabular-nums"
            />
            <button
              type="button"
              disabled={!backendOnline || !activeRunId}
              onClick={async () => {
                if (!activeRunId) return;
                try {
                  const res = await backendApi.blurryItems(activeRunId, blurThreshold);
                  setBlurry(res.blurry);
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Could not scan blurry photos.');
                }
              }}
              className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
            >
              Find blurry
            </button>
          </div>

          {dupCountScanned > 0 && (
            <div className="space-y-2 text-xs border-t border-[var(--fn-border)] pt-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium">
                  {browserDupGroups.length} duplicate group(s) in {dupCountScanned} scanned photo(s)
                </span>
                {browserDupGroups.length > 0 && (
                  <button
                    type="button"
                    onClick={handleDownloadDuplicateReport}
                    className="text-[var(--fn-accent)] inline-flex items-center gap-1 font-medium cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> Download report
                  </button>
                )}
              </div>
              {browserDupGroups.length > 0 && (
                <div className="max-h-32 overflow-y-auto space-y-1 text-[var(--fn-muted)]">
                  {browserDupGroups.map((g) => (
                    <p key={g.sha256} className="truncate">
                      {g.count}× {g.files.map((f) => f.name).join(' · ')} ({formatBytes(g.wastedBytes)} extra)
                    </p>
                  ))}
                </div>
              )}
            </div>
          )}

          {blurry.length > 0 && (
            <div className="space-y-2 text-xs border-t border-[var(--fn-border)] pt-3">
              <div className="flex items-center justify-between">
                <span className="font-medium">{blurry.length} blurry photo(s)</span>
                <button
                  type="button"
                  onClick={handleMoveBlurry}
                  className="text-[var(--fn-accent)] inline-flex items-center gap-1 font-medium cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" /> Move blurry to Trash
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Contact Sheet PDF (works directly in browser with download!) */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Best shots &amp; contact sheet PDF</h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => pdfPhotosRef.current?.click()}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-3.5 h-3.5" /> Choose photos for PDF
            </button>
            <button
              type="button"
              disabled={!backendOnline || !activeRunId}
              onClick={async () => {
                if (!activeRunId) return;
                try {
                  const res = await backendApi.bestShots(activeRunId);
                  setBestShots(res.best_shots);
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Best shots failed.');
                }
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
            >
              Rank best shots
            </button>
          </div>
          {pdfFiles.length > 0 && (
            <p className="text-xs text-[var(--fn-muted)] tabular-nums">
              {pdfFiles.length} photo(s) ready for browser PDF export.
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              value={pdfTitle}
              onChange={(e) => setPdfTitle(e.target.value)}
              placeholder="PDF title"
              className="flex-1 min-w-[140px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-1.5 text-xs"
            />
            <button
              type="button"
              disabled={pdfBusy || (pdfFiles.length === 0 && !(backendOnline && activeResult))}
              onClick={handleContactSheetPdf}
              className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <FileText className="w-3.5 h-3.5" /> {pdfBusy ? 'Building PDF...' : 'Download PDF'}
            </button>
          </div>
          {bestShots.length > 0 && (
            <div className="grid grid-cols-3 sm:grid-cols-4 gap-2 pt-2">
              {bestShots.map((b) =>
                b.best_shot ? (
                  <div key={b.cluster_id} className="border border-[var(--fn-border)] p-1">
                    <img
                      src={mediaUrl(b.best_shot.photo_path)}
                      alt={b.name}
                      className="aspect-[4/5] object-cover w-full"
                    />
                    <p className="text-[11px] font-medium truncate mt-1">{b.name}</p>
                    <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                      Score {b.best_shot.quality_score.toFixed(2)}
                    </p>
                  </div>
                ) : null
              )}
            </div>
          )}
        </section>

        {/* Who Appears Together Albums */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Who appears together</h2>
            </div>
            <button
              type="button"
              disabled={!backendOnline || !activeRunId}
              onClick={async () => {
                if (!activeRunId) return;
                try {
                  const res = await backendApi.togetherAlbums(activeRunId);
                  setTogetherAlbums(res.albums);
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Failed to build albums.');
                }
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
            >
              Build albums
            </button>
          </div>
          {togetherAlbums.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">
              Groups photos containing two or more people into shared pair albums (requires Python backend sort run).
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3 max-h-60 overflow-y-auto">
              {togetherAlbums.map((alb) => (
                <div key={alb.album_id} className="border border-[var(--fn-border)] p-2">
                  {alb.photo_paths[0] && (
                    <img
                      src={mediaUrl(alb.photo_paths[0])}
                      alt={alb.title}
                      className="aspect-video object-cover w-full mb-1.5"
                    />
                  )}
                  <p className="text-xs font-medium truncate">{alb.title}</p>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">{alb.photo_count} shared</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Video Person Timeline */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Clock className="w-4 h-4 text-[var(--fn-accent)]" />
              <h2 className="fn-serif text-2xl font-medium">Video person timeline</h2>
            </div>
            <div className="flex items-center gap-2">
              <input
                type="number"
                value={timelineFps}
                min={1}
                max={120}
                onChange={(e) => setTimelineFps(Number(e.target.value))}
                className="w-14 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs tabular-nums"
                aria-label="Video FPS"
              />
              <button
                type="button"
                disabled={!backendOnline || !activeRunId}
                onClick={async () => {
                  if (!activeRunId) return;
                  try {
                    const res = await backendApi.personTimeline(activeRunId, timelineFps);
                    setTimelines(res.timelines);
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Timeline failed.');
                  }
                }}
                className="px-3.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
              >
                Compute
              </button>
            </div>
          </div>
          {timelines.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">
              Shows timestamp ranges when each person appears in a sorted video run (requires Python backend).
            </p>
          ) : (
            <div className="space-y-3 max-h-56 overflow-y-auto text-xs">
              {timelines.map((t) => (
                <div key={t.cluster_id} className="border border-[var(--fn-border)] p-2.5 space-y-1">
                  <div className="flex justify-between font-medium">
                    <span>{t.name}</span>
                    <span className="tabular-nums text-[var(--fn-muted)]">
                      {t.total_duration_seconds}s ({t.total_frames_present} frames)
                    </span>
                  </div>
                  <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                    {t.segments.map((s) => `${s.start_seconds}s–${s.end_seconds}s`).join(' · ')}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Merge / Rename / One-person highlight video */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <GitMerge className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Merge, rename &amp; highlight video</h2>
          </div>

          <div className="flex flex-wrap gap-2 text-xs">
            <select
              value={selectedPersonId}
              onChange={(e) => setSelectedPersonId(e.target.value)}
              className="flex-1 min-w-[120px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
            >
              <option value="">Choose person...</option>
              {clusters.map((c) => (
                <option key={c.cluster_id} value={c.cluster_id}>
                  {c.name}
                </option>
              ))}
            </select>
            <input
              type="text"
              value={renameText}
              onChange={(e) => setRenameText(e.target.value)}
              placeholder="New name"
              className="flex-1 min-w-[120px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
            />
            <button
              type="button"
              disabled={!backendOnline || !activeRunId || !selectedPersonId || !renameText.trim()}
              onClick={async () => {
                if (!activeRunId || !selectedPersonId) return;
                try {
                  const res = await backendApi.renameCluster(activeRunId, selectedPersonId, renameText.trim());
                  onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
                  setRenameText('');
                  setNotice('Renamed person.');
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Rename failed.');
                }
              }}
              className="px-3 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] font-medium disabled:opacity-40 cursor-pointer"
            >
              Rename
            </button>
          </div>

          <div className="flex flex-wrap gap-2 text-xs pt-2 border-t border-[var(--fn-border)]">
            <select
              value={mergeTarget}
              onChange={(e) => setMergeTarget(e.target.value)}
              className="flex-1 min-w-[120px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
            >
              <option value="">Keep...</option>
              {clusters.map((c) => (
                <option key={c.cluster_id} value={c.cluster_id}>
                  {c.name}
                </option>
              ))}
            </select>
            <select
              value={mergeSource}
              onChange={(e) => setMergeSource(e.target.value)}
              className="flex-1 min-w-[120px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
            >
              <option value="">Fold in...</option>
              {clusters.map((c) => (
                <option key={c.cluster_id} value={c.cluster_id}>
                  {c.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              disabled={!backendOnline || !activeRunId || !mergeTarget || !mergeSource}
              onClick={async () => {
                if (!activeRunId) return;
                try {
                  const res = await backendApi.mergeClusters(activeRunId, mergeTarget, mergeSource);
                  onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
                  setNotice('Merged people.');
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Merge failed.');
                }
              }}
              className="px-3 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] font-medium disabled:opacity-40 cursor-pointer"
            >
              Merge
            </button>
          </div>

          <button
            type="button"
            disabled={!backendOnline || !activeRunId || clusters.length === 0}
            onClick={async () => {
              if (!activeRunId || clusters.length === 0) return;
              setError(null);
              try {
                const target = selectedPersonId || clusters[0].cluster_id;
                const out = await backendApi.exportPersonVideo(activeRunId, target, {
                  resolution: '1080p',
                  seconds_per_image: 1.8,
                  fade_seconds: 0.35,
                });
                const fname = `${sanitizeFilename(target)}_highlight.mp4`;
                triggerUrlDownload(mediaDownloadUrl(out.output_path), fname);
                setNotice(`Downloaded highlight video: ${fname}`);
              } catch (err) {
                setError(err instanceof Error ? err.message : 'Highlight video export failed.');
              }
            }}
            className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
          >
            <Film className="w-3.5 h-3.5" /> Download one-person highlight video
          </button>
        </section>
      </div>
    </div>
  );
}
