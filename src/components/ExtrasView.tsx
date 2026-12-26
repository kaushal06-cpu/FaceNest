import { useState } from 'react';
import {
  Clock,
  Copy,
  FileText,
  Film,
  FolderOpen,
  GitMerge,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  Users,
} from 'lucide-react';
import { backendApi, mediaUrl } from '../api/backendClient';
import type { BackendHealth, EngineImportResult } from '../types/facenest';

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
  const [dupFolder, setDupFolder] = useState<string | null>(null);
  const [dupGroups, setDupGroups] = useState<
    Array<{ sha256: string; count: number; wasted_bytes: number; paths: string[] }>
  >([]);
  const [blurThreshold, setBlurThreshold] = useState(45);
  const [blurry, setBlurry] = useState<Array<{ photo_path: string; blur_score: number }>>([]);
  const [lastManifest, setLastManifest] = useState<string | null>(null);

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
  const [pdfTitle, setPdfTitle] = useState('FaceNest Contact Sheet');
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const backendOnline = Boolean(health?.ok);
  const clusters = activeResult?.clusters ?? [];

  const handleSelfieSearch = async () => {
    if (!activeRunId || !selfieFile) return;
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

  const handleChooseDupFolder = async () => {
    setError(null);
    try {
      const { path } = await backendApi.pickFolder('Choose folder to scan for duplicates');
      if (!path) return;
      setDupFolder(path);
      const res = await backendApi.duplicates(path);
      setDupGroups(res.groups);
      setNotice(`Found ${res.groups.length} exact duplicate group(s).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Duplicate scan failed.');
    }
  };

  const handleMoveDuplicateCopies = async () => {
    if (!dupFolder || dupGroups.length === 0) return;
    const extras = dupGroups.flatMap((g) => g.paths.slice(1));
    if (extras.length === 0) return;
    setError(null);
    try {
      const res = await backendApi.cleanupMove(extras, `${dupFolder}/_FaceNest_Cleanup_Trash`);
      setLastManifest(res.manifest_path);
      setNotice(`Moved ${res.moved_count} duplicate copy(ies) to reversible Trash folder.`);
      const refreshed = await backendApi.duplicates(dupFolder);
      setDupGroups(refreshed.groups);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cleanup failed.');
    }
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

  const handleContactSheetPdf = async () => {
    setError(null);
    try {
      let imagePaths: string[] = [];
      if (selectedPersonId && activeResult) {
        const c = activeResult.clusters.find((x) => x.cluster_id === selectedPersonId);
        imagePaths = c?.photo_paths ?? [];
      } else if (activeResult) {
        imagePaths = activeResult.clusters.flatMap((c) => c.photo_paths ?? []).slice(0, 200);
      } else {
        const { paths } = await backendApi.pickFiles('image');
        imagePaths = paths;
      }
      if (imagePaths.length === 0) {
        setError('No images available for the contact sheet PDF.');
        return;
      }
      const { path: savePath } = await backendApi.saveFile('facenest_contact_sheet.pdf', '.pdf');
      if (!savePath) return;
      const out = await backendApi.contactSheetPdf({
        image_paths: imagePaths,
        output_path: savePath,
        title: pdfTitle.trim() || 'FaceNest Contact Sheet',
        cols: 4,
        rows: 5,
      });
      setNotice(`Saved ${out.pages}-page PDF (${out.image_count} images) to ${out.output_path}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF generation failed.');
    }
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
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            05 / Tools &amp; Extras
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Find, clean, print, and curate.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Selfie search, best shots, reversible duplicate &amp; blur cleanup, who-appears-together albums, video person timelines, highlight reels, and contact sheet PDFs.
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
          <input
            type="file"
            accept="image/*"
            onChange={(e) => setSelfieFile(e.target.files?.[0] ?? null)}
            className="block w-full text-xs file:mr-3 file:py-2 file:px-3 file:border file:border-[var(--fn-border)] file:bg-[var(--fn-surface)] file:text-[var(--fn-ink)] cursor-pointer"
          />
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

        {/* Duplicate & Blur Cleanup (button picker only) */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Copy className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Duplicate &amp; blur cleanup</h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={!backendOnline}
              onClick={handleChooseDupFolder}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <FolderOpen className="w-3.5 h-3.5" /> Choose folder for duplicates
            </button>
            <div className="flex items-center gap-2 text-xs">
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
                  const res = await backendApi.blurryItems(activeRunId, blurThreshold);
                  setBlurry(res.blurry);
                }}
                className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
              >
                Find blurry
              </button>
            </div>
          </div>

          {dupGroups.length > 0 && (
            <div className="space-y-2 text-xs border-t border-[var(--fn-border)] pt-3">
              <div className="flex items-center justify-between">
                <span className="font-medium">{dupGroups.length} duplicate group(s)</span>
                <button
                  type="button"
                  onClick={handleMoveDuplicateCopies}
                  className="text-[var(--fn-accent)] inline-flex items-center gap-1 font-medium cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" /> Move extra copies to Trash
                </button>
              </div>
              <div className="max-h-32 overflow-y-auto space-y-1 text-[var(--fn-muted)]">
                {dupGroups.map((g) => (
                  <p key={g.sha256} className="truncate">
                    {g.count}× {g.paths.map((p) => p.split(/[\\/]/).pop()).join(' · ')}
                  </p>
                ))}
              </div>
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
                const res = await backendApi.togetherAlbums(activeRunId);
                setTogetherAlbums(res.albums);
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
            >
              Build albums
            </button>
          </div>
          {togetherAlbums.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">
              Groups photos containing two or more people into shared pair albums.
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
                  const res = await backendApi.personTimeline(activeRunId, timelineFps);
                  setTimelines(res.timelines);
                }}
                className="px-3.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
              >
                Compute
              </button>
            </div>
          </div>
          {timelines.length === 0 ? (
            <p className="text-xs text-[var(--fn-muted)]">
              Shows timestamp ranges when each person appears in a sorted video run.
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

        {/* Best Shots & Contact Sheet PDF */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Best shots &amp; contact sheet PDF</h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={!backendOnline || !activeRunId}
              onClick={async () => {
                if (!activeRunId) return;
                const res = await backendApi.bestShots(activeRunId);
                setBestShots(res.best_shots);
              }}
              className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-40 text-xs font-medium cursor-pointer"
            >
              Rank best shots
            </button>
            <input
              type="text"
              value={pdfTitle}
              onChange={(e) => setPdfTitle(e.target.value)}
              placeholder="PDF title"
              className="flex-1 min-w-[140px] bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-1.5 text-xs"
            />
            <button
              type="button"
              disabled={!backendOnline}
              onClick={handleContactSheetPdf}
              className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <FileText className="w-3.5 h-3.5" /> Export PDF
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
                const res = await backendApi.renameCluster(activeRunId, selectedPersonId, renameText.trim());
                onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
                setRenameText('');
                setNotice('Renamed person.');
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
                const res = await backendApi.mergeClusters(activeRunId, mergeTarget, mergeSource);
                onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
                setNotice('Merged people.');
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
              const target = selectedPersonId || clusters[0].cluster_id;
              const saved = await backendApi.saveFile(`${target}_highlight.mp4`, '.mp4');
              if (!saved.path) return;
              const out = await backendApi.exportPersonVideo(activeRunId, target, {
                output_path: saved.path,
                resolution: '1080p',
                seconds_per_image: 1.8,
                fade_seconds: 0.35,
              });
              setNotice(`Saved highlight video: ${out.output_path}`);
            }}
            className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
          >
            <Film className="w-3.5 h-3.5" /> Export one-person highlight video
          </button>
        </section>
      </div>
    </div>
  );
}
