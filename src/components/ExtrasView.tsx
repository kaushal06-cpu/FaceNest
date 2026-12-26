import { useState } from 'react';
import { Copy, Film, GitMerge, RotateCcw, Search, Sparkles } from 'lucide-react';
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
  const [dupFolder, setDupFolder] = useState(activeResult?.input_dir ?? '');
  const [dupGroups, setDupGroups] = useState<
    Array<{ sha256: string; count: number; wasted_bytes: number; paths: string[] }>
  >([]);
  const [blurThreshold, setBlurThreshold] = useState(45);
  const [blurry, setBlurry] = useState<Array<{ photo_path: string; blur_score: number }>>([]);
  const [mergeTarget, setMergeTarget] = useState('');
  const [mergeSource, setMergeSource] = useState('');
  const [renameId, setRenameId] = useState('');
  const [renameText, setRenameText] = useState('');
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
      setNotice(res.message ?? `Found ${res.matches.length} matching photos.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Selfie search failed.');
    }
  };

  const handleBestShots = async () => {
    if (!activeRunId) return;
    setError(null);
    try {
      const res = await backendApi.bestShots(activeRunId);
      setBestShots(res.best_shots);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not rank best shots.');
    }
  };

  const handleDuplicates = async () => {
    if (!dupFolder.trim()) return;
    setError(null);
    try {
      const res = await backendApi.duplicates(dupFolder.trim());
      setDupGroups(res.groups);
      setNotice(`Found ${res.groups.length} exact duplicate group(s).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Duplicate scan failed.');
    }
  };

  const handleBlurry = async () => {
    if (!activeRunId) return;
    setError(null);
    try {
      const res = await backendApi.blurryItems(activeRunId, blurThreshold);
      setBlurry(res.blurry);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Blur scan failed.');
    }
  };

  const handleMerge = async () => {
    if (!activeRunId || !mergeTarget || !mergeSource) return;
    setError(null);
    try {
      const res = await backendApi.mergeClusters(activeRunId, mergeTarget, mergeSource);
      onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
      setNotice('Merged clusters. You can undo anytime.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Merge failed.');
    }
  };

  const handleRename = async () => {
    if (!activeRunId || !renameId || !renameText.trim()) return;
    setError(null);
    try {
      const res = await backendApi.renameCluster(activeRunId, renameId, renameText.trim());
      onResultUpdated(res.payload as unknown as EngineImportResult, activeRunId, res.undo_depth);
      setRenameText('');
      setNotice('Renamed person folder.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rename failed.');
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
            Find, curate, and refine every group.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Selfie search, best shot per person, SHA-256 duplicate finder, blur scanner, single-person appearance video export, and merge / rename / undo stored in SQLite.
          </p>
        </div>
        {activeRunId && backendOnline && undoDepth > 0 && (
          <button
            type="button"
            onClick={handleUndo}
            className="px-4 py-2 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer self-start"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Undo ({undoDepth})
          </button>
        )}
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
            <h2 className="fn-serif text-2xl font-medium">Find a person from one selfie</h2>
          </div>
          <p className="text-xs text-[var(--fn-muted)]">
            Matches a selfie embedding against the active run&apos;s cached faces.
          </p>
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
              className="px-4 py-2 bg-[var(--fn-accent)] text-[#F6F3EE] text-xs font-medium disabled:opacity-45 cursor-pointer"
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

        {/* Duplicate Finder */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Copy className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Exact duplicate finder</h2>
          </div>
          <p className="text-xs text-[var(--fn-muted)]">
            Compares SHA-256 digests across subfolders without touching originals.
          </p>
          <div className="flex gap-2">
            <input
              type="text"
              value={dupFolder}
              onChange={(e) => setDupFolder(e.target.value)}
              placeholder="/path/to/photos"
              className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-3 py-2 text-xs"
            />
            <button
              type="button"
              disabled={!backendOnline || !dupFolder.trim()}
              onClick={handleDuplicates}
              className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium disabled:opacity-45 cursor-pointer"
            >
              Scan
            </button>
          </div>
          {dupGroups.length > 0 && (
            <div className="space-y-2 max-h-48 overflow-y-auto text-xs">
              {dupGroups.map((g) => (
                <div key={g.sha256} className="border border-[var(--fn-border)] p-2.5">
                  <p className="font-medium">
                    {g.count} identical files ({Math.round(g.wasted_bytes / 1024)} KB wasted)
                  </p>
                  <p className="text-[11px] text-[var(--fn-muted)] break-all mt-1">
                    {g.paths.map((p) => p.split(/[\\/]/).pop()).join(' · ')}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Best Shot & Blur Finder */}
        <section className="fn-card p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Best shot &amp; blur finder</h2>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={!backendOnline || !activeRunId}
              onClick={handleBestShots}
              className="px-4 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium disabled:opacity-45 cursor-pointer"
            >
              Rank best shots
            </button>
            <div className="flex items-center gap-2 text-xs">
              <span className="text-[var(--fn-muted)]">Blur &lt;</span>
              <input
                type="number"
                value={blurThreshold}
                onChange={(e) => setBlurThreshold(Number(e.target.value))}
                className="w-16 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs tabular-nums"
              />
              <button
                type="button"
                disabled={!backendOnline || !activeRunId}
                onClick={handleBlurry}
                className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium disabled:opacity-45 cursor-pointer"
              >
                Find blurry
              </button>
            </div>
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

          {blurry.length > 0 && (
            <div className="pt-2 border-t border-[var(--fn-border)] space-y-1 text-xs max-h-40 overflow-y-auto">
              <p className="font-medium">{blurry.length} blurry item(s):</p>
              {blurry.map((b) => (
                <div key={b.photo_path} className="flex justify-between text-[var(--fn-muted)]">
                  <span className="truncate">{b.photo_path.split(/[\\/]/).pop()}</span>
                  <span className="tabular-nums">{b.blur_score}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Merge / Rename / Person Appearance Video */}
        <section className="fn-card p-6 space-y-5">
          <div className="flex items-center gap-2">
            <GitMerge className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">Merge, rename &amp; reel</h2>
          </div>

          <div className="space-y-2.5 text-xs">
            <p className="uppercase tracking-[0.12em] text-[var(--fn-muted)]">Rename person</p>
            <div className="flex gap-2">
              <select
                value={renameId}
                onChange={(e) => setRenameId(e.target.value)}
                className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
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
                className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
              />
              <button
                type="button"
                disabled={!backendOnline || !activeRunId || !renameId || !renameText.trim()}
                onClick={handleRename}
                className="px-3 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] font-medium disabled:opacity-45 cursor-pointer"
              >
                Save
              </button>
            </div>
          </div>

          <div className="space-y-2.5 text-xs pt-3 border-t border-[var(--fn-border)]">
            <p className="uppercase tracking-[0.12em] text-[var(--fn-muted)]">Merge two people</p>
            <div className="flex gap-2">
              <select
                value={mergeTarget}
                onChange={(e) => setMergeTarget(e.target.value)}
                className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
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
                className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-2"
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
                onClick={handleMerge}
                className="px-3 py-2 bg-[var(--fn-accent)] text-[#F6F3EE] font-medium disabled:opacity-45 cursor-pointer"
              >
                Merge
              </button>
            </div>
          </div>

          {clusters.length > 0 && backendOnline && activeRunId && (
            <div className="pt-3 border-t border-[var(--fn-border)]">
              <button
                type="button"
                onClick={async () => {
                  const target = renameId || clusters[0].cluster_id;
                  try {
                    const out = await backendApi.exportPersonVideo(activeRunId, target, {
                      resolution: '1080p',
                      seconds_per_image: 1.8,
                      fade_seconds: 0.35,
                    });
                    setNotice(`Exported appearance video: ${out.output_path}`);
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Export failed.');
                  }
                }}
                className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
              >
                <Film className="w-3.5 h-3.5" /> Export appearance reel for selected person
              </button>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
