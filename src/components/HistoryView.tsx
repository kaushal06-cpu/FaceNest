import { useEffect, useState } from 'react';
import { Download, Film, HardDrive, Pencil, Trash2, Video } from 'lucide-react';
import { backendApi, mediaUrl, runZipUrl } from '../api/backendClient';
import { sanitizeFolderName } from '../engine/facenestEngine';
import { clearClusteringConstraints } from '../utils/clusteringConstraints';
import { clearKnownPeople } from '../utils/knownPeople';
import {
  clearAllBrowserData,
  deleteBrowserRun,
  deleteMediaHistoryEntry,
  getBrowserRun,
  getMediaHistoryEntry,
  getStorageEstimateInfo,
  getVideoFrameBlob,
  listBrowserRunSummaries,
  listMediaHistoryEntries,
  renameBrowserRun,
  renameMediaHistoryEntry,
  type MediaHistoryRecord,
  type StorageEstimateInfo,
  type StoredBrowserRun,
  type StoredBrowserRunSummary,
} from '../utils/facenestDb';
import { getGroupPhotoIds } from '../utils/suspiciousMatches';
import {
  createZipBlob,
  formatBytes,
  sanitizeFilename,
  triggerBlobDownload,
  triggerUrlDownload,
} from '../utils/browserMedia';
import { formatDuration } from '../utils/scrfdMath';
import type { BackendHealth, BackendRunSummary, EngineImportResult } from '../types/facenest';

interface HistoryViewProps {
  health: BackendHealth | null;
  refreshToken?: number;
  onReopenBrowserRun: (run: StoredBrowserRun) => void;
  onReopenRun: (result: EngineImportResult, runId: string, undoDepth: number) => void;
  onReopenVideoHistory?: (entry: MediaHistoryRecord) => void;
  onReopenStudioHistory?: (entry: MediaHistoryRecord) => void;
  onAllDataCleared: () => void;
}

export function HistoryView({
  health,
  refreshToken = 0,
  onReopenBrowserRun,
  onReopenRun,
  onReopenVideoHistory,
  onReopenStudioHistory,
  onAllDataCleared,
}: HistoryViewProps) {
  const [browserRuns, setBrowserRuns] = useState<StoredBrowserRunSummary[]>([]);
  const [mediaHistory, setMediaHistory] = useState<MediaHistoryRecord[]>([]);
  const [serverRuns, setServerRuns] = useState<BackendRunSummary[]>([]);
  const [storage, setStorage] = useState<StorageEstimateInfo | null>(null);
  const [loading, setLoading] = useState(true);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingKind, setEditingKind] = useState<'run' | 'media' | null>(null);
  const [draftName, setDraftName] = useState('');
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [includeGroupInHistoryZip, setIncludeGroupInHistoryZip] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const backendOnline = Boolean(health?.ok);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [localRuns, mediaItems, est] = await Promise.all([
        listBrowserRunSummaries(),
        listMediaHistoryEntries(),
        getStorageEstimateInfo(),
      ]);
      setBrowserRuns(localRuns);
      setMediaHistory(mediaItems);
      setStorage(est);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not read browser history.');
    }

    if (backendOnline) {
      try {
        const res = await backendApi.listRuns();
        setServerRuns(res.runs);
      } catch {
        setServerRuns([]);
      }
    } else {
      setServerRuns([]);
    }
    setLoading(false);
  };

  useEffect(() => {
    void loadAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline, refreshToken]);

  const handleRenameBrowser = async (id: string) => {
    if (!draftName.trim()) return;
    await renameBrowserRun(id, draftName.trim());
    setEditingId(null);
    setEditingKind(null);
    await loadAll();
  };

  const handleRenameMedia = async (id: string) => {
    if (!draftName.trim()) return;
    await renameMediaHistoryEntry(id, draftName.trim());
    setEditingId(null);
    setEditingKind(null);
    await loadAll();
  };

  const handleReopenBrowser = async (id: string) => {
    const full = await getBrowserRun(id);
    if (!full) {
      setError('This run could not be loaded from browser storage.');
      return;
    }
    onReopenBrowserRun(full);
  };

  const handleReopenMedia = async (id: string) => {
    const entry = await getMediaHistoryEntry(id);
    if (!entry) {
      setError('This history item could not be loaded from browser storage.');
      return;
    }
    if (entry.kind === 'video-extract') {
      onReopenVideoHistory?.(entry);
    } else if (entry.kind === 'studio-export') {
      onReopenStudioHistory?.(entry);
    }
  };

  const handleDownloadBrowserZip = async (id: string) => {
    const full = await getBrowserRun(id);
    if (!full) return;
    const byId = new Map(full.items.map((it) => [it.id, it]));
    const groupPhotoIds = getGroupPhotoIds(full.result);
    const entries: Array<{ name: string; data: Uint8Array }> = [];

    const addFolder = async (folder: string, ids: string[]) => {
      const clean = sanitizeFolderName(folder);
      const used = new Set<string>();
      for (const pid of ids) {
        const rec = byId.get(pid);
        if (!rec) continue;
        let nm = rec.name;
        let n = 1;
        while (used.has(nm.toLowerCase())) {
          const dot = rec.name.lastIndexOf('.');
          nm =
            dot >= 0
              ? `${rec.name.slice(0, dot)}_${n}${rec.name.slice(dot)}`
              : `${rec.name}_${n}`;
          n++;
        }
        used.add(nm.toLowerCase());
        entries.push({
          name: `${clean}/${nm}`,
          data: new Uint8Array(await rec.blob.arrayBuffer()),
        });
      }
    };

    for (const c of full.result.clusters) {
      const cPaths = c.photo_paths ?? [];
      const chosen = includeGroupInHistoryZip
        ? cPaths
        : cPaths.filter((p) => !groupPhotoIds.has(p));
      if (chosen.length > 0) await addFolder(c.name, chosen);
    }
    if (groupPhotoIds.size > 0) {
      await addFolder('Group photos', Array.from(groupPhotoIds));
    }
    const reviewIds = (
      full.result.review_paths ??
      Array.from(new Set(full.result.review_faces.map((f) => f.photo_path)))
    ).filter((p) => !groupPhotoIds.has(p));
    await addFolder('Unclear', reviewIds);
    await addFolder('No Face', full.result.no_face_paths);

    triggerBlobDownload(createZipBlob(entries), `${sanitizeFilename(full.name)}_sorted.zip`);
    setNotice(
      `Downloaded ${entries.length} sorted files as ZIP` +
        (groupPhotoIds.size > 0
          ? includeGroupInHistoryZip
            ? ` (${groupPhotoIds.size} group photo(s) in "Group photos" and each person folder).`
            : ` (${groupPhotoIds.size} group photo(s) in "Group photos" only).`
          : '.')
    );
  };

  const handleDownloadMedia = async (entry: MediaHistoryRecord) => {
    setError(null);
    if (entry.kind === 'studio-export') {
      const fresh = await getMediaHistoryEntry(entry.id);
      if (!fresh?.blob) {
        setError('This saved video file is no longer available.');
        return;
      }
      const ext = fresh.mimeType?.includes('mp4') ? 'mp4' : 'webm';
      const filename = fresh.title.toLowerCase().endsWith(`.${ext}`)
        ? fresh.title
        : `${sanitizeFilename(fresh.title, 'facenest_reel')}.${ext}`;
      triggerBlobDownload(fresh.blob, filename);
      setNotice(`Downloaded ${filename}.`);
      return;
    }

    if (entry.kind === 'video-extract' && entry.videoRunId && entry.videoFramesMeta?.length) {
      const maxBatch = 400;
      const slice = entry.videoFramesMeta.slice(0, maxBatch);
      const entries: Array<{ name: string; data: Uint8Array }> = [];
      for (const m of slice) {
        const rec = await getVideoFrameBlob(entry.videoRunId, m.index);
        if (rec) {
          entries.push({ name: m.name, data: new Uint8Array(await rec.blob.arrayBuffer()) });
        }
      }
      if (entries.length === 0) {
        setError('No frame blobs were found for this video extraction.');
        return;
      }
      const base = sanitizeFilename(entry.title.replace(/\.[^.]+$/, ''), 'video');
      triggerBlobDownload(createZipBlob(entries), `${base}_frames.zip`);
      setNotice(
        entry.videoFramesMeta.length > maxBatch
          ? `Downloaded first ${maxBatch} frames as ${base}_frames.zip. Reopen in Video to download later batches.`
          : `Downloaded ${entries.length} frames as ${base}_frames.zip.`
      );
    }
  };

  const handleDeleteBrowser = async (id: string) => {
    await deleteBrowserRun(id);
    setBrowserRuns((prev) => prev.filter((r) => r.id !== id));
    setStorage(await getStorageEstimateInfo());
  };

  const handleDeleteMedia = async (id: string) => {
    await deleteMediaHistoryEntry(id);
    setMediaHistory((prev) => prev.filter((m) => m.id !== id));
    setStorage(await getStorageEstimateInfo());
  };

  const hasAnyItem =
    browserRuns.length > 0 || mediaHistory.length > 0 || serverRuns.length > 0;

  return (
    <div className="space-y-10">
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            04 / History
          </p>
          <h1 className="fn-serif text-4xl sm:text-5xl font-medium tracking-tight mt-2 leading-[1.08]">
            Every past run, saved right in your browser.
          </h1>
          <p className="text-sm sm:text-[15px] text-[var(--fn-muted)] mt-3 leading-relaxed">
            Sorted runs, extracted video frame sessions, and Studio video exports stay inside IndexedDB across browser reloads. Tap Reopen to pick up right where you left off.
          </p>
        </div>

        {storage && (
          <div className="fn-card p-3.5 text-xs space-y-1.5 shrink-0 min-w-[240px] tabular-nums">
            <div className="flex items-center gap-1.5 text-[var(--fn-muted)] uppercase tracking-[0.12em] text-[10px]">
              <HardDrive className="w-3 h-3" /> Browser Storage
            </div>
            <p className="font-medium text-sm">
              {formatBytes(storage.usedBytes)}
              {storage.quotaBytes > 0 ? ` / ${formatBytes(storage.quotaBytes)}` : ''}
            </p>
            <p className="text-[11px] text-[var(--fn-muted)]">
              {storage.runsCount} runs · {storage.mediaHistoryCount} video/studio ·{' '}
              {storage.videoFramesCount} frames · {storage.cacheCount} cached
            </p>
            {!confirmClearAll ? (
              <button
                type="button"
                onClick={() => setConfirmClearAll(true)}
                className="text-[11px] text-[var(--fn-accent)] font-medium cursor-pointer"
              >
                Clear all browser data
              </button>
            ) : (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    await clearAllBrowserData();
                    clearClusteringConstraints();
                    clearKnownPeople();
                    onAllDataCleared();
                    setConfirmClearAll(false);
                    setNotice('Cleared all saved runs, people memory, corrections, video sessions, exports, cache, and frames.');
                    await loadAll();
                  }}
                  className="text-[11px] text-[var(--fn-accent)] font-medium underline cursor-pointer"
                >
                  Confirm clear
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClearAll(false)}
                  className="text-[11px] text-[var(--fn-muted)] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            )}
          </div>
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

      {loading && <p className="text-sm text-[var(--fn-muted)]">Loading saved history...</p>}

      {!loading && !hasAnyItem && (
        <div className="fn-card p-8 text-center space-y-2">
          <p className="fn-serif text-2xl">No runs recorded yet.</p>
          <p className="text-sm text-[var(--fn-muted)]">
            Sort photos, extract video frames, or export a Studio video and they will appear here automatically.
          </p>
        </div>
      )}

      {browserRuns.length > 0 && (
        <section className="space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <h2 className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
              Sorted face runs ({browserRuns.length})
            </h2>
            <label className="inline-flex items-center gap-2 text-xs text-[var(--fn-muted)] cursor-pointer">
              <input
                type="checkbox"
                checked={includeGroupInHistoryZip}
                onChange={(e) => setIncludeGroupInHistoryZip(e.target.checked)}
                className="accent-[var(--fn-accent)]"
              />
              <span>Also copy group photos to each person when downloading ZIP</span>
            </label>
          </div>
          <div className="divide-y divide-[var(--fn-border)] border-t border-b border-[var(--fn-border)]">
            {browserRuns.map((run) => {
              const dateStr = new Date(run.createdAt).toLocaleString();
              const isEditing = editingId === run.id && editingKind === 'run';
              return (
                <article
                  key={run.id}
                  className="py-6 flex flex-col md:flex-row md:items-center gap-5"
                >
                  <div className="flex items-center gap-1.5 shrink-0">
                    {run.thumbnails.length > 0 ? (
                      run.thumbnails.slice(0, 3).map((thumb, idx) => (
                        <div
                          key={idx}
                          className="w-14 h-16 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden"
                        >
                          <img loading="lazy" decoding="async" src={thumb} alt="" className="w-full h-full object-cover" />
                        </div>
                      ))
                    ) : (
                      <div className="w-14 h-16 bg-[var(--fn-surface)] border border-[var(--fn-border)] flex items-center justify-center text-[10px] uppercase text-[var(--fn-muted)]">
                        {run.runType}
                      </div>
                    )}
                  </div>

                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)]">
                      <span className="text-[var(--fn-accent)] font-medium">{run.runType}</span>
                      <span>·</span>
                      <span className="tabular-nums">{dateStr}</span>
                      <span>·</span>
                      <span className="tabular-nums">{formatBytes(run.storageBytes)}</span>
                    </div>

                    {isEditing ? (
                      <div className="flex items-center gap-2 max-w-md pt-1">
                        <input
                          type="text"
                          value={draftName}
                          onChange={(e) => setDraftName(e.target.value)}
                          onKeyDown={(e) => e.key === 'Enter' && void handleRenameBrowser(run.id)}
                          className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-1 text-sm"
                          autoFocus
                        />
                        <button
                          type="button"
                          onClick={() => void handleRenameBrowser(run.id)}
                          className="px-3 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setEditingId(null);
                            setEditingKind(null);
                          }}
                          className="px-2 py-1 text-xs text-[var(--fn-muted)] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <h3 className="fn-serif text-2xl font-medium truncate">{run.name}</h3>
                    )}

                    <p className="text-xs text-[var(--fn-muted)] truncate">{run.sourceLabel}</p>
                    <p className="text-xs text-[var(--fn-muted)] tabular-nums pt-0.5">
                      {run.totalItems} items · {run.peopleCount} people · {run.reviewCount} Unclear ·{' '}
                      {run.noFaceCount} No Face
                      {run.imagesPerSec > 0 ? ` · ${run.imagesPerSec.toFixed(1)}/s` : ''}
                      {run.cacheHits > 0 ? ` · ${run.cacheHits} cached` : ''}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => void handleReopenBrowser(run.id)}
                      className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                    >
                      Reopen
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setEditingId(run.id);
                        setEditingKind('run');
                        setDraftName(run.name);
                      }}
                      className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                      aria-label={`Rename ${run.name}`}
                      title="Rename"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDownloadBrowserZip(run.id)}
                      className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                      aria-label={`Download ${run.name} ZIP`}
                      title="Download sorted ZIP"
                    >
                      <Download className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDeleteBrowser(run.id)}
                      className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] hover:text-[var(--fn-accent)] cursor-pointer"
                      aria-label={`Remove ${run.name}`}
                      title="Remove from history"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {mediaHistory.length > 0 && (
        <section className="space-y-3">
          <h2 className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-muted)] font-medium">
            Video extractions &amp; Studio exports ({mediaHistory.length})
          </h2>
          <div className="divide-y divide-[var(--fn-border)] border-t border-b border-[var(--fn-border)]">
            {mediaHistory.map((item) => {
              const dateStr = new Date(item.createdAt).toLocaleString();
              const isEditing = editingId === item.id && editingKind === 'media';
              const isVideoExtract = item.kind === 'video-extract';
              return (
                <article
                  key={item.id}
                  className="py-5 flex flex-col md:flex-row md:items-center gap-5"
                >
                  <div className="w-20 h-14 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden shrink-0 flex items-center justify-center">
                    {item.thumbnail ? (
                      <img loading="lazy" decoding="async" src={item.thumbnail} alt="" className="w-full h-full object-cover" />
                    ) : isVideoExtract ? (
                      <Film className="w-5 h-5 text-[var(--fn-muted)]" />
                    ) : (
                      <Video className="w-5 h-5 text-[var(--fn-muted)]" />
                    )}
                  </div>

                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)]">
                      <span className="text-[var(--fn-accent)] font-medium">
                        {isVideoExtract ? 'Video frames' : 'Studio export'}
                      </span>
                      <span>·</span>
                      <span className="tabular-nums">{dateStr}</span>
                      <span>·</span>
                      <span className="tabular-nums">{formatBytes(item.sizeBytes)}</span>
                    </div>

                    {isEditing ? (
                      <div className="flex items-center gap-2 max-w-md pt-1">
                        <input
                          type="text"
                          value={draftName}
                          onChange={(e) => setDraftName(e.target.value)}
                          onKeyDown={(e) => e.key === 'Enter' && void handleRenameMedia(item.id)}
                          className="flex-1 bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2.5 py-1 text-sm"
                          autoFocus
                        />
                        <button
                          type="button"
                          onClick={() => void handleRenameMedia(item.id)}
                          className="px-3 py-1 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setEditingId(null);
                            setEditingKind(null);
                          }}
                          className="px-2 py-1 text-xs text-[var(--fn-muted)] cursor-pointer"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <h3 className="fn-serif text-xl font-medium truncate">{item.title}</h3>
                    )}

                    <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                      {item.resolution} · {formatDuration(item.durationSeconds)}
                      {isVideoExtract && item.frameCount
                        ? ` · ${item.frameCount.toLocaleString()} frames`
                        : ''}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => void handleReopenMedia(item.id)}
                      className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                    >
                      Reopen
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setEditingId(item.id);
                        setEditingKind('media');
                        setDraftName(item.title);
                      }}
                      className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                      aria-label={`Rename ${item.title}`}
                      title="Rename"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDownloadMedia(item)}
                      className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
                      aria-label={`Download ${item.title}`}
                      title={isVideoExtract ? 'Download frames ZIP' : 'Download video'}
                    >
                      <Download className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDeleteMedia(item.id)}
                      className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] hover:text-[var(--fn-accent)] cursor-pointer"
                      aria-label={`Remove ${item.title}`}
                      title="Remove from history"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {serverRuns.length > 0 && (
        <section className="space-y-4">
          <h2 className="fn-serif text-2xl font-medium">Local accelerator runs</h2>
          <div className="divide-y divide-[var(--fn-border)] border-t border-b border-[var(--fn-border)]">
            {serverRuns.map((run) => (
              <article
                key={run.id}
                className="py-5 flex flex-col md:flex-row md:items-center gap-4"
              >
                <div className="flex items-center gap-1.5 shrink-0">
                  {run.thumbnails.slice(0, 3).map((t) => (
                    <img loading="lazy" decoding="async"
                      key={t}
                      src={mediaUrl(t)}
                      alt=""
                      className="w-12 h-14 object-cover border border-[var(--fn-border)]"
                    />
                  ))}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="fn-serif text-xl truncate">{run.name}</p>
                  <p className="text-xs text-[var(--fn-muted)] tabular-nums">
                    {run.total_items} items · {run.people_count} people
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={async () => {
                      const d = await backendApi.getRun(run.id);
                      onReopenRun(
                        d.payload as unknown as EngineImportResult,
                        run.id,
                        d.undo_depth ?? 0
                      );
                    }}
                    className="px-3 py-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                  >
                    Reopen
                  </button>
                  <button
                    type="button"
                    onClick={() => triggerUrlDownload(runZipUrl(run.id), `facenest_${run.id}.zip`)}
                    className="p-2 border border-[var(--fn-border)] cursor-pointer"
                    aria-label={`Download ${run.name} ZIP`}
                  >
                    <Download className="w-3.5 h-3.5" />
                  </button>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
