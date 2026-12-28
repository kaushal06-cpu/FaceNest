import { useEffect, useState } from 'react';
import { Cloud, CloudOff, Download, Film, HardDrive, LogIn, LogOut, Pencil, RefreshCw, Search, Trash2, UploadCloud, Video } from 'lucide-react';
import { backendApi, mediaUrl, runZipUrl } from '../api/backendClient';
import {
  backupRunToCloud,
  deleteAllCloudBackups,
  deleteCloudBackup,
  listCloudBackups,
  restoreCloudBackupAsRun,
  signInForCloudBackup,
  signOutFromCloudBackup,
  subscribeCloudAuthState,
  syncKnownPeopleWithCloud,
  type CloudBackupSummary,
  type CloudUser,
} from '../services/cloudBackup';
import { sanitizeFolderName } from '../engine/facenestEngine';
import { clearClusteringConstraints } from '../utils/clusteringConstraints';
import { clearKnownPeople } from '../utils/knownPeople';
import { purgeLearningForRun, resetAllLearning } from '../utils/localLearner';
import {
  buildLocalBackupJson,
  parseLocalBackupJson,
  restoreLocalBackupPayload,
} from '../utils/localBackup';
import { clearAllOpfsVideos, deleteOpfsFile, getOpfsVideosTotalBytes } from '../utils/opfsStorage';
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
import { ProgressiveThumb } from './ProgressiveThumb';

interface HistoryViewProps {
  health: BackendHealth | null;
  refreshToken?: number;
  onReopenBrowserRun: (run: StoredBrowserRun) => void;
  onReopenRun: (result: EngineImportResult, runId: string, undoDepth: number) => void;
  onReopenVideoHistory?: (entry: MediaHistoryRecord) => void;
  onReopenStudioHistory?: (entry: MediaHistoryRecord) => void;
  onReopenFindHistory?: (entry: MediaHistoryRecord) => void;
  onAllDataCleared: () => void;
}

export function HistoryView({
  health,
  refreshToken = 0,
  onReopenBrowserRun,
  onReopenRun,
  onReopenVideoHistory,
  onReopenStudioHistory,
  onReopenFindHistory,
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
  const [includeGroupInHistoryZip, setIncludeGroupInHistoryZip] = useState(true);
  const [opfsStats, setOpfsStats] = useState<{ count: number; totalBytes: number }>({ count: 0, totalBytes: 0 });
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Opt-in Cloud Backup state
  const [cloudUser, setCloudUser] = useState<CloudUser | null>(null);
  const [cloudEnabled, setCloudEnabled] = useState(() => {
    try {
      return localStorage.getItem('facenest_cloud_opt_in') === '1';
    } catch {
      return false;
    }
  });
  const [cloudBackups, setCloudBackups] = useState<CloudBackupSummary[]>([]);
  const [cloudBusy, setCloudBusy] = useState(false);
  const [confirmDeleteAllCloud, setConfirmDeleteAllCloud] = useState(false);

  const backendOnline = Boolean(health?.ok);

  const loadCloudBackups = async (uid: string) => {
    try {
      const items = await listCloudBackups(uid);
      setCloudBackups(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load cloud backups.');
    }
  };

  useEffect(() => {
    if (!cloudEnabled) {
      setCloudUser(null);
      setCloudBackups([]);
      return;
    }
    const unsub = subscribeCloudAuthState((u) => {
      setCloudUser(u);
      if (u) {
        void loadCloudBackups(u.uid);
      } else {
        setCloudBackups([]);
      }
    });
    return () => unsub();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cloudEnabled]);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [localRuns, mediaItems, est, opfs] = await Promise.all([
        listBrowserRunSummaries(),
        listMediaHistoryEntries(),
        getStorageEstimateInfo(),
        getOpfsVideosTotalBytes(),
      ]);
      setBrowserRuns(localRuns);
      setMediaHistory(mediaItems);
      setStorage(est);
      setOpfsStats(opfs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not read browser history.');
    }

    if (cloudUser) {
      await loadCloudBackups(cloudUser.uid);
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

  const handleToggleCloudOptIn = (next: boolean) => {
    setCloudEnabled(next);
    try {
      localStorage.setItem('facenest_cloud_opt_in', next ? '1' : '0');
    } catch {
      // ignore
    }
  };

  const handleCloudSignIn = async () => {
    setError(null);
    setCloudBusy(true);
    try {
      const u = await signInForCloudBackup();
      setCloudUser(u);
      handleToggleCloudOptIn(true);
      await loadCloudBackups(u.uid);
      setNotice(`Signed in as ${u.email ?? u.displayName ?? 'Google user'}. Cloud backup is ready.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Google sign-in failed or was cancelled.');
    } finally {
      setCloudBusy(false);
    }
  };

  const handleCloudSignOut = async () => {
    setError(null);
    await signOutFromCloudBackup();
    setCloudUser(null);
    setCloudBackups([]);
    setNotice('Signed out from cloud backup. All your local runs remain on this device.');
  };

  const handleBackupRun = async (runId: string) => {
    if (!cloudUser) return;
    setError(null);
    setCloudBusy(true);
    try {
      const full = await getBrowserRun(runId);
      if (!full) {
        setError('Could not read that local run for backup.');
        return;
      }
      await backupRunToCloud(cloudUser.uid, full);
      await loadCloudBackups(cloudUser.uid);
      setNotice(`Backed up "${full.name}" metadata & embeddings to your cloud account (photos stayed on device).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cloud backup failed.');
    } finally {
      setCloudBusy(false);
    }
  };

  const handleSyncKnownPeople = async () => {
    if (!cloudUser) return;
    setError(null);
    setCloudBusy(true);
    try {
      const res = await syncKnownPeopleWithCloud(cloudUser.uid);
      setNotice(`Synced remembered people: uploaded ${res.uploaded}, loaded ${res.downloaded} from cloud.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not sync remembered people.');
    } finally {
      setCloudBusy(false);
    }
  };

  const handleRestoreCloudBackup = async (summary: CloudBackupSummary) => {
    if (!cloudUser) return;
    setError(null);
    setCloudBusy(true);
    try {
      const run = await restoreCloudBackupAsRun(cloudUser.uid, summary);
      onReopenBrowserRun(run);
      setNotice(`Opened cloud backup "${summary.name}" (metadata only; original photos remain on the source device).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not open cloud backup.');
    } finally {
      setCloudBusy(false);
    }
  };

  const handleDeleteCloudBackup = async (backupId: string, name: string) => {
    if (!cloudUser) return;
    setError(null);
    setCloudBusy(true);
    try {
      await deleteCloudBackup(cloudUser.uid, backupId);
      setCloudBackups((prev) => prev.filter((b) => b.id !== backupId));
      setNotice(`Deleted cloud backup "${name}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete cloud backup.');
    } finally {
      setCloudBusy(false);
    }
  };

  const handleDeleteAllCloudData = async () => {
    if (!cloudUser) return;
    setError(null);
    setCloudBusy(true);
    try {
      const count = await deleteAllCloudBackups(cloudUser.uid);
      setCloudBackups([]);
      setConfirmDeleteAllCloud(false);
      setNotice(`Deleted ${count} cloud backup(s) and all synced people from your account.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete all cloud data.');
    } finally {
      setCloudBusy(false);
    }
  };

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
    } else if (entry.kind === 'find-people') {
      onReopenFindHistory?.(entry);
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
    const othersIds = (
      full.result.others_paths ??
      Array.from(new Set((full.result.others_faces ?? []).map((f) => f.photo_path)))
    ).filter((p) => !groupPhotoIds.has(p));
    if (othersIds.length > 0) {
      await addFolder('Others', othersIds);
    }
    const reviewIds = (
      full.result.review_paths ??
      Array.from(new Set(full.result.review_faces.map((f) => f.photo_path)))
    ).filter((p) => !groupPhotoIds.has(p));
    await addFolder('Review', reviewIds);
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
      return;
    }

    if (entry.kind === 'find-people' && entry.findPayload) {
      const lines = ['Person,File,Source,Label,Tier,Score'];
      const esc = (v: string) => `"${v.replace(/"/g, '""')}"`;
      for (const m of entry.findPayload.matches) {
        lines.push(
          [esc(m.personName), esc(m.fileName), esc(m.kind), esc(m.label), esc(m.tier), m.score.toFixed(4)].join(',')
        );
      }
      const csvBlob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
      const base = sanitizeFilename(entry.title, 'find_people');
      triggerBlobDownload(csvBlob, `${base}_matches.csv`);
      setNotice(`Downloaded ${entry.findPayload.matches.length} Find People match row(s) as CSV.`);
    }
  };

  const handleDeleteBrowser = async (id: string) => {
    await deleteBrowserRun(id);
    purgeLearningForRun(id);
    setBrowserRuns((prev) => prev.filter((r) => r.id !== id));
    setStorage(await getStorageEstimateInfo());
  };

  const handleDeleteMedia = async (id: string) => {
    const entry = await getMediaHistoryEntry(id);
    if (entry?.opfsFileKey) {
      await deleteOpfsFile(entry.opfsFileKey).catch(() => {});
    }
    await deleteMediaHistoryEntry(id);
    purgeLearningForRun(id);
    setMediaHistory((prev) => prev.filter((m) => m.id !== id));
    setStorage(await getStorageEstimateInfo());
    setOpfsStats(await getOpfsVideosTotalBytes());
  };

  const hasAnyItem =
    browserRuns.length > 0 || mediaHistory.length > 0 || serverRuns.length > 0 || cloudBackups.length > 0;

  return (
    <div className="space-y-10">
      <section className="pb-7 border-b border-[var(--fn-border)] flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="text-[11px] uppercase tracking-[0.18em] text-[var(--fn-accent)] font-medium">
            History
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
              {opfsStats.count > 0 ? ` · ${opfsStats.count} OPFS video (${formatBytes(opfsStats.totalBytes)})` : ''}
            </p>
            {!confirmClearAll ? (
              <button
                type="button"
                onClick={() => setConfirmClearAll(true)}
                className="text-[11px] text-[var(--fn-accent)] font-medium cursor-pointer"
              >
                Clear all device data
              </button>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={async () => {
                    await clearAllBrowserData();
                    await clearAllOpfsVideos();
                    clearClusteringConstraints();
                    clearKnownPeople();
                    resetAllLearning();
                    onAllDataCleared();
                    setConfirmClearAll(false);
                    setNotice('Cleared all device data (runs, OPFS videos, people memory, cache, and frames). Cloud backups were not deleted.');
                    await loadAll();
                  }}
                  className="text-[11px] text-[var(--fn-accent)] font-medium underline cursor-pointer"
                >
                  Confirm clear device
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

      {/* Local File Backup & Restore (stays 100% on device) */}
      <section className="fn-card p-5 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-1 max-w-2xl">
            <h2 className="fn-serif text-2xl font-medium">Local backup &amp; restore</h2>
            <p className="text-xs text-[var(--fn-muted)]">
              Save your People library, merge/split corrections, feedback memory, and history list to a local JSON file, or restore one later. No photos or data are uploaded.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={async () => {
                setError(null);
                try {
                  const { json, summary } = await buildLocalBackupJson();
                  const stamp = new Date().toISOString().slice(0, 10);
                  triggerBlobDownload(
                    new Blob([json], { type: 'application/json' }),
                    `facenest-backup-${stamp}.json`
                  );
                  setNotice(
                    `Exported local backup: ${summary.knownPeopleCount} people, ${summary.mustLinkCount + summary.cannotLinkCount} corrections, ${summary.feedbackCount} feedback entries, ${summary.historyCount} history items.`
                  );
                } catch (err) {
                  setError(err instanceof Error ? err.message : 'Could not export local backup.');
                }
              }}
              className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" /> Export backup (.json)
            </button>
            <label className="px-3.5 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer">
              <UploadCloud className="w-3.5 h-3.5" /> Restore backup (.json)
              <input
                type="file"
                accept="application/json,.json"
                className="sr-only"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.currentTarget.value = '';
                  if (!file) return;
                  setError(null);
                  try {
                    const text = await file.text();
                    const payload = parseLocalBackupJson(text);
                    const restored = await restoreLocalBackupPayload(payload);
                    setNotice(
                      `Restored backup: ${restored.knownPeopleCount} people, ${restored.mustLinkCount + restored.cannotLinkCount} corrections, ${restored.feedbackCount} feedback entries, ${restored.historyCount} history items.`
                    );
                    await loadAll();
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Could not restore backup file.');
                  }
                }}
              />
            </label>
          </div>
        </div>
      </section>

      {/* Opt-in Cloud Backup Section */}
      <section className="fn-card p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <div className="flex items-center gap-2">
              {cloudUser ? (
                <Cloud className="w-4 h-4 text-[var(--fn-accent)]" />
              ) : (
                <CloudOff className="w-4 h-4 text-[var(--fn-muted)]" />
              )}
              <h2 className="fn-serif text-2xl font-medium">Optional cloud backup</h2>
            </div>
            <p className="text-xs text-[var(--fn-muted)] leading-relaxed">
              Off by default. Sign in with Google only if you want to back up group names, counts, sample filenames, and face embeddings to reopen on another device. Original photos and videos always stay on your device.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {!cloudUser ? (
              <button
                type="button"
                disabled={cloudBusy}
                onClick={() => void handleCloudSignIn()}
                className="px-4 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <LogIn className="w-3.5 h-3.5" /> Sign in with Google
              </button>
            ) : (
              <>
                <span className="text-xs text-[var(--fn-muted)] truncate max-w-[180px]">
                  {cloudUser.email ?? cloudUser.displayName}
                </span>
                <button
                  type="button"
                  disabled={cloudBusy}
                  onClick={() => void handleSyncKnownPeople()}
                  className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                >
                  <RefreshCw className="w-3 h-3" /> Sync people
                </button>
                <button
                  type="button"
                  disabled={cloudBusy}
                  onClick={() => void handleCloudSignOut()}
                  className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs inline-flex items-center gap-1 cursor-pointer"
                >
                  <LogOut className="w-3 h-3" /> Sign out
                </button>
              </>
            )}
          </div>
        </div>

        {cloudUser && (
          <div className="space-y-3 pt-3 border-t border-[var(--fn-border)]">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={cloudEnabled}
                  onChange={(e) => handleToggleCloudOptIn(e.target.checked)}
                  className="accent-[var(--fn-accent)]"
                />
                <span>Enable Back up buttons on saved runs</span>
              </label>
              {!confirmDeleteAllCloud ? (
                <button
                  type="button"
                  disabled={cloudBusy}
                  onClick={() => setConfirmDeleteAllCloud(true)}
                  className="text-[11px] text-[var(--fn-accent)] font-medium cursor-pointer"
                >
                  Delete all cloud data
                </button>
              ) : (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={cloudBusy}
                    onClick={() => void handleDeleteAllCloudData()}
                    className="text-[11px] text-[var(--fn-accent)] font-medium underline cursor-pointer"
                  >
                    Confirm delete all cloud backups
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmDeleteAllCloud(false)}
                    className="text-[11px] text-[var(--fn-muted)] cursor-pointer"
                  >
                    Cancel
                  </button>
                </div>
              )}
            </div>

            {cloudBackups.length === 0 ? (
              <p className="text-xs text-[var(--fn-muted)]">
                No cloud backups yet. Use &ldquo;Back up&rdquo; on any sorted run below.
              </p>
            ) : (
              <div className="divide-y divide-[var(--fn-border)] border border-[var(--fn-border)]">
                {cloudBackups.map((b) => (
                  <div key={b.id} className="p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
                    <div className="min-w-0">
                      <p className="font-medium truncate">{b.name}</p>
                      <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                        {b.totalItems} items · {b.peopleCount} people · {b.reviewCount} Review · Updated{' '}
                        {new Date(b.updatedAtMs).toLocaleDateString()}
                      </p>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        disabled={cloudBusy}
                        onClick={() => void handleRestoreCloudBackup(b)}
                        className="px-3 py-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] font-medium cursor-pointer disabled:opacity-40"
                      >
                        Open on device
                      </button>
                      <button
                        type="button"
                        disabled={cloudBusy}
                        onClick={() => void handleDeleteCloudBackup(b.id, b.name)}
                        aria-label={`Delete cloud backup ${b.name}`}
                        title="Delete cloud backup"
                        className="p-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] hover:text-[var(--fn-accent)] cursor-pointer disabled:opacity-40"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      {error && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[var(--fn-accent)] px-4 py-3 text-sm">
          {error}
        </div>
      )}
      {notice && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] text-[#2E7D4F] px-4 py-3 text-sm">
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
                      run.thumbnails.slice(0, 4).map((thumb, idx) => (
                        <div
                          key={idx}
                          className="w-12 h-14 sm:w-14 sm:h-16 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden"
                        >
                          <ProgressiveThumb
                            src={thumb}
                            name={`${run.name} preview ${idx + 1}`}
                            mimeType="image/jpeg"
                            compact
                          />
                        </div>
                      ))
                    ) : (
                      <div className="w-16 h-16 bg-[var(--fn-surface)] border border-[var(--fn-border)] flex flex-col items-center justify-center p-1 text-center text-[10px] text-[var(--fn-muted)]">
                        <span className="uppercase font-medium">{run.runType}</span>
                        <span className="text-[9px]">{run.totalItems} items</span>
                      </div>
                    )}
                  </div>

                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)]">
                      <span className="text-[var(--fn-accent)] font-medium">{run.runType}</span>
                      {run.runStatus && run.runStatus !== 'completed' && (
                        <>
                          <span>·</span>
                          <span className="text-amber-700 dark:text-amber-400 font-medium">
                            {run.runStatus === 'cancelled' ? 'Cancelled (partial)' : 'Interrupted (partial)'}
                          </span>
                        </>
                      )}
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
                      {run.totalItems} items · {run.peopleCount} people · {run.reviewCount} Review ·{' '}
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
                      Reopen in Sort
                    </button>
                    {cloudUser && cloudEnabled && (
                      <button
                        type="button"
                        disabled={cloudBusy}
                        onClick={() => void handleBackupRun(run.id)}
                        title="Back up metadata & embeddings to cloud"
                        className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:opacity-40"
                      >
                        <UploadCloud className="w-3.5 h-3.5" /> Back up
                      </button>
                    )}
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
            Find People, Video &amp; Studio ({mediaHistory.length})
          </h2>
          <div className="divide-y divide-[var(--fn-border)] border-t border-b border-[var(--fn-border)]">
            {mediaHistory.map((item) => {
              const dateStr = new Date(item.createdAt).toLocaleString();
              const isEditing = editingId === item.id && editingKind === 'media';
              const isVideoExtract = item.kind === 'video-extract';
              const isFindPeople = item.kind === 'find-people';
              return (
                <article
                  key={item.id}
                  className="py-5 flex flex-col md:flex-row md:items-center gap-5"
                >
                  <div className="w-20 h-14 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden shrink-0 flex items-center justify-center">
                    {item.thumbnail ? (
                      <ProgressiveThumb
                        src={item.thumbnail}
                        name={item.title}
                        mimeType="image/jpeg"
                        compact
                      />
                    ) : isFindPeople ? (
                      <Search className="w-5 h-5 text-[var(--fn-muted)]" />
                    ) : isVideoExtract ? (
                      <Film className="w-5 h-5 text-[var(--fn-muted)]" />
                    ) : (
                      <Video className="w-5 h-5 text-[var(--fn-muted)]" />
                    )}
                  </div>

                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-[11px] uppercase tracking-[0.14em] text-[var(--fn-muted)]">
                      <span className="text-[var(--fn-accent)] font-medium">
                        {isFindPeople ? 'Find People' : isVideoExtract ? 'Video frames' : 'Studio export'}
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
                      {isFindPeople && item.findPayload
                        ? `${item.findPayload.people.length} people · ${item.findPayload.matchedCount} confident · ${item.findPayload.possibleCount} possible · ${item.findPayload.totalSources} items scanned`
                        : `${item.resolution} · ${formatDuration(item.durationSeconds)}${isVideoExtract && item.frameCount ? ` · ${item.frameCount.toLocaleString()} frames` : ''}`}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => void handleReopenMedia(item.id)}
                      className="px-3.5 py-2 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium cursor-pointer"
                    >
                      {isFindPeople ? 'Reopen in Find People' : isVideoExtract ? 'Reopen in Video' : 'Reopen in Studio'}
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
                      title={isFindPeople ? 'Download matches CSV' : isVideoExtract ? 'Download frames ZIP' : 'Download video'}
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
