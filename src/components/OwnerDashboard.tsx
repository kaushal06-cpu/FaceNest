import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Download,
  Lock,
  LogOut,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  X,
} from 'lucide-react';
import { auth, OWNER_EMAIL } from '../firebase';
import {
  signInForCloudBackup,
  signOutFromCloudBackup,
  subscribeCloudAuthState,
  type CloudUser,
} from '../services/cloudBackup';
import {
  fetchAnalyticsRetentionDays,
  fulfillOwnerDeletionRequest,
  listOwnerAnalyticsSessions,
  listOwnerDeletionRequests,
  purgeExpiredAnalyticsRecords,
  saveOwnerRetentionDays,
  type AnalyticsSessionRecord,
  type OwnerDeletionRequest,
} from '../services/usageAnalytics';
import { formatBytes, triggerBlobDownload } from '../utils/browserMedia';

interface OwnerDashboardProps {
  onClose: () => void;
}

const RETENTION_OPTIONS = [7, 14, 30, 60, 90, 180, 365];

function formatDuration(sec: number): string {
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return s > 0 ? `${m}m ${s}s` : `${m}m`;
}

export function OwnerDashboard({ onClose }: OwnerDashboardProps) {
  const [user, setUser] = useState<CloudUser | null>(null);
  const [serverVerified, setServerVerified] = useState<boolean | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);
  const [sessions, setSessions] = useState<AnalyticsSessionRecord[]>([]);
  const [deletionRequests, setDeletionRequests] = useState<OwnerDeletionRequest[]>([]);
  const [retentionDays, setRetentionDays] = useState<number>(30);
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => subscribeCloudAuthState(setUser), []);

  const verifyWithServerAndLoad = useCallback(async (u: CloudUser) => {
    setLoading(true);
    setVerifyError(null);
    setNotice(null);
    try {
      const token = await auth?.currentUser?.getIdToken();
      if (!token) {
        setServerVerified(false);
        setVerifyError('Could not retrieve a verified sign-in token.');
        return;
      }
      const resp = await fetch('/api/owner/verify', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          'Content-Type': 'application/json',
        },
      });
      if (!resp.ok) {
        const body = (await resp.json().catch(() => ({}))) as { error?: string };
        setServerVerified(false);
        setVerifyError(body.error || `Access denied by server (HTTP ${resp.status}).`);
        setSessions([]);
        setDeletionRequests([]);
        return;
      }
      setServerVerified(true);
      const [rows, reqs, days] = await Promise.all([
        listOwnerAnalyticsSessions(250),
        listOwnerDeletionRequests(),
        fetchAnalyticsRetentionDays(),
      ]);
      setSessions(rows);
      setDeletionRequests(reqs);
      setRetentionDays(days);
    } catch (err) {
      setServerVerified(false);
      setVerifyError(
        err instanceof Error
          ? err.message
          : `Owner verification failed for ${u.email || 'this account'}.`
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!user) {
      setServerVerified(null);
      setVerifyError(null);
      setSessions([]);
      setDeletionRequests([]);
      return;
    }
    void verifyWithServerAndLoad(user);
  }, [user, verifyWithServerAndLoad]);

  const stats = useMemo(() => {
    const uniqueVisitors = new Set(sessions.map((s) => s.visitorId)).size;
    const signedInCount = new Set(sessions.filter((s) => s.isSignedIn).map((s) => s.visitorId)).size;
    const featureTotals: Record<string, number> = {
      sort: 0,
      find: 0,
      video: 0,
      studio: 0,
      history: 0,
      extras: 0,
      training: 0,
    };
    let totalUploads = 0;
    let totalBytes = 0;
    let imageCount = 0;
    let pdfCount = 0;
    let videoCount = 0;
    let zipCount = 0;
    let audioCount = 0;
    for (const s of sessions) {
      for (const k of Object.keys(featureTotals)) {
        featureTotals[k] += s.activeSeconds[k as keyof typeof s.activeSeconds] ?? 0;
      }
      totalUploads += s.totalUploadCount;
      totalBytes += s.uploads.totalBytes;
      imageCount += s.uploads.imageCount;
      pdfCount += s.uploads.pdfCount;
      videoCount += s.uploads.videoCount;
      zipCount += s.uploads.zipCount;
      audioCount += s.uploads.audioCount;
    }
    const maxFeatureSec = Math.max(1, ...Object.values(featureTotals));
    return {
      totalVisits: sessions.length,
      uniqueVisitors,
      signedInCount,
      anonCount: Math.max(0, uniqueVisitors - signedInCount),
      totalActiveSec: Object.values(featureTotals).reduce((a, b) => a + b, 0),
      featureTotals,
      maxFeatureSec,
      totalUploads,
      totalBytes,
      imageCount,
      pdfCount,
      videoCount,
      zipCount,
      audioCount,
    };
  }, [sessions]);

  const handleSignIn = async () => {
    setBusyAction('signin');
    setVerifyError(null);
    try {
      await signInForCloudBackup();
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Sign-in failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveRetention = async (days: number) => {
    setBusyAction('retention');
    setNotice(null);
    try {
      const saved = await saveOwnerRetentionDays(days);
      setRetentionDays(saved);
      setNotice(`Saved deletion retention period: ${saved} days.`);
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Could not update retention period.');
    } finally {
      setBusyAction(null);
    }
  };

  const handlePurgeExpired = async () => {
    setBusyAction('purge');
    setNotice(null);
    try {
      const removed = await purgeExpiredAnalyticsRecords(retentionDays);
      setNotice(`Purged ${removed} expired analytics record(s) older than ${retentionDays} days.`);
      const rows = await listOwnerAnalyticsSessions(250);
      setSessions(rows);
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Purge failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleFulfillRequest = async (req: OwnerDeletionRequest) => {
    setBusyAction(req.id);
    setNotice(null);
    try {
      const removed = await fulfillOwnerDeletionRequest(req);
      setNotice(`Deleted ${removed} analytics session(s) for visitor ${req.visitorId}.`);
      const [rows, reqs] = await Promise.all([
        listOwnerAnalyticsSessions(250),
        listOwnerDeletionRequests(),
      ]);
      setSessions(rows);
      setDeletionRequests(reqs);
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : 'Deletion failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify({ exportedAt: new Date().toISOString(), retentionDays, stats, sessions }, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    triggerBlobDownload(blob, `facenest_owner_analytics_${new Date().toISOString().slice(0, 10)}.json`);
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/50 flex items-center justify-center p-2 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="owner-dashboard-title"
    >
      <div className="w-full max-w-5xl max-h-[92vh] overflow-y-auto bg-[var(--fn-bg)] border border-[var(--fn-border)] shadow-2xl p-5 sm:p-7 space-y-5">
        <div className="flex items-start justify-between gap-3 border-b border-[var(--fn-border)] pb-4">
          <div>
            <p className="text-[10px] uppercase tracking-[0.16em] text-[var(--fn-muted)] inline-flex items-center gap-1.5">
              <Lock className="w-3.5 h-3.5 text-[var(--fn-accent)]" />
              Server-Verified Owner Access
            </p>
            <h2 id="owner-dashboard-title" className="fn-serif text-2xl sm:text-3xl font-medium">
              Owner Analytics Dashboard
            </h2>
          </div>
          <div className="flex items-center gap-2">
            {user && (
              <button
                type="button"
                onClick={() => void signOutFromCloudBackup()}
                className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs inline-flex items-center gap-1 cursor-pointer"
              >
                <LogOut className="w-3.5 h-3.5" />
                Sign out
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close owner dashboard"
              className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {!user ? (
          <div className="py-10 text-center space-y-4">
            <ShieldCheck className="w-9 h-9 mx-auto text-[var(--fn-accent)]" />
            <div className="space-y-1">
              <p className="font-medium text-sm">Sign in required</p>
              <p className="text-xs text-[var(--fn-muted)] max-w-md mx-auto">
                Only the verified owner account (<strong>{OWNER_EMAIL}</strong>) can open this dashboard. Verification is enforced by both the backend server and Firestore security rules.
              </p>
            </div>
            <button
              type="button"
              disabled={busyAction === 'signin'}
              onClick={() => void handleSignIn()}
              className="px-5 py-2.5 bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer disabled:opacity-50"
            >
              {busyAction === 'signin' ? 'Signing in...' : 'Sign in with Google'}
            </button>
            {verifyError && <p className="text-xs text-red-700 dark:text-red-400">{verifyError}</p>}
          </div>
        ) : loading ? (
          <div className="py-12 text-center text-xs text-[var(--fn-muted)]">
            Verifying owner identity with server...
          </div>
        ) : serverVerified === false ? (
          <div className="py-10 text-center space-y-3 border border-red-300 dark:border-red-900 bg-red-50/40 dark:bg-red-950/20 p-6">
            <ShieldAlert className="w-9 h-9 mx-auto text-red-600 dark:text-red-400" />
            <p className="font-medium text-sm">Access Denied</p>
            <p className="text-xs text-[var(--fn-muted)] max-w-md mx-auto">
              Signed in as <strong>{user.email || user.uid}</strong>. {verifyError || `Only ${OWNER_EMAIL} is allowed.`}
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 text-emerald-700 dark:text-emerald-400 font-medium">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Verified owner: {user.email}
              </span>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void verifyWithServerAndLoad(user)}
                  className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] inline-flex items-center gap-1 cursor-pointer"
                >
                  <RefreshCw className="w-3 h-3" /> Refresh
                </button>
                <button
                  type="button"
                  onClick={handleExportJson}
                  className="px-3 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] inline-flex items-center gap-1 cursor-pointer"
                >
                  <Download className="w-3 h-3" /> Export JSON
                </button>
              </div>
            </div>

            {notice && (
              <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3 py-2 text-xs">
                {notice}
              </div>
            )}
            {verifyError && (
              <div className="border border-red-300 dark:border-red-900 px-3 py-2 text-xs text-red-700 dark:text-red-400">
                {verifyError}
              </div>
            )}

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="fn-card p-3.5">
                <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Consented Visits</p>
                <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">{stats.totalVisits}</p>
              </div>
              <div className="fn-card p-3.5">
                <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Unique Visitors</p>
                <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">
                  {stats.uniqueVisitors}
                  <span className="text-xs font-normal text-[var(--fn-muted)] ml-1">
                    ({stats.signedInCount} acct / {stats.anonCount} anon)
                  </span>
                </p>
              </div>
              <div className="fn-card p-3.5">
                <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Total Active Time</p>
                <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">{formatDuration(stats.totalActiveSec)}</p>
              </div>
              <div className="fn-card p-3.5">
                <p className="text-[10px] uppercase tracking-[0.12em] text-[var(--fn-muted)]">Uploads Tracked</p>
                <p className="fn-serif text-2xl font-medium mt-1 tabular-nums">
                  {stats.totalUploads}
                  <span className="text-xs font-normal text-[var(--fn-muted)] ml-1">
                    ({formatBytes(stats.totalBytes)})
                  </span>
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="fn-card p-4 space-y-3">
                <h3 className="text-xs uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                  Active Time per Feature
                </h3>
                <div className="space-y-2 text-xs">
                  {Object.entries(stats.featureTotals).map(([feature, sec]) => (
                    <div key={feature} className="space-y-0.5">
                      <div className="flex justify-between capitalize tabular-nums">
                        <span>{feature}</span>
                        <span className="text-[var(--fn-muted)]">{formatDuration(sec)}</span>
                      </div>
                      <div className="h-2 bg-[var(--fn-surface)] border border-[var(--fn-border)] overflow-hidden">
                        <div
                          className="h-full bg-[var(--fn-accent)]"
                          style={{ width: `${Math.round((sec / stats.maxFeatureSec) * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="fn-card p-4 space-y-3">
                <h3 className="text-xs uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                  Upload Breakdown &amp; Data Retention
                </h3>
                <div className="grid grid-cols-3 gap-2 text-xs tabular-nums">
                  <div className="border border-[var(--fn-border)] p-2">Images: <strong>{stats.imageCount}</strong></div>
                  <div className="border border-[var(--fn-border)] p-2">PDFs: <strong>{stats.pdfCount}</strong></div>
                  <div className="border border-[var(--fn-border)] p-2">Videos: <strong>{stats.videoCount}</strong></div>
                  <div className="border border-[var(--fn-border)] p-2">ZIPs: <strong>{stats.zipCount}</strong></div>
                  <div className="border border-[var(--fn-border)] p-2">Audio: <strong>{stats.audioCount}</strong></div>
                  <div className="border border-[var(--fn-border)] p-2">Total: <strong>{formatBytes(stats.totalBytes)}</strong></div>
                </div>
                <div className="pt-2 border-t border-[var(--fn-border)] space-y-2 text-xs">
                  <label className="flex items-center justify-between gap-2">
                    <span>Auto-deletion retention period</span>
                    <select
                      value={retentionDays}
                      disabled={busyAction === 'retention'}
                      onChange={(e) => void handleSaveRetention(Number(e.target.value))}
                      className="bg-[var(--fn-bg)] border border-[var(--fn-border)] px-2 py-1 text-xs"
                    >
                      {RETENTION_OPTIONS.map((d) => (
                        <option key={d} value={d}>{d} days</option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    disabled={busyAction === 'purge'}
                    onClick={() => void handlePurgeExpired()}
                    className="w-full py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    {busyAction === 'purge' ? 'Purging...' : `Purge expired records (>${retentionDays}d)`}
                  </button>
                </div>
              </div>
            </div>

            {deletionRequests.length > 0 && (
              <div className="fn-card p-4 space-y-2">
                <h3 className="text-xs uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                  Pending User Deletion Requests ({deletionRequests.length})
                </h3>
                <div className="divide-y divide-[var(--fn-border)] text-xs">
                  {deletionRequests.map((req) => (
                    <div key={req.id} className="py-2 flex items-center justify-between gap-3">
                      <span className="truncate font-mono text-[11px]">{req.visitorId}</span>
                      <button
                        type="button"
                        disabled={busyAction === req.id}
                        onClick={() => void handleFulfillRequest(req)}
                        className="px-2.5 py-1 border border-[var(--fn-accent)] text-[var(--fn-accent)] text-[11px] font-medium cursor-pointer shrink-0 disabled:opacity-50"
                      >
                        {busyAction === req.id ? 'Deleting...' : 'Delete visitor data'}
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="fn-card p-4 space-y-2">
              <h3 className="text-xs uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                Recent Consented Sessions (no photos, faces, or file names)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] border-collapse">
                  <thead>
                    <tr className="border-b border-[var(--fn-border)] text-left text-[var(--fn-muted)]">
                      <th className="py-2 pr-3">Visitor</th>
                      <th className="py-2 pr-3">IP</th>
                      <th className="py-2 pr-3">Device</th>
                      <th className="py-2 pr-3">Last Active</th>
                      <th className="py-2 pr-3">Features</th>
                      <th className="py-2 pr-3">Uploads</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--fn-border)]">
                    {sessions.length === 0 ? (
                      <tr>
                        <td colSpan={6} className="py-4 text-center text-[var(--fn-muted)]">
                          No consented analytics sessions recorded yet.
                        </td>
                      </tr>
                    ) : (
                      sessions.slice(0, 50).map((s) => (
                        <tr key={s.id}>
                          <td className="py-2 pr-3 font-mono max-w-[140px] truncate" title={s.visitorId}>
                            {s.isSignedIn ? 'Account: ' : 'Anon: '}
                            {s.visitorId.slice(0, 12)}
                          </td>
                          <td className="py-2 pr-3 font-mono">{s.ipAddress || '—'}</td>
                          <td className="py-2 pr-3 capitalize">{s.userAgentKind}</td>
                          <td className="py-2 pr-3 whitespace-nowrap">
                            {s.lastActiveAtMs ? new Date(s.lastActiveAtMs).toLocaleString() : '—'}
                          </td>
                          <td className="py-2 pr-3">{s.featuresUsed.join(', ') || '—'}</td>
                          <td className="py-2 pr-3 tabular-nums whitespace-nowrap">
                            {s.totalUploadCount} ({formatBytes(s.uploads.totalBytes)})
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
