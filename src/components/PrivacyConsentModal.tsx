import { useEffect, useState } from 'react';
import { Lock, Shield, Trash2, X } from 'lucide-react';
import {
  deleteMyAnalyticsData,
  fetchAnalyticsRetentionDays,
  getAnalyticsConsent,
  setAnalyticsConsent,
  type ConsentChoice,
} from '../services/usageAnalytics';

interface PrivacyConsentModalProps {
  forceOpen?: boolean;
  onClose?: () => void;
}

export function PrivacyConsentModal({ forceOpen = false, onClose }: PrivacyConsentModalProps) {
  const [consent, setConsent] = useState<ConsentChoice>(() => getAnalyticsConsent());
  const [showPolicy, setShowPolicy] = useState(false);
  const [retentionDays, setRetentionDays] = useState<number>(30);
  const [deleting, setDeleting] = useState(false);
  const [deleteMsg, setDeleteMsg] = useState<string | null>(null);

  useEffect(() => {
    void fetchAnalyticsRetentionDays().then(setRetentionDays);
  }, []);

  const open = forceOpen || consent === 'unset';
  if (!open) return null;

  const choose = (choice: 'granted' | 'denied') => {
    setAnalyticsConsent(choice);
    setConsent(choice);
    onClose?.();
  };

  const handleDeleteMyData = async () => {
    setDeleting(true);
    setDeleteMsg(null);
    try {
      const res = await deleteMyAnalyticsData();
      setConsent('denied');
      setDeleteMsg(res.message);
    } catch (err) {
      setDeleteMsg(err instanceof Error ? err.message : 'Could not delete analytics data.');
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/45 flex items-end sm:items-center justify-center p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="privacy-consent-title"
    >
      <div className="w-full max-w-xl bg-[var(--fn-bg)] border border-[var(--fn-border)] shadow-xl max-h-[90vh] overflow-y-auto p-5 sm:p-7 space-y-4">
        <div className="flex items-start justify-between gap-3">
          <div className="space-y-1">
            <p className="text-[10px] uppercase tracking-[0.16em] text-[var(--fn-muted)] inline-flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5 text-[var(--fn-accent)]" />
              Privacy &amp; Optional Usage Analytics
            </p>
            <h2 id="privacy-consent-title" className="fn-serif text-2xl font-medium">
              Your photos stay on your device.
            </h2>
          </div>
          {onClose && consent !== 'unset' && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close privacy notice"
              className="p-1.5 text-[var(--fn-muted)] hover:text-[var(--fn-ink)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        <p className="text-xs sm:text-sm text-[var(--fn-muted)] leading-relaxed">
          FaceNest processes photos, PDFs, and videos locally on your device. With your permission, we can collect basic usage analytics to help improve reliability and speed.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-1">
            <p className="font-medium text-[var(--fn-ink)]">Only if you accept</p>
            <ul className="list-disc pl-4 text-[var(--fn-muted)] space-y-0.5">
              <li>Account ID (if signed in) or anonymous ID</li>
              <li>IP address &amp; visit times</li>
              <li>Active time per feature &amp; features used</li>
              <li>Upload count, type &amp; total size</li>
            </ul>
          </div>
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 space-y-1">
            <p className="font-medium text-[var(--fn-ink)] inline-flex items-center gap-1">
              <Lock className="w-3 h-3 text-[var(--fn-accent)]" />
              Never collected
            </p>
            <ul className="list-disc pl-4 text-[var(--fn-muted)] space-y-0.5">
              <li>No photos, PDFs, or videos</li>
              <li>No face crops or embeddings</li>
              <li>No file names or folder paths</li>
              <li>No third-party ad tracking</li>
            </ul>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 text-xs">
          <button
            type="button"
            onClick={() => setShowPolicy((v) => !v)}
            className="text-[var(--fn-accent)] underline cursor-pointer"
          >
            {showPolicy ? 'Hide Privacy Policy' : 'Read full Privacy Policy'}
          </button>
          <span className="text-[11px] text-[var(--fn-muted)]">
            Retention period: <strong>{retentionDays} days</strong>
          </span>
        </div>

        {showPolicy && (
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3.5 text-[11px] text-[var(--fn-muted)] leading-relaxed space-y-2">
            <p>
              <strong className="text-[var(--fn-ink)]">1. Controller &amp; Purpose:</strong> FaceNest collects optional usage analytics strictly to understand feature usage, session duration, upload sizes, and stability. Nothing is transmitted unless you tap &ldquo;Accept analytics&rdquo;.
            </p>
            <p>
              <strong className="text-[var(--fn-ink)]">2. On-Device Media Guarantee:</strong> All face detection, clustering, search, ZIP export, video extraction, and automatic model training run locally in your browser. Photos, faces, embeddings, and file names never leave your device.
            </p>
            <p>
              <strong className="text-[var(--fn-ink)]">3. Storage &amp; Access:</strong> Consented analytics records (account/anonymous ID, IP address, timestamps, feature usage, active seconds, and aggregate upload count/type/bytes) are stored on Firebase Firestore and readable only by the verified app owner account.
            </p>
            <p>
              <strong className="text-[var(--fn-ink)]">4. Retention &amp; Deletion:</strong> Records carry an expiry date based on the configured retention window ({retentionDays} days) and can be purged by the owner. You may revoke consent and delete your data at any time below. Signed-in users delete their records immediately; anonymous visitors revoke consent, remove their local ID, and submit an immediate deletion request to the owner dashboard.
            </p>
          </div>
        )}

        {deleteMsg && (
          <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] px-3 py-2 text-xs">
            {deleteMsg}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--fn-border)]">
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => choose('granted')}
              className="px-4 py-2.5 min-h-[42px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] text-[var(--fn-accent-ink)] text-xs font-medium cursor-pointer"
            >
              Accept analytics
            </button>
            <button
              type="button"
              onClick={() => choose('denied')}
              className="px-4 py-2.5 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-xs font-medium cursor-pointer"
            >
              Decline (local only)
            </button>
          </div>

          {consent !== 'unset' && (
            <button
              type="button"
              disabled={deleting}
              onClick={() => void handleDeleteMyData()}
              className="px-3 py-2 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs text-[var(--fn-muted)] hover:text-[var(--fn-accent)] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Trash2 className="w-3.5 h-3.5" />
              {deleting ? 'Deleting...' : 'Delete my analytics data'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
