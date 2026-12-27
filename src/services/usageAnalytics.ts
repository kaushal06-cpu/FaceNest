/**
 * Privacy-first, consent-gated usage analytics service for FaceNest.
 *
 * Strict guarantees:
 * - Opt-in ONLY: zero network calls or Firestore writes before user explicitly accepts.
 * - NEVER collects or sends photos, faces, face embeddings, or file names.
 * - Collects ONLY (with consent):
 *     account UID (if signed in) or anonymous local ID,
 *     IP address (via /api/client-ip),
 *     visit timestamp,
 *     active seconds per feature tab,
 *     features used,
 *     upload count, type (image/pdf/video/zip/audio), and total bytes.
 * - Supports configurable retention period (from /analyticsConfig/retention) and user data deletion.
 */
import {
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  limit,
  query,
  serverTimestamp,
  setDoc,
  Timestamp,
  where,
  writeBatch,
} from 'firebase/firestore';
import {
  auth,
  db,
  handleFirestoreError,
  isFirebaseConfigured,
  OperationType,
} from '../firebase';

export type ConsentChoice = 'unset' | 'granted' | 'denied';
export type UploadMediaKind = 'image' | 'pdf' | 'video' | 'zip' | 'audio';
export type TrackedFeature = 'sort' | 'find' | 'video' | 'studio' | 'history' | 'extras' | 'training';

const CONSENT_KEY = 'facenest_analytics_consent_v1';
const ANON_ID_KEY = 'facenest_analytics_anon_id_v1';
const SESSION_ID_KEY = 'facenest_analytics_session_id_v1';
const DEFAULT_RETENTION_DAYS = 30;

export interface AnalyticsUploadCounts {
  imageCount: number;
  pdfCount: number;
  videoCount: number;
  zipCount: number;
  audioCount: number;
  totalBytes: number;
}

export interface AnalyticsFeatureSeconds {
  sort: number;
  find: number;
  video: number;
  studio: number;
  history: number;
  extras: number;
  training: number;
}

export interface AnalyticsSessionRecord {
  id: string;
  visitorId: string;
  ownerUid: string;
  isSignedIn: boolean;
  ipAddress: string;
  userAgentKind: 'desktop' | 'android' | 'ios' | 'other';
  visitedAtMs: number;
  lastActiveAtMs: number;
  expiresAtMs: number;
  featuresUsed: string[];
  activeSeconds: AnalyticsFeatureSeconds;
  uploads: AnalyticsUploadCounts;
  totalUploadCount: number;
}

const EMPTY_SECONDS: AnalyticsFeatureSeconds = {
  sort: 0,
  find: 0,
  video: 0,
  studio: 0,
  history: 0,
  extras: 0,
  training: 0,
};

const EMPTY_UPLOADS: AnalyticsUploadCounts = {
  imageCount: 0,
  pdfCount: 0,
  videoCount: 0,
  zipCount: 0,
  audioCount: 0,
  totalBytes: 0,
};

let currentSessionId: string | null = null;
let currentIp = '';
let ipFetched = false;
let retentionDaysCache = DEFAULT_RETENTION_DAYS;
let activeFeatureSeconds: AnalyticsFeatureSeconds = { ...EMPTY_SECONDS };
let featuresUsedSet = new Set<string>();
let uploadCounts: AnalyticsUploadCounts = { ...EMPTY_UPLOADS };
let flushTimer: number | null = null;
let dirty = false;
let consentListeners = new Set<(c: ConsentChoice) => void>();

export function detectUserAgentKind(): 'desktop' | 'android' | 'ios' | 'other' {
  if (typeof navigator === 'undefined') return 'other';
  const ua = navigator.userAgent || '';
  if (/iPhone|iPad|iPod/i.test(ua)) return 'ios';
  if (/Android/i.test(ua)) return 'android';
  if (/Windows|Macintosh|Linux|CrOS/i.test(ua)) return 'desktop';
  return 'other';
}

export function getAnalyticsConsent(): ConsentChoice {
  try {
    const raw = localStorage.getItem(CONSENT_KEY);
    if (raw === 'granted' || raw === 'denied') return raw;
  } catch {
    // ignore
  }
  return 'unset';
}

export function subscribeAnalyticsConsent(cb: (c: ConsentChoice) => void): () => void {
  consentListeners.add(cb);
  return () => {
    consentListeners.delete(cb);
  };
}

export function setAnalyticsConsent(choice: Exclude<ConsentChoice, 'unset'>): void {
  try {
    localStorage.setItem(CONSENT_KEY, choice);
  } catch {
    // ignore
  }
  if (choice === 'denied') {
    stopAnalyticsFlush();
    currentSessionId = null;
    dirty = false;
    activeFeatureSeconds = { ...EMPTY_SECONDS };
    featuresUsedSet = new Set();
    uploadCounts = { ...EMPTY_UPLOADS };
  }
  for (const cb of consentListeners) cb(choice);
  if (choice === 'granted') {
    void initializeConsentedSession();
  }
}

export function getOrCreateAnonVisitorId(): string {
  try {
    const existing = localStorage.getItem(ANON_ID_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,64}$/.test(existing)) return existing;
    const rand =
      typeof crypto !== 'undefined' && crypto.randomUUID
        ? crypto.randomUUID().replace(/-/g, '')
        : `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
    const next = `anon_${rand}`.slice(0, 64);
    localStorage.setItem(ANON_ID_KEY, next);
    return next;
  } catch {
    return `anon_${Date.now().toString(36)}`;
  }
}

function getOrCreateSessionId(): string {
  if (currentSessionId) return currentSessionId;
  try {
    const existing = sessionStorage.getItem(SESSION_ID_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,80}$/.test(existing)) {
      currentSessionId = existing;
      return existing;
    }
    const next = `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    sessionStorage.setItem(SESSION_ID_KEY, next);
    currentSessionId = next;
    return next;
  } catch {
    currentSessionId = `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
    return currentSessionId;
  }
}

export async function fetchAnalyticsRetentionDays(): Promise<number> {
  if (!db) return DEFAULT_RETENTION_DAYS;
  try {
    const snap = await getDoc(doc(db, 'analyticsConfig', 'retention'));
    if (snap.exists()) {
      const days = Number(snap.data().retentionDays);
      if (Number.isFinite(days) && days >= 7 && days <= 365) {
        retentionDaysCache = Math.round(days);
      }
    }
  } catch {
    // keep default silently
  }
  return retentionDaysCache;
}

async function fetchClientIpIfConsented(): Promise<string> {
  if (getAnalyticsConsent() !== 'granted' || ipFetched) return currentIp;
  ipFetched = true;
  try {
    const resp = await fetch('/api/client-ip', {
      method: 'GET',
      headers: { 'X-Analytics-Consent': 'granted' },
      cache: 'no-store',
    });
    if (resp.ok) {
      const data = (await resp.json()) as { ip?: string };
      if (typeof data.ip === 'string' && data.ip.length > 0 && data.ip.length <= 64) {
        currentIp = data.ip;
      }
    }
  } catch {
    // offline or static host without /api/client-ip
    currentIp = '';
  }
  return currentIp;
}

function stopAnalyticsFlush(): void {
  if (flushTimer !== null) {
    window.clearTimeout(flushTimer);
    flushTimer = null;
  }
}

function scheduleFlush(delayMs = 8000): void {
  if (getAnalyticsConsent() !== 'granted' || !isFirebaseConfigured || !db) return;
  dirty = true;
  if (flushTimer !== null) return;
  flushTimer = window.setTimeout(() => {
    flushTimer = null;
    void flushAnalyticsSession();
  }, delayMs);
}

let sessionCreated = false;

export async function initializeConsentedSession(initialFeature?: TrackedFeature): Promise<void> {
  if (getAnalyticsConsent() !== 'granted' || !isFirebaseConfigured || !db) return;
  if (initialFeature) featuresUsedSet.add(initialFeature);
  await Promise.all([fetchAnalyticsRetentionDays(), fetchClientIpIfConsented()]);
  dirty = true;
  await flushAnalyticsSession();
}

export function trackFeatureVisit(feature: TrackedFeature): void {
  if (getAnalyticsConsent() !== 'granted') return;
  featuresUsedSet.add(feature);
  scheduleFlush(6000);
}

export function addFeatureActiveSeconds(feature: TrackedFeature, seconds: number): void {
  if (getAnalyticsConsent() !== 'granted') return;
  if (!Number.isFinite(seconds) || seconds <= 0) return;
  activeFeatureSeconds[feature] = Math.min(86400, activeFeatureSeconds[feature] + Math.round(seconds));
  featuresUsedSet.add(feature);
  scheduleFlush(12000);
}

/**
 * Records upload metadata ONLY: count, media type, and byte size.
 * Never accepts or sends file names, photos, faces, or embeddings.
 */
export function recordUploadAnalytics(kind: UploadMediaKind, count: number, totalBytes: number): void {
  if (getAnalyticsConsent() !== 'granted') return;
  const safeCount = Math.max(0, Math.min(100000, Math.round(count)));
  const safeBytes = Math.max(0, Math.round(totalBytes));
  if (safeCount === 0 && safeBytes === 0) return;
  if (kind === 'image') uploadCounts.imageCount += safeCount;
  else if (kind === 'pdf') uploadCounts.pdfCount += safeCount;
  else if (kind === 'video') uploadCounts.videoCount += safeCount;
  else if (kind === 'zip') uploadCounts.zipCount += safeCount;
  else if (kind === 'audio') uploadCounts.audioCount += safeCount;
  uploadCounts.totalBytes += safeBytes;
  scheduleFlush(4000);
}

export async function flushAnalyticsSession(): Promise<void> {
  if (getAnalyticsConsent() !== 'granted' || !isFirebaseConfigured || !db || !dirty) return;
  dirty = false;
  const sid = getOrCreateSessionId();
  const user = auth?.currentUser ?? null;
  const ownerUid = user ? user.uid : '';
  const visitorId = user ? `uid_${user.uid}`.slice(0, 64) : getOrCreateAnonVisitorId();
  const expiresAt = Timestamp.fromMillis(Date.now() + retentionDaysCache * 24 * 60 * 60 * 1000);
  const path = `analyticsSessions/${sid}`;

  const payload: Record<string, unknown> = {
    visitorId,
    ownerUid,
    isSignedIn: Boolean(user),
    ipAddress: currentIp.slice(0, 64),
    userAgentKind: detectUserAgentKind(),
    featuresUsed: Array.from(featuresUsedSet).slice(0, 16),
    activeSeconds: {
      sort: Math.round(activeFeatureSeconds.sort),
      find: Math.round(activeFeatureSeconds.find),
      video: Math.round(activeFeatureSeconds.video),
      studio: Math.round(activeFeatureSeconds.studio),
      history: Math.round(activeFeatureSeconds.history),
      extras: Math.round(activeFeatureSeconds.extras),
      training: Math.round(activeFeatureSeconds.training),
    },
    uploads: {
      imageCount: Math.round(uploadCounts.imageCount),
      pdfCount: Math.round(uploadCounts.pdfCount),
      videoCount: Math.round(uploadCounts.videoCount),
      zipCount: Math.round(uploadCounts.zipCount),
      audioCount: Math.round(uploadCounts.audioCount),
      totalBytes: Math.round(uploadCounts.totalBytes),
    },
    totalUploadCount:
      Math.round(uploadCounts.imageCount) +
      Math.round(uploadCounts.pdfCount) +
      Math.round(uploadCounts.videoCount) +
      Math.round(uploadCounts.zipCount) +
      Math.round(uploadCounts.audioCount),
    lastActiveAt: serverTimestamp(),
    expiresAt,
  };

  if (!sessionCreated) {
    payload.visitedAt = serverTimestamp();
    try {
      await setDoc(doc(db, 'analyticsSessions', sid), payload);
      sessionCreated = true;
    } catch {
      // Do not break user flows if analytics write is denied/offline
      dirty = false;
    }
    return;
  }

  try {
    await setDoc(doc(db, 'analyticsSessions', sid), payload, { merge: true });
  } catch {
    // Non-fatal
  }
}

/**
 * Lets a user delete their own analytics data:
 * - Signed-in users: deletes all Firestore analyticsSessions matching their ownerUid immediately.
 * - Anonymous visitors: revokes consent, deletes local IDs, and logs a deletion request
 *   so the owner dashboard can purge any previously recorded anonymous session documents.
 */
export async function deleteMyAnalyticsData(): Promise<{
  mode: 'immediate' | 'requested' | 'local-only';
  deletedCount: number;
  message: string;
}> {
  const anonId = (() => {
    try {
      return localStorage.getItem(ANON_ID_KEY) || '';
    } catch {
      return '';
    }
  })();
  const user = auth?.currentUser ?? null;

  let deletedCount = 0;
  let mode: 'immediate' | 'requested' | 'local-only' = 'local-only';

  if (db && user) {
    try {
      const q = query(
        collection(db, 'analyticsSessions'),
        where('ownerUid', '==', user.uid),
        limit(200)
      );
      const snap = await getDocs(q);
      if (!snap.empty) {
        const batch = writeBatch(db);
        snap.docs.forEach((d) => batch.delete(d.ref));
        await batch.commit();
        deletedCount = snap.size;
      }
      mode = 'immediate';
    } catch (err) {
      handleFirestoreError(err, OperationType.DELETE, 'analyticsSessions');
    }
  } else if (db && anonId) {
    const reqId = `del_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    try {
      await setDoc(doc(db, 'deletionRequests', reqId), {
        visitorId: anonId.slice(0, 64),
        ownerUid: '',
        requestedAt: serverTimestamp(),
        status: 'pending',
      });
      mode = 'requested';
    } catch {
      mode = 'local-only';
    }
  }

  try {
    localStorage.removeItem(ANON_ID_KEY);
    sessionStorage.removeItem(SESSION_ID_KEY);
  } catch {
    // ignore
  }
  setAnalyticsConsent('denied');
  sessionCreated = false;

  if (mode === 'immediate') {
    return {
      mode,
      deletedCount,
      message: `Deleted ${deletedCount} analytics record(s) for your signed-in account and turned analytics off.`,
    };
  }
  if (mode === 'requested') {
    return {
      mode,
      deletedCount: 0,
      message:
        'Turned analytics off, removed your local ID, and submitted a deletion request for prior anonymous records.',
    };
  }
  return {
    mode: 'local-only',
    deletedCount: 0,
    message: 'Turned analytics off and cleared local analytics identifiers.',
  };
}

// ---------------------------------------------------------------------------
// Owner-only Firestore helpers (enforced by firestore.rules + server verify)
// ---------------------------------------------------------------------------

export async function listOwnerAnalyticsSessions(maxRows = 250): Promise<AnalyticsSessionRecord[]> {
  if (!db) return [];
  const path = 'analyticsSessions';
  try {
    const snap = await getDocs(query(collection(db, path), limit(maxRows)));
    return snap.docs
      .map((d) => {
        const x = d.data();
        const toMs = (v: unknown) => (v instanceof Timestamp ? v.toMillis() : 0);
        const sec = (x.activeSeconds ?? {}) as Partial<AnalyticsFeatureSeconds>;
        const up = (x.uploads ?? {}) as Partial<AnalyticsUploadCounts>;
        return {
          id: d.id,
          visitorId: String(x.visitorId || ''),
          ownerUid: String(x.ownerUid || ''),
          isSignedIn: Boolean(x.isSignedIn),
          ipAddress: String(x.ipAddress || ''),
          userAgentKind: (x.userAgentKind as AnalyticsSessionRecord['userAgentKind']) || 'other',
          visitedAtMs: toMs(x.visitedAt),
          lastActiveAtMs: toMs(x.lastActiveAt),
          expiresAtMs: toMs(x.expiresAt),
          featuresUsed: Array.isArray(x.featuresUsed) ? x.featuresUsed.map(String) : [],
          activeSeconds: {
            sort: Number(sec.sort ?? 0),
            find: Number(sec.find ?? 0),
            video: Number(sec.video ?? 0),
            studio: Number(sec.studio ?? 0),
            history: Number(sec.history ?? 0),
            extras: Number(sec.extras ?? 0),
            training: Number(sec.training ?? 0),
          },
          uploads: {
            imageCount: Number(up.imageCount ?? 0),
            pdfCount: Number(up.pdfCount ?? 0),
            videoCount: Number(up.videoCount ?? 0),
            zipCount: Number(up.zipCount ?? 0),
            audioCount: Number(up.audioCount ?? 0),
            totalBytes: Number(up.totalBytes ?? 0),
          },
          totalUploadCount: Number(x.totalUploadCount ?? 0),
        };
      })
      .sort((a, b) => b.lastActiveAtMs - a.lastActiveAtMs);
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function saveOwnerRetentionDays(days: number): Promise<number> {
  if (!db || !auth?.currentUser) throw new Error('Sign in as the owner first.');
  const safeDays = Math.max(7, Math.min(365, Math.round(days)));
  const path = 'analyticsConfig/retention';
  try {
    await setDoc(doc(db, 'analyticsConfig', 'retention'), {
      retentionDays: safeDays,
      updatedBy: auth.currentUser.email || auth.currentUser.uid,
      updatedAt: serverTimestamp(),
    });
    retentionDaysCache = safeDays;
    return safeDays;
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, path);
  }
}

export async function purgeExpiredAnalyticsRecords(retentionDays: number): Promise<number> {
  if (!db) return 0;
  const cutoffMs = Date.now() - Math.max(1, retentionDays) * 24 * 60 * 60 * 1000;
  const path = 'analyticsSessions';
  try {
    const snap = await getDocs(query(collection(db, path), limit(400)));
    const toDelete = snap.docs.filter((d) => {
      const x = d.data();
      const exp = x.expiresAt instanceof Timestamp ? x.expiresAt.toMillis() : 0;
      const last = x.lastActiveAt instanceof Timestamp ? x.lastActiveAt.toMillis() : 0;
      return (exp > 0 && exp <= Date.now()) || (last > 0 && last < cutoffMs);
    });
    if (toDelete.length === 0) return 0;
    const batch = writeBatch(db);
    toDelete.forEach((d) => batch.delete(d.ref));
    await batch.commit();
    return toDelete.length;
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, path);
  }
}

export interface OwnerDeletionRequest {
  id: string;
  visitorId: string;
  ownerUid: string;
  requestedAtMs: number;
  status: 'pending' | 'completed';
}

export async function listOwnerDeletionRequests(): Promise<OwnerDeletionRequest[]> {
  if (!db) return [];
  const path = 'deletionRequests';
  try {
    const snap = await getDocs(query(collection(db, path), limit(100)));
    return snap.docs
      .map((d) => {
        const x = d.data();
        return {
          id: d.id,
          visitorId: String(x.visitorId || ''),
          ownerUid: String(x.ownerUid || ''),
          requestedAtMs: x.requestedAt instanceof Timestamp ? x.requestedAt.toMillis() : 0,
          status: (x.status === 'completed' ? 'completed' : 'pending') as 'pending' | 'completed',
        };
      })
      .sort((a, b) => b.requestedAtMs - a.requestedAtMs);
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function fulfillOwnerDeletionRequest(req: OwnerDeletionRequest): Promise<number> {
  if (!db) return 0;
  let removed = 0;
  try {
    const q = query(
      collection(db, 'analyticsSessions'),
      where('visitorId', '==', req.visitorId),
      limit(200)
    );
    const snap = await getDocs(q);
    if (!snap.empty) {
      const batch = writeBatch(db);
      snap.docs.forEach((d) => batch.delete(d.ref));
      await batch.commit();
      removed = snap.size;
    }
    await deleteDoc(doc(db, 'deletionRequests', req.id));
    return removed;
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, `deletionRequests/${req.id}`);
  }
}
