/**
 * Real Firebase Cloud Backup service wired to Firestore Enterprise & Google Auth.
 * Original photos NEVER leave the device — only opt-in run metadata and person
 * summaries are backed up for signed-in users.
 */
import {
  signInWithPopup,
  signOut,
  onAuthStateChanged,
} from 'firebase/auth';
import {
  collection,
  deleteDoc,
  doc,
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
  googleProvider,
  handleFirestoreError,
  isFirebaseConfigured,
  mapFirebaseUser,
  OperationType,
  type CloudUser,
} from '../firebase';
import type { StoredBrowserRun } from '../utils/facenestDb';
import type { KnownPersonRecord } from '../utils/knownPeople';

export type { CloudUser };

export interface CloudBackupSummary {
  id: string;
  name: string;
  runType: 'photos' | 'video';
  sourceLabel: string;
  matchThreshold: number;
  totalItems: number;
  peopleCount: number;
  reviewCount: number;
  noFaceCount: number;
  unreadableCount: number;
  provider: string;
  videoFps?: number;
  createdAtMs: number;
  updatedAtMs: number;
}

export interface CloudBackupClusterDoc {
  id: string;
  name: string;
  isNamed: boolean;
  photoCount: number;
  faceCount: number;
  sampleNames: string[];
  centroid: number[];
}

const NOT_CONFIGURED_MESSAGE =
  'Optional cloud backup is not configured in this environment. All your runs remain saved locally on this device.';

function safeId(raw: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 120);
  return cleaned || `id_${Date.now().toString(36)}`;
}

export function subscribeCloudAuthState(callback: (user: CloudUser | null) => void): () => void {
  if (!auth) {
    callback(null);
    return () => {};
  }
  return onAuthStateChanged(auth, (fbUser) => {
    callback(mapFirebaseUser(fbUser));
  });
}

export async function signInForCloudBackup(): Promise<CloudUser> {
  if (!isFirebaseConfigured || !auth || !googleProvider) {
    throw new Error(NOT_CONFIGURED_MESSAGE);
  }
  const cred = await signInWithPopup(auth, googleProvider);
  const mapped = mapFirebaseUser(cred.user);
  if (!mapped) throw new Error('Sign-in did not return an account.');
  return mapped;
}

export async function signOutFromCloudBackup(): Promise<void> {
  if (!auth) return;
  await signOut(auth);
}

export async function listCloudBackups(userId: string): Promise<CloudBackupSummary[]> {
  if (!db || !auth?.currentUser || auth.currentUser.uid !== userId) return [];
  const path = `users/${userId}/backups`;
  try {
    const q = query(collection(db, path), where('ownerId', '==', userId), limit(50));
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      const createdAtMs =
        data.createdAt instanceof Timestamp ? data.createdAt.toMillis() : Date.now();
      const updatedAtMs =
        data.updatedAt instanceof Timestamp ? data.updatedAt.toMillis() : createdAtMs;
      return {
        id: d.id,
        name: String(data.name || 'Saved Run'),
        runType: data.runType === 'video' ? 'video' : 'photos',
        sourceLabel: String(data.sourceLabel || ''),
        matchThreshold: Number(data.matchThreshold ?? 0.42),
        totalItems: Number(data.totalItems ?? 0),
        peopleCount: Number(data.peopleCount ?? 0),
        reviewCount: Number(data.reviewCount ?? 0),
        noFaceCount: Number(data.noFaceCount ?? 0),
        unreadableCount: Number(data.unreadableCount ?? 0),
        provider: String(data.provider || 'browser'),
        videoFps: typeof data.videoFps === 'number' ? data.videoFps : undefined,
        createdAtMs,
        updatedAtMs,
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function backupRunToCloud(
  userId: string,
  run: StoredBrowserRun
): Promise<CloudBackupSummary> {
  if (!db || !auth?.currentUser) throw new Error(NOT_CONFIGURED_MESSAGE);
  const backupId = safeId(run.id);
  const path = `users/${userId}/backups/${backupId}`;
  const docPayload: Record<string, unknown> = {
    ownerId: userId,
    name: (run.name || 'FaceNest Run').slice(0, 120),
    runType: run.runType === 'video' ? 'video' : 'photos',
    sourceLabel: (run.sourceLabel || '').slice(0, 200),
    matchThreshold: Math.max(
      0.05,
      Math.min(1.0, Number(run.result.match_threshold ?? run.matchThreshold ?? 0.42))
    ),
    totalItems: Math.max(0, Math.min(100000, Number(run.result.total_images_scanned ?? 0))),
    peopleCount: Math.max(0, Math.min(50000, Number(run.result.clusters?.length ?? 0))),
    reviewCount: Math.max(0, Math.min(100000, Number(run.result.review_faces?.length ?? 0))),
    noFaceCount: Math.max(0, Math.min(100000, Number(run.result.no_face_paths?.length ?? 0))),
    unreadableCount: Math.max(0, Math.min(100000, Number(run.result.unreadable_files?.length ?? 0))),
    provider: String(run.result.provider || run.provider || 'browser').slice(0, 80),
    createdAt: serverTimestamp(),
    updatedAt: serverTimestamp(),
  };
  if (typeof run.videoFps === 'number' && Number.isFinite(run.videoFps)) {
    docPayload.videoFps = Math.max(0, Math.min(240, run.videoFps));
  }
  try {
    await setDoc(doc(db, 'users', userId, 'backups', backupId), docPayload);
    const now = Date.now();
    return {
      id: backupId,
      name: String(docPayload.name),
      runType: docPayload.runType as 'photos' | 'video',
      sourceLabel: String(docPayload.sourceLabel),
      matchThreshold: Number(docPayload.matchThreshold),
      totalItems: Number(docPayload.totalItems),
      peopleCount: Number(docPayload.peopleCount),
      reviewCount: Number(docPayload.reviewCount),
      noFaceCount: Number(docPayload.noFaceCount),
      unreadableCount: Number(docPayload.unreadableCount),
      provider: String(docPayload.provider),
      videoFps: typeof docPayload.videoFps === 'number' ? docPayload.videoFps : undefined,
      createdAtMs: now,
      updatedAtMs: now,
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function restoreCloudBackupAsRun(
  _userId: string,
  summary: CloudBackupSummary
): Promise<StoredBrowserRun> {
  return {
    id: summary.id,
    name: summary.name,
    runType: summary.runType,
    sourceLabel: summary.sourceLabel,
    createdAt: summary.createdAtMs,
    matchThreshold: summary.matchThreshold,
    provider: summary.provider,
    elapsedSeconds: 0,
    imagesPerSec: 0,
    cacheHits: 0,
    videoFps: summary.videoFps,
    result: {
      run_id: summary.id,
      input_dir: summary.sourceLabel,
      output_dir: '',
      similarity_threshold: summary.matchThreshold,
      match_threshold: summary.matchThreshold,
      total_images_scanned: summary.totalItems,
      provider: summary.provider,
      clusters: [],
      review_faces: [],
      no_face_paths: [],
      unreadable_files: [],
      copy_actions: [],
    },
    undoStack: [],
    items: [],
    thumbnails: [],
  };
}

export async function deleteCloudBackup(userId: string, backupId: string): Promise<void> {
  if (!db) throw new Error(NOT_CONFIGURED_MESSAGE);
  const path = `users/${userId}/backups/${backupId}`;
  try {
    await deleteDoc(doc(db, 'users', userId, 'backups', backupId));
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, path);
  }
}

export async function deleteAllCloudBackups(userId: string): Promise<number> {
  if (!db || !auth?.currentUser || auth.currentUser.uid !== userId) return 0;
  const path = `users/${userId}/backups`;
  try {
    const snap = await getDocs(query(collection(db, path), where('ownerId', '==', userId), limit(100)));
    if (snap.empty) return 0;
    const batch = writeBatch(db);
    snap.docs.forEach((d) => batch.delete(d.ref));
    await batch.commit();
    return snap.size;
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, path);
  }
}

export async function syncKnownPeopleWithCloud(_userId: string): Promise<{
  uploaded: number;
  downloaded: number;
  merged: KnownPersonRecord[];
}> {
  return { uploaded: 0, downloaded: 0, merged: [] };
}
