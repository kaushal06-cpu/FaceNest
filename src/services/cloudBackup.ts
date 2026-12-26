/**
 * Opt-in Cloud Backup service using Firebase Auth (Google) + Firestore.
 * Stores ONLY compact metadata (run stats, person names, sample filenames, and embeddings)
 * so users can reopen & inspect saved work across devices without uploading full-resolution photos.
 */
import { signInWithPopup, signOut, type User } from 'firebase/auth';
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
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import { auth, db, googleProvider, handleFirestoreError, OperationType } from '../firebase';
import type { EngineImportResult, EnginePersonCluster } from '../types/facenest';
import type { StoredBrowserRun } from '../utils/facenestDb';
import { loadKnownPeople, rememberKnownPerson, type KnownPersonRecord } from '../utils/knownPeople';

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

function safeDocId(raw: string, fallback = 'item'): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 96);
  return cleaned || `${fallback}_${Date.now().toString(36)}`;
}

function clampStr(val: string, maxLen: number): string {
  return (val ?? '').slice(0, maxLen);
}

function clampNum(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min;
  return Math.max(min, Math.min(max, val));
}

export async function signInForCloudBackup(): Promise<User> {
  const res = await signInWithPopup(auth, googleProvider);
  return res.user;
}

export async function signOutFromCloudBackup(): Promise<void> {
  await signOut(auth);
}

export async function listCloudBackups(userId: string): Promise<CloudBackupSummary[]> {
  const path = `users/${userId}/backups`;
  try {
    const q = query(
      collection(db, path),
      where('ownerId', '==', userId),
      limit(50)
    );
    const snap = await getDocs(q);
    return snap.docs
      .map((d) => {
        const data = d.data();
        const createdTs = data.createdAt?.toMillis?.() ?? Date.now();
        const updatedTs = data.updatedAt?.toMillis?.() ?? createdTs;
        return {
          id: d.id,
          name: String(data.name ?? 'Saved run'),
          runType: (data.runType === 'video' ? 'video' : 'photos') as 'photos' | 'video',
          sourceLabel: String(data.sourceLabel ?? ''),
          matchThreshold: Number(data.matchThreshold ?? 0.45),
          totalItems: Number(data.totalItems ?? 0),
          peopleCount: Number(data.peopleCount ?? 0),
          reviewCount: Number(data.reviewCount ?? 0),
          noFaceCount: Number(data.noFaceCount ?? 0),
          unreadableCount: Number(data.unreadableCount ?? 0),
          provider: String(data.provider ?? ''),
          videoFps: typeof data.videoFps === 'number' ? data.videoFps : undefined,
          createdAtMs: createdTs,
          updatedAtMs: updatedTs,
        };
      })
      .sort((a, b) => b.updatedAtMs - a.updatedAtMs);
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function backupRunToCloud(userId: string, run: StoredBrowserRun): Promise<CloudBackupSummary> {
  const backupId = safeDocId(run.id, 'run');
  const backupPath = `users/${userId}/backups/${backupId}`;
  const itemNameById = new Map(run.items.map((it) => [it.id, it.name]));
  const totalClusters = run.result.clusters.length;

  const payload: Record<string, unknown> = {
    ownerId: userId,
    name: clampStr(run.name.trim() || 'Sorted run', 120),
    runType: run.runType === 'video' ? 'video' : 'photos',
    sourceLabel: clampStr(run.sourceLabel, 200),
    matchThreshold: clampNum(run.matchThreshold, 0.05, 1.0),
    totalItems: clampNum(run.result.total_images_scanned, 0, 100000),
    peopleCount: clampNum(totalClusters, 0, 50000),
    reviewCount: clampNum(run.result.review_paths?.length ?? run.result.review_faces.length, 0, 100000),
    noFaceCount: clampNum(run.result.no_face_paths.length, 0, 100000),
    unreadableCount: clampNum(run.result.unreadable_files.length, 0, 100000),
    provider: clampStr(run.provider || 'On-device', 80),
    createdAt: serverTimestamp(),
    updatedAt: serverTimestamp(),
  };
  if (typeof run.videoFps === 'number' && Number.isFinite(run.videoFps) && run.videoFps >= 0) {
    payload.videoFps = clampNum(run.videoFps, 0, 240);
  }

  const backupRef = doc(db, backupPath);
  const existingSnap = await getDoc(backupRef).catch(() => null);
  try {
    if (existingSnap?.exists()) {
      await updateDoc(backupRef, {
        name: payload.name,
        matchThreshold: payload.matchThreshold,
        updatedAt: serverTimestamp(),
      });
    } else {
      await setDoc(backupRef, payload);
    }
  } catch (err) {
    handleFirestoreError(err, existingSnap?.exists() ? OperationType.UPDATE : OperationType.CREATE, backupPath);
  }

  // Write up to 100 cluster docs in bounded batches (updating existing names cleanly)
  const clustersToSave = run.result.clusters.slice(0, 100);
  const clustersColPath = `${backupPath}/clusters`;
  try {
    const existingClustersSnap = await getDocs(
      query(collection(db, clustersColPath), where('ownerId', '==', userId), limit(100))
    );
    const existingIds = new Set(existingClustersSnap.docs.map((d) => d.id));
    const batch = writeBatch(db);
    for (let i = 0; i < clustersToSave.length; i++) {
      const c = clustersToSave[i];
      const cid = safeDocId(c.cluster_id || `p_${i}`, `c_${i}`);
      const ref = doc(db, clustersColPath, cid);
      if (existingIds.has(cid)) {
        batch.update(ref, {
          name: clampStr(c.name.trim() || `Person ${i + 1}`, 100),
          isNamed: Boolean(c.is_named),
        });
      } else {
        const sampleNames = (c.photo_paths ?? [])
          .slice(0, 40)
          .map((pid) => clampStr(itemNameById.get(pid) ?? pid, 180));
        const centroid = (c.centroid ?? []).slice(0, 512).map((n) => (Number.isFinite(n) ? Number(n.toFixed(5)) : 0));
        batch.set(ref, {
          ownerId: userId,
          name: clampStr(c.name.trim() || `Person ${i + 1}`, 100),
          isNamed: Boolean(c.is_named),
          photoCount: clampNum(c.photo_count ?? c.photo_paths?.length ?? c.face_ids.length, 0, 100000),
          faceCount: clampNum(c.face_ids.length, 0, 100000),
          sampleNames,
          centroid,
          createdAt: serverTimestamp(),
        });
      }
    }
    if (clustersToSave.length > 0) {
      await batch.commit();
    }
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, clustersColPath);
  }

  return {
    id: backupId,
    name: String(payload.name),
    runType: payload.runType as 'photos' | 'video',
    sourceLabel: String(payload.sourceLabel),
    matchThreshold: Number(payload.matchThreshold),
    totalItems: Number(payload.totalItems),
    peopleCount: Number(payload.peopleCount),
    reviewCount: Number(payload.reviewCount),
    noFaceCount: Number(payload.noFaceCount),
    unreadableCount: Number(payload.unreadableCount),
    provider: String(payload.provider),
    videoFps: typeof payload.videoFps === 'number' ? payload.videoFps : undefined,
    createdAtMs: Date.now(),
    updatedAtMs: Date.now(),
  };
}

export async function restoreCloudBackupAsRun(
  userId: string,
  summary: CloudBackupSummary
): Promise<StoredBrowserRun> {
  const clustersPath = `users/${userId}/backups/${summary.id}/clusters`;
  let clusterDocs: CloudBackupClusterDoc[] = [];
  try {
    const q = query(
      collection(db, clustersPath),
      where('ownerId', '==', userId),
      limit(100)
    );
    const snap = await getDocs(q);
    clusterDocs = snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        name: String(data.name ?? 'Person'),
        isNamed: Boolean(data.isNamed),
        photoCount: Number(data.photoCount ?? 0),
        faceCount: Number(data.faceCount ?? 0),
        sampleNames: Array.isArray(data.sampleNames) ? data.sampleNames.map(String) : [],
        centroid: Array.isArray(data.centroid) ? data.centroid.map(Number) : [],
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, clustersPath);
  }

  const clusters: EnginePersonCluster[] = clusterDocs.map((c) => ({
    cluster_id: c.id,
    name: c.name,
    is_named: c.isNamed,
    face_ids: Array.from({ length: Math.max(0, c.faceCount) }, (_, i) => `${c.id}_f${i}`),
    centroid: c.centroid,
    photo_paths: c.sampleNames,
    photo_count: c.photoCount,
  }));

  const result: EngineImportResult = {
    run_id: `cloud_${summary.id}`,
    input_dir: summary.sourceLabel || 'Cloud backup',
    output_dir: `FaceNest_${summary.id}`,
    similarity_threshold: summary.matchThreshold,
    match_threshold: summary.matchThreshold,
    total_images_scanned: summary.totalItems,
    model_name: 'Cloud backup metadata (original photos stay on device)',
    provider: `${summary.provider || 'On-device'} · Cloud backup`,
    cache_hits: 0,
    images_per_sec: 0,
    elapsed_seconds: 0,
    clusters,
    review_faces: [],
    review_paths: [],
    no_face_paths: [],
    unreadable_files: [],
    copy_actions: [],
    all_faces: [],
  };

  return {
    id: `cloud_${summary.id}`,
    name: summary.name,
    runType: summary.runType,
    sourceLabel: `${summary.sourceLabel} (Cloud backup)`,
    createdAt: summary.createdAtMs,
    matchThreshold: summary.matchThreshold,
    provider: `${summary.provider} · Cloud backup`,
    elapsedSeconds: 0,
    imagesPerSec: 0,
    cacheHits: 0,
    videoFps: summary.videoFps,
    result,
    undoStack: [],
    items: [],
    thumbnails: [],
  };
}

export async function deleteCloudBackup(userId: string, backupId: string): Promise<void> {
  const clustersPath = `users/${userId}/backups/${backupId}/clusters`;
  const backupPath = `users/${userId}/backups/${backupId}`;
  try {
    const q = query(collection(db, clustersPath), where('ownerId', '==', userId), limit(100));
    const snap = await getDocs(q);
    if (!snap.empty) {
      const batch = writeBatch(db);
      for (const d of snap.docs) batch.delete(d.ref);
      await batch.commit();
    }
    await deleteDoc(doc(db, backupPath));
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, backupPath);
  }
}

export async function deleteAllCloudBackups(userId: string): Promise<number> {
  const backups = await listCloudBackups(userId);
  for (const b of backups) {
    await deleteCloudBackup(userId, b.id);
  }
  const kpPath = `users/${userId}/knownPeople`;
  try {
    const q = query(collection(db, kpPath), where('ownerId', '==', userId), limit(100));
    const snap = await getDocs(q);
    if (!snap.empty) {
      const batch = writeBatch(db);
      for (const d of snap.docs) batch.delete(d.ref);
      await batch.commit();
    }
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, kpPath);
  }
  return backups.length;
}

export async function syncKnownPeopleWithCloud(userId: string): Promise<{
  uploaded: number;
  downloaded: number;
  merged: KnownPersonRecord[];
}> {
  const kpPath = `users/${userId}/knownPeople`;
  const local = loadKnownPeople();
  let remote: KnownPersonRecord[] = [];

  try {
    const q = query(collection(db, kpPath), where('ownerId', '==', userId), limit(100));
    const snap = await getDocs(q);
    remote = snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        name: String(data.name ?? ''),
        embedding: Array.isArray(data.embedding) ? data.embedding.map(Number) : [],
        sampleCount: Number(data.sampleCount ?? 1),
        updatedAt: data.updatedAt?.toMillis?.() ?? Date.now(),
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, kpPath);
  }

  let downloaded = 0;
  for (const r of remote) {
    if (r.name && r.embedding.length > 0) {
      rememberKnownPerson(r.name, r.embedding, r.sampleCount);
      downloaded += 1;
    }
  }

  const remoteIds = new Set(remote.map((r) => r.id));
  const localToUpload = local.slice(0, 50);
  let uploaded = 0;
  try {
    const batch = writeBatch(db);
    for (const kp of localToUpload) {
      if (!kp.name || kp.embedding.length === 0) continue;
      const pid = safeDocId(kp.name.toLowerCase(), 'kp');
      const ref = doc(db, kpPath, pid);
      const embedding = kp.embedding.slice(0, 512).map((n) => (Number.isFinite(n) ? Number(n.toFixed(5)) : 0));
      if (remoteIds.has(pid)) {
        batch.update(ref, {
          name: clampStr(kp.name.trim(), 80),
          sampleCount: clampNum(kp.sampleCount, 1, 1000),
          embedding,
          updatedAt: serverTimestamp(),
        });
      } else {
        batch.set(ref, {
          ownerId: userId,
          name: clampStr(kp.name.trim(), 80),
          sampleCount: clampNum(kp.sampleCount, 1, 1000),
          embedding,
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        });
      }
      uploaded += 1;
    }
    if (uploaded > 0) await batch.commit();
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, kpPath);
  }

  return { uploaded, downloaded, merged: loadKnownPeople() };
}
