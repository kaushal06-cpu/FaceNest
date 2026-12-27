/**
 * Opt-in Cloud Backup service stub.
 * Firebase (`firebase-applet-config.json` and the `firebase` npm package) is not
 * present in this imported repository, so all cloud backup operations fail cleanly
 * with an explanatory message while keeping on-device IndexedDB storage working.
 */
import type { CloudUser } from '../firebase';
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

export function subscribeCloudAuthState(callback: (user: CloudUser | null) => void): () => void {
  callback(null);
  return () => {};
}

export async function signInForCloudBackup(): Promise<CloudUser> {
  throw new Error(NOT_CONFIGURED_MESSAGE);
}

export async function signOutFromCloudBackup(): Promise<void> {
  // No-op when Firebase is not configured.
}

export async function listCloudBackups(_userId: string): Promise<CloudBackupSummary[]> {
  return [];
}

export async function backupRunToCloud(
  _userId: string,
  _run: StoredBrowserRun
): Promise<CloudBackupSummary> {
  throw new Error(NOT_CONFIGURED_MESSAGE);
}

export async function restoreCloudBackupAsRun(
  _userId: string,
  _summary: CloudBackupSummary
): Promise<StoredBrowserRun> {
  throw new Error(NOT_CONFIGURED_MESSAGE);
}

export async function deleteCloudBackup(_userId: string, _backupId: string): Promise<void> {
  throw new Error(NOT_CONFIGURED_MESSAGE);
}

export async function deleteAllCloudBackups(_userId: string): Promise<number> {
  return 0;
}

export async function syncKnownPeopleWithCloud(_userId: string): Promise<{
  uploaded: number;
  downloaded: number;
  merged: KnownPersonRecord[];
}> {
  throw new Error(NOT_CONFIGURED_MESSAGE);
}
