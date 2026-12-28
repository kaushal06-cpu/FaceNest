import {
  clearClusteringConstraints,
  loadClusteringConstraints,
  saveClusteringConstraints,
} from './clusteringConstraints';
import type { ClusteringConstraints } from '../engine/facenestEngine';
import {
  loadKnownPeople,
  saveKnownPeopleList,
  type KnownPersonRecord,
} from './knownPeople';
import {
  restoreLearningState,
  snapshotLearningState,
} from './learnerWorkerClient';
import type { LocalLearningState } from './localLearner';
import {
  listMediaHistoryEntries,
  saveMediaHistoryEntry,
  type MediaHistoryRecord,
} from './facenestDb';

export const FACENEST_BACKUP_FORMAT = 'facenest-local-backup';
export const FACENEST_BACKUP_VERSION = 1;

export interface FaceNestLocalBackupPayload {
  format: typeof FACENEST_BACKUP_FORMAT;
  version: typeof FACENEST_BACKUP_VERSION;
  exportedAt: number;
  knownPeople: KnownPersonRecord[];
  constraints: ClusteringConstraints;
  learningState: LocalLearningState;
  mediaHistory: MediaHistoryRecord[];
}

export interface BackupRestoreSummary {
  knownPeopleCount: number;
  mustLinkCount: number;
  cannotLinkCount: number;
  feedbackCount: number;
  historyCount: number;
}

/**
 * Validates and normalizes an imported local backup JSON payload.
 * Throws a clear user-facing error if the file is not a valid FaceNest backup.
 */
export function parseLocalBackupJson(rawText: string): FaceNestLocalBackupPayload {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new Error('This file is not valid JSON.');
  }
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Invalid backup file structure.');
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.format !== FACENEST_BACKUP_FORMAT || obj.version !== FACENEST_BACKUP_VERSION) {
    throw new Error('This file is not a recognized FaceNest v1 backup.');
  }
  const knownPeople = Array.isArray(obj.knownPeople)
    ? (obj.knownPeople as KnownPersonRecord[]).filter(
        (p) =>
          Boolean(p) &&
          typeof p.id === 'string' &&
          typeof p.name === 'string' &&
          Array.isArray(p.embedding) &&
          p.embedding.length > 0
      )
    : [];
  const rawConstraints = (obj.constraints && typeof obj.constraints === 'object'
    ? obj.constraints
    : {}) as Partial<ClusteringConstraints>;
  const constraints: ClusteringConstraints = {
    mustLink: Array.isArray(rawConstraints.mustLink) ? rawConstraints.mustLink : [],
    cannotLink: Array.isArray(rawConstraints.cannotLink) ? rawConstraints.cannotLink : [],
  };
  const rawLearning = (obj.learningState && typeof obj.learningState === 'object'
    ? obj.learningState
    : {}) as Partial<LocalLearningState>;
  const learningState: LocalLearningState = {
    ...snapshotLearningState(),
    ...rawLearning,
    feedback: Array.isArray(rawLearning.feedback) ? rawLearning.feedback : [],
  };
  const mediaHistory = Array.isArray(obj.mediaHistory)
    ? (obj.mediaHistory as MediaHistoryRecord[]).filter(
        (h) => Boolean(h) && typeof h.id === 'string' && typeof h.kind === 'string'
      )
    : [];

  return {
    format: FACENEST_BACKUP_FORMAT,
    version: FACENEST_BACKUP_VERSION,
    exportedAt: typeof obj.exportedAt === 'number' ? obj.exportedAt : Date.now(),
    knownPeople,
    constraints,
    learningState,
    mediaHistory,
  };
}

/**
 * Serializes People library, clustering corrections, learning state, and saved
 * history metadata into a single portable local JSON string (no photo blobs uploaded).
 */
export async function buildLocalBackupJson(): Promise<{
  json: string;
  summary: BackupRestoreSummary;
}> {
  const knownPeople = loadKnownPeople();
  const constraints = loadClusteringConstraints();
  const learningState = snapshotLearningState();
  const mediaHistory = await listMediaHistoryEntries().catch(() => [] as MediaHistoryRecord[]);
  const payload: FaceNestLocalBackupPayload = {
    format: FACENEST_BACKUP_FORMAT,
    version: FACENEST_BACKUP_VERSION,
    exportedAt: Date.now(),
    knownPeople,
    constraints,
    learningState,
    mediaHistory,
  };
  return {
    json: JSON.stringify(payload, null, 2),
    summary: {
      knownPeopleCount: knownPeople.length,
      mustLinkCount: constraints.mustLink.length,
      cannotLinkCount: constraints.cannotLink.length,
      feedbackCount: learningState.feedback.length,
      historyCount: mediaHistory.length,
    },
  };
}

/**
 * Restores a validated local backup JSON payload into localStorage + IndexedDB.
 */
export async function restoreLocalBackupPayload(
  payload: FaceNestLocalBackupPayload
): Promise<BackupRestoreSummary> {
  saveKnownPeopleList(payload.knownPeople);
  clearClusteringConstraints();
  saveClusteringConstraints(payload.constraints);
  restoreLearningState(payload.learningState);
  let savedHistory = 0;
  for (const entry of payload.mediaHistory) {
    try {
      await saveMediaHistoryEntry(entry);
      savedHistory += 1;
    } catch {
      // skip individual corrupt/oversized entry without aborting restore
    }
  }
  return {
    knownPeopleCount: payload.knownPeople.length,
    mustLinkCount: payload.constraints.mustLink.length,
    cannotLinkCount: payload.constraints.cannotLink.length,
    feedbackCount: payload.learningState.feedback.length,
    historyCount: savedHistory,
  };
}
