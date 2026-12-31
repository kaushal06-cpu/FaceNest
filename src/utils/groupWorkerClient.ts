import type { EngineImportResult } from '../types/facenest';
import { buildResultFromObservations } from './buildResult';
import { loadClusteringConstraints } from './clusteringConstraints';
import { loadKnownPeople } from './knownPeople';

type BuildArgs = Parameters<typeof buildResultFromObservations>;

let worker: Worker | null = null;
let workerBroken = false;
let seq = 0;
const pending = new Map<number, { resolve: (r: EngineImportResult) => void; reject: (e: Error) => void }>();

function getWorker(): Worker | null {
  if (worker || workerBroken || typeof Worker === 'undefined') return worker;
  try {
    worker = new Worker(new URL('../workers/groupWorker.ts', import.meta.url), { type: 'module' });
  } catch {
    workerBroken = true;
    return null;
  }
  worker.onmessage = (event: MessageEvent) => {
    const { id, result, error } = event.data as { id: number; result?: EngineImportResult; error?: string };
    const job = pending.get(id);
    if (!job) return;
    pending.delete(id);
    if (result) job.resolve(result);
    else job.reject(new Error(error ?? 'Grouping failed'));
  };
  worker.onerror = () => {
    workerBroken = true;
    worker?.terminate();
    worker = null;
    for (const job of pending.values()) job.reject(new Error('Grouping worker stopped'));
    pending.clear();
  };
  return worker;
}

/** Same arguments and result as buildResultFromObservations, computed off the UI thread. */
export async function buildResultOffThread(...args: BuildArgs): Promise<EngineImportResult> {
  // localStorage does not exist inside workers, so read saved choices here and pass them in.
  const full = [...args] as unknown[];
  while (full.length < 13) full.push(undefined);
  full[10] = args[10] ?? loadClusteringConstraints();
  full[11] = args[11] ?? true;
  full[12] = { ...(args[12] ?? {}), known: args[12]?.known ?? loadKnownPeople() };
  const target = getWorker();
  if (!target) return buildResultFromObservations(...(full as BuildArgs));
  try {
    return await new Promise<EngineImportResult>((resolve, reject) => {
      const id = ++seq;
      pending.set(id, { resolve, reject });
      target.postMessage({ id, args: full });
    });
  } catch {
    // A worker that cannot run must never lose the person's scan.
    return buildResultFromObservations(...(full as BuildArgs));
  }
}
