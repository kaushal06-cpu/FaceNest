import { useState } from 'react';
import { Check, Download, Undo2, X } from 'lucide-react';
import type { EngineImportResult, EnginePersonCluster, HistoryEntry } from '../types/facenest';

interface FoldersViewProps {
  result: EngineImportResult | null;
  history: HistoryEntry[];
  onThresholdChange: (threshold: number) => void;
  onRename: (clusterId: string, newName: string) => void;
  onMerge: (targetId: string, sourceId: string) => void;
  onSplit: (clusterId: string, faceId: string) => void;
  onUndo: () => void;
  onGoToScan: () => void;
}

export function FoldersView({
  result,
  history,
  onThresholdChange,
  onRename,
  onMerge,
  onSplit,
  onUndo,
  onGoToScan,
}: FoldersViewProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [mergeMap, setMergeMap] = useState<Record<string, string>>({});

  if (!result) {
    return (
      <section className="py-16 max-w-lg space-y-4">
        <h1 className="text-2xl font-semibold text-[#F2EFE9]">No sorted folders yet</h1>
        <p className="text-sm leading-relaxed text-[#9A968F]">
          Run the offline PC engine on your folder and open the exported <span className="text-[#F2EFE9]">facenest_results.json</span> file to review clusters, adjust the match threshold, rename, merge, split, and undo here.
        </p>
        <div className="pt-2">
          <button
            type="button"
            onClick={onGoToScan}
            className="px-4 py-2 rounded-lg text-sm font-medium bg-[#D99B26] text-[#0A0A0B] hover:bg-[#E5A935] fn-transition cursor-pointer"
          >
            Go to Scan
          </button>
        </div>
      </section>
    );
  }

  const canRecluster = Array.isArray(result.all_faces) && result.all_faces.length > 0;

  const exportManifest = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'facenest_results_updated.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const startEdit = (cluster: EnginePersonCluster) => {
    setEditingId(cluster.cluster_id);
    setDraftName(cluster.is_named ? cluster.name : '');
  };

  const commitEdit = (id: string) => {
    if (draftName.trim()) onRename(id, draftName.trim());
    setEditingId(null);
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4 border-b border-[#26262A] pb-5">
        <div className="space-y-1">
          <h1 className="text-2xl font-semibold text-[#F2EFE9]">Folders</h1>
          <p className="text-xs text-[#9A968F] tabular-nums">
            {result.clusters.length} people
            <span aria-hidden="true"> · </span>
            {result.review_faces.length} Review
            <span aria-hidden="true"> · </span>
            {result.no_face_paths.length} No Face
            <span aria-hidden="true"> · </span>
            {result.copy_actions.length} copy actions
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={onUndo}
            disabled={history.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium text-[#F2EFE9] bg-[#141416] hover:bg-[#1A1A1E] border border-[#26262A] fn-transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Undo2 className="w-3.5 h-3.5" />
            {history.length > 0 ? `Undo (${history[history.length - 1].label})` : 'Undo'}
          </button>
          <button
            type="button"
            onClick={exportManifest}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-medium bg-[#D99B26] text-[#0A0A0B] hover:bg-[#E5A935] fn-transition cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Save JSON
          </button>
        </div>
      </div>

      {/* Adjustable cosine similarity threshold */}
      <section className="fn-surface rounded-lg p-4 flex flex-col sm:flex-row sm:items-center gap-4">
        <div className="min-w-0 flex-1 space-y-1">
          <label htmlFor="threshold-slider" className="text-xs font-medium text-[#F2EFE9] block tabular-nums">
            Cosine match threshold: {result.similarity_threshold.toFixed(2)}
          </label>
          <p className="text-[11px] text-[#9A968F]">
            {canRecluster
              ? 'Higher values split look-alikes apart. Lower values group side-profile shots together.'
              : 'Re-run facenest_engine.py with --threshold or include all_faces in JSON to re-cluster live.'}
          </p>
        </div>
        <input
          id="threshold-slider"
          type="range"
          min={0.30}
          max={0.75}
          step={0.01}
          value={result.similarity_threshold}
          disabled={!canRecluster}
          onChange={(e) => onThresholdChange(Number(e.target.value))}
          className="w-full sm:w-56 accent-[#D99B26] cursor-pointer disabled:opacity-40"
        />
      </section>

      {/* Person folders list (singletons included) */}
      <div className="space-y-3">
        {result.clusters.map((cluster) => {
          const others = result.clusters.filter((c) => c.cluster_id !== cluster.cluster_id);
          const selectedTarget = mergeMap[cluster.cluster_id] ?? others[0]?.cluster_id ?? '';
          const isExpanded = expandedId === cluster.cluster_id;

          return (
            <article key={cluster.cluster_id} className="fn-surface rounded-lg p-5 space-y-4">
              <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                <div className="space-y-1 min-w-0">
                  {editingId === cluster.cluster_id ? (
                    <div className="flex items-center gap-2">
                      <input
                        type="text"
                        value={draftName}
                        onChange={(e) => setDraftName(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') commitEdit(cluster.cluster_id);
                          if (e.key === 'Escape') setEditingId(null);
                        }}
                        placeholder="Person name"
                        aria-label={`Rename ${cluster.name}`}
                        autoFocus
                        className="px-3 py-1.5 rounded-md text-sm bg-[#0A0A0B] border border-[#D99B26] text-[#F2EFE9] focus:outline-none w-48"
                      />
                      <button
                        type="button"
                        onClick={() => commitEdit(cluster.cluster_id)}
                        aria-label="Save name"
                        className="p-1.5 rounded-md bg-[#D99B26] text-[#0A0A0B] cursor-pointer"
                      >
                        <Check className="w-4 h-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingId(null)}
                        aria-label="Cancel"
                        className="p-1.5 rounded-md border border-[#26262A] text-[#9A968F] cursor-pointer"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                  ) : (
                    <h2 className="text-base font-medium text-[#F2EFE9] truncate">{cluster.name}</h2>
                  )}
                  <p className="text-xs text-[#9A968F] tabular-nums">
                    {cluster.face_ids.length} {cluster.face_ids.length === 1 ? 'face (kept as folder)' : 'faces'}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => startEdit(cluster)}
                    className="px-3 py-1.5 rounded-md text-xs text-[#F2EFE9] border border-[#26262A] hover:bg-[#1A1A1E] cursor-pointer"
                  >
                    Rename
                  </button>
                  {others.length > 0 && (
                    <>
                      <select
                        value={selectedTarget}
                        onChange={(e) =>
                          setMergeMap((prev) => ({ ...prev, [cluster.cluster_id]: e.target.value }))
                        }
                        aria-label={`Merge ${cluster.name} into`}
                        className="px-2.5 py-1.5 rounded-md text-xs bg-[#0A0A0B] border border-[#26262A] text-[#F2EFE9] cursor-pointer"
                      >
                        {others.map((o) => (
                          <option key={o.cluster_id} value={o.cluster_id}>
                            {o.name}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        onClick={() => selectedTarget && onMerge(selectedTarget, cluster.cluster_id)}
                        className="px-3 py-1.5 rounded-md text-xs text-[#D99B26] border border-[#26262A] hover:bg-[#1A1A1E] cursor-pointer"
                      >
                        Merge
                      </button>
                    </>
                  )}
                  {cluster.face_ids.length > 1 && (
                    <button
                      type="button"
                      onClick={() => setExpandedId(isExpanded ? null : cluster.cluster_id)}
                      className="px-3 py-1.5 rounded-md text-xs text-[#9A968F] border border-[#26262A] hover:text-[#F2EFE9] cursor-pointer"
                    >
                      {isExpanded ? 'Hide items' : 'Split items'}
                    </button>
                  )}
                </div>
              </div>

              {isExpanded && (
                <div className="pt-3 border-t border-[#26262A] space-y-2">
                  {cluster.face_ids.map((fid) => (
                    <div key={fid} className="flex items-center justify-between text-xs py-1">
                      <span className="text-[#9A968F] truncate">{fid}</span>
                      <button
                        type="button"
                        onClick={() => onSplit(cluster.cluster_id, fid)}
                        className="text-[#D99B26] hover:text-[#E5A935] cursor-pointer shrink-0 ml-4"
                      >
                        Move to new folder
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </article>
          );
        })}
      </div>
    </div>
  );
}
