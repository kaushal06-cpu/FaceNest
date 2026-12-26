import { useMemo, useState } from 'react';
import {
  Check,
  Download,
  Folder,
  Merge,
  Pencil,
  Search,
  Split,
  Undo2,
  UserPlus,
  X,
} from 'lucide-react';
import { FaceThumbnail } from './FaceThumbnail';
import type {
  FaceDetection,
  HistorySnapshot,
  PersonCluster,
  PhotoItem,
  ScanResult,
} from '../types/facenest';

interface PeopleViewProps {
  photos: PhotoItem[];
  scanResult: ScanResult | null;
  history: HistorySnapshot[];
  onRunScan: () => void;
  onRenameCluster: (clusterId: string, newName: string) => void;
  onMergeClusters: (targetId: string, sourceId: string) => void;
  onSplitFace: (clusterId: string, faceId: string, dest: 'new-person' | 'review') => void;
  onAssignReview: (faceId: string, clusterId: string) => void;
  onAssignReviewNewPerson: (faceId: string, name?: string) => void;
  onUndo: () => void;
}

type FilterMode = 'people' | 'review' | 'no-face' | 'manifest';

export function PeopleView({
  photos,
  scanResult,
  history,
  onRunScan,
  onRenameCluster,
  onMergeClusters,
  onSplitFace,
  onAssignReview,
  onAssignReviewNewPerson,
  onUndo,
}: PeopleViewProps) {
  const [filter, setFilter] = useState<FilterMode>('people');
  const [query, setQuery] = useState('');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');
  const [mergeTargetMap, setMergeTargetMap] = useState<Record<string, string>>({});
  const [reviewAssignMap, setReviewAssignMap] = useState<Record<string, string>>({});

  const photoMap = useMemo(() => new Map(photos.map((p) => [p.id, p])), [photos]);
  const faceMap = useMemo(() => {
    const map = new Map<string, FaceDetection>();
    for (const p of photos) {
      for (const f of p.faces) map.set(f.id, f);
    }
    return map;
  }, [photos]);

  const handleDownloadManifest = () => {
    if (!scanResult) return;
    const payload = {
      app: 'FaceNest',
      mode: 'COPY_ONLY',
      generatedAt: new Date().toISOString(),
      originalsModified: false,
      operations: scanResult.manifest,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'facenest-copy-manifest.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  if (!scanResult) {
    return (
      <div className="glass-panel rounded-2xl p-12 text-center space-y-3 animate-fn-enter">
        <Folder className="w-9 h-9 text-cyan-300 mx-auto" />
        <h1 className="font-display text-xl font-bold text-white">No sorted folders yet</h1>
        <p className="text-sm text-slate-400 max-w-md mx-auto">
          Run your first offline scan to cluster faces into person folders, isolate blurry matches in Review, and list zero-face photos safely.
        </p>
        <div className="pt-2">
          <button
            type="button"
            onClick={onRunScan}
            className="px-5 py-2.5 rounded-xl text-sm font-semibold text-white fn-gradient-bg cursor-pointer"
          >
            Run Scan Now
          </button>
        </div>
      </div>
    );
  }

  const normalizedQuery = query.trim().toLowerCase();
  const filteredClusters = scanResult.clusters.filter((c) =>
    normalizedQuery ? c.name.toLowerCase().includes(normalizedQuery) : true
  );
  const filteredManifest = scanResult.manifest.filter((op) =>
    normalizedQuery
      ? op.destinationFolder.toLowerCase().includes(normalizedQuery) ||
        op.filename.toLowerCase().includes(normalizedQuery)
      : true
  );

  const startRename = (cluster: PersonCluster) => {
    setEditingId(cluster.id);
    setDraftName(cluster.isNamed ? cluster.name : '');
  };

  const commitRename = (clusterId: string) => {
    if (draftName.trim()) onRenameCluster(clusterId, draftName.trim());
    setEditingId(null);
  };

  const lastHistory = history[history.length - 1];

  return (
    <div className="space-y-6 animate-fn-enter">
      {/* Header row with Undo and Manifest download */}
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-white">
            Sorted Folders
          </h1>
          <p className="text-sm text-slate-300 mt-1 tabular-nums">
            {scanResult.clusters.length} people
            <span aria-hidden="true"> · </span>
            {scanResult.reviewItems.length} in Review
            <span aria-hidden="true"> · </span>
            {scanResult.noFacePhotoIds.length} in No Face
            <span aria-hidden="true"> · </span>
            {scanResult.manifest.length} safe copies
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onUndo}
            disabled={history.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium text-slate-200 bg-slate-900/75 hover:bg-slate-800 border border-white/10 transition-colors cursor-pointer whitespace-nowrap disabled:opacity-40 disabled:cursor-not-allowed"
            title={lastHistory ? `Undo: ${lastHistory.label}` : 'Nothing to undo'}
          >
            <Undo2 className="w-3.5 h-3.5" />
            {lastHistory ? `Undo: ${lastHistory.label}` : 'Undo'}
          </button>
          <button
            type="button"
            onClick={handleDownloadManifest}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold text-white fn-gradient-bg hover:opacity-95 transition-opacity cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export Copy Manifest
          </button>
        </div>
      </div>

      {/* Filter tabs + search */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div
          className="inline-flex items-center gap-1 p-1 rounded-xl bg-slate-900/75 border border-white/10 self-start overflow-x-auto max-w-full"
          role="tablist"
          aria-label="Folder categories"
        >
          {(
            [
              { id: 'people', label: `People (${scanResult.clusters.length})` },
              { id: 'review', label: `Review (${scanResult.reviewItems.length})` },
              { id: 'no-face', label: `No Face (${scanResult.noFacePhotoIds.length})` },
              { id: 'manifest', label: `Copy Manifest (${scanResult.manifest.length})` },
            ] as Array<{ id: FilterMode; label: string }>
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={filter === tab.id}
              onClick={() => setFilter(tab.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 tabular-nums ${
                filter === tab.id
                  ? 'bg-slate-700/90 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {(filter === 'people' || filter === 'manifest') && (
          <div className="relative w-full sm:w-64">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={filter === 'people' ? 'Search people...' : 'Filter folders or files...'}
              aria-label={filter === 'people' ? 'Search people' : 'Filter copy manifest'}
              className="w-full pl-9 pr-3 py-2 rounded-xl text-xs bg-slate-900/75 border border-white/10 text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400/50"
            />
          </div>
        )}
      </div>

      {/* PEOPLE TAB */}
      {filter === 'people' && (
        <div className="space-y-4">
          {filteredClusters.length === 0 ? (
            <div className="glass-panel rounded-2xl p-10 text-center text-sm text-slate-400">
              No matching person folders.
            </div>
          ) : (
            filteredClusters.map((cluster) => {
              const coverFace = faceMap.get(cluster.coverFaceId) ?? faceMap.get(cluster.faceIds[0]);
              const coverPhoto = coverFace ? photoMap.get(coverFace.photoId) : undefined;
              const isExpanded = expandedId === cluster.id;
              const otherClusters = scanResult.clusters.filter((c) => c.id !== cluster.id);
              const selectedMergeTarget = mergeTargetMap[cluster.id] ?? otherClusters[0]?.id ?? '';

              // Unique photos represented in this cluster
              const photoEntries = cluster.faceIds
                .map((fid) => ({ fid, face: faceMap.get(fid) }))
                .filter((x): x is { fid: string; face: FaceDetection } => Boolean(x.face))
                .map((x) => ({ ...x, photo: photoMap.get(x.face.photoId) }))
                .filter((x): x is { fid: string; face: FaceDetection; photo: PhotoItem } =>
                  Boolean(x.photo)
                );

              return (
                <article key={cluster.id} className="glass-panel rounded-2xl overflow-hidden">
                  <div className="p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                    <div className="flex items-center gap-4 min-w-0">
                      <FaceThumbnail
                        src={coverPhoto?.src ?? ''}
                        alt={cluster.name}
                        box={coverFace?.box}
                        focusX={coverFace?.box.focusX}
                        focusY={coverFace?.box.focusY}
                        sizeClass="w-16 h-16"
                      />
                      <div className="min-w-0 space-y-1">
                        {editingId === cluster.id ? (
                          <div className="flex items-center gap-1.5">
                            <input
                              type="text"
                              value={draftName}
                              onChange={(e) => setDraftName(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') commitRename(cluster.id);
                                if (e.key === 'Escape') setEditingId(null);
                              }}
                              aria-label={`New name for ${cluster.name}`}
                              placeholder="Enter person's name"
                              autoFocus
                              className="px-2.5 py-1 rounded-lg text-sm bg-slate-900 border border-cyan-400/60 text-white focus:outline-none w-48"
                            />
                            <button
                              type="button"
                              onClick={() => commitRename(cluster.id)}
                              aria-label="Confirm rename"
                              className="p-1.5 rounded-lg bg-cyan-500/20 text-cyan-200 hover:bg-cyan-500/30 cursor-pointer"
                            >
                              <Check className="w-4 h-4" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingId(null)}
                              aria-label="Cancel rename"
                              className="p-1.5 rounded-lg bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
                            >
                              <X className="w-4 h-4" />
                            </button>
                          </div>
                        ) : (
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                            <h2 className="font-display text-lg font-semibold text-white truncate">
                              {cluster.name}
                            </h2>
                            {cluster.matchedMemoryId && (
                              <span className="text-xs text-cyan-300 tabular-nums">
                                Remembered match ({Math.round((cluster.memorySimilarity ?? 0) * 100)}%)
                              </span>
                            )}
                          </div>
                        )}
                        <p className="text-xs text-slate-400 tabular-nums">
                          FaceNest_Sorted/{cluster.name}
                          <span aria-hidden="true"> · </span>
                          {photoEntries.length} {photoEntries.length === 1 ? 'photo' : 'photos'}
                          {cluster.isNamed && (
                            <>
                              <span aria-hidden="true"> · </span>
                              Saved to memory
                            </>
                          )}
                        </p>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => startRename(cluster)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-slate-800/80 hover:bg-slate-700/80 border border-white/10 transition-colors cursor-pointer whitespace-nowrap"
                      >
                        <Pencil className="w-3.5 h-3.5" />
                        Rename
                      </button>

                      {otherClusters.length > 0 && (
                        <div className="inline-flex items-center gap-1.5">
                          <select
                            value={selectedMergeTarget}
                            onChange={(e) =>
                              setMergeTargetMap((prev) => ({
                                ...prev,
                                [cluster.id]: e.target.value,
                              }))
                            }
                            aria-label={`Select person to merge ${cluster.name} into`}
                            className="px-2.5 py-1.5 rounded-lg text-xs bg-slate-900/90 border border-white/10 text-slate-200 focus:outline-none focus:border-cyan-400/50 cursor-pointer"
                          >
                            {otherClusters.map((c) => (
                              <option key={c.id} value={c.id}>
                                {c.name}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            onClick={() =>
                              selectedMergeTarget &&
                              onMergeClusters(selectedMergeTarget, cluster.id)
                            }
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-violet-200 bg-violet-500/15 hover:bg-violet-500/25 border border-violet-400/30 transition-colors cursor-pointer whitespace-nowrap"
                          >
                            <Merge className="w-3.5 h-3.5" />
                            Merge
                          </button>
                        </div>
                      )}

                      <button
                        type="button"
                        onClick={() => setExpandedId(isExpanded ? null : cluster.id)}
                        aria-expanded={isExpanded}
                        className="px-3 py-1.5 rounded-lg text-xs font-medium text-cyan-300 hover:text-cyan-200 bg-slate-900/60 border border-white/10 transition-colors cursor-pointer whitespace-nowrap"
                      >
                        {isExpanded ? 'Hide Photos' : `Inspect Photos (${photoEntries.length})`}
                      </button>
                    </div>
                  </div>

                  {isExpanded && (
                    <div className="px-4 sm:px-5 pb-5 pt-3 border-t border-white/10">
                      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
                        {photoEntries.map(({ fid, face, photo }) => (
                          <div
                            key={fid}
                            className="rounded-xl overflow-hidden bg-slate-900/65 border border-white/10 flex flex-col"
                          >
                            <div className="relative aspect-[4/3] bg-slate-950 overflow-hidden">
                              <img
                                src={photo.src}
                                alt={`${cluster.name} in ${photo.filename}`}
                                referrerPolicy="no-referrer"
                                className="w-full h-full object-cover"
                              />
                              <div className="absolute inset-x-0 bottom-0 h-12 bg-gradient-to-t from-black/80 to-transparent pointer-events-none" />
                              <span className="absolute bottom-2 left-2.5 text-[11px] text-slate-200 font-medium tabular-nums">
                                {photo.category === 'group' ? 'Group copy' : `Blur ${Math.round(face.blurScore)}`}
                              </span>
                            </div>
                            <div className="p-3 space-y-2">
                              <p className="text-xs font-medium text-white truncate">{photo.filename}</p>
                              <div className="flex flex-wrap items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => onSplitFace(cluster.id, fid, 'new-person')}
                                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 cursor-pointer"
                                >
                                  <Split className="w-3 h-3" />
                                  Split to New
                                </button>
                                <button
                                  type="button"
                                  onClick={() => onSplitFace(cluster.id, fid, 'review')}
                                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium text-amber-300 bg-amber-500/10 hover:bg-amber-500/20 cursor-pointer"
                                >
                                  Send to Review
                                </button>
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </article>
              );
            })
          )}
        </div>
      )}

      {/* REVIEW TAB */}
      {filter === 'review' && (
        <div className="space-y-4">
          {scanResult.reviewItems.length === 0 ? (
            <div className="glass-panel rounded-2xl p-10 text-center text-sm text-slate-400">
              Review queue is clear. Every detected face passed quality checks or was assigned.
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {scanResult.reviewItems.map((item) => {
                const face = faceMap.get(item.faceId);
                const photo = photoMap.get(item.photoId);
                if (!face || !photo) return null;
                const suggested = item.suggestedClusterId
                  ? scanResult.clusters.find((c) => c.id === item.suggestedClusterId)
                  : undefined;
                const selectedCluster =
                  reviewAssignMap[item.faceId] ??
                  suggested?.id ??
                  scanResult.clusters[0]?.id ??
                  '';

                return (
                  <article key={item.faceId} className="glass-panel rounded-2xl p-4 flex flex-col sm:flex-row gap-4">
                    <div className="relative w-full sm:w-36 aspect-square rounded-xl overflow-hidden bg-slate-900 shrink-0 border border-amber-400/30">
                      <img
                        src={photo.src}
                        alt={`Review ${photo.filename}`}
                        referrerPolicy="no-referrer"
                        className="w-full h-full object-cover"
                        style={{
                          objectPosition: `${face.box.focusX}% ${face.box.focusY}%`,
                        }}
                      />
                    </div>
                    <div className="min-w-0 flex-1 flex flex-col justify-between gap-3">
                      <div className="space-y-1.5">
                        <h2 className="font-display text-base font-semibold text-white truncate">
                          {photo.filename}
                        </h2>
                        <p className="text-xs text-amber-300 leading-relaxed">
                          {item.reasons.join(' · ')}
                        </p>
                        <p className="text-xs text-slate-400 tabular-nums">
                          Confidence {Math.round(face.detConfidence * 100)}%
                          <span aria-hidden="true"> · </span>
                          Sharpness {Math.round(face.blurScore)}
                          <span aria-hidden="true"> · </span>
                          Size {Math.round(face.faceSizePx)}px
                          <span aria-hidden="true"> · </span>
                          Yaw {face.yawDeg}°
                        </p>
                        {suggested && (
                          <p className="text-xs text-cyan-300 tabular-nums">
                            Closest match: {suggested.name}
                            {item.suggestedSimilarity
                              ? ` (${Math.round(item.suggestedSimilarity * 100)}% similarity)`
                              : ''}
                          </p>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-white/10">
                        {scanResult.clusters.length > 0 && (
                          <>
                            <select
                              value={selectedCluster}
                              onChange={(e) =>
                                setReviewAssignMap((prev) => ({
                                  ...prev,
                                  [item.faceId]: e.target.value,
                                }))
                              }
                              aria-label={`Assign ${photo.filename} to person`}
                              className="px-2.5 py-1.5 rounded-lg text-xs bg-slate-900 border border-white/10 text-slate-200 focus:outline-none"
                            >
                              {scanResult.clusters.map((c) => (
                                <option key={c.id} value={c.id}>
                                  {c.name}
                                </option>
                              ))}
                            </select>
                            <button
                              type="button"
                              onClick={() =>
                                selectedCluster && onAssignReview(item.faceId, selectedCluster)
                              }
                              className="px-3 py-1.5 rounded-lg text-xs font-medium text-white bg-cyan-600 hover:bg-cyan-500 transition-colors cursor-pointer"
                            >
                              Assign
                            </button>
                          </>
                        )}
                        <button
                          type="button"
                          onClick={() => onAssignReviewNewPerson(item.faceId)}
                          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 cursor-pointer"
                        >
                          <UserPlus className="w-3.5 h-3.5" />
                          New Person
                        </button>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* NO FACE TAB */}
      {filter === 'no-face' && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {scanResult.noFacePhotoIds.length === 0 ? (
            <div className="glass-panel rounded-2xl p-10 text-center text-sm text-slate-400 col-span-full">
              Every scanned photo contained at least one face.
            </div>
          ) : (
            scanResult.noFacePhotoIds.map((pid) => {
              const photo = photoMap.get(pid);
              if (!photo) return null;
              return (
                <article key={pid} className="glass-panel rounded-2xl overflow-hidden">
                  <div className="aspect-[4/3] bg-slate-900 overflow-hidden">
                    <img
                      src={photo.src}
                      alt={photo.filename}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-cover"
                    />
                  </div>
                  <div className="p-3.5 space-y-1">
                    <p className="text-sm font-medium text-white truncate">{photo.filename}</p>
                    <p className="text-xs text-slate-400">
                      Copied to FaceNest_Sorted/No Face · Original untouched
                    </p>
                  </div>
                </article>
              );
            })
          )}
        </div>
      )}

      {/* COPY-ONLY MANIFEST TAB */}
      {filter === 'manifest' && (
        <div className="glass-panel rounded-2xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-white/10 text-slate-400 bg-slate-900/50">
                  <th className="py-3 px-4 font-medium">Action</th>
                  <th className="py-3 px-4 font-medium">Source (untouched)</th>
                  <th className="py-3 px-4 font-medium">Destination Folder</th>
                  <th className="py-3 px-4 font-medium">Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {filteredManifest.map((op) => (
                  <tr key={op.id} className="hover:bg-white/[0.03] transition-colors">
                    <td className="py-2.5 px-4 font-mono text-cyan-300 font-medium whitespace-nowrap">
                      {op.operation}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-300 whitespace-nowrap">
                      {op.sourcePath}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-white whitespace-nowrap">
                      {op.destinationFolder}
                    </td>
                    <td className="py-2.5 px-4 text-slate-300 whitespace-nowrap">
                      {op.reason === 'group-multi-copy' && 'Group photo (copied to every match)'}
                      {op.reason === 'person' && 'Matched person'}
                      {op.reason === 'review' && 'Low quality / confidence'}
                      {op.reason === 'no-face' && 'No face detected'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
