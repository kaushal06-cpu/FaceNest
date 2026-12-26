import { useState } from 'react';
import { Trash2, Check, X, Pencil } from 'lucide-react';
import { FaceThumbnail } from './FaceThumbnail';
import type { RememberedPerson } from '../types/facenest';

interface MemoryViewProps {
  people: RememberedPerson[];
  onRename: (id: string, newName: string) => void;
  onForget: (id: string) => void;
}

export function MemoryView({ people, onRename, onForget }: MemoryViewProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');

  const startEdit = (p: RememberedPerson) => {
    setEditingId(p.id);
    setDraftName(p.name);
  };

  const commitEdit = (id: string) => {
    const trimmed = draftName.trim();
    if (trimmed) onRename(id, trimmed);
    setEditingId(null);
  };

  return (
    <div className="space-y-6 animate-fn-enter">
      <div>
        <h1 className="font-display text-2xl font-bold tracking-tight text-white">
          Remembered People
        </h1>
        <p className="text-sm text-slate-300 mt-1 max-w-2xl">
          Whenever you rename a person cluster, FaceNest stores their L2-normalized embedding centroid locally in this browser (mirroring SQLite on desktop and mobile) so future scans recognize them automatically.
        </p>
      </div>

      {people.length === 0 ? (
        <div className="glass-panel rounded-2xl p-12 text-center space-y-2">
          <h2 className="font-display text-base font-semibold text-white">
            No saved identities yet
          </h2>
          <p className="text-sm text-slate-400 max-w-md mx-auto">
            Run a scan, open Sorted Folders, and rename any person (for example, “Maya Lin”). They will appear here and match automatically on later scans.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {people.map((person) => (
            <article key={person.id} className="glass-panel rounded-2xl p-4 flex items-center gap-4">
              <FaceThumbnail
                src={person.avatarSrc}
                alt={person.name}
                focusX={person.avatarFocusX}
                focusY={person.avatarFocusY}
                sizeClass="w-16 h-16"
              />
              <div className="min-w-0 flex-1 space-y-1">
                {editingId === person.id ? (
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={draftName}
                      onChange={(e) => setDraftName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') commitEdit(person.id);
                        if (e.key === 'Escape') setEditingId(null);
                      }}
                      aria-label={`Rename ${person.name}`}
                      autoFocus
                      className="w-full px-2.5 py-1 rounded-lg text-sm bg-slate-900 border border-cyan-400/50 text-white focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => commitEdit(person.id)}
                      aria-label="Save name"
                      className="p-1.5 rounded-lg bg-cyan-500/20 text-cyan-200 hover:bg-cyan-500/30 cursor-pointer"
                    >
                      <Check className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      aria-label="Cancel rename"
                      className="p-1.5 rounded-lg bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ) : (
                  <div className="flex items-center gap-2">
                    <h2 className="font-display text-base font-semibold text-white truncate">
                      {person.name}
                    </h2>
                  </div>
                )}
                <p className="text-xs text-slate-400 tabular-nums">
                  {person.sampleCount} {person.sampleCount === 1 ? 'sample' : 'samples'}
                  <span aria-hidden="true"> · </span>
                  Saved locally
                </p>
                {editingId !== person.id && (
                  <div className="flex items-center gap-3 pt-1">
                    <button
                      type="button"
                      onClick={() => startEdit(person)}
                      className="inline-flex items-center gap-1 text-xs text-slate-300 hover:text-cyan-300 cursor-pointer"
                    >
                      <Pencil className="w-3 h-3" />
                      Rename
                    </button>
                    <button
                      type="button"
                      onClick={() => onForget(person.id)}
                      className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-rose-300 cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                      Forget
                    </button>
                  </div>
                )}
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
