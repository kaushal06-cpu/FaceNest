import { useEffect, useRef, useState, type ChangeEvent, type ClipboardEvent } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Check,
  ClipboardPaste,
  Music,
  Play,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  buildUnsupportedPasteNote,
  extractFilesFromClipboardEvent,
  markPasteZoneActive,
  readFilesFromClipboardButton,
  registerPasteZone,
} from '../utils/clipboardUpload';
import { formatBytes } from '../utils/browserMedia';
import {
  CUSTOM_AUDIO_CHANGED_EVENT,
  MAX_CUSTOM_AUDIO_TRACKS,
  SELECTED_CUSTOM_AUDIO_KEY,
  formatAudioCountLabel,
  isQuotaExceededError,
  planCustomAudioBatch,
  reorderCustomAudioList,
  validateCustomAudioHeader,
  type CustomAudioExtension,
} from '../utils/customAudioLibrary';
import {
  deleteCustomAudioTrack,
  listCustomAudioTracks,
  saveCustomAudioOrder,
  saveCustomAudioTrack,
  type CustomAudioTrackRecord,
} from '../utils/facenestDb';

const EXT_TO_MIME: Record<CustomAudioExtension, string> = {
  mp3: 'audio/mpeg',
  m4a: 'audio/mp4',
  wav: 'audio/wav',
  ogg: 'audio/ogg',
};

function notifyCustomAudioChanged(): void {
  try {
    window.dispatchEvent(new Event(CUSTOM_AUDIO_CHANGED_EVENT));
  } catch {
    // ignore in non-browser environments
  }
}

function readSelectedCustomAudioId(): string | null {
  try {
    return window.localStorage.getItem(SELECTED_CUSTOM_AUDIO_KEY);
  } catch {
    return null;
  }
}

function writeSelectedCustomAudioId(id: string | null): void {
  try {
    if (id) {
      window.localStorage.setItem(SELECTED_CUSTOM_AUDIO_KEY, id);
    } else {
      window.localStorage.removeItem(SELECTED_CUSTOM_AUDIO_KEY);
    }
  } catch {
    // ignore private mode/quota errors
  }
}

function probeAudioDuration(file: Blob, timeoutMs = 4500): Promise<{ ok: boolean; duration: number; reason?: string }> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const audio = new Audio();
    audio.preload = 'metadata';
    let settled = false;

    const finish = (res: { ok: boolean; duration: number; reason?: string }) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      audio.onloadedmetadata = null;
      audio.onerror = null;
      audio.src = '';
      URL.revokeObjectURL(url);
      resolve(res);
    };

    const timer = window.setTimeout(() => {
      finish({ ok: false, duration: 0, reason: 'Timed out reading audio metadata (file may be corrupt).' });
    }, timeoutMs);

    audio.onloadedmetadata = () => {
      const dur = Number.isFinite(audio.duration) ? Math.max(0, audio.duration) : 0;
      finish({ ok: true, duration: dur });
    };
    audio.onerror = () => {
      finish({ ok: false, duration: 0, reason: 'Could not decode this audio file on this device.' });
    };
    audio.src = url;
  });
}

export interface CustomAudioLibraryPanelProps {
  onTracksAdded?: (added: CustomAudioTrackRecord[]) => void;
  externalPasteRef?: React.MutableRefObject<((files: File[]) => Promise<void>) | null>;
  externalPickRef?: React.MutableRefObject<(() => void) | null>;
}

export function CustomAudioLibraryPanel({
  onTracksAdded,
  externalPasteRef,
  externalPickRef,
}: CustomAudioLibraryPanelProps = {}) {
  const [tracks, setTracks] = useState<CustomAudioTrackRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [importing, setImporting] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(() => readSelectedCustomAudioId());
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [issues, setIssues] = useState<string[]>([]);

  const inputRef = useRef<HTMLInputElement | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const playingUrlRef = useRef<string | null>(null);

  const stopPreview = () => {
    if (audioElRef.current) {
      audioElRef.current.pause();
      audioElRef.current.onended = null;
      audioElRef.current = null;
    }
    if (playingUrlRef.current) {
      URL.revokeObjectURL(playingUrlRef.current);
      playingUrlRef.current = null;
    }
    setPlayingId(null);
  };

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const saved = await listCustomAudioTracks();
        if (!active) return;
        setTracks(saved);
        const sel = readSelectedCustomAudioId();
        if (sel && !saved.some((t) => t.id === sel)) {
          writeSelectedCustomAudioId(null);
          setSelectedId(null);
        } else {
          setSelectedId(sel);
        }
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Could not load saved audio library.');
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();

    const onSync = () => {
      setSelectedId(readSelectedCustomAudioId());
      void load();
    };
    window.addEventListener(CUSTOM_AUDIO_CHANGED_EVENT, onSync);
    window.addEventListener('storage', onSync);
    return () => {
      active = false;
      window.removeEventListener(CUSTOM_AUDIO_CHANGED_EVENT, onSync);
      window.removeEventListener('storage', onSync);
      stopPreview();
    };
  }, []);

  const ingestAudioFiles = async (picked: File[]) => {
    if (picked.length === 0) return;

    setError(null);
    setNotice(null);
    setIssues([]);

    const plan = planCustomAudioBatch(tracks.length, picked, MAX_CUSTOM_AUDIO_TRACKS);
    const nextIssues: string[] = [];
    for (const rej of plan.rejected) {
      nextIssues.push(`${rej.name}: ${rej.reason}`);
    }
    if (plan.limitMessage) {
      nextIssues.push(plan.limitMessage);
    }

    if (plan.accepted.length === 0) {
      setIssues(nextIssues);
      setError(plan.limitMessage || nextIssues[0] || 'No valid audio files selected.');
      return;
    }

    setImporting(true);
    let currentTracks = [...tracks];
    const addedRecords: CustomAudioTrackRecord[] = [];
    let storageFull = false;

    try {
      for (const entry of plan.accepted) {
        if (currentTracks.length >= MAX_CUSTOM_AUDIO_TRACKS) {
          nextIssues.push(
            `Limit reached (${MAX_CUSTOM_AUDIO_TRACKS}/${MAX_CUSTOM_AUDIO_TRACKS}). Blocked ${entry.file.name}.`
          );
          break;
        }
        const file = entry.file;
        let head: Uint8Array;
        try {
          const slice = await file.slice(0, 64).arrayBuffer();
          head = new Uint8Array(slice);
        } catch {
          nextIssues.push(`${file.name}: Could not read file bytes.`);
          continue;
        }

        const headerCheck = validateCustomAudioHeader(entry.ext, head);
        if (!headerCheck.ok) {
          nextIssues.push(`${file.name}: ${headerCheck.reason || 'Invalid audio header.'}`);
          continue;
        }

        const mimeType = file.type && file.type.startsWith('audio/') ? file.type : EXT_TO_MIME[entry.ext];
        const probe = await probeAudioDuration(file);
        if (!probe.ok) {
          nextIssues.push(`${file.name}: ${probe.reason || 'Audio file could not be decoded.'}`);
          continue;
        }

        const record: CustomAudioTrackRecord = {
          id: `aud_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`,
          name: file.name,
          mimeType,
          sizeBytes: file.size,
          durationSeconds: Number(probe.duration.toFixed(1)),
          order: currentTracks.length,
          addedAt: Date.now(),
          blob: file,
        };

        try {
          await saveCustomAudioTrack(record);
          currentTracks = [...currentTracks, record];
          addedRecords.push(record);
        } catch (err) {
          if (isQuotaExceededError(err)) {
            storageFull = true;
            setError(
              `Device storage is full. Saved ${addedRecords.length} new file(s) and kept all ${tracks.length} previously saved track(s). Remove unused items or older runs to free space.`
            );
            nextIssues.push(`${file.name}: Device storage is full (QuotaExceededError).`);
            break;
          }
          nextIssues.push(
            `${file.name}: ${err instanceof Error ? err.message : 'Failed to save to device storage.'}`
          );
        }
      }

      setTracks(currentTracks);
      setIssues(nextIssues);
      if (addedRecords.length > 0) {
        notifyCustomAudioChanged();
        onTracksAdded?.(addedRecords);
        setNotice(
          `Saved ${addedRecords.length} audio file${addedRecords.length === 1 ? '' : 's'} on this device (${formatAudioCountLabel(currentTracks.length)}).`
        );
      } else if (!storageFull && nextIssues.length > 0) {
        setError(nextIssues[0]);
      }
    } finally {
      setImporting(false);
    }
  };

  const handleFilesSelected = async (e: ChangeEvent<HTMLInputElement>) => {
    const picked = Array.from(e.target.files ?? []);
    e.target.value = '';
    await ingestAudioFiles(picked);
  };

  const pasteRef = useRef(ingestAudioFiles);
  pasteRef.current = ingestAudioFiles;

  useEffect(() => {
    if (externalPasteRef) {
      externalPasteRef.current = (files: File[]) => pasteRef.current(files);
    }
    if (externalPickRef) {
      externalPickRef.current = () => inputRef.current?.click();
    }
    const off = registerPasteZone('extras', 'audio', (files) => void pasteRef.current(files), false);
    return () => {
      off();
      if (externalPasteRef) externalPasteRef.current = null;
      if (externalPickRef) externalPickRef.current = null;
    };
  }, [externalPasteRef, externalPickRef]);

  const handlePasteButton = async () => {
    markPasteZoneActive('extras', 'audio');
    if (atLimit) {
      setError(
        `Limit reached (${formatAudioCountLabel(tracks.length)}). Remove a track before adding more audio files.`
      );
      return;
    }
    const res = await readFilesFromClipboardButton(['audio'], 'pasted_audio', {
      onFallbackPick: () => inputRef.current?.click(),
    });
    if (res.files.length > 0) {
      await ingestAudioFiles(res.files);
    } else if (res.notice) {
      setNotice(res.notice);
    }
  };

  const handleZonePaste = (e: ClipboardEvent<HTMLElement>) => {
    const files = extractFilesFromClipboardEvent(e, 'pasted_audio');
    if (files.length === 0) return;
    e.preventDefault();
    void ingestAudioFiles(files);
  };

  const togglePlay = (track: CustomAudioTrackRecord) => {
    if (playingId === track.id) {
      stopPreview();
      return;
    }
    stopPreview();
    setError(null);
    const url = URL.createObjectURL(track.blob);
    const audio = new Audio(url);
    playingUrlRef.current = url;
    audioElRef.current = audio;
    setPlayingId(track.id);
    audio.onended = () => {
      stopPreview();
    };
    audio.onerror = () => {
      stopPreview();
      setError(`Could not play "${track.name}". The file may be unsupported on this device.`);
    };
    void audio.play().catch(() => {
      stopPreview();
      setError(`Playback blocked for "${track.name}". Tap play again.`);
    });
  };

  const handleMove = async (fromIdx: number, delta: -1 | 1) => {
    const toIdx = fromIdx + delta;
    if (toIdx < 0 || toIdx >= tracks.length) return;
    const reordered = reorderCustomAudioList(tracks, fromIdx, toIdx).map((t, idx) => ({
      ...t,
      order: idx,
    }));
    setTracks(reordered);
    setError(null);
    try {
      await saveCustomAudioOrder(reordered.map((t) => t.id));
      notifyCustomAudioChanged();
    } catch (err) {
      setTracks(tracks);
      setError(err instanceof Error ? err.message : 'Could not save new track order.');
    }
  };

  const handleRemove = async (track: CustomAudioTrackRecord) => {
    setError(null);
    setNotice(null);
    if (playingId === track.id) stopPreview();
    try {
      await deleteCustomAudioTrack(track.id);
      const next = tracks.filter((t) => t.id !== track.id).map((t, idx) => ({ ...t, order: idx }));
      setTracks(next);
      if (next.length > 0) {
        await saveCustomAudioOrder(next.map((t) => t.id));
      }
      if (selectedId === track.id) {
        writeSelectedCustomAudioId(null);
        setSelectedId(null);
      }
      notifyCustomAudioChanged();
      setNotice(`Removed "${track.name}" (${formatAudioCountLabel(next.length)}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not remove audio track.');
    }
  };

  const handleUseInStudio = (track: CustomAudioTrackRecord) => {
    setError(null);
    writeSelectedCustomAudioId(track.id);
    setSelectedId(track.id);
    notifyCustomAudioChanged();
    setNotice(`"${track.name}" is now selected for Studio video export.`);
  };

  const totalBytes = tracks.reduce((sum, t) => sum + (t.sizeBytes || 0), 0);
  const atLimit = tracks.length >= MAX_CUSTOM_AUDIO_TRACKS;

  return (
    <section
      tabIndex={0}
      onPaste={handleZonePaste}
      onMouseEnter={() => markPasteZoneActive('extras', 'audio')}
      onFocus={() => markPasteZoneActive('extras', 'audio')}
      onClick={() => markPasteZoneActive('extras', 'audio')}
      className="fn-card p-6 space-y-4 lg:col-span-2"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Music className="w-4 h-4 text-[var(--fn-accent)]" />
            <h2 className="fn-serif text-2xl font-medium">My audio library</h2>
          </div>
          <p className="text-xs text-[var(--fn-muted)]">
            Add up to {MAX_CUSTOM_AUDIO_TRACKS} MP3, M4A, WAV, or OGG files. Saved privately on this device across reloads — play, reorder, remove, or pick one for your Studio video.
          </p>
          <p className="text-[11px] text-[var(--fn-muted)]">
            {buildUnsupportedPasteNote(['audio'])}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 sm:gap-3">
          <div
            aria-label={`Saved audio count ${formatAudioCountLabel(tracks.length)}`}
            className={`px-3 py-1.5 border text-xs font-medium tabular-nums ${
              atLimit
                ? 'border-[var(--fn-accent)] text-[var(--fn-accent)] bg-[var(--fn-bg)]'
                : 'border-[var(--fn-border)] text-[var(--fn-ink)] bg-[var(--fn-bg)]'
            }`}
          >
            {formatAudioCountLabel(tracks.length)}
            {totalBytes > 0 ? ` · ${formatBytes(totalBytes)}` : ''}
          </div>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".mp3,.m4a,.wav,.ogg,audio/mpeg,audio/mp4,audio/x-m4a,audio/wav,audio/x-wav,audio/ogg"
            className="hidden"
            onChange={(ev) => void handleFilesSelected(ev)}
          />
          <button
            type="button"
            disabled={importing}
            onClick={() => void handlePasteButton()}
            className="px-3.5 py-2 min-h-[42px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:cursor-not-allowed"
          >
            <ClipboardPaste className="w-3.5 h-3.5" />
            Paste audio
          </button>
          <button
            type="button"
            disabled={importing}
            onClick={() => {
              if (atLimit) {
                setError(
                  `Limit reached (${formatAudioCountLabel(tracks.length)}). Remove a track before adding more audio files.`
                );
                return;
              }
              inputRef.current?.click();
            }}
            className="px-4 py-2 min-h-[42px] bg-[var(--fn-ink)] text-[var(--fn-bg)] disabled:opacity-40 text-xs font-medium inline-flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
          >
            <Upload className="w-3.5 h-3.5" />
            {importing ? 'Saving audio...' : 'Add audio files'}
          </button>
        </div>
      </div>

      {error && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-bg)] text-[var(--fn-accent)] px-3.5 py-2.5 text-xs">
          {error}
        </div>
      )}
      {notice && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-bg)] text-[#2E7D4F] px-3.5 py-2.5 text-xs">
          {notice}
        </div>
      )}
      {issues.length > 0 && (
        <div className="border border-[var(--fn-border)] bg-[var(--fn-bg)] px-3.5 py-2.5 text-[11px] text-[var(--fn-muted)] space-y-1 max-h-36 overflow-y-auto">
          <p className="font-medium text-[var(--fn-ink)]">
            Skipped {issues.length} item{issues.length === 1 ? '' : 's'}:
          </p>
          <ul className="list-disc pl-4 space-y-0.5">
            {issues.map((msg, i) => (
              <li key={i}>{msg}</li>
            ))}
          </ul>
        </div>
      )}

      {loading ? (
        <p className="text-xs text-[var(--fn-muted)] py-4">Loading saved audio tracks...</p>
      ) : tracks.length === 0 ? (
        <div className="border border-dashed border-[var(--fn-border)] bg-[var(--fn-bg)] p-6 text-center space-y-1">
          <p className="text-xs font-medium">No custom audio files saved yet ({formatAudioCountLabel(0)}).</p>
          <p className="text-[11px] text-[var(--fn-muted)]">
            Tap &ldquo;Add audio files&rdquo; to select one or many MP3, M4A, WAV, or OGG tracks.
          </p>
        </div>
      ) : (
        <div className="space-y-2 max-h-96 overflow-y-auto pr-0.5">
          {tracks.map((track, idx) => {
            const isPlaying = playingId === track.id;
            const isSelected = selectedId === track.id;
            return (
              <div
                key={track.id}
                className={`border px-3 py-2.5 flex flex-wrap items-center gap-2.5 text-xs ${
                  isSelected
                    ? 'border-[var(--fn-accent)] bg-[var(--fn-bg)]'
                    : 'border-[var(--fn-border)] bg-[var(--fn-bg)]'
                }`}
              >
                <span className="text-[10px] text-[var(--fn-muted)] tabular-nums w-6 text-right shrink-0">
                  {idx + 1}.
                </span>
                <button
                  type="button"
                  onClick={() => togglePlay(track)}
                  aria-label={isPlaying ? `Stop ${track.name}` : `Play ${track.name}`}
                  className="w-9 h-9 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] flex items-center justify-center shrink-0 cursor-pointer"
                >
                  {isPlaying ? (
                    <Square className="w-3.5 h-3.5 text-[var(--fn-accent)]" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                </button>
                <div className="flex-1 min-w-[140px]">
                  <p className="font-medium truncate">{track.name}</p>
                  <p className="text-[10px] text-[var(--fn-muted)] tabular-nums">
                    {track.durationSeconds > 0 ? `${track.durationSeconds.toFixed(1)}s · ` : ''}
                    {formatBytes(track.sizeBytes)}
                  </p>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    disabled={idx === 0}
                    onClick={() => void handleMove(idx, -1)}
                    aria-label={`Move ${track.name} up`}
                    className="w-8 h-8 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-30 flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
                  >
                    <ArrowUp className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={idx === tracks.length - 1}
                    onClick={() => void handleMove(idx, 1)}
                    aria-label={`Move ${track.name} down`}
                    className="w-8 h-8 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] disabled:opacity-30 flex items-center justify-center cursor-pointer disabled:cursor-not-allowed"
                  >
                    <ArrowDown className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleUseInStudio(track)}
                    className={`px-2.5 h-8 border text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer ${
                      isSelected
                        ? 'border-[var(--fn-accent)] bg-[var(--fn-accent)] text-[var(--fn-accent-ink)]'
                        : 'border-[var(--fn-border)] hover:border-[var(--fn-accent)]'
                    }`}
                  >
                    {isSelected && <Check className="w-3 h-3" />}
                    {isSelected ? 'For Studio' : 'Use in Studio'}
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleRemove(track)}
                    aria-label={`Remove ${track.name}`}
                    className="w-8 h-8 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] hover:text-[var(--fn-accent)] flex items-center justify-center cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
