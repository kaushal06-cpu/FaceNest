/**
 * Pure validation, batching, header sniffing, and ordering helpers for the
 * on-device custom audio library (up to 100 tracks: MP3, M4A, WAV, OGG).
 */

export const MAX_CUSTOM_AUDIO_TRACKS = 100;
export const ALLOWED_CUSTOM_AUDIO_EXTENSIONS = ['mp3', 'm4a', 'wav', 'ogg'] as const;
export type CustomAudioExtension = (typeof ALLOWED_CUSTOM_AUDIO_EXTENSIONS)[number];

const ALLOWED_EXT_SET = new Set<string>(ALLOWED_CUSTOM_AUDIO_EXTENSIONS);
const ALLOWED_MIME_MAP = new Map<string, CustomAudioExtension>([
  ['audio/mpeg', 'mp3'],
  ['audio/mp3', 'mp3'],
  ['audio/mp4', 'm4a'],
  ['audio/x-m4a', 'm4a'],
  ['audio/m4a', 'm4a'],
  ['audio/wav', 'wav'],
  ['audio/x-wav', 'wav'],
  ['audio/wave', 'wav'],
  ['audio/ogg', 'ogg'],
  ['application/ogg', 'ogg'],
]);

export function getAudioExtension(name: string): string {
  const idx = name.lastIndexOf('.');
  return idx >= 0 ? name.slice(idx + 1).toLowerCase() : '';
}

export function isAllowedCustomAudioFile(file: { name: string; type?: string; size?: number }): {
  ok: boolean;
  ext?: CustomAudioExtension;
  reason?: string;
} {
  if (typeof file.size === 'number' && file.size === 0) {
    return { ok: false, reason: 'File is empty (0 bytes).' };
  }
  const ext = getAudioExtension(file.name);
  if (ALLOWED_EXT_SET.has(ext)) {
    return { ok: true, ext: ext as CustomAudioExtension };
  }
  const mimeExt = file.type ? ALLOWED_MIME_MAP.get(file.type.toLowerCase()) : undefined;
  if (mimeExt) {
    return { ok: true, ext: mimeExt };
  }
  return {
    ok: false,
    reason: `Unsupported format (${ext || file.type || 'unknown'}). Use MP3, M4A, WAV, or OGG.`,
  };
}

/**
 * Checks the leading bytes of a file to reject renamed HTML/text/corrupt files.
 */
export function validateCustomAudioHeader(
  ext: CustomAudioExtension | undefined,
  head: Uint8Array
): { ok: boolean; reason?: string } {
  if (!head || head.byteLength < 4) {
    return { ok: false, reason: 'File is too small to be valid audio.' };
  }
  // Reject HTML / XML / JSON error payloads disguised as audio
  const preview = Array.from(head.subarray(0, Math.min(32, head.byteLength)))
    .map((b) => String.fromCharCode(b))
    .join('')
    .trimStart()
    .toLowerCase();
  if (preview.startsWith('<!doctype') || preview.startsWith('<html') || preview.startsWith('<?xml')) {
    return { ok: false, reason: 'File contains HTML/XML instead of audio.' };
  }

  const b0 = head[0];
  const b1 = head[1];
  const b2 = head[2];
  const b3 = head[3];

  const isWav =
    head.byteLength >= 12 &&
    b0 === 0x52 && b1 === 0x49 && b2 === 0x46 && b3 === 0x46 && // RIFF
    head[8] === 0x57 && head[9] === 0x41 && head[10] === 0x56 && head[11] === 0x45; // WAVE

  const isOgg = b0 === 0x4f && b1 === 0x67 && b2 === 0x67 && b3 === 0x53; // OggS

  const isMp3 =
    (b0 === 0x49 && b1 === 0x44 && b2 === 0x33) || // ID3 tag
    (b0 === 0xff && (b1 & 0xe0) === 0xe0); // MPEG audio frame sync

  const isM4a =
    head.byteLength >= 8 &&
    head[4] === 0x66 && head[5] === 0x74 && head[6] === 0x79 && head[7] === 0x70; // ftyp box

  if (ext === 'wav') {
    return isWav ? { ok: true } : { ok: false, reason: 'Not a valid WAV file (missing RIFF/WAVE header).' };
  }
  if (ext === 'ogg') {
    return isOgg ? { ok: true } : { ok: false, reason: 'Not a valid OGG file (missing OggS header).' };
  }
  if (ext === 'mp3') {
    return isMp3 ? { ok: true } : { ok: false, reason: 'Not a valid MP3 file (missing ID3 or MPEG sync header).' };
  }
  if (ext === 'm4a') {
    return isM4a ? { ok: true } : { ok: false, reason: 'Not a valid M4A file (missing MP4/M4A ftyp header).' };
  }
  return isWav || isOgg || isMp3 || isM4a
    ? { ok: true }
    : { ok: false, reason: 'Unrecognized audio file header.' };
}

export interface BatchPlanResult<T> {
  accepted: Array<{ file: T; ext: CustomAudioExtension }>;
  rejected: Array<{ name: string; reason: string }>;
  blockedByLimit: string[];
  limitMessage: string | null;
}

export function planCustomAudioBatch<T extends { name: string; type?: string; size?: number }>(
  existingCount: number,
  incomingFiles: ReadonlyArray<T>,
  maxTracks = MAX_CUSTOM_AUDIO_TRACKS
): BatchPlanResult<T> {
  const safeExisting = Math.max(0, existingCount);
  let remaining = Math.max(0, maxTracks - safeExisting);
  const accepted: Array<{ file: T; ext: CustomAudioExtension }> = [];
  const rejected: Array<{ name: string; reason: string }> = [];
  const blockedByLimit: string[] = [];

  for (const file of incomingFiles) {
    const check = isAllowedCustomAudioFile(file);
    if (!check.ok || !check.ext) {
      rejected.push({ name: file.name, reason: check.reason || 'Unsupported audio file.' });
      continue;
    }
    if (remaining <= 0) {
      blockedByLimit.push(file.name);
      continue;
    }
    accepted.push({ file, ext: check.ext });
    remaining -= 1;
  }

  let limitMessage: string | null = null;
  if (blockedByLimit.length > 0) {
    if (safeExisting >= maxTracks) {
      limitMessage = `Limit reached (${safeExisting}/${maxTracks}). Remove a track before adding more audio files.`;
    } else {
      limitMessage = `Limit is ${maxTracks} audio files (${maxTracks}/${maxTracks}). Blocked ${blockedByLimit.length} extra file(s): ${blockedByLimit.slice(0, 3).join(', ')}${blockedByLimit.length > 3 ? '...' : ''}.`;
    }
  }

  return { accepted, rejected, blockedByLimit, limitMessage };
}

export function reorderCustomAudioList<T>(items: ReadonlyArray<T>, fromIdx: number, toIdx: number): T[] {
  if (fromIdx < 0 || fromIdx >= items.length || toIdx < 0 || toIdx >= items.length || fromIdx === toIdx) {
    return [...items];
  }
  const next = [...items];
  const [moved] = next.splice(fromIdx, 1);
  next.splice(toIdx, 0, moved);
  return next;
}

export function formatAudioCountLabel(count: number, maxTracks = MAX_CUSTOM_AUDIO_TRACKS): string {
  return `${Math.max(0, count)}/${maxTracks}`;
}

export function isQuotaExceededError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: string; message?: string; code?: number };
  return (
    e.name === 'QuotaExceededError' ||
    e.name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
    e.code === 22 ||
    e.code === 1014 ||
    (typeof e.message === 'string' && /quota|storage.*full/i.test(e.message))
  );
}

export const SELECTED_CUSTOM_AUDIO_KEY = 'facenest.selectedCustomAudioId';
export const CUSTOM_AUDIO_CHANGED_EVENT = 'facenest:custom-audio-changed';
