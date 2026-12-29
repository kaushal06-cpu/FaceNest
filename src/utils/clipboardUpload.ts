/**
 * Shared clipboard paste helpers for Ctrl+V / Cmd+V and Paste buttons across every upload area.
 * - Ctrl+V / Cmd+V routes globally to the active tab's last hovered/clicked upload zone
 *   (falling back to that tab's primary zone), never intercepting text inputs.
 * - Paste buttons use the async Clipboard API, which varies by browser/OS (especially on phones):
 *   when a file type cannot be read via the button, we show an honest message and can open the file picker.
 */

import type { AppTab } from '../types/facenest';

export type UploadAcceptKind = 'images' | 'videos' | 'pdfs' | 'zips' | 'audio';

export function buildUnsupportedPasteNote(accepts: UploadAcceptKind[]): string {
  const labels: string[] = [];
  if (accepts.includes('images')) labels.push('photos');
  if (accepts.includes('videos')) labels.push('video');
  if (accepts.includes('pdfs')) labels.push('PDF');
  if (accepts.includes('zips')) labels.push('ZIP');
  if (accepts.includes('audio')) labels.push('audio');
  if (labels.length === 0) {
    return 'Press Ctrl+V (Cmd+V on Mac) to paste files, or use Drag & Drop / the file picker.';
  }
  const hasNonImage = accepts.some((k) => k !== 'images');
  const list =
    labels.length === 1
      ? labels[0]
      : labels.length === 2
        ? `${labels[0]} and ${labels[1]}`
        : `${labels.slice(0, -1).join(', ')}, and ${labels[labels.length - 1]}`;
  if (!hasNonImage) {
    return 'Press Ctrl+V (Cmd+V on Mac), use the Paste button, or drag and drop photos here.';
  }
  return `Press Ctrl+V (Cmd+V on Mac) to paste ${list} (support varies by browser/OS). The Paste button can only read clipboard types your browser exposes — if unavailable, the file picker opens.`;
}

function makeNamedFile(blob: Blob, prefix: string, index: number): File {
  const type = blob.type || 'image/png';
  const ext =
    type.includes('jpeg') || type.includes('jpg') || type.includes('pjpeg') || type.includes('jfif')
      ? 'jpg'
      : type.includes('webp')
        ? 'webp'
        : type.includes('gif')
          ? 'gif'
          : type.includes('pdf')
            ? 'pdf'
            : type.includes('zip')
              ? 'zip'
              : type.includes('mp4')
                ? 'mp4'
                : type.includes('quicktime')
                  ? 'mov'
                  : type.includes('webm')
                    ? 'webm'
                    : type.includes('mpeg') || type.includes('mp3')
                      ? 'mp3'
                      : type.includes('wav')
                        ? 'wav'
                        : type.includes('ogg')
                          ? 'ogg'
                          : type.includes('audio/')
                            ? 'm4a'
                            : 'png';
  if (blob instanceof File && blob.name) return blob;
  return new File([blob], `${prefix}_${Date.now()}_${index + 1}.${ext}`, {
    type: ext === 'jpg' && !type.includes('jpeg') ? 'image/jpeg' : type,
    lastModified: Date.now(),
  });
}

export function extractFilesFromClipboardEvent(
  event: ClipboardEvent | React.ClipboardEvent,
  prefix = 'pasted'
): File[] {
  const dt = event.clipboardData;
  if (!dt) return [];
  const files: File[] = [];
  if (dt.files && dt.files.length > 0) {
    for (let i = 0; i < dt.files.length; i++) {
      const f = dt.files[i];
      if (f) files.push(makeNamedFile(f, prefix, files.length));
    }
    return files;
  }
  if (dt.items && dt.items.length > 0) {
    for (let i = 0; i < dt.items.length; i++) {
      const item = dt.items[i];
      if (item.kind === 'file') {
        const f = item.getAsFile();
        if (f) files.push(makeNamedFile(f, prefix, files.length));
      }
    }
  }
  return files;
}

function matchesAcceptKind(mime: string, accepts: UploadAcceptKind[]): boolean {
  const lower = mime.toLowerCase();
  if (lower.startsWith('image/') && accepts.includes('images')) return true;
  if (lower.startsWith('video/') && accepts.includes('videos')) return true;
  if (lower.startsWith('audio/') && accepts.includes('audio')) return true;
  if (lower === 'application/pdf' && accepts.includes('pdfs')) return true;
  if ((lower === 'application/zip' || lower === 'application/x-zip-compressed' || lower.includes('zip')) && accepts.includes('zips')) {
    return true;
  }
  return false;
}

export async function readFilesFromClipboardButton(
  accepts: UploadAcceptKind[],
  prefix = 'pasted',
  options?: { onFallbackPick?: () => void }
): Promise<{ files: File[]; notice: string | null; openedPicker?: boolean }> {
  const clip = typeof navigator !== 'undefined' ? navigator.clipboard : undefined;
  const fallbackWithPicker = (message: string) => {
    if (options?.onFallbackPick) {
      options.onFallbackPick();
      return { files: [] as File[], notice: message, openedPicker: true };
    }
    return { files: [] as File[], notice: message, openedPicker: false };
  };

  if (!clip || typeof clip.read !== 'function') {
    return fallbackWithPicker(
      options?.onFallbackPick
        ? 'This browser cannot read files from the Paste button — opening the file picker. You can also try Ctrl+V (Cmd+V on Mac) or Drag & Drop.'
        : 'This browser does not allow a Paste button for files. Try Ctrl+V (Cmd+V on Mac) or Drag & Drop.'
    );
  }
  try {
    const items = await clip.read();
    const files: File[] = [];
    let sawUnsupported = false;
    for (const item of items) {
      const matchedType = item.types.find((t) => matchesAcceptKind(t, accepts));
      if (matchedType) {
        const blob = await item.getType(matchedType);
        files.push(makeNamedFile(blob, prefix, files.length));
        continue;
      }
      if (item.types.some((t) => t.startsWith('video/') || t.startsWith('audio/') || t === 'application/pdf' || t.includes('zip') || t.startsWith('image/'))) {
        sawUnsupported = true;
      }
    }
    if (files.length === 0) {
      const msg = sawUnsupported
        ? options?.onFallbackPick
          ? 'Your browser did not expose a supported copied file type to the Paste button — opening the file picker. You can also try Ctrl+V (Cmd+V on Mac).'
          : 'No matching file type found on the clipboard. Try Ctrl+V (Cmd+V on Mac) or Drag & Drop.'
        : accepts.includes('images')
          ? options?.onFallbackPick
            ? 'No clipboard file readable by this browser — opening the file picker. You can also copy a file and press Ctrl+V (Cmd+V on Mac).'
            : 'No image found on the clipboard. Copy a file first, or drag & drop / pick a file.'
          : options?.onFallbackPick
            ? 'This browser cannot read video, PDF, ZIP, or audio files via the Paste button — opening the file picker. You can also try Ctrl+V (Cmd+V on Mac).'
            : buildUnsupportedPasteNote(accepts);
      return fallbackWithPicker(msg);
    }
    return {
      files,
      notice: sawUnsupported ? 'Some copied clipboard items were skipped because this area does not accept that file type.' : null,
      openedPicker: false,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : '';
    const friendly =
      msg.toLowerCase().includes('denied') || msg.toLowerCase().includes('permission')
        ? options?.onFallbackPick
          ? 'Clipboard permission was blocked — opening the file picker. You can also press Ctrl+V (Cmd+V on Mac).'
          : 'Clipboard permission was blocked. Press Ctrl+V (Cmd+V on Mac) or drag & drop instead.'
        : options?.onFallbackPick
          ? 'This browser blocked reading files from the Paste button — opening the file picker. You can also press Ctrl+V (Cmd+V on Mac).'
          : 'Could not read clipboard file. Press Ctrl+V (Cmd+V on Mac) or drag & drop instead.';
    return fallbackWithPicker(friendly);
  }
}

export function extractDroppedFiles(e: React.DragEvent): File[] {
  const out: File[] = [];
  if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
    for (let i = 0; i < e.dataTransfer.files.length; i++) {
      const f = e.dataTransfer.files[i];
      if (f) out.push(f);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Global active-tab Ctrl+V / Cmd+V paste routing
// ---------------------------------------------------------------------------

export function shouldIgnoreGlobalPasteTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== 'object') return false;
  const el = target as { tagName?: string; isContentEditable?: boolean; getAttribute?: (k: string) => string | null };
  const tag = (el.tagName ?? '').toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (el.isContentEditable) return true;
  const ce = typeof el.getAttribute === 'function' ? el.getAttribute('contenteditable') : null;
  if (ce === '' || ce === 'true' || ce === 'plaintext-only') return true;
  return false;
}

export type GlobalPasteHandler = (files: File[]) => void;

interface RegisteredPasteZone {
  zoneId: string;
  tab: AppTab;
  primary: boolean;
  handler: GlobalPasteHandler;
}

const registeredZones = new Map<string, RegisteredPasteZone>();
const lastActiveZoneByTab = new Map<AppTab, string>();

export function registerPasteZone(
  tab: AppTab,
  zoneId: string,
  handler: GlobalPasteHandler,
  primary = false
): () => void {
  const key = `${tab}:${zoneId}`;
  registeredZones.set(key, { zoneId, tab, primary, handler });
  return () => {
    registeredZones.delete(key);
    if (lastActiveZoneByTab.get(tab) === key) {
      lastActiveZoneByTab.delete(tab);
    }
  };
}

export function markPasteZoneActive(tab: AppTab, zoneId: string): void {
  const key = `${tab}:${zoneId}`;
  if (registeredZones.has(key)) {
    lastActiveZoneByTab.set(tab, key);
  }
}

export function resolveActivePasteHandler(tab: AppTab): GlobalPasteHandler | null {
  const lastKey = lastActiveZoneByTab.get(tab);
  if (lastKey) {
    const last = registeredZones.get(lastKey);
    if (last) return last.handler;
  }
  let fallback: RegisteredPasteZone | null = null;
  for (const zone of registeredZones.values()) {
    if (zone.tab !== tab) continue;
    if (zone.primary) return zone.handler;
    if (!fallback) fallback = zone;
  }
  return fallback?.handler ?? null;
}

export type TabPasteNoticeHandler = (message: string) => void;
const tabNoticeHandlers = new Map<AppTab, TabPasteNoticeHandler>();

export function registerTabPasteNotice(tab: AppTab, handler: TabPasteNoticeHandler): () => void {
  tabNoticeHandlers.set(tab, handler);
  return () => {
    if (tabNoticeHandlers.get(tab) === handler) {
      tabNoticeHandlers.delete(tab);
    }
  };
}

function isAudioPasteFile(file: File): boolean {
  const lower = (file.name || '').toLowerCase();
  return (
    file.type.startsWith('audio/') ||
    /\.(mp3|m4a|wav|ogg|aac|flac)$/i.test(lower)
  );
}

function isZipPasteFile(file: File): boolean {
  const lower = (file.name || '').toLowerCase();
  return (
    file.type === 'application/zip' ||
    file.type === 'application/x-zip-compressed' ||
    lower.endsWith('.zip')
  );
}

export interface PasteDispatchResult {
  handler: GlobalPasteHandler | null;
  notice?: string;
  zoneId?: string;
}

/**
 * Resolves where a global Ctrl+V / Cmd+V paste should go on the active tab:
 * 1) Respects the last hovered/clicked upload zone on that tab.
 * 2) When no zone is active yet, routes audio files straight to an audio zone
 *    (e.g. extras:audio or studio:music), and for ZIP files on Extras returns a
 *    clear notice naming Duplicate finder, Blur finder, and Contact sheet PDF
 *    instead of silently dropping them into Selfie search.
 * 3) Otherwise falls back to the tab's primary upload zone.
 */
export function resolvePasteDispatch(tab: AppTab, files: File[]): PasteDispatchResult {
  const lastKey = lastActiveZoneByTab.get(tab);
  if (lastKey) {
    const last = registeredZones.get(lastKey);
    if (last) return { handler: last.handler, zoneId: last.zoneId };
  }

  if (files.length > 0 && files.some(isAudioPasteFile)) {
    const audioZone =
      registeredZones.get(`${tab}:audio`) ??
      registeredZones.get(`${tab}:music`) ??
      null;
    if (audioZone) {
      return { handler: audioZone.handler, zoneId: audioZone.zoneId };
    }
  }

  if (tab === 'extras' && files.length > 0 && files.every(isZipPasteFile)) {
    return {
      handler: null,
      notice:
        'ZIP pasted on Extras: hover or click Duplicate finder, Blur finder, or Contact sheet PDF, then press Ctrl+V (Cmd+V on Mac).',
    };
  }

  let fallback: RegisteredPasteZone | null = null;
  for (const zone of registeredZones.values()) {
    if (zone.tab !== tab) continue;
    if (zone.primary) return { handler: zone.handler, zoneId: zone.zoneId };
    if (!fallback) fallback = zone;
  }
  return fallback ? { handler: fallback.handler, zoneId: fallback.zoneId } : { handler: null };
}

export function notifyTabPasteNotice(tab: AppTab, message: string): void {
  tabNoticeHandlers.get(tab)?.(message);
}

export function clearRegisteredPasteZonesForTest(): void {
  registeredZones.clear();
  lastActiveZoneByTab.clear();
  tabNoticeHandlers.clear();
}

