/**
 * Shared clipboard paste helpers for Ctrl+V and Paste buttons across every upload area.
 * Browsers only expose image bitmaps (and sometimes text/files) via the Clipboard API;
 * video, PDF, and ZIP files cannot be reliably pasted from most browsers' clipboards,
 * so callers pass `accepts` and display a clear plain-language note when needed.
 */

export type UploadAcceptKind = 'images' | 'videos' | 'pdfs' | 'zips';

export function buildUnsupportedPasteNote(accepts: UploadAcceptKind[]): string {
  const blocked: string[] = [];
  if (accepts.includes('videos')) blocked.push('video');
  if (accepts.includes('pdfs')) blocked.push('PDF');
  if (accepts.includes('zips')) blocked.push('ZIP');
  if (blocked.length === 0) {
    return 'Paste photos with Ctrl+V or the Paste button, or drag and drop files here.';
  }
  const list =
    blocked.length === 1
      ? blocked[0]
      : blocked.length === 2
        ? `${blocked[0]} or ${blocked[1]}`
        : `${blocked.slice(0, -1).join(', ')}, or ${blocked[blocked.length - 1]}`;
  return `Browsers cannot paste ${list} files from the clipboard — use Drag & Drop or the file picker for those.`;
}

function makeNamedFile(blob: Blob, prefix: string, index: number): File {
  const type = blob.type || 'image/png';
  const ext = type.includes('jpeg') || type.includes('jpg') || type.includes('pjpeg') || type.includes('jfif')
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

export async function readFilesFromClipboardButton(
  accepts: UploadAcceptKind[],
  prefix = 'pasted'
): Promise<{ files: File[]; notice: string | null }> {
  const clip = typeof navigator !== 'undefined' ? navigator.clipboard : undefined;
  if (!clip || typeof clip.read !== 'function') {
    return {
      files: [],
      notice:
        'This browser does not allow a Paste button for files. Press Ctrl+V (Cmd+V on Mac) or use Drag & Drop. ' +
        buildUnsupportedPasteNote(accepts),
    };
  }
  try {
    const items = await clip.read();
    const files: File[] = [];
    let sawUnsupported = false;
    for (const item of items) {
      const imgType = item.types.find((t) => t.startsWith('image/'));
      if (imgType && accepts.includes('images')) {
        const blob = await item.getType(imgType);
        files.push(makeNamedFile(blob, prefix, files.length));
        continue;
      }
      if (item.types.some((t) => t.startsWith('video/') || t === 'application/pdf' || t.includes('zip'))) {
        sawUnsupported = true;
      }
    }
    if (files.length === 0) {
      return {
        files: [],
        notice: sawUnsupported
          ? buildUnsupportedPasteNote(accepts)
          : accepts.includes('images')
            ? 'No image found on the clipboard. Copy a photo first, or drag & drop / pick a file.'
            : buildUnsupportedPasteNote(accepts),
      };
    }
    return {
      files,
      notice: sawUnsupported ? buildUnsupportedPasteNote(accepts) : null,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : '';
    return {
      files: [],
      notice: msg.toLowerCase().includes('denied') || msg.toLowerCase().includes('permission')
        ? 'Clipboard permission was blocked. Press Ctrl+V (Cmd+V on Mac) or drag & drop instead.'
        : 'Could not read clipboard image. Press Ctrl+V (Cmd+V on Mac) or drag & drop instead.',
    };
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
