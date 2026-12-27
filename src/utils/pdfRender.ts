/**
 * Pure-browser PDF page renderer backed by locally bundled pdfjs-dist worker.
 * Converts every page of a PDF file into a JPEG Blob so FaceNest can preview and
 * run face detection on PDF pages without any server or Python backend.
 */
import * as pdfjsLib from 'pdfjs-dist';
import { publicAssetUrl } from './assetUrl';

pdfjsLib.GlobalWorkerOptions.workerSrc = publicAssetUrl('pdfjs/pdf.worker.min.mjs');

export interface RenderedPdfPage {
  sourcePdfName: string;
  pageNumber: number;
  totalPages: number;
  name: string;
  width: number;
  height: number;
  blob: Blob;
}

export async function renderPdfToPages(
  file: File,
  options: {
    scale?: number;
    maxDim?: number;
    jpegQuality?: number;
    pageNumbers?: number[];
    onProgress?: (page: number, total: number) => void;
    shouldCancel?: () => boolean;
  } = {}
): Promise<RenderedPdfPage[]> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const loadingTask = pdfjsLib.getDocument({ data: bytes, useWorkerFetch: false });
  const pdf = await loadingTask.promise;
  const totalPages = pdf.numPages;
  const targetScale = options.scale ?? 1.5;
  const maxDim = options.maxDim ?? 1280;
  const quality = options.jpegQuality ?? 0.86;
  const baseName = file.name.replace(/\.pdf$/i, '') || 'document';
  const targetPages =
    options.pageNumbers && options.pageNumbers.length > 0
      ? Array.from(new Set(options.pageNumbers.filter((n) => n >= 1 && n <= totalPages))).sort((a, b) => a - b)
      : Array.from({ length: totalPages }, (_, i) => i + 1);

  const pages: RenderedPdfPage[] = [];
  try {
    for (let i = 0; i < targetPages.length; i++) {
      if (options.shouldCancel?.()) break;
      const pageNum = targetPages[i];
      const page = await pdf.getPage(pageNum);
      const rawViewport = page.getViewport({ scale: targetScale });
      const fit = Math.min(1, maxDim / Math.max(rawViewport.width || 1, rawViewport.height || 1));
      const viewport = page.getViewport({ scale: targetScale * fit });

      const canvas = document.createElement('canvas');
      try {
        canvas.width = Math.max(1, Math.round(viewport.width));
        canvas.height = Math.max(1, Math.round(viewport.height));
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas 2D context unavailable for PDF rendering.');
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        await page.render({ canvasContext: ctx, viewport, canvas }).promise;

        const blob = await new Promise<Blob | null>((resolve) =>
          canvas.toBlob((b) => resolve(b), 'image/jpeg', quality)
        );
        if (blob) {
          pages.push({
            sourcePdfName: file.name,
            pageNumber: pageNum,
            totalPages,
            name: `${baseName}_page_${String(pageNum).padStart(3, '0')}.jpg`,
            width: canvas.width,
            height: canvas.height,
            blob,
          });
        }
      } finally {
        canvas.width = 0;
        canvas.height = 0;
      }
      page.cleanup();
      options.onProgress?.(i + 1, targetPages.length);
    }
  } finally {
    await loadingTask.destroy();
  }
  return pages;
}
