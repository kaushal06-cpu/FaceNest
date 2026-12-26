import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  AlertTriangle,
  Check,
  Download,
  Film,
  FileText,
  FolderOpen,
  Images,
  Loader2,
  Play,
  Plus,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Trash2,
  UserPlus,
  X,
} from 'lucide-react';
import { sanitizeFolderName } from '../engine/facenestEngine';
import {
  analyzeBlobWithSlot,
  ensureFindPeopleWorkerPool,
  type SpeedProfile,
} from '../utils/browserFaceClient';
import {
  createZipBlob,
  formatBytes,
  isImageFile,
  isPdfFile,
  isVideoFile,
  sanitizeFilename,
  streamBrowserVideoFrames,
  triggerBlobDownload,
} from '../utils/browserMedia';
import {
  applyPersonFeedback,
  assessFaceQuality,
  buildFindPeopleCsv,
  categorizeFindResults,
  computeVideoTimeRanges,
  DEFAULT_FIND_CONFIDENT_THRESHOLD,
  DEFAULT_FIND_POSSIBLE_THRESHOLD,
  formatTimecode,
  rematchAllSources,
  type FindDetectedFace,
  type FindMatchEntry,
  type FindPerson,
  type FindPersonRef,
  type FindSearchSourceItem,
} from '../utils/findPeopleEngine';
import {
  clearSavedFindPeople,
  loadSavedFindPeople,
  saveFindPeople,
} from '../utils/findPeopleStorage';
import { renderPdfToPages } from '../utils/pdfRender';
import { makeFaceCropDataUrl, normalizeBbox } from '../utils/previewUtils';
import { ProgressPanel } from './ProgressPanel';

interface QueuedSearchFile {
  id: string;
  file: File;
  relPath: string;
  kind: 'image' | 'pdf' | 'video';
}

interface PendingRefPicker {
  personId: string;
  personName: string;
  file: File;
  previewUrl: string;
  faces: FindDetectedFace[];
}

interface ScannedSourceRecord {
  sourceItem: FindSearchSourceItem;
  faces: FindDetectedFace[];
}

function FaceBoxOverlay({
  bboxNorm,
  label,
}: {
  bboxNorm: [number, number, number, number];
  label?: string;
}) {
  const [x1, y1, x2, y2] = bboxNorm;
  const left = Math.max(0, Math.min(100, x1 * 100));
  const top = Math.max(0, Math.min(100, y1 * 100));
  const width = Math.max(2, Math.min(100 - left, (x2 - x1) * 100));
  const height = Math.max(2, Math.min(100 - top, (y2 - y1) * 100));
  return (
    <div
      className="absolute border-2 border-[var(--fn-accent)] pointer-events-none shadow-[0_0_0_1px_rgba(0,0,0,0.45)]"
      style={{
        left: `${left}%`,
        top: `${top}%`,
        width: `${width}%`,
        height: `${height}%`,
      }}
    >
      {label && (
        <span className="absolute -top-5 left-0 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium px-1.5 py-0.5 whitespace-nowrap leading-none">
          {label}
        </span>
      )}
    </div>
  );
}

function normalizeDetectedFaces(
  rawFaces: Array<{
    bbox?: number[];
    bbox_norm?: [number, number, number, number];
    landmarks_5?: number[][];
    det_score: number;
    blur_score: number;
    face_size_px: number;
    embedding: number[];
  }>,
  imgWidth: number,
  imgHeight: number
): FindDetectedFace[] {
  return rawFaces.map((f, idx) => {
    const norm =
      f.bbox_norm && f.bbox_norm.length === 4
        ? f.bbox_norm
        : normalizeBbox(f.bbox, imgWidth || 1, imgHeight || 1) ?? [0, 0, 0, 0];
    return {
      faceIndex: idx,
      bboxNorm: norm,
      detScore: f.det_score,
      blurScore: f.blur_score,
      faceSizePx: f.face_size_px,
      landmarks_5: f.landmarks_5,
      embedding: f.embedding,
    };
  });
}

export function FindPeopleView() {
  const [people, setPeople] = useState<FindPerson[]>(() => loadSavedFindPeople());
  const [newPersonName, setNewPersonName] = useState('');
  const [pendingRefQueue, setPendingRefQueue] = useState<PendingRefPicker[]>([]);
  const [addingRefFor, setAddingRefFor] = useState<string | null>(null);

  const [queuedFiles, setQueuedFiles] = useState<QueuedSearchFile[]>([]);
  const [crowdTilesEnabled, setCrowdTilesEnabled] = useState(true);
  const [videoFps, setVideoFps] = useState<number>(2);
  const [speedProfile, setSpeedProfile] = useState<SpeedProfile>('fast');
  const [confidentThreshold, setConfidentThreshold] = useState<number>(
    DEFAULT_FIND_CONFIDENT_THRESHOLD
  );
  const [includePossibleInExport, setIncludePossibleInExport] = useState(false);

  const [isScanning, setIsScanning] = useState(false);
  const [scanProgress, setScanProgress] = useState<{
    label: string;
    message: string;
    done: number;
    total: number;
    elapsedSeconds: number;
    workerCount: number;
    totalThreads: number;
    crossOriginIsolated: boolean;
  } | null>(null);
  const cancelScanRef = useRef(false);

  const [scannedSources, setScannedSources] = useState<ScannedSourceRecord[]>([]);
  const [matchOverrides, setMatchOverrides] = useState<Map<string, 'confirmed' | 'rejected'>>(
    () => new Map()
  );
  const [sourcePreviewUrls, setSourcePreviewUrls] = useState<Map<string, string>>(
    () => new Map()
  );
  const sourceBlobsRef = useRef<Map<string, Blob>>(new Map());
  const videoFilesRef = useRef<Map<string, File>>(new Map());
  const previewUrlsToRevokeRef = useRef<string[]>([]);

  const [activeResultFilter, setActiveResultFilter] = useState<'all' | 'confident' | 'possible' | 'not-found'>('all');
  const [lightboxMatch, setLightboxMatch] = useState<FindMatchEntry | null>(null);
  const [videoPlayerState, setVideoPlayerState] = useState<{
    url: string;
    fileName: string;
    startSeconds: number;
    personName: string;
  } | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const [isExporting, setIsExporting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const newRefInputRef = useRef<HTMLInputElement | null>(null);
  const addMoreRefInputRef = useRef<HTMLInputElement | null>(null);
  const addMoreTargetIdRef = useRef<string | null>(null);
  const photosInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const pdfsInputRef = useRef<HTMLInputElement | null>(null);
  const videosInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    saveFindPeople(people);
  }, [people]);

  useEffect(() => {
    return () => {
      for (const u of previewUrlsToRevokeRef.current) {
        URL.revokeObjectURL(u);
      }
      previewUrlsToRevokeRef.current = [];
    };
  }, []);

  const currentRefPicker = pendingRefQueue[0] ?? null;

  const matches = useMemo(() => {
    if (scannedSources.length === 0 || people.length === 0) return [];
    const possibleThresh = Math.max(
      0.28,
      Math.min(DEFAULT_FIND_POSSIBLE_THRESHOLD, confidentThreshold - 0.14)
    );
    return rematchAllSources(scannedSources, people, {
      confidentThreshold,
      possibleThreshold: possibleThresh,
      overrides: matchOverrides,
    });
  }, [scannedSources, people, confidentThreshold, matchOverrides]);

  const { confidentByPerson, possibleByPerson, notFoundPeople } = useMemo(
    () => categorizeFindResults(people, matches),
    [people, matches]
  );

  const queueStats = useMemo(() => {
    let images = 0;
    let pdfs = 0;
    let videos = 0;
    let bytes = 0;
    for (const q of queuedFiles) {
      bytes += q.file.size;
      if (q.kind === 'image') images += 1;
      else if (q.kind === 'pdf') pdfs += 1;
      else videos += 1;
    }
    return { images, pdfs, videos, total: queuedFiles.length, bytes };
  }, [queuedFiles]);

  const totalConfidentCount = useMemo(() => {
    let n = 0;
    for (const list of confidentByPerson.values()) n += list.length;
    return n;
  }, [confidentByPerson]);

  const totalPossibleCount = useMemo(() => {
    let n = 0;
    for (const list of possibleByPerson.values()) n += list.length;
    return n;
  }, [possibleByPerson]);

  const buildRefFromFace = async (
    file: File,
    face: FindDetectedFace
  ): Promise<FindPersonRef> => {
    const quality = assessFaceQuality(face);
    let cropDataUrl: string | undefined;
    try {
      cropDataUrl = await makeFaceCropDataUrl(file, face.bboxNorm, 160, 0.78);
    } catch {
      cropDataUrl = undefined;
    }
    return {
      id: `ref_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`,
      fileName: file.name,
      cropDataUrl,
      embedding: face.embedding,
      bboxNorm: face.bboxNorm,
      blurScore: face.blurScore,
      faceSizePx: face.faceSizePx,
      detScore: face.detScore,
      isBlurry: quality.isBlurry,
      isSmall: quality.isSmall,
      isSide: quality.isSide,
      warnings: quality.warnings,
    };
  };

  const attachReferenceFiles = async (personId: string, personName: string, files: File[]) => {
    const valid = files.filter((f) => isImageFile(f));
    if (valid.length === 0) {
      setError('Please pick image files (JPG, PNG, WEBP, or HEIC) for reference photos.');
      return;
    }
    setError(null);
    setAddingRefFor(personId);
    try {
      const pool = await ensureFindPeopleWorkerPool('responsive', 'mbf');
      const slot = pool.slots[0];
      const addedRefs: FindPersonRef[] = [];
      const pickersToShow: PendingRefPicker[] = [];
      let noFaceCount = 0;
      let blurryWarnCount = 0;

      for (const file of valid) {
        const res = await analyzeBlobWithSlot(slot, file, {
          name: file.name,
          inputSize: 640,
          maxDecodeSide: 1280,
          crowdMode: false,
          detScoreThreshold: 0.4,
          retryCloseup: true,
          useCache: true,
        });
        const detected = normalizeDetectedFaces(res.faces, res.width, res.height);
        if (detected.length === 0) {
          noFaceCount += 1;
          continue;
        }
        if (detected.length === 1) {
          const refObj = await buildRefFromFace(file, detected[0]);
          if (refObj.warnings.length > 0) blurryWarnCount += 1;
          addedRefs.push(refObj);
        } else {
          const previewUrl = URL.createObjectURL(file);
          previewUrlsToRevokeRef.current.push(previewUrl);
          pickersToShow.push({
            personId,
            personName,
            file,
            previewUrl,
            faces: detected,
          });
        }
      }

      if (addedRefs.length > 0) {
        setPeople((prev) =>
          prev.map((p) =>
            p.id === personId
              ? { ...p, references: [...p.references, ...addedRefs] }
              : p
          )
        );
      }
      if (pickersToShow.length > 0) {
        setPendingRefQueue((prev) => [...prev, ...pickersToShow]);
      }

      const msgs: string[] = [];
      if (addedRefs.length > 0) msgs.push(`Added ${addedRefs.length} reference photo(s) to "${personName}".`);
      if (pickersToShow.length > 0) msgs.push(`${pickersToShow.length} photo(s) have multiple faces — tap the right face.`);
      if (blurryWarnCount > 0) msgs.push(`${blurryWarnCount} reference(s) look blurry/small/side — consider adding a sharper front shot.`);
      if (noFaceCount > 0) msgs.push(`No face found in ${noFaceCount} photo(s).`);
      if (msgs.length > 0) setNotice(msgs.join(' '));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not analyze reference photo(s).');
    } finally {
      setAddingRefFor(null);
    }
  };

  const handleAddPerson = async (files?: File[]) => {
    const trimmed = newPersonName.trim();
    if (!trimmed) {
      setError('Enter a name before adding a person.');
      return;
    }
    const existing = people.find((p) => p.name.toLowerCase() === trimmed.toLowerCase());
    const targetPerson: FindPerson = existing ?? {
      id: `person_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      name: trimmed,
      references: [],
      confirmedEmbeddings: [],
      rejectedEmbeddings: [],
      createdAt: Date.now(),
    };
    if (!existing) {
      setPeople((prev) => [...prev, targetPerson]);
    }
    setNewPersonName('');
    setError(null);
    if (files && files.length > 0) {
      await attachReferenceFiles(targetPerson.id, targetPerson.name, files);
    } else {
      setNotice(`Added "${targetPerson.name}". Now add 1 or more reference photos.`);
    }
  };

  const handleSelectPickerFace = async (picker: PendingRefPicker, face: FindDetectedFace) => {
    try {
      const refObj = await buildRefFromFace(picker.file, face);
      setPeople((prev) =>
        prev.map((p) =>
          p.id === picker.personId
            ? { ...p, references: [...p.references, refObj] }
            : p
        )
      );
      if (refObj.warnings.length > 0) {
        setNotice(`Added face to "${picker.personName}" with warning: ${refObj.warnings[0]}`);
      } else {
        setNotice(`Added selected face to "${picker.personName}".`);
      }
    } finally {
      URL.revokeObjectURL(picker.previewUrl);
      setPendingRefQueue((prev) => prev.slice(1));
    }
  };

  const handleSkipPicker = (picker: PendingRefPicker) => {
    URL.revokeObjectURL(picker.previewUrl);
    setPendingRefQueue((prev) => prev.slice(1));
  };

  const appendSearchFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const incoming: QueuedSearchFile[] = [];
    for (const file of Array.from(fileList)) {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      if (rel.includes('FaceNest_Sorted')) continue;
      if (isImageFile(file)) {
        incoming.push({
          id: `q_img_${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`,
          file,
          relPath: rel,
          kind: 'image',
        });
      } else if (isPdfFile(file)) {
        incoming.push({
          id: `q_pdf_${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`,
          file,
          relPath: rel,
          kind: 'pdf',
        });
      } else if (isVideoFile(file)) {
        incoming.push({
          id: `q_vid_${file.name}_${file.size}_${file.lastModified}_${Math.random().toString(36).slice(2, 6)}`,
          file,
          relPath: rel,
          kind: 'video',
        });
      }
    }
    if (incoming.length === 0) {
      setNotice('No supported images, PDFs, or videos found in that selection.');
      return;
    }
    setQueuedFiles((prev) => {
      const existingKeys = new Set(prev.map((q) => `${q.relPath}|${q.file.size}|${q.file.lastModified}`));
      const deduped = incoming.filter(
        (q) => !existingKeys.has(`${q.relPath}|${q.file.size}|${q.file.lastModified}`)
      );
      if (deduped.length > 0) {
        setNotice(`Added ${deduped.length} item(s) to search queue.`);
      }
      return [...prev, ...deduped];
    });
  };

  const resetPreviousScanPreviews = () => {
    for (const url of sourcePreviewUrls.values()) {
      URL.revokeObjectURL(url);
    }
    setSourcePreviewUrls(new Map());
    sourceBlobsRef.current = new Map();
    videoFilesRef.current = new Map();
    setScannedSources([]);
    setMatchOverrides(new Map());
    setLightboxMatch(null);
  };

  const handleStartSearch = async () => {
    const readyPeople = people.filter(
      (p) => p.references.length > 0 || p.confirmedEmbeddings.length > 0
    );
    if (readyPeople.length === 0) {
      setError('Add at least one person with a reference photo first.');
      return;
    }
    if (queuedFiles.length === 0) {
      setError('Add images, a folder, PDFs, or videos to search in.');
      return;
    }

    setError(null);
    setNotice(null);
    cancelScanRef.current = false;
    setIsScanning(true);
    resetPreviousScanPreviews();

    const startMs = performance.now();
    const collectedSources: ScannedSourceRecord[] = [];
    const nextPreviewUrls = new Map<string, string>();
    const nextBlobs = new Map<string, Blob>();
    const nextVideoFiles = new Map<string, File>();

    const trackBlob = (id: string, blob: Blob, makeUrl: boolean) => {
      nextBlobs.set(id, blob);
      if (makeUrl) {
        const u = URL.createObjectURL(blob);
        nextPreviewUrls.set(id, u);
        previewUrlsToRevokeRef.current.push(u);
      }
    };

    try {
      setScanProgress({
        label: 'Starting face scanner',
        message: 'Loading on-device recognition model...',
        done: 0,
        total: queuedFiles.length,
        elapsedSeconds: 0,
        workerCount: 1,
        totalThreads: 1,
        crossOriginIsolated: Boolean(self.crossOriginIsolated),
      });

      const pool = await ensureFindPeopleWorkerPool(speedProfile, 'mbf');
      const { slots } = pool;

      // Expand PDFs & prepare work list (keeping videos streamed one-by-one for flat RAM)
      const imageFiles = queuedFiles.filter((q) => q.kind === 'image');
      const pdfFiles = queuedFiles.filter((q) => q.kind === 'pdf');
      const videoFiles = queuedFiles.filter((q) => q.kind === 'video');

      let totalUnits = imageFiles.length + pdfFiles.length + videoFiles.length;
      let doneUnits = 0;

      // 1. Scan images in parallel across the worker pool with optional overlapping crowd tiles
      let imgIdx = 0;
      const runImageWorker = async (slot: typeof slots[number]) => {
        while (imgIdx < imageFiles.length && !cancelScanRef.current) {
          const item = imageFiles[imgIdx++];
          try {
            const res = await analyzeBlobWithSlot(slot, item.file, {
              name: item.file.name,
              inputSize: crowdTilesEnabled ? 640 : 640,
              maxDecodeSide: crowdTilesEnabled ? 2400 : 1280,
              crowdMode: crowdTilesEnabled,
              detScoreThreshold: crowdTilesEnabled ? 0.38 : 0.44,
              retryCloseup: true,
              speedProfile,
              useCache: true,
            });
            const detected = normalizeDetectedFaces(res.faces, res.width, res.height);
            const sourceItem: FindSearchSourceItem = {
              id: item.id,
              sourceKind: 'image',
              fileName: item.file.name,
              relPath: item.relPath,
            };
            collectedSources.push({ sourceItem, faces: detected });
            trackBlob(item.id, item.file, true);
          } catch {
            // Skip unreadable image without aborting batch
          } finally {
            doneUnits += 1;
            setScanProgress({
              label: 'Scanning photos',
              message: `${item.file.name} (${doneUnits}/${totalUnits})`,
              done: doneUnits,
              total: totalUnits,
              elapsedSeconds: (performance.now() - startMs) / 1000,
              workerCount: slots.length,
              totalThreads: pool.totalThreads,
              crossOriginIsolated: pool.crossOriginIsolated,
            });
          }
        }
      };

      await Promise.all(slots.map((s) => runImageWorker(s)));

      // 2. Render and scan EVERY page of each PDF
      for (const pdfItem of pdfFiles) {
        if (cancelScanRef.current) break;
        setScanProgress({
          label: 'Reading PDF',
          message: `Rendering pages from ${pdfItem.file.name}...`,
          done: doneUnits,
          total: totalUnits,
          elapsedSeconds: (performance.now() - startMs) / 1000,
          workerCount: slots.length,
          totalThreads: pool.totalThreads,
          crossOriginIsolated: pool.crossOriginIsolated,
        });
        try {
          const pages = await renderPdfToPages(pdfItem.file, {
            scale: 1.5,
            maxDim: crowdTilesEnabled ? 1800 : 1400,
            shouldCancel: () => cancelScanRef.current,
          });
          totalUnits += Math.max(0, pages.length - 1);
          let pIdx = 0;
          const runPdfWorker = async (slot: typeof slots[number]) => {
            while (pIdx < pages.length && !cancelScanRef.current) {
              const page = pages[pIdx++];
              const pageId = `${pdfItem.id}_p${page.pageNumber}`;
              const res = await analyzeBlobWithSlot(slot, page.blob, {
                name: page.name,
                inputSize: 640,
                maxDecodeSide: crowdTilesEnabled ? 1800 : 1400,
                crowdMode: crowdTilesEnabled,
                detScoreThreshold: 0.4,
                retryCloseup: true,
                speedProfile,
                useCache: true,
              });
              const detected = normalizeDetectedFaces(res.faces, res.width || page.width, res.height || page.height);
              collectedSources.push({
                sourceItem: {
                  id: pageId,
                  sourceKind: 'pdf-page',
                  fileName: page.name,
                  relPath: pdfItem.relPath,
                  pageNumber: page.pageNumber,
                  totalPages: page.totalPages,
                },
                faces: detected,
              });
              trackBlob(pageId, page.blob, true);
              doneUnits += 1;
              setScanProgress({
                label: 'Scanning PDF pages',
                message: `${pdfItem.file.name} · Page ${page.pageNumber}/${page.totalPages}`,
                done: doneUnits,
                total: totalUnits,
                elapsedSeconds: (performance.now() - startMs) / 1000,
                workerCount: slots.length,
                totalThreads: pool.totalThreads,
                crossOriginIsolated: pool.crossOriginIsolated,
              });
            }
          };
          await Promise.all(slots.map((s) => runPdfWorker(s)));
        } catch {
          doneUnits += 1;
        }
      }

      // 3. Stream each video at the selected fps (2 fps default, 4 fps dense, 1 fps fast)
      for (const vidItem of videoFiles) {
        if (cancelScanRef.current) break;
        nextVideoFiles.set(vidItem.id, vidItem.file);
        let frameRoundRobin = 0;
        let framesDone = 0;
        let durationSec = 0;

        try {
          const streamRes = await streamBrowserVideoFrames(vidItem.file, {
            mode: 'fps',
            fps: videoFps,
            maxEdge: crowdTilesEnabled ? 1280 : 960,
            jpegQuality: 0.82,
            shouldCancel: () => cancelScanRef.current,
            onFrame: async (frame, doneFrame, expectedFrames) => {
              const slot = slots[frameRoundRobin % slots.length];
              frameRoundRobin += 1;
              const frameId = `${vidItem.id}_t${Math.round(frame.timestampSeconds * 100)}`;
              const res = await analyzeBlobWithSlot(slot, frame.blob, {
                name: `${vidItem.file.name}_${formatTimecode(frame.timestampSeconds)}`,
                inputSize: 640,
                maxDecodeSide: 1280,
                crowdMode: false,
                detScoreThreshold: 0.42,
                retryCloseup: false,
                speedProfile,
                useCache: false,
              });
              const detected = normalizeDetectedFaces(res.faces, res.width, res.height);
              collectedSources.push({
                sourceItem: {
                  id: frameId,
                  sourceKind: 'video-frame',
                  fileName: `${sanitizeFilename(vidItem.file.name.replace(/\.[^.]+$/, ''))}_${formatTimecode(frame.timestampSeconds).replace(/:/g, '-')}.jpg`,
                  relPath: vidItem.relPath,
                  videoId: vidItem.id,
                  videoFileName: vidItem.file.name,
                  timestampSeconds: frame.timestampSeconds,
                },
                faces: detected,
              });
              // Only allocate preview URL / keep blob in memory for frames that actually contain faces
              if (detected.length > 0) {
                trackBlob(frameId, frame.blob, true);
              }
              framesDone = doneFrame;
              if (framesDone === 1 || framesDone % 4 === 0 || doneFrame === expectedFrames) {
                setScanProgress({
                  label: 'Scanning video',
                  message: `${vidItem.file.name} · ${formatTimecode(frame.timestampSeconds)} (${doneFrame}/${expectedFrames} frames @ ${videoFps} fps)`,
                  done: doneUnits,
                  total: totalUnits,
                  elapsedSeconds: (performance.now() - startMs) / 1000,
                  workerCount: slots.length,
                  totalThreads: pool.totalThreads,
                  crossOriginIsolated: pool.crossOriginIsolated,
                });
              }
            },
          });
          durationSec = streamRes.durationSeconds;
          for (const rec of collectedSources) {
            if (rec.sourceItem.videoId === vidItem.id) {
              rec.sourceItem.durationSeconds = durationSec;
            }
          }
        } catch {
          // continue to next video
        } finally {
          doneUnits += 1;
        }
      }

      sourceBlobsRef.current = nextBlobs;
      videoFilesRef.current = nextVideoFiles;
      setSourcePreviewUrls(nextPreviewUrls);
      setScannedSources(collectedSources);

      const elapsedSec = (performance.now() - startMs) / 1000;
      const totalFacesFound = collectedSources.reduce((s, r) => s + r.faces.length, 0);
      setScanProgress({
        label: cancelScanRef.current ? 'Stopped' : 'Search complete',
        message: `Scanned ${collectedSources.length} image(s)/page(s)/frame(s) (${totalFacesFound} faces) in ${elapsedSec.toFixed(1)}s`,
        done: totalUnits,
        total: totalUnits,
        elapsedSeconds: elapsedSec,
        workerCount: slots.length,
        totalThreads: pool.totalThreads,
        crossOriginIsolated: pool.crossOriginIsolated,
      });
      setNotice(
        `Finished searching ${collectedSources.length} item(s) across ${totalFacesFound} detected faces in ${elapsedSec.toFixed(1)}s on-device.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Find People scan failed.');
    } finally {
      setIsScanning(false);
    }
  };

  const handleFeedback = (match: FindMatchEntry, decision: 'confirmed' | 'rejected') => {
    setMatchOverrides((prev) => {
      const next = new Map(prev);
      next.set(match.id, decision);
      return next;
    });
    setPeople((prev) =>
      prev.map((p) =>
        p.id === match.personId
          ? applyPersonFeedback(p, match.embedding, decision)
          : p
      )
    );
    setNotice(
      decision === 'confirmed'
        ? 'Confirmed match and learned it for future scans.'
        : 'Rejected match and saved feedback so similar false positives are penalized.'
    );
  };

  const handleJumpToVideoRange = (videoId: string, videoFileName: string, startSeconds: number, personName: string) => {
    const file = videoFilesRef.current.get(videoId);
    if (!file) {
      setError('Original video file is no longer in memory — reselect it to jump playback.');
      return;
    }
    if (videoPlayerState?.url) {
      URL.revokeObjectURL(videoPlayerState.url);
    }
    const url = URL.createObjectURL(file);
    setVideoPlayerState({ url, fileName: videoFileName, startSeconds, personName });
  };

  const handleExportZip = async () => {
    if (matches.length === 0) return;
    setIsExporting(true);
    try {
      const entries: Array<{ name: string; data: Uint8Array }> = [];
      const usedPerFolder = new Map<string, Set<string>>();

      for (const person of people) {
        const conf = confidentByPerson.get(person.id) ?? [];
        const poss = includePossibleInExport ? possibleByPerson.get(person.id) ?? [] : [];
        const allForPerson = [...conf, ...poss];
        if (allForPerson.length === 0) continue;

        const baseFolder = sanitizeFolderName(person.name);
        for (const m of allForPerson) {
          const blob = sourceBlobsRef.current.get(m.sourceItem.id);
          if (!blob || blob.size === 0) continue;
          const folder = m.status === 'possible' ? `${baseFolder}/Possible` : baseFolder;
          const used = usedPerFolder.get(folder) ?? new Set<string>();
          usedPerFolder.set(folder, used);

          let nm = m.sourceItem.fileName;
          let counter = 1;
          while (used.has(nm.toLowerCase())) {
            const dot = m.sourceItem.fileName.lastIndexOf('.');
            nm =
              dot >= 0
                ? `${m.sourceItem.fileName.slice(0, dot)}_${counter}${m.sourceItem.fileName.slice(dot)}`
                : `${m.sourceItem.fileName}_${counter}`;
            counter += 1;
          }
          used.add(nm.toLowerCase());
          entries.push({
            name: `${folder}/${nm}`,
            data: new Uint8Array(await blob.arrayBuffer()),
          });
        }
      }

      const csvText = buildFindPeopleCsv(matches, people, includePossibleInExport);
      entries.push({
        name: 'matches.csv',
        data: new TextEncoder().encode(csvText),
      });

      const zipBlob = createZipBlob(entries);
      triggerBlobDownload(zipBlob, 'FaceNest_Find_People.zip');
      setNotice(`Exported ${entries.length - 1} matched file(s) plus matches.csv.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'ZIP export failed.');
    } finally {
      setIsExporting(false);
    }
  };

  return (
    <div className="space-y-8">
      <div className="space-y-2 max-w-2xl">
        <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
          On-device search
        </p>
        <h1 className="fn-serif text-3xl sm:text-4xl font-medium tracking-tight">
          Find People
        </h1>
        <p className="text-sm text-[var(--fn-muted)] leading-relaxed">
          Add reference photos for specific people, then search across photos, folders, PDFs, and videos together — completely privately on your device.
        </p>
      </div>

      {error && (
        <div className="border-l-2 border-[var(--fn-accent)] bg-[var(--fn-surface)] px-4 py-3 text-sm">
          {error}
        </div>
      )}
      {notice && (
        <div className="border-l-2 border-[#2E7D4F] bg-[var(--fn-surface)] px-4 py-3 text-sm">
          {notice}
        </div>
      )}

      {/* 1. Target People */}
      <section className="fn-card p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="fn-serif text-xl font-medium">1. People to find</h2>
            <p className="text-xs text-[var(--fn-muted)]">
              Add any number of people with 1 or more reference photos. If a photo has several faces, you&apos;ll tap the right one.
            </p>
          </div>
          {people.length > 0 && (
            <button
              type="button"
              onClick={() => {
                clearSavedFindPeople();
                setPeople([]);
                setNotice('Cleared saved target people.');
              }}
              className="text-xs text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
            >
              Clear all people
            </button>
          )}
        </div>

        <div className="flex flex-col sm:flex-row gap-2.5">
          <input
            type="text"
            value={newPersonName}
            onChange={(e) => setNewPersonName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && newPersonName.trim()) {
                newRefInputRef.current?.click();
              }
            }}
            placeholder="Person's name (e.g. Priya, Grandpa, Arjun)"
            className="flex-1 px-3 py-2.5 bg-[var(--fn-bg)] border border-[var(--fn-border)] text-sm focus:outline-none focus:border-[var(--fn-accent)]"
          />
          <input
            ref={newRefInputRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            className="hidden"
            onChange={(e: ChangeEvent<HTMLInputElement>) => {
              const list = e.target.files ? Array.from(e.target.files) : [];
              e.target.value = '';
              if (list.length > 0) void handleAddPerson(list);
            }}
          />
          <input
            ref={addMoreRefInputRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            className="hidden"
            onChange={(e: ChangeEvent<HTMLInputElement>) => {
              const list = e.target.files ? Array.from(e.target.files) : [];
              e.target.value = '';
              const pid = addMoreTargetIdRef.current;
              const target = people.find((p) => p.id === pid);
              if (target && list.length > 0) {
                void attachReferenceFiles(target.id, target.name, list);
              }
            }}
          />
          <button
            type="button"
            disabled={!newPersonName.trim() || addingRefFor !== null}
            onClick={() => newRefInputRef.current?.click()}
            className="px-4 py-2.5 min-h-[44px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
          >
            {addingRefFor !== null ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <UserPlus className="w-3.5 h-3.5" />}
            Add with photo(s)
          </button>
        </div>

        {people.length > 0 && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
            {people.map((person) => {
              const hasWarning = person.references.some((r) => r.warnings.length > 0);
              const learnedCount = person.confirmedEmbeddings.length + person.rejectedEmbeddings.length;
              return (
                <div
                  key={person.id}
                  className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3.5 space-y-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="fn-serif text-lg font-medium truncate">{person.name}</h3>
                      <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                        {person.references.length} reference{person.references.length === 1 ? '' : 's'}
                        {learnedCount > 0
                          ? ` · +${person.confirmedEmbeddings.length} / −${person.rejectedEmbeddings.length} learned`
                          : ''}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setPeople((prev) => prev.filter((p) => p.id !== person.id))}
                      aria-label={`Remove ${person.name}`}
                      className="p-1 text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {person.references.map((ref) => (
                      <div key={ref.id} className="relative group">
                        <div
                          className={`w-14 h-14 overflow-hidden border bg-[var(--fn-card)] ${
                            ref.warnings.length > 0 ? 'border-amber-500 border-2' : 'border-[var(--fn-border)]'
                          }`}
                          title={ref.warnings.length > 0 ? ref.warnings.join(' ') : ref.fileName}
                        >
                          {ref.cropDataUrl ? (
                            <img src={ref.cropDataUrl} alt={person.name} className="w-full h-full object-cover" />
                          ) : (
                            <div className="w-full h-full flex items-center justify-center text-[10px] text-[var(--fn-muted)]">
                              Ref
                            </div>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            setPeople((prev) =>
                              prev.map((p) =>
                                p.id === person.id
                                  ? { ...p, references: p.references.filter((r) => r.id !== ref.id) }
                                  : p
                              )
                            )
                          }
                          aria-label="Remove reference photo"
                          className="absolute -top-1.5 -right-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] rounded-full p-0.5 opacity-0 group-hover:opacity-100 fn-transition cursor-pointer"
                        >
                          <X className="w-2.5 h-2.5" />
                        </button>
                      </div>
                    ))}

                    <button
                      type="button"
                      disabled={addingRefFor === person.id}
                      onClick={() => {
                        addMoreTargetIdRef.current = person.id;
                        addMoreRefInputRef.current?.click();
                      }}
                      className="w-14 h-14 border border-dashed border-[var(--fn-border)] hover:border-[var(--fn-accent)] flex flex-col items-center justify-center gap-0.5 text-[10px] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                    >
                      {addingRefFor === person.id ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Plus className="w-3.5 h-3.5" />
                      )}
                      Add
                    </button>
                  </div>

                  {hasWarning && (
                    <p className="text-[11px] text-amber-700 dark:text-amber-400 flex items-start gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>
                        {person.references.find((r) => r.warnings.length > 0)?.warnings[0]}
                      </span>
                    </p>
                  )}

                  {learnedCount > 0 && (
                    <button
                      type="button"
                      onClick={() =>
                        setPeople((prev) =>
                          prev.map((p) =>
                            p.id === person.id
                              ? { ...p, confirmedEmbeddings: [], rejectedEmbeddings: [] }
                              : p
                          )
                        )
                      }
                      className="text-[11px] text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer"
                    >
                      Reset learned choices
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 2. Search In + Options */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 fn-card p-6 space-y-5">
          <div className="space-y-1">
            <h2 className="fn-serif text-xl font-medium">2. Search in</h2>
            <p className="text-xs text-[var(--fn-muted)]">
              Combine photos, entire folders, PDFs (every page), and videos (or video folders) in one search.
            </p>
          </div>

          <input
            ref={photosInputRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={folderInputRef}
            type="file"
            multiple
            webkitdirectory=""
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={pdfsInputRef}
            type="file"
            accept="application/pdf,.pdf"
            multiple
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={videosInputRef}
            type="file"
            accept="video/*,.mp4,.mov,.mkv,.avi,.webm,.m4v,.3gp"
            multiple
            className="hidden"
            onChange={(e) => {
              appendSearchFiles(e.target.files);
              e.target.value = '';
            }}
          />

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <button
              type="button"
              onClick={() => photosInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <Images className="w-4 h-4 text-[var(--fn-accent)]" />
              Photos
            </button>
            <button
              type="button"
              onClick={() => folderInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <FolderOpen className="w-4 h-4 text-[var(--fn-accent)]" />
              Folder
            </button>
            <button
              type="button"
              onClick={() => pdfsInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <FileText className="w-4 h-4 text-[var(--fn-accent)]" />
              PDFs
            </button>
            <button
              type="button"
              onClick={() => videosInputRef.current?.click()}
              className="px-3 py-3 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs font-medium flex flex-col items-center gap-1.5 cursor-pointer"
            >
              <Film className="w-4 h-4 text-[var(--fn-accent)]" />
              Videos
            </button>
          </div>

          {queueStats.total > 0 && (
            <div className="border border-[var(--fn-border)] bg-[var(--fn-surface)] p-3 flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums">
              <div className="flex flex-wrap gap-x-3 gap-y-1">
                <span><strong>{queueStats.images}</strong> photo(s)</span>
                <span><strong>{queueStats.pdfs}</strong> PDF(s)</span>
                <span><strong>{queueStats.videos}</strong> video(s)</span>
                <span className="text-[var(--fn-muted)]">({formatBytes(queueStats.bytes)})</span>
              </div>
              <button
                type="button"
                disabled={isScanning}
                onClick={() => setQueuedFiles([])}
                className="text-[var(--fn-muted)] hover:text-[var(--fn-accent)] cursor-pointer disabled:opacity-40"
              >
                Clear queue
              </button>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              disabled={isScanning || people.length === 0 || queuedFiles.length === 0}
              onClick={() => void handleStartSearch()}
              className="px-5 py-2.5 min-h-[44px] bg-[var(--fn-accent)] hover:bg-[var(--fn-accent-hover)] disabled:opacity-40 text-[var(--fn-accent-ink)] text-sm font-medium inline-flex items-center gap-2 cursor-pointer"
            >
              {isScanning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
              {isScanning ? 'Searching...' : 'Find people'}
            </button>
            {isScanning && (
              <button
                type="button"
                onClick={() => {
                  cancelScanRef.current = true;
                }}
                className="px-4 py-2.5 min-h-[44px] border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-xs font-medium cursor-pointer"
              >
                Stop
              </button>
            )}
          </div>

          {scanProgress && (
            <div className="space-y-2">
              <ProgressPanel
                label={scanProgress.label}
                message={scanProgress.message}
                done={scanProgress.done}
                total={scanProgress.total}
                elapsedSeconds={scanProgress.elapsedSeconds}
              />
              <p className="text-[11px] text-[var(--fn-muted)] tabular-nums">
                Workers: {scanProgress.workerCount} · Threads: {scanProgress.totalThreads}{' '}
                {scanProgress.crossOriginIsolated ? '(multi-threaded)' : '(single-threaded)'}
              </p>
            </div>
          )}
        </div>

        {/* Options Sidebar */}
        <aside className="lg:col-span-5 fn-card p-6 space-y-5">
          <div className="flex items-center gap-2 text-sm font-medium">
            <SlidersHorizontal className="w-4 h-4 text-[var(--fn-accent)]" />
            <span>Search options</span>
          </div>

          <label className="flex items-start gap-2.5 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={crowdTilesEnabled}
              onChange={(e) => setCrowdTilesEnabled(e.target.checked)}
              className="mt-0.5 accent-[var(--fn-accent)]"
            />
            <span>
              <span className="font-medium block">Scan big images in overlapping tiles</span>
              <span className="text-[var(--fn-muted)]">Detects small faces in large group photos and 100+ face crowds.</span>
            </span>
          </label>

          <div className="space-y-1.5">
            <label className="text-xs font-medium block">Video check rate</label>
            <div className="grid grid-cols-3 gap-1.5 text-[11px]">
              {[
                { fps: 1, label: '1 fps (fast)' },
                { fps: 2, label: '2 fps (default)' },
                { fps: 4, label: '4 fps (denser)' },
              ].map((opt) => (
                <button
                  key={opt.fps}
                  type="button"
                  onClick={() => setVideoFps(opt.fps)}
                  className={`py-2 border text-center cursor-pointer ${
                    videoFps === opt.fps
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)] font-medium'
                      : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-[var(--fn-muted)]">
              Use 4 fps to catch brief appearances; 2 fps balances speed and accuracy.
            </p>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-medium block">Speed mode</label>
            <div className="grid grid-cols-2 gap-1.5 text-[11px]">
              {(['fast', 'responsive'] as SpeedProfile[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setSpeedProfile(mode)}
                  className={`py-2 border capitalize cursor-pointer ${
                    speedProfile === mode
                      ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)] font-medium'
                      : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5 pt-2 border-t border-[var(--fn-border)]">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium">Confident match cutoff</span>
              <span className="fn-serif text-lg tabular-nums text-[var(--fn-accent)]">
                {confidentThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.35}
              max={0.75}
              step={0.01}
              value={confidentThreshold}
              onChange={(e) => setConfidentThreshold(Number(e.target.value))}
              className="w-full fn-range cursor-pointer"
            />
            <p className="text-[11px] text-[var(--fn-muted)]">
              Adjusts Confident vs Possible live without rescanning.
            </p>
          </div>
        </aside>
      </section>

      {/* 3. Results */}
      {scannedSources.length > 0 && (
        <section className="pt-6 border-t border-[var(--fn-border)] space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
            <div>
              <p className="text-[11px] uppercase tracking-[0.15em] text-[var(--fn-accent)] font-medium">
                Results
              </p>
              <h2 className="fn-serif text-2xl sm:text-3xl font-medium mt-1">
                {totalConfidentCount} confident · {totalPossibleCount} possible · {notFoundPeople.length} not found
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex items-center gap-1.5 text-xs cursor-pointer">
                <input
                  type="checkbox"
                  checked={includePossibleInExport}
                  onChange={(e) => setIncludePossibleInExport(e.target.checked)}
                  className="accent-[var(--fn-accent)]"
                />
                <span>Include Possible in export</span>
              </label>
              <button
                type="button"
                disabled={isExporting || (totalConfidentCount === 0 && (!includePossibleInExport || totalPossibleCount === 0))}
                onClick={() => void handleExportZip()}
                className="px-4 py-2.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
              >
                {isExporting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
                Export ZIP + CSV
              </button>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 text-xs">
            {[
              { id: 'all' as const, label: 'All people' },
              { id: 'confident' as const, label: `Confident (${totalConfidentCount})` },
              { id: 'possible' as const, label: `Possible (${totalPossibleCount})` },
              { id: 'not-found' as const, label: `Not found (${notFoundPeople.length})` },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveResultFilter(tab.id)}
                className={`px-3 py-1.5 border cursor-pointer ${
                  activeResultFilter === tab.id
                    ? 'border-[var(--fn-accent)] bg-[var(--fn-surface)] text-[var(--fn-accent)] font-medium'
                    : 'border-[var(--fn-border)] text-[var(--fn-muted)]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Not Found summary */}
          {(activeResultFilter === 'all' || activeResultFilter === 'not-found') && notFoundPeople.length > 0 && (
            <div className="fn-card p-4 space-y-2 border-l-2 border-[var(--fn-border)]">
              <p className="text-xs font-medium text-[var(--fn-muted)] uppercase tracking-[0.12em]">
                Not found ({notFoundPeople.length})
              </p>
              <div className="flex flex-wrap gap-2">
                {notFoundPeople.map((p) => (
                  <span key={p.id} className="px-2.5 py-1 border border-[var(--fn-border)] bg-[var(--fn-surface)] text-xs">
                    {p.name}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Person Albums */}
          {activeResultFilter !== 'not-found' && (
            <div className="space-y-6">
              {people.map((person) => {
                const confList = confidentByPerson.get(person.id) ?? [];
                const possList = possibleByPerson.get(person.id) ?? [];
                const visibleConf = activeResultFilter === 'possible' ? [] : confList;
                const visiblePoss = activeResultFilter === 'confident' ? [] : possList;
                if (visibleConf.length === 0 && visiblePoss.length === 0) return null;

                const ranges = computeVideoTimeRanges(
                  matches,
                  person.id,
                  Math.max(1.6, 2.5 / videoFps)
                );

                const renderMatchCard = (m: FindMatchEntry) => {
                  const url = sourcePreviewUrls.get(m.sourceItem.id);
                  const sourceLabel =
                    m.sourceItem.sourceKind === 'pdf-page'
                      ? `PDF p.${m.sourceItem.pageNumber}`
                      : m.sourceItem.sourceKind === 'video-frame'
                        ? `Video ${formatTimecode(m.sourceItem.timestampSeconds ?? 0)}`
                        : 'Photo';
                  return (
                    <div
                      key={m.id}
                      className={`border bg-[var(--fn-surface)] overflow-hidden flex flex-col ${
                        m.status === 'possible' ? 'border-amber-500/70' : 'border-[var(--fn-border)]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => setLightboxMatch(m)}
                        className="relative w-full bg-black/5 overflow-hidden cursor-pointer block text-left"
                      >
                        {url ? (
                          <div className="relative w-full">
                            <img src={url} alt={m.sourceItem.fileName} className="w-full h-auto block" loading="lazy" />
                            <FaceBoxOverlay bboxNorm={m.bboxNorm} label={`${(m.score * 100).toFixed(0)}%`} />
                          </div>
                        ) : (
                          <div className="aspect-[4/3] flex items-center justify-center text-xs text-[var(--fn-muted)]">
                            No preview
                          </div>
                        )}
                      </button>
                      <div className="p-2.5 space-y-1.5 text-[11px] flex-1 flex flex-col justify-between">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium truncate">{m.sourceItem.videoFileName ?? m.sourceItem.fileName}</span>
                            <span className="tabular-nums font-medium text-[var(--fn-accent)] shrink-0">
                              {(m.score * 100).toFixed(0)}%
                            </span>
                          </div>
                          <div className="flex flex-wrap gap-1 text-[10px] text-[var(--fn-muted)]">
                            <span>{sourceLabel}</span>
                            {m.status === 'confirmed' && <span className="text-[#2E7D4F] font-medium">· Confirmed</span>}
                            {m.reasonTags.map((tag) => (
                              <span key={tag}>· {tag}</span>
                            ))}
                          </div>
                        </div>
                        {m.status === 'possible' && (
                          <div className="flex gap-1.5 pt-1">
                            <button
                              type="button"
                              onClick={() => handleFeedback(m, 'confirmed')}
                              className="flex-1 py-1.5 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer"
                            >
                              <Check className="w-3 h-3" /> Confirm
                            </button>
                            <button
                              type="button"
                              onClick={() => handleFeedback(m, 'rejected')}
                              className="flex-1 py-1.5 border border-[var(--fn-border)] bg-[var(--fn-card)] hover:border-[var(--fn-accent)] text-[10px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer"
                            >
                              <X className="w-3 h-3" /> Reject
                            </button>
                          </div>
                        )}
                        {m.sourceItem.sourceKind === 'video-frame' && m.sourceItem.videoId && (
                          <button
                            type="button"
                            onClick={() =>
                              handleJumpToVideoRange(
                                m.sourceItem.videoId!,
                                m.sourceItem.videoFileName ?? m.sourceItem.fileName,
                                m.sourceItem.timestampSeconds ?? 0,
                                person.name
                              )
                            }
                            className="w-full py-1 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] text-[10px] inline-flex items-center justify-center gap-1 cursor-pointer"
                          >
                            <Play className="w-2.5 h-2.5" /> Jump to {formatTimecode(m.sourceItem.timestampSeconds ?? 0)}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                };

                return (
                  <div key={person.id} className="fn-card p-5 space-y-4">
                    <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[var(--fn-border)] pb-3">
                      <h3 className="fn-serif text-2xl font-medium">{person.name}</h3>
                      <span className="text-xs text-[var(--fn-muted)] tabular-nums">
                        {confList.length} confident · {possList.length} possible
                      </span>
                    </div>

                    {ranges.length > 0 && (
                      <div className="space-y-1.5">
                        <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                          Video appearances (tap to jump)
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {ranges.map((r, i) => (
                            <button
                              key={`${r.videoId}-${i}`}
                              type="button"
                              onClick={() =>
                                handleJumpToVideoRange(r.videoId, r.videoFileName, r.startSeconds, person.name)
                              }
                              className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-accent)] bg-[var(--fn-surface)] text-xs inline-flex items-center gap-1.5 tabular-nums cursor-pointer"
                            >
                              <Play className="w-3 h-3 text-[var(--fn-accent)]" />
                              <span className="truncate max-w-[140px]">{r.videoFileName}</span>
                              <span>
                                {formatTimecode(r.startSeconds)}
                                {r.endSeconds > r.startSeconds + 0.4 ? `–${formatTimecode(r.endSeconds)}` : ''}
                              </span>
                              <span className="text-[var(--fn-muted)]">{(r.peakScore * 100).toFixed(0)}%</span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {visibleConf.length > 0 && (
                      <div className="space-y-2">
                        <p className="text-[11px] uppercase tracking-[0.12em] text-[var(--fn-muted)] font-medium">
                          Confident ({visibleConf.length})
                        </p>
                        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                          {visibleConf.map(renderMatchCard)}
                        </div>
                      </div>
                    )}

                    {visiblePoss.length > 0 && (
                      <div className="space-y-2 pt-2">
                        <p className="text-[11px] uppercase tracking-[0.12em] text-amber-700 dark:text-amber-400 font-medium">
                          Possible — confirm or reject to teach FaceNest ({visiblePoss.length})
                        </p>
                        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
                          {visiblePoss.map(renderMatchCard)}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* Multi-face Reference Picker Modal */}
      {currentRefPicker && (
        <div
          className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Pick the right face in reference photo"
        >
          <div className="fn-card w-full max-w-2xl max-h-[90vh] overflow-y-auto p-5 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                  Multiple faces found
                </p>
                <h3 className="fn-serif text-xl font-medium">
                  Tap {currentRefPicker.personName}&apos;s face
                </h3>
                <p className="text-xs text-[var(--fn-muted)]">{currentRefPicker.file.name}</p>
              </div>
              <button
                type="button"
                onClick={() => handleSkipPicker(currentRefPicker)}
                className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                aria-label="Skip photo"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="relative inline-block w-full bg-black/10">
              <img
                src={currentRefPicker.previewUrl}
                alt="Select face"
                className="w-full h-auto block"
              />
              {currentRefPicker.faces.map((face, i) => {
                const [x1, y1, x2, y2] = face.bboxNorm;
                const q = assessFaceQuality(face);
                return (
                  <button
                    key={face.faceIndex}
                    type="button"
                    onClick={() => void handleSelectPickerFace(currentRefPicker, face)}
                    title={q.warnings.length > 0 ? q.warnings.join(' ') : `Select face ${i + 1}`}
                    style={{
                      left: `${x1 * 100}%`,
                      top: `${y1 * 100}%`,
                      width: `${Math.max(4, (x2 - x1) * 100)}%`,
                      height: `${Math.max(4, (y2 - y1) * 100)}%`,
                    }}
                    className={`absolute border-2 hover:bg-[var(--fn-accent)]/25 cursor-pointer fn-transition ${
                      q.isBlurry ? 'border-amber-400' : 'border-[var(--fn-accent)]'
                    }`}
                  >
                    <span className="absolute -top-5 left-0 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-[10px] font-medium px-1.5 py-0.5 leading-none">
                      {i + 1}{q.isBlurry ? ' (blurry)' : ''}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => handleSkipPicker(currentRefPicker)}
                className="px-3.5 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
              >
                Skip this photo
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Match Lightbox Modal */}
      {lightboxMatch && (
        <div
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          onClick={() => setLightboxMatch(null)}
        >
          <div
            className="fn-card w-full max-w-3xl max-h-[92vh] overflow-y-auto p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                  {people.find((p) => p.id === lightboxMatch.personId)?.name ?? 'Match'} · {(lightboxMatch.score * 100).toFixed(1)}% match
                </p>
                <p className="text-sm font-medium mt-0.5">
                  {lightboxMatch.sourceItem.videoFileName ?? lightboxMatch.sourceItem.fileName}
                  {lightboxMatch.sourceItem.sourceKind === 'pdf-page' ? ` — Page ${lightboxMatch.sourceItem.pageNumber}` : ''}
                  {lightboxMatch.sourceItem.sourceKind === 'video-frame'
                    ? ` — ${formatTimecode(lightboxMatch.sourceItem.timestampSeconds ?? 0)}`
                    : ''}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setLightboxMatch(null)}
                className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                aria-label="Close viewer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {sourcePreviewUrls.get(lightboxMatch.sourceItem.id) && (
              <div className="relative inline-block w-full bg-black/10">
                <img
                  src={sourcePreviewUrls.get(lightboxMatch.sourceItem.id)}
                  alt={lightboxMatch.sourceItem.fileName}
                  className="w-full h-auto block"
                />
                <FaceBoxOverlay
                  bboxNorm={lightboxMatch.bboxNorm}
                  label={`${(lightboxMatch.score * 100).toFixed(0)}%`}
                />
              </div>
            )}

            <div className="flex flex-wrap items-center justify-end gap-2">
              {lightboxMatch.status === 'possible' && (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      handleFeedback(lightboxMatch, 'rejected');
                      setLightboxMatch(null);
                    }}
                    className="px-3.5 py-2 border border-[var(--fn-border)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" /> Reject
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      handleFeedback(lightboxMatch, 'confirmed');
                      setLightboxMatch(null);
                    }}
                    className="px-4 py-2 bg-[var(--fn-accent)] text-[var(--fn-accent-ink)] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Check className="w-3.5 h-3.5" /> Confirm match
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={() => setLightboxMatch(null)}
                className="px-3.5 py-2 border border-[var(--fn-border)] text-xs cursor-pointer"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Video Jump Player Modal */}
      {videoPlayerState && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          onClick={() => {
            URL.revokeObjectURL(videoPlayerState.url);
            setVideoPlayerState(null);
          }}
        >
          <div
            className="fn-card w-full max-w-3xl p-5 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <p className="text-[11px] uppercase tracking-[0.14em] text-[var(--fn-accent)] font-medium">
                  {videoPlayerState.personName} · {formatTimecode(videoPlayerState.startSeconds)}
                </p>
                <p className="text-sm font-medium">{videoPlayerState.fileName}</p>
              </div>
              <button
                type="button"
                onClick={() => {
                  URL.revokeObjectURL(videoPlayerState.url);
                  setVideoPlayerState(null);
                }}
                className="p-1.5 border border-[var(--fn-border)] cursor-pointer"
                aria-label="Close video player"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <video
              ref={videoElRef}
              src={videoPlayerState.url}
              controls
              autoPlay
              playsInline
              className="w-full max-h-[65vh] bg-black"
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                v.currentTime = Math.min(videoPlayerState.startSeconds, Math.max(0, (v.duration || 0) - 0.1));
              }}
            />
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => {
                  if (videoElRef.current) {
                    videoElRef.current.currentTime = videoPlayerState.startSeconds;
                    void videoElRef.current.play();
                  }
                }}
                className="px-3 py-1.5 border border-[var(--fn-border)] text-xs inline-flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Replay from {formatTimecode(videoPlayerState.startSeconds)}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
