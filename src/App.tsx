import { useCallback, useEffect, useState } from 'react';
import { FaceNestLogo } from './components/FaceNestLogo';
import { ScanView } from './components/ScanView';
import { VideoView } from './components/VideoView';
import { FoldersView } from './components/FoldersView';
import { ReviewView } from './components/ReviewView';
import { CodeGuideView } from './components/CodeGuideView';
import {
  clusterByCosine,
  computeLaplacianVariance,
  getExtension,
  isInsideOutputFolder,
  isSupportedImage,
  mergeEngineClusters,
  readJpegExifOrientation,
  renameEngineCluster,
  resolveUniqueFilename,
  splitFaceToNewCluster,
} from './engine/facenestEngine';
import type {
  AppTab,
  EngineImportResult,
  HistoryEntry,
  ScannedLocalFile,
  SupportedExt,
} from './types/facenest';

const RESULT_STORAGE_KEY = 'facenest.realEngineResult.v2';

function loadSavedResult(): EngineImportResult | null {
  try {
    const raw = localStorage.getItem(RESULT_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && Array.isArray(parsed.clusters) ? parsed : null;
  } catch {
    return null;
  }
}

const TABS: Array<{ id: AppTab; label: string; shortLabel: string }> = [
  { id: 'scan', label: 'Scan', shortLabel: 'Scan' },
  { id: 'video', label: 'Video', shortLabel: 'Video' },
  { id: 'folders', label: 'Folders', shortLabel: 'Folders' },
  { id: 'review', label: 'Review', shortLabel: 'Review' },
  { id: 'code', label: 'Engine', shortLabel: 'Code' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('scan');
  const [localFiles, setLocalFiles] = useState<ScannedLocalFile[]>([]);
  const [rootFolderName, setRootFolderName] = useState<string | null>(null);
  const [excludedCount, setExcludedCount] = useState(0);
  const [isReading, setIsReading] = useState(false);
  const [readDone, setReadDone] = useState(0);
  const [readTotal, setReadTotal] = useState(0);
  const [engineResult, setEngineResult] = useState<EngineImportResult | null>(() => loadSavedResult());
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [importError, setImportError] = useState<string | null>(null);

  useEffect(() => {
    try {
      if (engineResult) {
        localStorage.setItem(RESULT_STORAGE_KEY, JSON.stringify(engineResult));
      } else {
        localStorage.removeItem(RESULT_STORAGE_KEY);
      }
    } catch {
      // ignore storage quota errors
    }
  }, [engineResult]);

  // Revoke object URLs on clear / unmount
  useEffect(() => {
    return () => {
      for (const f of localFiles) {
        if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
      }
    };
  }, [localFiles]);

  const handlePickFolder = useCallback(async (fileList: FileList) => {
    setImportError(null);
    const all = Array.from(fileList);
    if (all.length === 0) return;

    const firstPath = (all[0] as File & { webkitRelativePath?: string }).webkitRelativePath ?? '';
    const rootName = firstPath.includes('/') ? firstPath.split('/')[0] : 'Selected folder';
    setRootFolderName(rootName);

    let skippedOutput = 0;
    const eligible: File[] = [];
    for (const file of all) {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      if (isInsideOutputFolder(rel, 'FaceNest_Sorted')) {
        skippedOutput++;
        continue;
      }
      if (isSupportedImage(file.name)) {
        eligible.push(file);
      }
    }

    setExcludedCount(skippedOutput);
    setLocalFiles([]);
    setReadDone(0);
    setReadTotal(eligible.length);
    setIsReading(true);

    const usedNames = new Set<string>();
    const results: ScannedLocalFile[] = [];

    for (let i = 0; i < eligible.length; i++) {
      const file = eligible[i];
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      const ext = getExtension(file.name) as SupportedExt;
      const { name: plannedCopyName, isDuplicate } = resolveUniqueFilename(file.name, usedNames);

      const id = `${rel}-${file.size}-${i}`;
      if (ext === 'heic' || ext === 'heif') {
        results.push({
          id,
          relativePath: rel,
          filename: file.name,
          ext,
          sizeBytes: file.size,
          exifOrientation: 1,
          status: 'needs-native-heic',
          plannedCopyName,
          isDuplicateFilename: isDuplicate,
        });
        setReadDone(i + 1);
        continue;
      }

      let exifOrientation = 1;
      try {
        if (ext === 'jpg' || ext === 'jpeg') {
          const head = await file.slice(0, 65536).arrayBuffer();
          exifOrientation = readJpegExifOrientation(head);
        }
      } catch {
        exifOrientation = 1;
      }

      const objectUrl = URL.createObjectURL(file);
      const decoded = await new Promise<{
        ok: boolean;
        w?: number;
        h?: number;
        blur?: number;
        err?: string;
      }>((resolve) => {
        const img = new Image();
        img.onload = () => {
          try {
            const sampleW = Math.min(256, img.naturalWidth || 256);
            const sampleH = Math.max(
              16,
              Math.round(((img.naturalHeight || 256) / Math.max(1, img.naturalWidth)) * sampleW)
            );
            const canvas = document.createElement('canvas');
            canvas.width = sampleW;
            canvas.height = sampleH;
            const ctx = canvas.getContext('2d');
            if (!ctx) {
              resolve({ ok: true, w: img.naturalWidth, h: img.naturalHeight });
              return;
            }
            ctx.drawImage(img, 0, 0, sampleW, sampleH);
            const data = ctx.getImageData(0, 0, sampleW, sampleH).data;
            resolve({
              ok: true,
              w: img.naturalWidth,
              h: img.naturalHeight,
              blur: computeLaplacianVariance(data, sampleW, sampleH),
            });
          } catch (err) {
            resolve({ ok: false, err: err instanceof Error ? err.message : 'Decode failed' });
          }
        };
        img.onerror = () => resolve({ ok: false, err: 'Corrupt or unsupported image file' });
        img.src = objectUrl;
      });

      if (!decoded.ok) {
        URL.revokeObjectURL(objectUrl);
        results.push({
          id,
          relativePath: rel,
          filename: file.name,
          ext,
          sizeBytes: file.size,
          exifOrientation,
          status: 'unreadable',
          errorReason: decoded.err,
          plannedCopyName,
          isDuplicateFilename: isDuplicate,
        });
      } else {
        results.push({
          id,
          relativePath: rel,
          filename: file.name,
          ext,
          sizeBytes: file.size,
          previewUrl: objectUrl,
          width: decoded.w,
          height: decoded.h,
          exifOrientation,
          blurScore: decoded.blur,
          status: 'ok',
          plannedCopyName,
          isDuplicateFilename: isDuplicate,
        });
      }
      setReadDone(i + 1);
    }

    setLocalFiles(results);
    setIsReading(false);
  }, []);

  const handleImportEngineJson = useCallback(async (file: File) => {
    setImportError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as EngineImportResult;
      if (!parsed || !Array.isArray(parsed.clusters) || !Array.isArray(parsed.copy_actions)) {
        setImportError('That file is not a valid facenest_results.json export.');
        return;
      }
      setEngineResult(parsed);
      setHistory([]);
      setActiveTab('folders');
    } catch {
      setImportError('Could not read that JSON file.');
    }
  }, []);

  const pushHistory = (label: string, current: EngineImportResult) => {
    setHistory((prev) => [...prev.slice(-19), { label, result: current }]);
  };

  const handleThresholdChange = (threshold: number) => {
    if (!engineResult || !engineResult.all_faces || engineResult.all_faces.length === 0) return;
    pushHistory('threshold', engineResult);
    const { clusters, review } = clusterByCosine(engineResult.all_faces, threshold);
    setEngineResult({
      ...engineResult,
      similarity_threshold: threshold,
      clusters,
      review_faces: review,
    });
  };

  const handleRename = (clusterId: string, newName: string) => {
    if (!engineResult) return;
    pushHistory('rename', engineResult);
    setEngineResult(renameEngineCluster(engineResult, clusterId, newName));
  };

  const handleMerge = (targetId: string, sourceId: string) => {
    if (!engineResult) return;
    pushHistory('merge', engineResult);
    setEngineResult(mergeEngineClusters(engineResult, targetId, sourceId));
  };

  const handleSplit = (clusterId: string, faceId: string) => {
    if (!engineResult) return;
    pushHistory('split', engineResult);
    setEngineResult(splitFaceToNewCluster(engineResult, clusterId, faceId));
  };

  const handleUndo = () => {
    if (history.length === 0) return;
    const prev = history[history.length - 1];
    setEngineResult(prev.result);
    setHistory((curr) => curr.slice(0, -1));
  };

  return (
    <div className="min-h-screen bg-[#0A0A0B] text-[#F2EFE9] flex flex-col">
      <header className="border-b border-[#26262A] bg-[#0A0A0B]">
        <div className="max-w-[1280px] mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-3 sm:gap-6">
          <button
            type="button"
            onClick={() => setActiveTab('scan')}
            className="flex items-center gap-2 text-[#F2EFE9] cursor-pointer whitespace-nowrap shrink-0"
          >
            <FaceNestLogo size={24} />
            <span className="text-[16px] sm:text-[17px] font-semibold tracking-tight">FaceNest</span>
          </button>

          <nav className="flex items-center gap-2.5 sm:gap-7" aria-label="Main navigation">
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`text-[12px] sm:text-sm font-medium whitespace-nowrap shrink-0 py-1 border-b-2 fn-transition cursor-pointer ${
                    active
                      ? 'text-[#F2EFE9] border-[#D99B26]'
                      : 'text-[#9A968F] hover:text-[#F2EFE9] border-transparent'
                  }`}
                >
                  <span className="sm:hidden">{tab.shortLabel}</span>
                  <span className="hidden sm:inline">{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 w-full max-w-[1280px] mx-auto px-5 sm:px-8 py-10">
        {activeTab === 'scan' && (
          <ScanView
            localFiles={localFiles}
            rootFolderName={rootFolderName}
            excludedCount={excludedCount}
            isReading={isReading}
            readDone={readDone}
            readTotal={readTotal}
            onPickFolder={handlePickFolder}
            onImportEngineJson={handleImportEngineJson}
            onClearFolder={() => {
              setLocalFiles([]);
              setRootFolderName(null);
              setExcludedCount(0);
              setReadDone(0);
              setReadTotal(0);
            }}
            engineResult={engineResult}
            onOpenFolders={() => setActiveTab('folders')}
            importError={importError}
          />
        )}

        {activeTab === 'video' && <VideoView />}

        {activeTab === 'folders' && (
          <FoldersView
            result={engineResult}
            history={history}
            onThresholdChange={handleThresholdChange}
            onRename={handleRename}
            onMerge={handleMerge}
            onSplit={handleSplit}
            onUndo={handleUndo}
            onGoToScan={() => setActiveTab('scan')}
          />
        )}

        {activeTab === 'review' && (
          <ReviewView localFiles={localFiles} engineResult={engineResult} />
        )}

        {activeTab === 'code' && <CodeGuideView />}
      </main>

      <footer className="border-t border-[#26262A] py-5 px-5 sm:px-8">
        <div className="max-w-[1280px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 text-xs text-[#9A968F]">
          <span>FaceNest · Offline copy-only photo sorting</span>
          <span>Originals are never moved or deleted</span>
        </div>
      </footer>
    </div>
  );
}
