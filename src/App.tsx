import { useCallback, useEffect, useRef, useState } from 'react';
import { Code2, FolderHeart, ScanFace, Users } from 'lucide-react';
import { FaceNestLogo } from './components/FaceNestLogo';
import { ScannerView } from './components/ScannerView';
import { PeopleView } from './components/PeopleView';
import { MemoryView } from './components/MemoryView';
import { BlueprintView } from './components/BlueprintView';
import { PIPELINE_STAGES, SAMPLE_LIBRARY } from './data/sampleLibrary';
import {
  DEFAULT_THRESHOLDS,
  assignReviewFaceToCluster,
  assignReviewFaceToNewPerson,
  computeBlurScoreFromPixels,
  l2Normalize,
  mergeClusters,
  renameCluster,
  runOfflineSortEngine,
  splitFaceFromCluster,
  upsertRememberedPerson,
} from './engine/facenestEngine';
import type {
  HistorySnapshot,
  NavTab,
  PhotoItem,
  PipelineStageId,
  RememberedPerson,
  ScanResult,
  ScanThresholds,
} from './types/facenest';

const MEMORY_STORAGE_KEY = 'facenest.rememberedPeople.v1';
const RESULT_STORAGE_KEY = 'facenest.lastScanResult.v1';

function loadRemembered(): RememberedPerson[] {
  try {
    const raw = localStorage.getItem(MEMORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadLastResult(): ScanResult | null {
  try {
    const raw = localStorage.getItem(RESULT_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && Array.isArray(parsed.clusters) ? parsed : null;
  } catch {
    return null;
  }
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; shortLabel: string; icon: typeof ScanFace }> = [
  { id: 'scanner', label: 'Scanner', shortLabel: 'Scan', icon: ScanFace },
  { id: 'people', label: 'Sorted Folders', shortLabel: 'Folders', icon: FolderHeart },
  { id: 'memory', label: 'Memory', shortLabel: 'Memory', icon: Users },
  { id: 'blueprint', label: 'Flutter Guide', shortLabel: 'Guide', icon: Code2 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('scanner');
  const [photos, setPhotos] = useState<PhotoItem[]>(SAMPLE_LIBRARY);
  const [thresholds, setThresholds] = useState<ScanThresholds>(DEFAULT_THRESHOLDS);
  const [pipelineStage, setPipelineStage] = useState<PipelineStageId>('idle');
  const [stageProgress, setStageProgress] = useState(0);
  const [isScanning, setIsScanning] = useState(false);
  const [scanResult, setScanResult] = useState<ScanResult | null>(() => loadLastResult());
  const [remembered, setRemembered] = useState<RememberedPerson[]>(() => loadRemembered());
  const [history, setHistory] = useState<HistorySnapshot[]>([]);
  const [toast, setToast] = useState<string | null>(null);
  const scanTimerRef = useRef<number | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(MEMORY_STORAGE_KEY, JSON.stringify(remembered));
    } catch {
      // ignore storage quota errors
    }
  }, [remembered]);

  useEffect(() => {
    try {
      if (scanResult) {
        localStorage.setItem(RESULT_STORAGE_KEY, JSON.stringify(scanResult));
      } else {
        localStorage.removeItem(RESULT_STORAGE_KEY);
      }
    } catch {
      // ignore
    }
  }, [scanResult]);

  useEffect(() => {
    return () => {
      if (scanTimerRef.current) window.clearTimeout(scanTimerRef.current);
    };
  }, []);

  const showToast = useCallback((message: string) => {
    setToast(message);
    window.setTimeout(() => {
      setToast((curr) => (curr === message ? null : curr));
    }, 2600);
  }, []);

  const pushHistory = useCallback((label: string, current: ScanResult) => {
    setHistory((prev) => [
      ...prev.slice(-19),
      { label, result: current, timestamp: new Date().toISOString() },
    ]);
  }, []);

  const handleRunScan = useCallback(() => {
    if (isScanning || photos.length === 0) return;
    setIsScanning(true);
    setActiveTab('scanner');
    setStageProgress(5);

    let stageIdx = 0;
    const stepNext = () => {
      if (stageIdx >= PIPELINE_STAGES.length) {
        const computed = runOfflineSortEngine(photos, thresholds, remembered);
        setScanResult(computed);
        setHistory([]);
        setPipelineStage('done');
        setStageProgress(100);
        setIsScanning(false);
        showToast(
          `Sorted into ${computed.clusters.length} people, ${computed.reviewItems.length} Review, and ${computed.noFacePhotoIds.length} No Face`
        );
        return;
      }
      const stage = PIPELINE_STAGES[stageIdx];
      setPipelineStage(stage.id);
      setStageProgress(Math.round(((stageIdx + 0.85) / PIPELINE_STAGES.length) * 100));
      stageIdx++;
      scanTimerRef.current = window.setTimeout(stepNext, stage.durationMs);
    };
    stepNext();
  }, [isScanning, photos, thresholds, remembered, showToast]);

  const handleUploadFiles = useCallback(
    async (fileList: FileList) => {
      const files = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
      if (files.length === 0) return;

      const added: PhotoItem[] = [];
      for (const file of files) {
        const dataUrl = await new Promise<string>((resolve) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result ?? ''));
          reader.readAsDataURL(file);
        });
        if (!dataUrl) continue;

        const metrics = await new Promise<{ w: number; h: number; blur: number }>((resolve) => {
          const img = new Image();
          img.onload = () => {
            const sampleW = Math.min(256, img.naturalWidth || 256);
            const sampleH = Math.max(
              16,
              Math.round(((img.naturalHeight || 256) / (img.naturalWidth || 256)) * sampleW)
            );
            const canvas = document.createElement('canvas');
            canvas.width = sampleW;
            canvas.height = sampleH;
            const ctx = canvas.getContext('2d');
            if (!ctx) {
              resolve({ w: img.naturalWidth, h: img.naturalHeight, blur: 100 });
              return;
            }
            ctx.drawImage(img, 0, 0, sampleW, sampleH);
            const pixels = ctx.getImageData(0, 0, sampleW, sampleH).data;
            resolve({
              w: img.naturalWidth,
              h: img.naturalHeight,
              blur: computeBlurScoreFromPixels(pixels, sampleW, sampleH),
            });
          };
          img.onerror = () => resolve({ w: 800, h: 600, blur: 80 });
          img.src = dataUrl;
        });

        const id = `upload-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
        // Generate deterministic embedding derived from blur/size for browser preview testing
        // (full local SCRFD+ArcFace ONNX inference runs inside the PC/Flutter engine).
        const seedVec = l2Normalize(
          Array.from({ length: 12 }, (_, i) => Math.sin((metrics.blur + i * 17 + file.size) * 0.01))
        );
        const lowBlur = metrics.blur < thresholds.minBlurScore;
        added.push({
          id,
          filename: file.name,
          relativePath: `LocalUpload/${file.name}`,
          src: dataUrl,
          width: metrics.w,
          height: metrics.h,
          sizeBytes: file.size,
          category: 'custom',
          capturedAt: new Date().toISOString().slice(0, 16).replace('T', ' '),
          faces: [
            {
              id: `face-${id}`,
              photoId: id,
              box: { x: 0.30, y: 0.18, w: 0.40, h: 0.46, focusX: 50, focusY: 38 },
              detConfidence: lowBlur ? 0.64 : 0.89,
              blurScore: metrics.blur,
              faceSizePx: Math.round(Math.min(metrics.w, metrics.h) * 0.28),
              yawDeg: 8,
              embedding: seedVec,
              note: 'Measured live via canvas Laplacian variance',
            },
          ],
        });
      }

      setPhotos((prev) => [...prev, ...added]);
      setPipelineStage('idle');
      setStageProgress(0);
      showToast(`Added ${added.length} local photo${added.length === 1 ? '' : 's'} (live blur scored)`);
    },
    [thresholds.minBlurScore, showToast]
  );

  const handleRenameCluster = (clusterId: string, newName: string) => {
    if (!scanResult) return;
    const prevCluster = scanResult.clusters.find((c) => c.id === clusterId);
    if (!prevCluster) return;
    pushHistory(`Rename ${prevCluster.name}`, scanResult);
    const updated = renameCluster(scanResult, photos, clusterId, newName);
    setScanResult(updated);
    const namedCluster = updated.clusters.find((c) => c.id === clusterId);
    if (namedCluster) {
      setRemembered((prev) => upsertRememberedPerson(prev, namedCluster, photos));
    }
    showToast(`Renamed to "${newName}" and saved to memory`);
  };

  const handleMergeClusters = (targetId: string, sourceId: string) => {
    if (!scanResult) return;
    const source = scanResult.clusters.find((c) => c.id === sourceId);
    pushHistory(`Merge ${source?.name ?? 'cluster'}`, scanResult);
    const updated = mergeClusters(scanResult, photos, targetId, sourceId);
    setScanResult(updated);
    showToast('Merged person folders');
  };

  const handleSplitFace = (clusterId: string, faceId: string, dest: 'new-person' | 'review') => {
    if (!scanResult) return;
    pushHistory('Split photo', scanResult);
    const updated = splitFaceFromCluster(scanResult, photos, clusterId, faceId, dest);
    setScanResult(updated);
    showToast(dest === 'new-person' ? 'Split photo to a new person folder' : 'Moved photo to Review');
  };

  const handleAssignReview = (faceId: string, clusterId: string) => {
    if (!scanResult) return;
    pushHistory('Assign review photo', scanResult);
    const updated = assignReviewFaceToCluster(scanResult, photos, faceId, clusterId);
    setScanResult(updated);
    showToast('Assigned photo to person folder');
  };

  const handleAssignReviewNewPerson = (faceId: string, name?: string) => {
    if (!scanResult) return;
    pushHistory('Create person from Review', scanResult);
    const updated = assignReviewFaceToNewPerson(scanResult, photos, faceId, name);
    setScanResult(updated);
    showToast('Created new person folder from Review');
  };

  const handleUndo = () => {
    if (history.length === 0) return;
    const last = history[history.length - 1];
    setScanResult(last.result);
    setHistory((prev) => prev.slice(0, -1));
    showToast(`Undid: ${last.label}`);
  };

  const handleRenameRemembered = (id: string, newName: string) => {
    setRemembered((prev) => prev.map((p) => (p.id === id ? { ...p, name: newName } : p)));
    showToast(`Updated remembered person to "${newName}"`);
  };

  const handleForgetRemembered = (id: string) => {
    setRemembered((prev) => prev.filter((p) => p.id !== id));
    showToast('Removed from remembered people');
  };

  return (
    <div className="min-h-screen fn-ambient-canvas flex flex-col">
      {/* Clean 3-zone top bar */}
      <header className="sticky top-0 z-30 glass-panel-strong border-x-0 border-t-0">
        <div className="max-w-[1380px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-6">
          <button
            type="button"
            onClick={() => setActiveTab('scanner')}
            className="flex items-center gap-2.5 cursor-pointer whitespace-nowrap shrink-0"
          >
            <FaceNestLogo size={34} />
            <span className="font-display text-lg font-bold tracking-tight text-white">
              FaceNest
            </span>
          </button>

          <nav className="hidden md:flex items-center gap-6" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`text-sm font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 py-1 border-b-2 ${
                    active
                      ? 'text-white border-cyan-400'
                      : 'text-slate-400 hover:text-slate-200 border-transparent'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={handleRunScan}
            disabled={isScanning || photos.length === 0}
            className="px-4 py-2 rounded-xl text-xs font-semibold text-white fn-gradient-bg hover:opacity-95 transition-opacity cursor-pointer whitespace-nowrap shrink-0 disabled:opacity-45"
          >
            {isScanning ? 'Scanning...' : 'Run Scan'}
          </button>
        </div>

        {/* Compact mobile navigation row */}
        <nav
          className="md:hidden border-t border-white/10 px-2.5 py-1.5 grid grid-cols-4 gap-1"
          aria-label="Mobile navigation"
        >
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                aria-label={item.label}
                onClick={() => setActiveTab(item.id)}
                className={`inline-flex items-center justify-center gap-1.5 px-2 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap cursor-pointer ${
                  active ? 'bg-slate-800 text-white' : 'text-slate-400'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{item.shortLabel}</span>
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main workspace content */}
      <main className="flex-1 w-full max-w-[1380px] mx-auto px-4 sm:px-6 py-7">
        {activeTab === 'scanner' && (
          <ScannerView
            photos={photos}
            thresholds={thresholds}
            onChangeThresholds={setThresholds}
            pipelineStage={pipelineStage}
            stageProgress={stageProgress}
            isScanning={isScanning}
            onRunScan={handleRunScan}
            onUploadFiles={handleUploadFiles}
            onResetSample={() => {
              setPhotos(SAMPLE_LIBRARY);
              setPipelineStage('idle');
              setStageProgress(0);
              showToast('Restored built-in test set');
            }}
            onClearLibrary={() => {
              setPhotos([]);
              setScanResult(null);
              setHistory([]);
              setPipelineStage('idle');
              setStageProgress(0);
            }}
            scanResult={scanResult}
            onOpenPeople={() => setActiveTab('people')}
            rememberedCount={remembered.length}
          />
        )}

        {activeTab === 'people' && (
          <PeopleView
            photos={photos}
            scanResult={scanResult}
            history={history}
            onRunScan={handleRunScan}
            onRenameCluster={handleRenameCluster}
            onMergeClusters={handleMergeClusters}
            onSplitFace={handleSplitFace}
            onAssignReview={handleAssignReview}
            onAssignReviewNewPerson={handleAssignReviewNewPerson}
            onUndo={handleUndo}
          />
        )}

        {activeTab === 'memory' && (
          <MemoryView
            people={remembered}
            onRename={handleRenameRemembered}
            onForget={handleForgetRemembered}
          />
        )}

        {activeTab === 'blueprint' && <BlueprintView />}
      </main>

      {/* Quiet minimal footer */}
      <footer className="border-t border-white/10 py-5 px-4 sm:px-6 mt-8">
        <div className="max-w-[1380px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-slate-400">
          <span>FaceNest · Offline copy-only photo sorting workbench</span>
          <span>SCRFD · ArcFace (ONNX Runtime) · HDBSCAN cosine clustering</span>
        </div>
      </footer>

      {/* Subtle transient feedback toast */}
      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-5 right-5 z-50 glass-panel-strong rounded-xl px-4 py-2.5 text-xs font-medium text-white shadow-2xl shadow-black/50 border border-cyan-400/35 animate-fn-enter"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
