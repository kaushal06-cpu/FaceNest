import { useCallback, useEffect, useState } from 'react';
import { Monitor, Moon, Sun } from 'lucide-react';
import { backendApi } from './api/backendClient';
import { FaceNestLogo } from './components/FaceNestLogo';
import { LogoOptionsPanel } from './components/LogoOptionsPanel';
import { SortView } from './components/SortView';
import { VideoExtractView } from './components/VideoExtractView';
import { StudioView } from './components/StudioView';
import { HistoryView } from './components/HistoryView';
import { ExtrasView } from './components/ExtrasView';
import {
  computeLaplacianVariance,
  getExtension,
  isInsideOutputFolder,
  isSupportedImage,
  readJpegExifOrientation,
  resolveUniqueFilename,
} from './engine/facenestEngine';
import type {
  AppTab,
  BackendHealth,
  EngineImportResult,
  LogoVariant,
  ScannedLocalFile,
  SupportedExt,
  ThemeMode,
} from './types/facenest';

const THEME_KEY = 'facenest.theme';
const LOGO_KEY = 'facenest.logoVariant';

const TABS: Array<{ id: AppTab; label: string }> = [
  { id: 'sort', label: 'Sort' },
  { id: 'video', label: 'Video' },
  { id: 'studio', label: 'Studio' },
  { id: 'history', label: 'History' },
  { id: 'extras', label: 'Extras' },
];

function applyTheme(mode: ThemeMode) {
  const prefersDark =
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-color-scheme: dark)').matches;
  const isDark = mode === 'dark' || (mode === 'system' && prefersDark);
  document.documentElement.classList.toggle('dark', isDark);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('sort');
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
    } catch {
      // ignore
    }
    return 'system';
  });
  const [logoVariant, setLogoVariant] = useState<LogoVariant>(() => {
    try {
      const saved = localStorage.getItem(LOGO_KEY);
      if (saved === 'woven' || saved === 'brush' || saved === 'etched') return saved;
    } catch {
      // ignore
    }
    return 'woven';
  });
  const [showLogoPanel, setShowLogoPanel] = useState(false);

  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [activeResult, setActiveResult] = useState<EngineImportResult | null>(null);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [undoDepth, setUndoDepth] = useState(0);

  const [localFiles, setLocalFiles] = useState<ScannedLocalFile[]>([]);
  const [rootFolderName, setRootFolderName] = useState<string | null>(null);
  const [isReadingLocal, setIsReadingLocal] = useState(false);
  const [localReadDone, setLocalReadDone] = useState(0);
  const [localReadTotal, setLocalReadTotal] = useState(0);

  // Sync theme to documentElement + system listener
  useEffect(() => {
    applyTheme(theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore
    }
    if (theme !== 'system') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applyTheme('system');
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(LOGO_KEY, logoVariant);
    } catch {
      // ignore
    }
  }, [logoVariant]);

  const refreshHealth = useCallback(async () => {
    try {
      const info = await backendApi.health();
      setHealth(info);
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    return () => {
      for (const f of localFiles) {
        if (f.previewUrl) URL.revokeObjectURL(f.previewUrl);
      }
    };
  }, [localFiles]);

  const handlePickLocalFolder = useCallback(async (fileList: FileList) => {
    const all = Array.from(fileList);
    if (!all.length) return;
    const firstPath = (all[0] as File & { webkitRelativePath?: string }).webkitRelativePath ?? '';
    const rootName = firstPath.includes('/') ? firstPath.split('/')[0] : 'Selected folder';
    setRootFolderName(rootName);

    const eligible: File[] = [];
    for (const file of all) {
      const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name;
      if (isInsideOutputFolder(rel, 'FaceNest_Sorted')) continue;
      if (isSupportedImage(file.name)) eligible.push(file);
    }

    setLocalFiles([]);
    setLocalReadDone(0);
    setLocalReadTotal(eligible.length);
    setIsReadingLocal(true);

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
        setLocalReadDone(i + 1);
        continue;
      }

      let exifOrientation = 1;
      try {
        if (ext === 'jpg' || ext === 'jpeg') {
          exifOrientation = readJpegExifOrientation(await file.slice(0, 65536).arrayBuffer());
        }
      } catch {
        exifOrientation = 1;
      }

      const objectUrl = URL.createObjectURL(file);
      const decoded = await new Promise<{ ok: boolean; w?: number; h?: number; blur?: number }>((resolve) => {
        const img = new Image();
        img.onload = () => {
          const sw = Math.min(200, img.naturalWidth || 200);
          const sh = Math.max(16, Math.round(((img.naturalHeight || 200) / Math.max(1, img.naturalWidth)) * sw));
          const c = document.createElement('canvas');
          c.width = sw;
          c.height = sh;
          const ctx = c.getContext('2d');
          if (!ctx) return resolve({ ok: true, w: img.naturalWidth, h: img.naturalHeight });
          ctx.drawImage(img, 0, 0, sw, sh);
          resolve({
            ok: true,
            w: img.naturalWidth,
            h: img.naturalHeight,
            blur: computeLaplacianVariance(ctx.getImageData(0, 0, sw, sh).data, sw, sh),
          });
        };
        img.onerror = () => resolve({ ok: false });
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
      setLocalReadDone(i + 1);
    }

    setLocalFiles(results);
    setIsReadingLocal(false);
  }, []);

  const handleImportJson = useCallback(async (file: File) => {
    try {
      const parsed = JSON.parse(await file.text()) as EngineImportResult;
      if (parsed && Array.isArray(parsed.clusters)) {
        setActiveResult(parsed);
        setActiveRunId(parsed.run_id ?? null);
        setUndoDepth(0);
      }
    } catch {
      // ignore invalid json
    }
  }, []);

  const cycleTheme = () => {
    setTheme((prev) => (prev === 'light' ? 'dark' : prev === 'dark' ? 'system' : 'light'));
  };

  return (
    <div className="min-h-screen bg-[var(--fn-bg)] text-[var(--fn-ink)] flex flex-col">
      <header className="border-b border-[var(--fn-border)] bg-[var(--fn-bg)] sticky top-0 z-30">
        <div className="max-w-[1280px] mx-auto px-4 sm:px-8">
          <div className="h-14 sm:h-16 flex items-center justify-between gap-4">
            <button
              type="button"
              onClick={() => setActiveTab('sort')}
              className="flex items-center gap-2 text-[var(--fn-ink)] cursor-pointer whitespace-nowrap shrink-0"
            >
              <FaceNestLogo variant={logoVariant} size={24} />
              <span className="fn-serif text-xl sm:text-[22px] font-medium tracking-tight">
                FaceNest
              </span>
            </button>

            <nav className="hidden sm:flex items-center gap-7" aria-label="Main navigation">
              {TABS.map((tab) => {
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`text-[13px] font-medium tracking-[0.02em] whitespace-nowrap shrink-0 py-1.5 border-b-2 fn-transition cursor-pointer ${
                      active
                        ? 'text-[var(--fn-ink)] border-[var(--fn-accent)]'
                        : 'text-[var(--fn-muted)] hover:text-[var(--fn-ink)] border-transparent'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </nav>

            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => setShowLogoPanel(true)}
                className="px-2.5 py-1.5 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-[11px] uppercase tracking-[0.12em] font-medium cursor-pointer"
                title="Compare 3 logo options"
              >
                Logos
              </button>
              <button
                type="button"
                onClick={cycleTheme}
                aria-label={`Theme: ${theme}. Click to cycle.`}
                title={`Theme: ${theme}`}
                className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-[var(--fn-ink)] cursor-pointer"
              >
                {theme === 'light' ? (
                  <Sun className="w-3.5 h-3.5" />
                ) : theme === 'dark' ? (
                  <Moon className="w-3.5 h-3.5" />
                ) : (
                  <Monitor className="w-3.5 h-3.5" />
                )}
              </button>
            </div>
          </div>

          <nav
            className="sm:hidden flex items-center justify-between border-t border-[var(--fn-border)] -mx-4 px-4"
            aria-label="Mobile navigation"
          >
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`text-[12px] font-medium py-2.5 border-b-2 fn-transition cursor-pointer whitespace-nowrap ${
                    active
                      ? 'text-[var(--fn-ink)] border-[var(--fn-accent)]'
                      : 'text-[var(--fn-muted)] hover:text-[var(--fn-ink)] border-transparent'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-8 py-10 sm:py-12">
        {activeTab === 'sort' && (
          <SortView
            health={health}
            activeResult={activeResult}
            activeRunId={activeRunId}
            undoDepth={undoDepth}
            localFiles={localFiles}
            rootFolderName={rootFolderName}
            isReadingLocal={isReadingLocal}
            localReadDone={localReadDone}
            localReadTotal={localReadTotal}
            onPickLocalFolder={handlePickLocalFolder}
            onImportJson={handleImportJson}
            onResultReady={(res, rid, depth) => {
              setActiveResult(res);
              if (rid !== undefined) setActiveRunId(rid);
              if (depth !== undefined) setUndoDepth(depth);
            }}
            onRefreshHealth={refreshHealth}
            onClearLocal={() => {
              setLocalFiles([]);
              setRootFolderName(null);
              setLocalReadDone(0);
              setLocalReadTotal(0);
            }}
          />
        )}

        {activeTab === 'video' && <VideoExtractView health={health} />}

        {activeTab === 'studio' && <StudioView health={health} />}

        {activeTab === 'history' && (
          <HistoryView
            health={health}
            onReopenRun={(res, rid, depth) => {
              setActiveResult(res);
              setActiveRunId(rid);
              setUndoDepth(depth);
              setActiveTab('sort');
            }}
          />
        )}

        {activeTab === 'extras' && (
          <ExtrasView
            health={health}
            activeRunId={activeRunId}
            activeResult={activeResult}
            undoDepth={undoDepth}
            onResultUpdated={(res, rid, depth) => {
              setActiveResult(res);
              setActiveRunId(rid);
              setUndoDepth(depth);
            }}
          />
        )}
      </main>

      <footer className="border-t border-[var(--fn-border)] py-6 px-4 sm:px-8">
        <div className="max-w-[1280px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-[var(--fn-muted)]">
          <span>FaceNest — Offline PC archive · Copy-only safety</span>
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={() => setShowLogoPanel(true)}
              className="hover:text-[var(--fn-accent)] cursor-pointer sm:hidden"
            >
              Compare 3 logo options
            </button>
            <span>Start locally: python3 start_facenest.py</span>
          </div>
        </div>
      </footer>

      {showLogoPanel && (
        <LogoOptionsPanel
          selected={logoVariant}
          onSelect={setLogoVariant}
          onClose={() => setShowLogoPanel(false)}
        />
      )}
    </div>
  );
}
