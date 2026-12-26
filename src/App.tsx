import { getBrowserRun, listBrowserRunSummaries } from './utils/facenestDb';
import { useCallback, useEffect, useState } from 'react';
import { Moon, Sun } from 'lucide-react';
import { backendApi } from './api/backendClient';
import { FaceNestLogo } from './components/FaceNestLogo';
import { LogoOptionsPanel } from './components/LogoOptionsPanel';
import { OfflineIndicator, PWAInstallButton } from './components/PWAControls';
import { SortView } from './components/SortView';
import { VideoExtractView } from './components/VideoExtractView';
import { StudioView } from './components/StudioView';
import { HistoryView } from './components/HistoryView';
import { ExtrasView } from './components/ExtrasView';
import {
  saveBrowserRun,
  type MediaHistoryRecord,
  type StoredBrowserRun,
} from './utils/facenestDb';
import type {
  AppTab,
  BackendHealth,
  EngineImportResult,
  LogoVariant,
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

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>(
    () => (localStorage.getItem('facenest_tab') as AppTab | null) ?? 'sort'
  );
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === 'dark') return 'dark';
    } catch {
      // ignore
    }
    return 'light';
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
  const [activeBrowserRun, setActiveBrowserRun] = useState<StoredBrowserRun | null>(null);

  // Reopen the last tab and sorted run after a reload or a phone closing the page.
  useEffect(() => {
       // Ask the browser not to evict saved work when storage runs low.
    void navigator.storage?.persist?.();
    const saved = localStorage.getItem('facenest_run');
    const latest = saved
      ? Promise.resolve(saved)
      : listBrowserRunSummaries().then((all) => [...all].sort((a, b) => String(b.createdAt).localeCompare(String(a.createdAt)))[0]?.id);
    void latest.then((id) => (id ? getBrowserRun(id) : null)).then((run) => {
      if (!run) return;
      setActiveBrowserRun(run);
      setActiveResult(run.result);
      setUndoDepth(run.undoStack.length);
      setActiveRunId(run.id);
    });
  }, []);
  useEffect(() => {
    localStorage.setItem('facenest_tab', activeTab);
  }, [activeTab]);
  useEffect(() => {
    if (activeRunId) localStorage.setItem('facenest_run', activeRunId);
  }, [activeRunId]);
  const [undoDepth, setUndoDepth] = useState(0);

  // Reopen triggers for Video extraction sessions & Studio exports stored in History
  const [reopenVideoEntry, setReopenVideoEntry] = useState<MediaHistoryRecord | null>(null);
  const [reopenStudioEntry, setReopenStudioEntry] = useState<MediaHistoryRecord | null>(null);
  const [historyRefreshToken, setHistoryRefreshToken] = useState(0);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore
    }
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

  const updateBrowserRunState = useCallback(async (updated: StoredBrowserRun) => {
    setActiveBrowserRun(updated);
    setActiveResult(updated.result);
    setActiveRunId(updated.id);
    setUndoDepth(updated.undoStack.length);
    try {
      await saveBrowserRun(updated);
    } catch {
      // quota error surfaced by callers if needed
    }
  }, []);

  const clearActiveRunState = useCallback(() => {
    setActiveBrowserRun(null);
    setActiveResult(null);
    setActiveRunId(null);
    setUndoDepth(0);
    setReopenVideoEntry(null);
    setReopenStudioEntry(null);
    setHistoryRefreshToken((n) => n + 1);
  }, []);

  const bumpHistory = useCallback(() => {
    setHistoryRefreshToken((n) => n + 1);
  }, []);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));
  };

  return (
    <div className="min-h-screen bg-[var(--fn-bg)] text-[var(--fn-ink)] flex flex-col">
      <header className="border-b border-[var(--fn-border)] bg-[var(--fn-bg)] sticky top-0 z-30">
        <div className="max-w-[1280px] mx-auto px-4 sm:px-8">
          <div className="h-14 sm:h-16 flex items-center justify-between gap-3">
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
              <PWAInstallButton />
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
                onClick={toggleTheme}
                aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
                title={`Theme: ${theme}`}
                className="p-2 border border-[var(--fn-border)] hover:border-[var(--fn-ink)] text-[var(--fn-ink)] cursor-pointer"
              >
                {theme === 'light' ? (
                  <Moon className="w-3.5 h-3.5" />
                ) : (
                  <Sun className="w-3.5 h-3.5" />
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

      {/* All tabs stay mounted so switching tabs NEVER stops work or resets inputs */}
      <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-8 py-8 sm:py-12">
        <div className={activeTab === 'sort' ? '' : 'hidden'} aria-hidden={activeTab !== 'sort'}>
          <SortView
            health={health}
            activeResult={activeResult}
            activeRunId={activeRunId}
            activeBrowserRun={activeBrowserRun}
            undoDepth={undoDepth}
            onBrowserRunReady={(run) => {
              setActiveBrowserRun(run);
              setActiveResult(run.result);
              setActiveRunId(run.id);
              setUndoDepth(run.undoStack.length);
              bumpHistory();
            }}
            onBrowserRunUpdated={updateBrowserRunState}
            onResultReady={(res, rid, depth) => {
              setActiveBrowserRun(null);
              setActiveResult(res);
              if (rid !== undefined) setActiveRunId(rid);
              if (depth !== undefined) setUndoDepth(depth);
              bumpHistory();
            }}
            onClearActiveRun={clearActiveRunState}
            onRefreshHealth={refreshHealth}
          />
        </div>

        <div className={activeTab === 'video' ? '' : 'hidden'} aria-hidden={activeTab !== 'video'}>
          <VideoExtractView
            health={health}
            reopenEntry={reopenVideoEntry}
            onReopenConsumed={() => setReopenVideoEntry(null)}
            onVideoSavedToHistory={bumpHistory}
            onSortedVideoRun={(run) => {
              setActiveBrowserRun(run);
              setActiveResult(run.result);
              setActiveRunId(run.id);
              setUndoDepth(run.undoStack.length);
              bumpHistory();
              setActiveTab('sort');
            }}
          />
        </div>

        <div className={activeTab === 'studio' ? '' : 'hidden'} aria-hidden={activeTab !== 'studio'}>
          <StudioView
            health={health}
            activeBrowserRun={activeBrowserRun}
            reopenExport={reopenStudioEntry}
            onReopenConsumed={() => setReopenStudioEntry(null)}
            onExportSavedToHistory={bumpHistory}
          />
        </div>

        <div className={activeTab === 'history' ? '' : 'hidden'} aria-hidden={activeTab !== 'history'}>
          <HistoryView
            health={health}
            refreshToken={historyRefreshToken}
            onReopenBrowserRun={(run) => {
              setActiveBrowserRun(run);
              setActiveResult(run.result);
              setActiveRunId(run.id);
              setUndoDepth(run.undoStack.length);
              setActiveTab('sort');
            }}
            onReopenRun={(res, rid, depth) => {
              setActiveBrowserRun(null);
              setActiveResult(res);
              setActiveRunId(rid);
              setUndoDepth(depth);
              setActiveTab('sort');
            }}
            onReopenVideoHistory={(entry) => {
              setReopenVideoEntry(entry);
              setActiveTab('video');
            }}
            onReopenStudioHistory={(entry) => {
              setReopenStudioEntry(entry);
              setActiveTab('studio');
            }}
            onAllDataCleared={clearActiveRunState}
          />
        </div>

        <div className={activeTab === 'extras' ? '' : 'hidden'} aria-hidden={activeTab !== 'extras'}>
          <ExtrasView
            health={health}
            activeRunId={activeRunId}
            activeResult={activeResult}
            activeBrowserRun={activeBrowserRun}
            undoDepth={undoDepth}
            onBrowserRunUpdated={updateBrowserRunState}
            onResultUpdated={(res, rid, depth) => {
              setActiveResult(res);
              setActiveRunId(rid);
              setUndoDepth(depth);
            }}
          />
        </div>
      </main>

      <footer className="border-t border-[var(--fn-border)] py-6 px-4 sm:px-8">
        <div className="max-w-[1280px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-[var(--fn-muted)]">
          <span>FaceNest — Private, on-device photo sorting · Originals never modified</span>
          <span>
            {health?.engine_ready
              ? `Optional local speed boost connected (${health.active_provider})`
              : 'Works online or offline · Saved privately on your device'}
          </span>
        </div>
      </footer>

      <OfflineIndicator />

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
