import { getBrowserRun, listBrowserRunSummaries } from './utils/facenestDb';
import { useCallback, useEffect, useRef, useState, type TouchEvent } from 'react';
import { Moon, RefreshCw, Sun } from 'lucide-react';
import { backendApi } from './api/backendClient';
import { FaceNestLogo } from './components/FaceNestLogo';
import { LogoOptionsPanel } from './components/LogoOptionsPanel';
import { OfflineIndicator, PWAInstallButton } from './components/PWAControls';
import { SortView } from './components/SortView';
import { FindPeopleView } from './components/FindPeopleView';
import { VideoExtractView } from './components/VideoExtractView';
import { StudioView } from './components/StudioView';
import { HistoryView } from './components/HistoryView';
import { ExtrasView } from './components/ExtrasView';
import { TrainingDashboard } from './components/TrainingDashboard';
import { PrivacyConsentModal } from './components/PrivacyConsentModal';
import { OwnerDashboard } from './components/OwnerDashboard';
import {
  addFeatureActiveSeconds,
  flushAnalyticsSession,
  getAnalyticsConsent,
  initializeConsentedSession,
  trackFeatureVisit,
  type TrackedFeature,
} from './services/usageAnalytics';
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
  { id: 'find', label: 'Find People' },
  { id: 'video', label: 'Video' },
  { id: 'studio', label: 'Studio' },
  { id: 'training', label: 'Training' },
  { id: 'history', label: 'History' },
  { id: 'extras', label: 'Extras' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>(() => {
    const saved = localStorage.getItem('facenest_tab');
    return saved && ['sort', 'find', 'video', 'studio', 'training', 'history', 'extras'].includes(saved)
      ? (saved as AppTab)
      : 'sort';
  });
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
  const [showPrivacyModal, setShowPrivacyModal] = useState(false);
  const [showOwnerDashboard, setShowOwnerDashboard] = useState(false);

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
      : listBrowserRunSummaries().then((all) => [...all].sort((a, b) => b.createdAt - a.createdAt)[0]?.id);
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
    trackFeatureVisit(activeTab as TrackedFeature);
  }, [activeTab]);
  useEffect(() => {
    if (activeRunId) localStorage.setItem('facenest_run', activeRunId);
  }, [activeRunId]);

  // Consent-gated usage analytics: zero network/Firestore writes unless user explicitly opted in.
  useEffect(() => {
    if (getAnalyticsConsent() === 'granted') {
      void initializeConsentedSession(activeTab as TrackedFeature);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const activeTabRef = { current: activeTab as TrackedFeature };
    activeTabRef.current = activeTab as TrackedFeature;
    const tick = window.setInterval(() => {
      if (document.visibilityState === 'visible' && getAnalyticsConsent() === 'granted') {
        addFeatureActiveSeconds(activeTabRef.current, 10);
      }
    }, 10000);
    const onHide = () => {
      if (document.visibilityState === 'hidden') {
        void flushAnalyticsSession();
      }
    };
    const onUnload = () => {
      void flushAnalyticsSession();
    };
    document.addEventListener('visibilitychange', onHide);
    window.addEventListener('beforeunload', onUnload);
    return () => {
      window.clearInterval(tick);
      document.removeEventListener('visibilitychange', onHide);
      window.removeEventListener('beforeunload', onUnload);
    };
  }, [activeTab]);
  const [undoDepth, setUndoDepth] = useState(0);

  // Reopen triggers for Video extraction sessions, Studio exports & Find My People runs stored in History
  const [reopenVideoEntry, setReopenVideoEntry] = useState<MediaHistoryRecord | null>(null);
  const [reopenStudioEntry, setReopenStudioEntry] = useState<MediaHistoryRecord | null>(null);
  const [reopenFindEntry, setReopenFindEntry] = useState<MediaHistoryRecord | null>(null);
  const [historyRefreshToken, setHistoryRefreshToken] = useState(0);
  const [pullDistance, setPullDistance] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const touchStartYRef = useRef<number | null>(null);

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

  const handleTouchStart = (e: TouchEvent<HTMLDivElement>) => {
    if (window.scrollY <= 0 && e.touches.length === 1) {
      touchStartYRef.current = e.touches[0].clientY;
    } else {
      touchStartYRef.current = null;
    }
  };

  const handleTouchMove = (e: TouchEvent<HTMLDivElement>) => {
    if (touchStartYRef.current === null || refreshing) return;
    const dy = e.touches[0].clientY - touchStartYRef.current;
    if (dy > 0 && window.scrollY <= 0) {
      setPullDistance(Math.min(84, dy * 0.55));
    } else if (dy < 0) {
      setPullDistance(0);
    }
  };

  const handleTouchEnd = async () => {
    const shouldRefresh = pullDistance >= 64 && !refreshing;
    touchStartYRef.current = null;
    if (!shouldRefresh) {
      setPullDistance(0);
      return;
    }
    setRefreshing(true);
    setPullDistance(44);
    try {
      await refreshHealth();
      bumpHistory();
      const savedRunId = activeRunId || localStorage.getItem('facenest_run');
      if (savedRunId) {
        const latest = await getBrowserRun(savedRunId);
        if (latest) {
          setActiveBrowserRun(latest);
          setActiveResult(latest.result);
          setActiveRunId(latest.id);
          setUndoDepth(latest.undoStack.length);
        }
      }
      // Keep the user on the exact same screen & tab
    } finally {
      window.setTimeout(() => {
        setRefreshing(false);
        setPullDistance(0);
      }, 280);
    }
  };

  return (
    <div
      className="min-h-screen bg-[var(--fn-bg)] text-[var(--fn-ink)] flex flex-col overflow-x-hidden"
      onTouchStart={handleTouchStart}
      onTouchMove={handleTouchMove}
      onTouchEnd={() => void handleTouchEnd()}
      onTouchCancel={() => {
        touchStartYRef.current = null;
        setPullDistance(0);
      }}
    >
      {pullDistance > 8 && (
        <div
          className="fixed top-0 left-0 right-0 z-50 flex items-center justify-center pointer-events-none fn-transition"
          style={{ transform: `translateY(${Math.min(56, pullDistance - 24)}px)` }}
        >
          <span className="px-3 py-1.5 bg-[var(--fn-ink)] text-[var(--fn-bg)] text-[11px] font-medium inline-flex items-center gap-1.5 shadow-sm">
            <RefreshCw className={`w-3 h-3 ${refreshing ? 'animate-spin' : ''}`} />
            {refreshing
              ? 'Refreshing view...'
              : pullDistance >= 64
                ? 'Release to refresh'
                : 'Pull to refresh'}
          </span>
        </div>
      )}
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
            className="sm:hidden flex items-center gap-1 overflow-x-auto border-t border-[var(--fn-border)] -mx-4 px-4"
            aria-label="Mobile navigation"
          >
            {TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`text-[12px] font-medium min-h-[44px] px-2.5 py-2.5 border-b-2 fn-transition cursor-pointer whitespace-nowrap ${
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
      <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-8 py-5 sm:py-12">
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

        <div className={activeTab === 'find' ? '' : 'hidden'} aria-hidden={activeTab !== 'find'}>
          <FindPeopleView
            reopenEntry={reopenFindEntry}
            onReopenConsumed={() => setReopenFindEntry(null)}
            onSavedToHistory={bumpHistory}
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

        <div className={activeTab === 'training' ? '' : 'hidden'} aria-hidden={activeTab !== 'training'}>
          <TrainingDashboard />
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
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
            onReopenStudioHistory={(entry) => {
              setReopenStudioEntry(entry);
              setActiveTab('studio');
              try {
                localStorage.setItem('facenest_tab', 'studio');
              } catch {
                // ignore
              }
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
            onReopenFindHistory={(entry) => {
              setReopenFindEntry(entry);
              setActiveTab('find');
              try {
                localStorage.setItem('facenest_tab', 'find');
              } catch {
                // ignore
              }
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
            onAllDataCleared={clearActiveRunState}
          />
        </div>

        <div className={activeTab === 'extras' ? '' : 'hidden'} aria-hidden={activeTab !== 'extras'}>
          <ExtrasView
            health={health}
            refreshToken={historyRefreshToken}
            activeRunId={activeRunId}
            activeResult={activeResult}
            activeBrowserRun={activeBrowserRun}
            undoDepth={undoDepth}
            onBrowserRunSelected={(run) => {
              setActiveBrowserRun(run);
              setActiveResult(run.result);
              setActiveRunId(run.id);
              setUndoDepth(run.undoStack.length);
            }}
            onBrowserRunUpdated={updateBrowserRunState}
            onResultUpdated={(res, rid, depth) => {
              setActiveResult(res);
              setActiveRunId(rid);
              setUndoDepth(depth);
            }}
            onOpenVideoTab={() => {
              setActiveTab('video');
              try {
                localStorage.setItem('facenest_tab', 'video');
              } catch {
                // ignore
              }
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
          />
        </div>
      </main>

      <footer className="border-t border-[var(--fn-border)] py-6 px-4 sm:px-8">
        <div className="max-w-[1280px] mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-[var(--fn-muted)]">
          <span>FaceNest — Private, on-device photo sorting · Originals never modified</span>
          <div className="flex flex-wrap items-center gap-3">
            <span>
              {health?.engine_ready
                ? `Optional local speed boost connected (${health.active_provider})`
                : 'Works online or offline · Saved privately on your device'}
            </span>
            <button
              type="button"
              onClick={() => setShowPrivacyModal(true)}
              className="underline hover:text-[var(--fn-ink)] cursor-pointer"
            >
              Privacy
            </button>
            <button
              type="button"
              onClick={() => setShowOwnerDashboard(true)}
              className="underline hover:text-[var(--fn-ink)] cursor-pointer"
            >
              Owner
            </button>
          </div>
        </div>
      </footer>

      <OfflineIndicator />

      <PrivacyConsentModal
        forceOpen={showPrivacyModal}
        onClose={() => setShowPrivacyModal(false)}
      />

      {showOwnerDashboard && (
        <OwnerDashboard onClose={() => setShowOwnerDashboard(false)} />
      )}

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
