import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

// Offline bundled fonts (no external CDN requests)
import '@fontsource/newsreader/400.css';
import '@fontsource/newsreader/500.css';
import '@fontsource/newsreader/600.css';
import '@fontsource/newsreader/400-italic.css';
import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';

import App from './App.tsx';
import './index.css';
import { registerSW } from 'virtual:pwa-register';

const COI_RELOAD_KEY = 'facenest.coiReloaded';

function setupIsolationServiceWorker(): void {
  if (typeof window === 'undefined' || !('serviceWorker' in navigator) || !window.isSecureContext) {
    return;
  }

  // Never force-reload inside an embedded preview iframe (e.g. AI Studio preview).
  let isTopLevel = false;
  try {
    isTopLevel = window.self === window.top;
  } catch {
    isTopLevel = false;
  }

  if (window.crossOriginIsolated) {
    try {
      sessionStorage.removeItem(COI_RELOAD_KEY);
    } catch {
      // ignore
    }
  }

  const maybeReloadOnceForCoi = () => {
    if (!isTopLevel || window.crossOriginIsolated) return;
    try {
      if (sessionStorage.getItem(COI_RELOAD_KEY) === '1') return;
      sessionStorage.setItem(COI_RELOAD_KEY, '1');
    } catch {
      return;
    }
    window.location.reload();
  };

  registerSW({
    immediate: true,
    onRegisteredSW(_swUrl, registration) {
      if (!registration || window.crossOriginIsolated || !isTopLevel) return;
      navigator.serviceWorker.addEventListener('controllerchange', () => {
        maybeReloadOnceForCoi();
      }, { once: true });
      if (navigator.serviceWorker.controller) {
        // Already controlled by an older SW without isolation headers — update so the new SW claims this tab.
        void registration.update().catch(() => {});
      }
    },
  });
}

setupIsolationServiceWorker();

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
