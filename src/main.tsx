import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import './index.css';
import './ui/art/art.css';

if ('serviceWorker' in navigator && import.meta.env.PROD) {
  const pageLoadedAt = Date.now();
  const hadControllerAtBoot = Boolean(navigator.serviceWorker.controller);
  let reloadedForUpdate = false;

  navigator.serviceWorker.addEventListener('controllerchange', () => {
    // Only auto-reload when upgrading an already-installed SW right after opening the app
    // (never interrupt an in-progress game minutes later).
    if (!hadControllerAtBoot || reloadedForUpdate) return;
    if (Date.now() - pageLoadedAt > 15_000) return;
    reloadedForUpdate = true;
    window.location.reload();
  });

  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('/sw.js', { updateViaCache: 'none' })
      .then((reg) => {
        document.addEventListener('visibilitychange', () => {
          if (document.visibilityState === 'visible') {
            reg.update().catch(() => {});
          }
        });
      })
      .catch(() => {
        // Non-fatal if SW registration fails in dev/private contexts
      });
  });
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
