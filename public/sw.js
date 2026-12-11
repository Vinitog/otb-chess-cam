const CACHE_NAME = 'otb-chess-cam-v10';
const ASSET_CACHE_NAME = 'otb-chess-cam-assets-v1';
const APP_SHELL = ['/', '/index.html', '/manifest.webmanifest', '/icon.svg'];
const PRESERVED_CACHES = new Set([
  ASSET_CACHE_NAME,
  'otb-chess-cam-models-v1',
  'maia3-onnx-models-v1',
]);

function isHtmlResponse(response) {
  const contentType = (response && response.headers && response.headers.get('content-type')) || '';
  return contentType.toLowerCase().includes('text/html');
}

function offlineResponse() {
  return new Response('Offline', {
    status: 503,
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter(
              (key) =>
                key !== CACHE_NAME &&
                !PRESERVED_CACHES.has(key) &&
                /^otb-chess-cam-v\d+$/.test(key)
            )
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  // Never intercept Lichess API streams, local CV server API/WS, Vision proxy, or cross-origin model downloads
  if (url.origin !== self.location.origin || url.pathname.startsWith('/api/')) {
    return;
  }

  // Network-first for HTML navigations and app shell metadata so deployments take effect immediately
  const isNavigationOrShell =
    request.mode === 'navigate' ||
    url.pathname === '/' ||
    url.pathname === '/index.html' ||
    url.pathname === '/manifest.webmanifest';

  if (isNavigationOrShell) {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.status === 200 && response.type === 'basic') {
            if (url.pathname === '/' || url.pathname === '/index.html') {
              const rootClone = response.clone();
              const indexClone = response.clone();
              caches.open(CACHE_NAME).then((cache) =>
                Promise.all([
                  cache.put('/', rootClone),
                  cache.put('/index.html', indexClone),
                ])
              );
            } else {
              const clone = response.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
            }
          }
          return response;
        })
        .catch(() =>
          caches
            .match(request)
            .then((cached) => cached || caches.match('/index.html'))
            .then((fallback) => fallback || offlineResponse())
        )
    );
    return;
  }

  // Strict cache-first (no background re-fetch on hit, preserved across shell upgrades) for
  // content-hashed Vite /assets/* and versioned WASM /litert/*, /ort/* assets.
  const isImmutableAsset =
    url.pathname.startsWith('/assets/') ||
    url.pathname.startsWith('/litert/') ||
    url.pathname.startsWith('/ort/');

  if (isImmutableAsset) {
    event.respondWith(
      caches.open(ASSET_CACHE_NAME).then((cache) =>
        cache.match(request).then((cached) => {
          if (cached) return cached;
          return fetch(request)
            .then((response) => {
              if (
                response &&
                response.status === 200 &&
                response.type === 'basic' &&
                !isHtmlResponse(response)
              ) {
                cache.put(request, response.clone());
              }
              return response;
            })
            .catch(() => offlineResponse());
        })
      )
    );
    return;
  }

  // Cache-first for other same-origin static files (never cache HTML fallback responses)
  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) return cached;
      return fetch(request)
        .then((response) => {
          if (
            response &&
            response.status === 200 &&
            response.type === 'basic' &&
            !isHtmlResponse(response)
          ) {
            const clone = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
          }
          return response;
        })
        .catch(() => offlineResponse());
    })
  );
});
