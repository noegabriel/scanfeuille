// Offline cache + cross-origin isolation headers (enables multi-threaded WASM when WebGPU is unavailable).
const VERSION = 'scanfeuille-v5';
const SHELL = [
  './', 'index.html', 'css/app.css', 'js/app.js', 'js/detector.js', 'js/pdf.js', 'js/worker.js',
  'manifest.webmanifest', 'icons/icon-180.png', 'icons/icon-192.png', 'icons/icon-512.png',
];
// Large files: cached on first use (the worker downloads them at start-up).
const LARGE = /\/(models|vendor)\//;

self.addEventListener('install', e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k !== VERSION) await caches.delete(k);
    await self.clients.claim();
  })());
});

function isolate(res) {
  if (!res || res.type === 'opaque' || res.status === 0) return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(VERSION);
    if (LARGE.test(url.pathname)) {
      // Cache-first: the model and the runtime never change within a version.
      const hit = await cache.match(e.request);   // URL carries the model version
      if (hit) return isolate(hit);
      const res = await fetch(e.request, { cache: 'no-store' });
      if (res.ok) e.waitUntil(cache.put(e.request, res.clone()));   // stream to the page meanwhile (progress bar)
      return isolate(res);
    }
    // App shell: network first (fresh code when online), cache when offline.
    try {
      const res = await fetch(e.request);
      if (res.ok) cache.put(e.request, res.clone());
      return isolate(res);
    } catch {
      const hit = await cache.match(e.request, { ignoreSearch: true }) || (e.request.mode === 'navigate' && await cache.match('index.html'));
      return isolate(hit || Response.error());
    }
  })());
});
