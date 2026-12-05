import { detectSheet, lumaFromRGBA, quadArea, quadDistance, quadLerp, orderQuad, FULL_QUAD } from './detector.js';
import { buildPDF, pdfFileName } from './pdf.js';

const $ = id => document.getElementById(id);
const FRAMES_FOR_AUTO_CAPTURE = 14;   // ≈ 1.2 s at ~12 detections/s (same as iOS)

const state = {
  screen: null,
  pages: [],            // {id, original: Blob, preview: Blob, quad, rotation, filter, blob, url, thumbUrl, width, height, usedModel, busy}
  selected: null,
  autoCapture: true,
  capturing: false,
  exportedOnce: false,
  model: { state: 'idle', progress: 0, backend: null },
};

// ───────────────────────── Worker ─────────────────────────

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const pending = new Map();
let nextId = 1;
worker.onmessage = ({ data: m }) => {
  if (m.type === 'log') { console.info('[ScanFeuille]', m.text); return; }
  if (m.type === 'model') {
    state.model = { ...state.model, ...m };
    if (m.state === 'compiling') markBusy('model', true);   // the memory-hungry part
    if (m.state === 'ready' || m.state === 'error') markBusy('model', false);
    renderModelStatus(); return;
  }
  const p = pending.get(m.id);
  if (!p) return;
  pending.delete(m.id);
  m.type === 'error' ? p.reject(new Error(m.message)) : p.resolve(m);
};
worker.onerror = e => console.error('worker', e);

// ───────────────────────── Memory safety ─────────────────────────
// iOS Safari kills a tab that uses too much memory and reloads it ("a problem repeatedly occurred").
// A marker is stored while the model starts and while a page is processed; if it is still there at the next
// start, the tab died: step down to a lighter mode (1: pages ≤ 2000 px, 2: no neural network).
const qs = new URLSearchParams(location.search);
if (qs.has('reset')) { localStorage.removeItem('sf-safe'); localStorage.removeItem('sf-busy'); }
let SAFE = Number(localStorage.getItem('sf-safe') || 0);
const crashedDuring = localStorage.getItem('sf-busy');
if (crashedDuring) {
  SAFE = Math.min(2, SAFE + 1);
  localStorage.setItem('sf-safe', String(SAFE));
  localStorage.removeItem('sf-busy');
}
const LIMITS = { maxSide: SAFE >= 1 ? 2000 : 3000, useModel: SAFE < 2 };
const busy = new Set();
// A normal close/reload fires pagehide; a tab killed for memory does not.
window.addEventListener('pagehide', () => localStorage.removeItem('sf-busy'));
window.addEventListener('pageshow', () => { if (busy.size) localStorage.setItem('sf-busy', [...busy].join(',')); });
function markBusy(tag, on) {
  on ? busy.add(tag) : busy.delete(tag);
  if (busy.size) localStorage.setItem('sf-busy', [...busy].join(',')); else localStorage.removeItem('sf-busy');
}

function runWorker(msg, transfer) {
  const id = nextId++;
  const tag = 'process' + id;
  if (msg.type === 'process') { markBusy(tag, true); msg = { maxSide: LIMITS.maxSide, useModel: LIMITS.useModel, ...msg }; }
  return new Promise((resolve, reject) => { pending.set(id, { resolve, reject }); worker.postMessage({ ...msg, id }, transfer); })
    .finally(() => markBusy(tag, false));
}
if (LIMITS.useModel) {
  worker.postMessage({ type: 'init', ep: qs.get('ep') });   // downloads (or reads from cache) and warms up the shadow model
} else {
  state.model = { state: 'off' };
}

// ───────────────────────── Screens ─────────────────────────

function show(screen) {
  for (const s of ['camera', 'processing', 'review', 'crop']) $(s).hidden = s !== screen;
  const prev = state.screen;
  state.screen = screen;
  if (screen === 'camera') { startCamera(); renderCameraBottom(); }
  else if (prev === 'camera') stopCamera();
  if (screen === 'review') renderReview();
  document.querySelector('meta[name=theme-color]').content = screen === 'review' ? '#f9f9f9' : '#000000';
}

// ───────────────────────── Camera ─────────────────────────

const video = $('video');
let stream = null, track = null, detectTimer = 0, torchOn = false;
const live = { quad: null, smoothed: null, stable: 0, missed: 0, steadiness: 0, last: 0 };
const detCanvas = document.createElement('canvas');
const detCtx = detCanvas.getContext('2d', { willReadFrequently: true });

async function startCamera() {
  if (stream) return;
  $('cam-error').hidden = true;
  if (!navigator.mediaDevices?.getUserMedia) {
    return cameraError(window.isSecureContext
      ? 'Ce navigateur ne donne pas accès à l’appareil photo. Importez une photo à la place.'
      : 'L’appareil photo n’est disponible qu’en HTTPS. Ouvrez l’app via l’adresse https:// affichée par le serveur, ou importez une photo.');
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: SAFE ? 2560 : 3264 }, height: { ideal: SAFE ? 1920 : 2448 } },
    });
    if (state.screen !== 'camera') { stopCamera(); return; }
    track = stream.getVideoTracks()[0];
    video.srcObject = stream;
    await video.play().catch(() => {});
    const caps = track.getCapabilities?.() || {};
    $('torch').hidden = !caps.torch;
    try { if (caps.focusMode?.includes('continuous')) await track.applyConstraints({ advanced: [{ focusMode: 'continuous' }] }); } catch {}
    Object.assign(live, { quad: null, smoothed: null, stable: 0, missed: 0, steadiness: 0 });
    state.capturing = false;
    detectLoop();
  } catch (e) {
    stream = null;
    cameraError(e.name === 'NotAllowedError'
      ? 'Autorisez l’appareil photo pour ce site (réglages du navigateur), ou importez une photo. Rien n’est envoyé sur Internet.'
      : `Appareil photo indisponible (${e.name || e.message}). Vous pouvez importer une photo.`);
  }
}

function cameraError(text) {
  $('cam-error-text').textContent = text;
  $('cam-error').hidden = false;
  renderHint();
}

function stopCamera() {
  cancelAnimationFrame(detectTimer);
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; track = null; torchOn = false;
  video.srcObject = null;
  setTorchIcon();
}

function detectLoop() {
  detectTimer = requestAnimationFrame(detectLoop);
  const now = performance.now();
  if (now - live.last < 80 || !video.videoWidth || state.capturing) return;
  live.last = now;
  const vw = video.videoWidth, vh = video.videoHeight;
  const w = 320, h = Math.round(320 * vh / vw);
  if (detCanvas.width !== w || detCanvas.height !== h) { detCanvas.width = w; detCanvas.height = h; }
  detCtx.drawImage(video, 0, 0, w, h);
  const det = detectSheet(lumaFromRGBA(detCtx.getImageData(0, 0, w, h).data, w, h));
  const found = det.confidence === 'medium' ? det.quad : null;

  let steady = 0;
  if (found) {
    live.missed = 0;
    if (live.smoothed) {
      const moved = quadDistance(live.smoothed, found);
      live.stable = moved < 0.025 ? live.stable + 1 : 0;
      live.smoothed = quadLerp(live.smoothed, found, moved > 0.15 ? 1 : 0.55);
    } else { live.smoothed = found; live.stable = 0; }
    if (quadArea(found) > 0.12) steady = Math.min(1, live.stable / FRAMES_FOR_AUTO_CAPTURE);
  } else {
    live.missed++; live.stable = 0;
    if (live.missed > 4) live.smoothed = null;   // tolerate brief misses without flicker
  }
  live.quad = live.smoothed;
  live.steadiness = state.autoCapture ? steady : 0;
  renderOverlay();
  if (state.autoCapture && steady >= 1 && !state.capturing) capture();
}

/** Rect of the displayed video inside the viewport (object-fit: contain). */
function videoRect() {
  const vp = $('viewport').getBoundingClientRect();
  const vw = video.videoWidth || 3, vh = video.videoHeight || 4;
  const s = Math.min(vp.width / vw, vp.height / vh);
  const w = vw * s, h = vh * s;
  return { x: (vp.width - w) / 2, y: (vp.height - h) / 2, w, h, vpw: vp.width, vph: vp.height };
}

function renderOverlay() {
  const r = videoRect();
  const svg = $('overlay');
  svg.setAttribute('viewBox', `0 0 ${r.vpw} ${r.vph}`);
  const pts = live.quad ? live.quad.map(p => `${(r.x + p.x * r.w).toFixed(1)},${(r.y + p.y * r.h).toFixed(1)}`).join(' ') : '';
  $('quad-fill').setAttribute('points', pts);
  $('quad-line').setAttribute('points', pts);
  $('steady-ring').style.strokeDashoffset = String(232.5 * (1 - live.steadiness));
  renderHint();
}

function renderHint() {
  let text;
  if (state.capturing) text = 'Capture…';
  else if (!stream) text = 'Importez une photo de la feuille';
  else if (!live.quad) text = 'Cadrez la feuille avec ses bords, ou appuyez pour tout scanner';
  else if (state.autoCapture) text = live.steadiness > 0.1 ? 'Ne bougez plus…' : 'Document détecté';
  else text = 'Document détecté · appuyez pour scanner';
  const el = $('hint');
  if (el.textContent !== text) el.textContent = text;
}

async function capture() {
  if (state.capturing) return;
  if (!stream || !video.videoWidth) { $('file-input').click(); return; }
  state.capturing = true;
  $('shutter').classList.add('busy');
  navigator.vibrate?.(15);
  const flash = $('flash'); flash.classList.remove('go'); void flash.offsetWidth; flash.classList.add('go');
  renderHint();
  try {
    const hint = live.quad;
    const bitmap = await capped(video, video.videoWidth, video.videoHeight);
    drawProcessingPreview(bitmap);
    await addPhoto(bitmap, { hint, original: null });
  } catch (e) {
    console.error(e);
    showAlert('Capture impossible', String(e.message || e));
    show(state.pages.length ? 'review' : 'camera');
  } finally {
    state.capturing = false;
    $('shutter').classList.remove('busy');
  }
}

function setTorchIcon() {
  $('torch').querySelector('use').setAttribute('href', torchOn ? '#i-bolt' : '#i-bolt-slash');
  $('torch').setAttribute('aria-label', torchOn ? 'Éteindre la lampe' : 'Allumer la lampe');
}

$('torch').onclick = async () => {
  if (!track) return;
  try { await track.applyConstraints({ advanced: [{ torch: !torchOn }] }); torchOn = !torchOn; setTorchIcon(); } catch {}
};
$('auto-toggle').onclick = () => {
  state.autoCapture = !state.autoCapture;
  const b = $('auto-toggle');
  b.textContent = state.autoCapture ? 'AUTO' : 'MANUEL';
  b.classList.toggle('on', state.autoCapture);
  b.setAttribute('aria-label', state.autoCapture ? 'Capture automatique activée' : 'Capture manuelle');
  live.stable = 0; live.steadiness = 0; renderOverlay();
};
$('shutter').onclick = () => capture();
$('import-btn').onclick = () => $('file-input').click();
$('cam-retry').onclick = () => { stopCamera(); startCamera(); };
$('thumb-btn').onclick = () => show('review');
$('file-input').onchange = async e => {
  const files = [...e.target.files];
  e.target.value = '';
  for (const f of files) {
    try {
      const bitmap = await decodeImage(f);
      drawProcessingPreview(bitmap);
      await addPhoto(bitmap, { hint: null, original: f });
    } catch (err) {
      console.error(err);
      showAlert('Image illisible', `${f.name} n’a pas pu être ouverte.`);
    }
  }
  if (!state.pages.length) show('camera');
};

function renderCameraBottom() {
  const last = state.pages[state.pages.length - 1];
  $('thumb-btn').hidden = !last;
  if (last) {
    $('thumb-img').src = last.thumbUrl;
    $('thumb-badge').textContent = state.pages.length;
    $('thumb-btn').setAttribute('aria-label', `Voir les ${state.pages.length} pages`);
  }
}

window.addEventListener('resize', () => { if (state.screen === 'camera') renderOverlay(); if (state.screen === 'crop') layoutCrop(); });
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopCamera();
  else if (state.screen === 'camera') startCamera();
});

// ───────────────────────── Model status ─────────────────────────

let chipTimer = 0;
function renderModelStatus() {
  const m = state.model, chip = $('ai-chip'), label = chip.querySelector('span');
  clearTimeout(chipTimer);
  chip.classList.remove('fade');
  let text = '';
  if (m.state === 'loading') text = `Modèle IA ${Math.round(m.progress * 100)} %`;
  else if (m.state === 'compiling') text = 'Préparation IA…';
  else if (m.state === 'ready') {
    text = m.backend === 'webgpu' ? 'IA prête · GPU' : 'IA prête · CPU';
    chipTimer = setTimeout(() => chip.classList.add('fade'), 2500);
  } else if (m.state === 'error') text = 'IA indisponible · mode simple';
  else if (m.state === 'off') text = 'Mode économe · sans IA';
  chip.hidden = !text;
  label.textContent = text;
  const sub = $('processing-sub');
  if (state.screen === 'processing') {
    sub.textContent = m.state === 'loading' ? `Premier lancement : téléchargement du modèle IA (${Math.round(m.progress * 100)} %)`
                    : m.state === 'compiling' ? 'Préparation du modèle IA…'
                    : m.state === 'off' ? 'Méthode simple (mode économe)' : 'Suppression des ombres par IA';
  }
}

// ───────────────────────── Pages ─────────────────────────

/** Bitmap of `src`, at most LIMITS.maxSide on its long side: pages are never bigger, so no 12-Mpx copies. */
async function capped(src, w, h) {
  const s = Math.min(1, LIMITS.maxSide / Math.max(w, h));
  if (s >= 1) return createImageBitmap(src);
  return createImageBitmap(src, { resizeWidth: Math.round(w * s), resizeHeight: Math.round(h * s), resizeQuality: 'high' });
}

async function decodeImage(blob) {
  let full;
  try { full = await createImageBitmap(blob, { imageOrientation: 'from-image' }); }
  catch {
    // Fallback (e.g. HEIC on some browsers): let an <img> decode it.
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image(); img.src = url; await img.decode();
      return await capped(img, img.naturalWidth, img.naturalHeight);
    } finally { URL.revokeObjectURL(url); }
  }
  if (Math.max(full.width, full.height) <= LIMITS.maxSide) return full;
  const small = await capped(full, full.width, full.height);
  full.close();
  return small;
}

function drawProcessingPreview(bitmap) {
  const c = $('processing-preview');
  const s = Math.min(1, 900 / Math.max(bitmap.width, bitmap.height));
  c.width = Math.round(bitmap.width * s); c.height = Math.round(bitmap.height * s);
  c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
  show('processing');
  renderModelStatus();
}

/** Right after the shutter: detect → flatten → remove shadows, all on the device. */
async function addPhoto(bitmap, { hint, original }) {
  const res = await runWorker({ type: 'process', bitmap, quad: null, hint, filter: 'color', rotation: 0,
                                wantOriginal: !original, wantPreview: true }, [bitmap]);
  const page = { id: crypto.randomUUID(), original: original || res.originalBlob, preview: res.previewBlob,
                 quad: res.quad, rotation: 0, filter: 'color', busy: false };
  setResult(page, res);
  state.pages.push(page);
  state.selected = page.id;
  show('review');
}

function setResult(page, res) {
  if (page.url) URL.revokeObjectURL(page.url);
  if (page.thumbUrl) URL.revokeObjectURL(page.thumbUrl);
  page.blob = res.blob; page.width = res.width; page.height = res.height;
  page.url = URL.createObjectURL(res.blob);
  page.thumbUrl = URL.createObjectURL(res.thumb);
  page.usedModel = res.usedModel;
  if (res.quad) page.quad = res.quad;
  console.info(`[ScanFeuille] page ${res.width}×${res.height}`, JSON.stringify(res.timings), res.usedModel ? `IA (${res.backend})` : 'sans IA');
}

/** Re-runs the pipeline from the original photo (new crop / filter / rotation). */
async function reprocess(page) {
  page.busy = true; renderReview();
  try {
    const bitmap = await decodeImage(page.original);
    const res = await runWorker({ type: 'process', bitmap, quad: page.quad, filter: page.filter, rotation: page.rotation }, [bitmap]);
    if (state.pages.includes(page)) setResult(page, res);
  } catch (e) {
    showAlert('Traitement impossible', String(e.message || e));
  } finally {
    page.busy = false;
    if (state.screen === 'review') renderReview();
  }
}

/** Quarter turn of the finished page only (no need to redo the whole pipeline). */
async function rotatePage(page) {
  page.rotation = (page.rotation + 1) % 4;
  page.busy = true; renderReview();
  try {
    const bmp = await createImageBitmap(page.blob);
    const c = new OffscreenCanvas(bmp.height, bmp.width);
    const x = c.getContext('2d');
    x.translate(c.width / 2, c.height / 2); x.rotate(Math.PI / 2); x.drawImage(bmp, -bmp.width / 2, -bmp.height / 2);
    const blob = await c.convertToBlob({ type: 'image/jpeg', quality: 0.86 });
    const s = Math.min(1, 240 / c.width);
    const t = new OffscreenCanvas(Math.round(c.width * s), Math.round(c.height * s));
    t.getContext('2d').drawImage(c, 0, 0, t.width, t.height);
    const thumb = await t.convertToBlob({ type: 'image/jpeg', quality: 0.8 });
    setResult(page, { blob, thumb, width: c.width, height: c.height, usedModel: page.usedModel, quad: null, timings: {} });
  } finally { page.busy = false; renderReview(); }
}

// ───────────────────────── Review ─────────────────────────

const pager = $('pager');
const current = () => state.pages.find(p => p.id === state.selected) || null;

function renderReview() {
  const n = state.pages.length;
  $('review-title').textContent = n > 1 ? `${n} pages` : '1 page';

  // Pager: reuse slides, keyed by page id.
  const existing = new Map([...pager.children].map(el => [el.dataset.id, el]));
  state.pages.forEach((p, i) => {
    let el = existing.get(p.id);
    if (!el) {
      el = document.createElement('div');
      el.className = 'slide'; el.dataset.id = p.id;
      el.innerHTML = '<img alt=""><div class="ai-tag" hidden><svg><use href="#i-sparkle"/></svg>Ombres retirées par IA</div><div class="busy" hidden><span><div class="spinner dark"></div></span></div>';
    }
    existing.delete(p.id);
    const img = el.querySelector('img');
    if (img.getAttribute('src') !== p.url) img.src = p.url;
    img.alt = `Page ${i + 1}`;
    el.querySelector('.busy').hidden = !p.busy;
    el.querySelector('.ai-tag').hidden = !(p.usedModel && p.filter !== 'original');
    if (pager.children[i] !== el) pager.insertBefore(el, pager.children[i] || null);
  });
  existing.forEach(el => el.remove());

  // Thumbnails
  const thumbs = $('thumbs');
  thumbs.classList.toggle('single', n <= 1);
  thumbs.innerHTML = '';
  state.pages.forEach((p, i) => {
    const b = document.createElement('button');
    b.className = 'thumb' + (p.id === state.selected ? ' on' : '');
    b.innerHTML = `<img alt="" src="${p.thumbUrl}"><span>${i + 1}</span>`;
    b.onclick = () => select(p.id, true);
    thumbs.appendChild(b);
  });

  const page = current();
  for (const s of document.querySelectorAll('.seg')) {
    const on = page && s.dataset.filter === page.filter;
    s.classList.toggle('on', !!on); s.setAttribute('aria-checked', on ? 'true' : 'false');
  }
  for (const id of ['crop-btn', 'rotate-btn', 'delete-btn']) $(id).disabled = !page || page.busy;
  $('export-btn').disabled = exporting || !n || state.pages.some(p => p.busy);

  requestAnimationFrame(() => scrollToSelected(false));
  preparePdf();
}

function select(id, scroll) {
  state.selected = id;
  for (const [i, el] of [...$('thumbs').children].entries()) {
    el.classList.toggle('on', state.pages[i]?.id === id);
    if (state.pages[i]?.id === id) el.scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'smooth' });
  }
  const page = current();
  for (const s of document.querySelectorAll('.seg')) s.classList.toggle('on', page && s.dataset.filter === page.filter);
  if (scroll) scrollToSelected(true);
}

let programmaticScroll = false;
function scrollToSelected(smooth) {
  const i = state.pages.findIndex(p => p.id === state.selected);
  if (i < 0) return;
  const left = i * pager.clientWidth;
  if (Math.abs(pager.scrollLeft - left) < 2) return;
  programmaticScroll = true;
  pager.scrollTo({ left, behavior: smooth ? 'smooth' : 'instant' });
  setTimeout(() => { programmaticScroll = false; }, smooth ? 400 : 50);
}
let scrollTimer = 0;
pager.addEventListener('scroll', () => {
  clearTimeout(scrollTimer);
  scrollTimer = setTimeout(() => {
    if (programmaticScroll) return;
    const i = Math.round(pager.scrollLeft / Math.max(1, pager.clientWidth));
    const p = state.pages[i];
    if (p && p.id !== state.selected) select(p.id, false);
  }, 80);
}, { passive: true });

$('add-btn').onclick = () => show('camera');
$('crop-btn').onclick = () => { const p = current(); if (p) openCrop(p); };
$('rotate-btn').onclick = () => { const p = current(); if (p && !p.busy) rotatePage(p); };
$('delete-btn').onclick = () => {
  const i = state.pages.findIndex(p => p.id === state.selected);
  if (i < 0) return;
  const [p] = state.pages.splice(i, 1);
  URL.revokeObjectURL(p.url); URL.revokeObjectURL(p.thumbUrl);
  if (!state.pages.length) { state.selected = null; show('camera'); }
  else { state.selected = state.pages[Math.min(i, state.pages.length - 1)].id; renderReview(); }
};
$('new-btn').onclick = () => {
  const n = state.pages.length;
  showSheet('Commencer un nouveau scan ?',
            state.exportedOnce ? 'Le PDF a déjà été exporté.' : 'Les pages n’ont pas encore été exportées.',
            `Effacer les ${n} page(s)`, () => {
              state.pages.forEach(p => { URL.revokeObjectURL(p.url); URL.revokeObjectURL(p.thumbUrl); });
              state.pages = []; state.selected = null; state.exportedOnce = false;
              show('camera');
            });
};
for (const s of document.querySelectorAll('.seg')) {
  s.onclick = () => {
    const p = current();
    if (!p || p.busy || p.filter === s.dataset.filter) return;
    p.filter = s.dataset.filter;
    reprocess(p);
  };
}

// ───────────────────────── Export ─────────────────────────

let exporting = false;
let pdfCache = { key: '', promise: null };
function preparePdf() {
  const key = state.pages.map(p => p.url).join('|');
  if (!state.pages.length || state.pages.some(p => p.busy)) return null;
  if (pdfCache.key !== key) pdfCache = { key, promise: buildPDF(state.pages.map(p => ({ blob: p.blob, width: p.width, height: p.height }))) };
  return pdfCache.promise;
}

$('export-btn').onclick = async () => {
  const promise = preparePdf();
  if (!promise || exporting) return;
  exporting = true; renderExportBtn();
  try {
    const pdf = await promise;
    const file = new File([pdf], pdfFileName(), { type: 'application/pdf' });
    if (navigator.canShare?.({ files: [file] })) {
      try { await navigator.share({ files: [file], title: 'Scan' }); state.exportedOnce = true; }
      catch (e) { if (e.name !== 'AbortError') { download(file); state.exportedOnce = true; } }
    } else { download(file); state.exportedOnce = true; }
  } catch (e) {
    showAlert('Export impossible', String(e.message || e));
  } finally { exporting = false; renderExportBtn(); }
};

function renderExportBtn() {
  const b = $('export-btn');
  b.disabled = exporting || !state.pages.length || state.pages.some(p => p.busy);
  b.querySelector('span').textContent = exporting ? 'Export…' : 'OK · Exporter PDF';
}

function download(file) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file); a.download = file.name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

// ───────────────────────── Crop editor ─────────────────────────

const crop = { page: null, corners: null, rect: null, imgW: 1, imgH: 1, drag: -1, previewUrl: null, bmp: null };

async function openCrop(page) {
  crop.page = page;
  crop.corners = page.quad.map(p => ({ ...p }));
  if (crop.previewUrl) URL.revokeObjectURL(crop.previewUrl);
  crop.previewUrl = URL.createObjectURL(page.preview || page.original);
  const img = $('crop-img');
  img.src = crop.previewUrl;
  show('crop');
  await img.decode().catch(() => {});
  crop.imgW = img.naturalWidth || 3; crop.imgH = img.naturalHeight || 4;
  crop.bmp = await createImageBitmap(img).catch(() => null);
  layoutCrop();
}

function layoutCrop() {
  const area = $('crop-area').getBoundingClientRect();
  const s = Math.min(area.width / crop.imgW, area.height / crop.imgH);
  const w = crop.imgW * s, h = crop.imgH * s;
  crop.rect = { x: (area.width - w) / 2, y: (area.height - h) / 2, w, h, aw: area.width, ah: area.height };
  const img = $('crop-img');
  Object.assign(img.style, { left: `${crop.rect.x}px`, top: `${crop.rect.y}px`, width: `${w}px`, height: `${h}px` });
  $('crop-svg').setAttribute('viewBox', `0 0 ${area.width} ${area.height}`);
  renderCrop();
}

const toView = p => ({ x: crop.rect.x + p.x * crop.rect.w, y: crop.rect.y + p.y * crop.rect.h });

function renderCrop() {
  const svg = $('crop-svg');
  const pts = crop.corners.map(toView);
  const str = pts.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  $('crop-fill').setAttribute('points', str);
  $('crop-line').setAttribute('points', str);
  svg.querySelectorAll('g.h').forEach(g => g.remove());
  pts.forEach((p, i) => {
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('class', 'h');
    g.innerHTML = `<circle class="handle" cx="${p.x}" cy="${p.y}" r="14"/><circle class="handle-hit" data-i="${i}" cx="${p.x}" cy="${p.y}" r="32"/>`;
    svg.appendChild(g);
  });
}

function renderLoupe(i) {
  const loupe = $('loupe');
  if (i < 0 || !crop.bmp) { loupe.hidden = true; return; }
  const p = toView(crop.corners[i]);
  loupe.hidden = false;
  // Keep the loupe away from the finger: above the point, or below if too close to the top.
  const lx = Math.min(Math.max(p.x - 55, 0), crop.rect.aw - 110);
  const ly = p.y - 150 < -24 ? p.y + 50 : p.y - 150;
  loupe.style.left = `${lx}px`; loupe.style.top = `${ly}px`;
  const c = loupe.querySelector('canvas'), x = c.getContext('2d');
  const zoom = 3 * crop.rect.w / crop.imgW;   // 3× the on-screen scale
  const srcSize = 220 / (zoom * (c.width / 110));
  const cx = crop.corners[i].x * crop.imgW, cy = crop.corners[i].y * crop.imgH;
  x.fillStyle = '#000'; x.fillRect(0, 0, 220, 220);
  x.drawImage(crop.bmp, cx - srcSize / 2, cy - srcSize / 2, srcSize, srcSize, 0, 0, 220, 220);
  x.strokeStyle = '#007AFF'; x.lineWidth = 3;
  x.beginPath(); x.moveTo(110, 90); x.lineTo(110, 130); x.moveTo(90, 110); x.lineTo(130, 110); x.stroke();
}

const cropArea = $('crop-area');
cropArea.addEventListener('pointerdown', e => {
  const hit = e.target.closest('.handle-hit');
  let i = hit ? +hit.dataset.i : -1;
  if (i < 0) {
    // Grab the nearest corner if the touch is close enough.
    const r = cropArea.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    let best = 60;
    crop.corners.forEach((c, k) => { const v = toView(c), d = Math.hypot(v.x - px, v.y - py); if (d < best) { best = d; i = k; } });
  }
  if (i < 0) return;
  crop.drag = i;
  cropArea.setPointerCapture(e.pointerId);
  renderLoupe(i);
  e.preventDefault();
});
cropArea.addEventListener('pointermove', e => {
  if (crop.drag < 0) return;
  const r = cropArea.getBoundingClientRect();
  crop.corners[crop.drag] = {
    x: Math.min(Math.max((e.clientX - r.left - crop.rect.x) / crop.rect.w, 0), 1),
    y: Math.min(Math.max((e.clientY - r.top - crop.rect.y) / crop.rect.h, 0), 1),
  };
  renderCrop(); renderLoupe(crop.drag);
});
const endDrag = () => { crop.drag = -1; renderLoupe(-1); };
cropArea.addEventListener('pointerup', endDrag);
cropArea.addEventListener('pointercancel', endDrag);

$('crop-cancel').onclick = () => show('review');
$('crop-full').onclick = () => { crop.corners = FULL_QUAD.map(p => ({ ...p })); renderCrop(); };
$('crop-done').onclick = () => {
  const page = crop.page;
  page.quad = orderQuad(crop.corners);
  show('review');
  reprocess(page);
};

// ───────────────────────── Sheet & alert ─────────────────────────

function showSheet(title, msg, actionLabel, action) {
  $('sheet-title').textContent = title; $('sheet-msg').textContent = msg;
  $('sheet-action').textContent = actionLabel;
  $('sheet').hidden = false;
  $('sheet-action').onclick = () => { $('sheet').hidden = true; action(); };
}
$('sheet-cancel').onclick = () => { $('sheet').hidden = true; };
$('sheet').onclick = e => { if (e.target === $('sheet')) $('sheet').hidden = true; };

function showAlert(title, msg) {
  $('alert-title').textContent = title; $('alert-msg').textContent = msg;
  $('alert').hidden = false;
}
$('alert-ok').onclick = () => { $('alert').hidden = true; };

// ───────────────────────── Start ─────────────────────────

show('camera');
if (crashedDuring) {
  showAlert('Mémoire insuffisante', SAFE >= 2
    ? 'Safari a fermé l’app faute de mémoire. L’IA anti-ombres est désactivée sur cet appareil ; la méthode simple reste disponible. (Ajoutez ?reset à l’adresse pour réessayer.)'
    : 'Safari a fermé l’app faute de mémoire. Elle passe en mode économe (pages de 2000 px) et réessaie avec l’IA.');
}
if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('sw.js').then(reg => {
    // First visit: reload once the worker controls the page so cross-origin isolation (multi-threaded WASM) kicks in.
    if (!navigator.serviceWorker.controller && !window.crossOriginIsolated && !sessionStorage.coiReloaded) {
      navigator.serviceWorker.ready.then(() => {
        if (state.pages.length === 0) { sessionStorage.coiReloaded = '1'; location.reload(); }
      });
    }
  }).catch(e => console.warn('service worker', e));
}
