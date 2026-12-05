// Processing worker: detect → flatten (perspective) → AI shadow removal (DocShadow) → enhance → JPEG.
// Everything runs on the device; the model files are served by the app itself and cached offline.
import * as ort from '../vendor/ort/ort.webgpu.min.mjs';
import { detectSheet, lumaFromRGBA, FULL_QUAD, isFull, quadInset } from './detector.js';

const MAX_SIDE = 3000;          // output page long side (≈ A4 at 360 dpi)
const MODEL_LONG = 480, MODEL_SHORT = 352, PAD = 16;   // fixed model input (graph exported with a static shape)
const IN_W = MODEL_SHORT + 2 * PAD, IN_H = MODEL_LONG + 2 * PAD;
const MODEL_URL = new URL('../models/', import.meta.url).href;
const MODEL_VERSION = '4';   // bump when models/ change (cache key)

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.logLevel = 'error';

let session = null, backend = null, modelPromise = null, passMs = 0, forcedEp = null;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const log = (...a) => post({ type: 'log', text: a.join(' ') });   // shown in the page console

self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'init') { forcedEp = m.ep; await loadModel(); }
    else if (m.type === 'process') await processPage(m);
  } catch (e) {
    console.error(e);
    post({ type: 'error', id: m.id, message: String(e && e.message || e) });
  }
};

// ───────────────────────── Model ─────────────────────────

async function fetchWithProgress(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); onBytes(b.length); return b; }
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; onBytes(value.length);
  }
  const out = total === got ? new Uint8Array(total) : new Uint8Array(got);
  let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

/** float32 → IEEE half bits (round to nearest even). */
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(v) {
  f32[0] = v;
  const x = u32[0], sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15, m = x & 0x7fffff;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m = (m | 0x800000) >> (1 - e);
    return sign | ((m + 0x1000) >> 13);
  }
  const h = sign | (e << 10) | (m >> 13);
  return h + (((m & 0x1fff) > 0x1000 || ((m & 0x1fff) === 0x1000 && (h & 1))) ? 1 : 0);
}

let q8Promise = null, layoutPromise = null;
const fetchLayout = () => (layoutPromise ||= fetch(MODEL_URL + 'docshadow.json?v=' + MODEL_VERSION).then(r => r.json()));

/** Rebuilds one full ONNX model in memory: skeleton bytes + tensors dequantized from the shared int8 file. */
async function buildModel(variant, tick) {
  const layout = await fetchLayout();
  const L = layout[variant];
  q8Promise ||= fetchWithProgress(MODEL_URL + 'docshadow.q8?v=' + MODEL_VERSION, tick);
  const [skel, q8] = await Promise.all([fetchWithProgress(MODEL_URL + `docshadow_${variant}.skel?v=` + MODEL_VERSION, tick), q8Promise]);
  const model = new Uint8Array(L.bytes);
  const view = new DataView(model.buffer);
  const half = variant === 'fp16';
  let dst = 0;
  for (const seg of L.segments) {
    if (seg.k === 'c') { model.set(skel.subarray(seg.src, seg.src + seg.len), dst); dst += seg.len; continue; }
    const t = layout.tensors[seg.t];
    const scales = new Float32Array(q8.buffer, q8.byteOffset + t.src, t.rows);
    const q = new Int8Array(q8.buffer, q8.byteOffset + t.src + 4 * t.rows, t.rows * t.cols);
    let i = 0;
    for (let r = 0; r < t.rows; r++) {
      const sc = scales[r];
      if (half) for (let c = 0; c < t.cols; c++, dst += 2) view.setUint16(dst, toHalf(q[i++] * sc), true);
      else for (let c = 0; c < t.cols; c++, dst += 4) view.setFloat32(dst, q[i++] * sc, true);
    }
  }
  return model;
}

function loadModel() {
  if (!modelPromise) modelPromise = (async () => {
    post({ type: 'model', state: 'loading', progress: 0 });
    const layout = await fetchLayout();
    // GPU (WebGPU) when available: one pass ≈ 0.1–0.7 s, in float16 when the GPU supports it (every iPhone):
    // half the memory — iOS Safari kills tabs that use too much. Otherwise CPU (WASM), float32.
    // `?ep=wasm` in the page URL forces the CPU path (testing).
    let adapter = null;
    if (self.navigator.gpu && forcedEp !== 'wasm') adapter = await navigator.gpu.requestAdapter().catch(() => null);
    const plan = adapter ? [['webgpu', adapter.features.has('shader-f16') ? 'fp16' : 'fp32'], ['wasm', 'fp32']] : [['wasm', 'fp32']];

    let got = 0;
    const total = layout.q8 + layout[plan[0][1]].skel;
    const tick = n => { got += n; post({ type: 'model', state: 'loading', progress: Math.min(0.99, got / total) }); };
    const opts = ep => ({ executionProviders: [ep], graphOptimizationLevel: 'all',
                          enableCpuMemArena: false, enableMemPattern: ep !== 'wasm' ? false : true });
    for (const [ep, variant] of plan) {
      try {
        let model = await buildModel(variant, tick);
        post({ type: 'model', state: 'compiling' });
        let t = performance.now();
        const sess = await ort.InferenceSession.create(model, opts(ep));
        model = null;                                   // let the 60–120 MB buffer go before the warm-up
        log(`session ${ep} ${variant} ${Math.round(performance.now() - t)} ms`);
        t = performance.now();
        await runModel(new Float32Array(3 * IN_W * IN_H).fill(0.8), sess);   // warm-up: compiles the GPU shaders
        passMs = performance.now() - t;
        log(`passe ${ep} ${Math.round(passMs)} ms`);
        session = sess; backend = ep;
        break;
      } catch (e) { log(`${ep} ${variant} indisponible : ` + (e && e.message || e)); }
    }
    q8Promise = null;                                   // the int8 file is no longer needed
    if (!session) throw new Error('aucun moteur disponible');
    post({ type: 'model', state: 'ready', backend, passMs: Math.round(passMs) });
    return session;
  })().catch(e => {
    modelPromise = null;
    post({ type: 'model', state: 'error', message: String(e && e.message || e) });
    throw e;
  });
  return modelPromise;
}

// One model call at a time.
let chain = Promise.resolve();
function exclusive(fn) { const p = chain.then(fn, fn); chain = p.catch(() => {}); return p; }

async function runModel(chw, s) {
  const run = async sess => {
    const input = new ort.Tensor('float32', chw, [1, 3, IN_H, IN_W]);
    const out = await sess.run({ image: input });
    const r = out.result;
    return r.location === 'gpu-buffer' ? await r.getData(true) : r.data;
  };
  return s ? run(s) : exclusive(() => run(session));
}

// ───────────────────────── Pipeline ─────────────────────────

async function processPage(m) {
  const t0 = performance.now();
  const bitmap = m.bitmap;
  const W0 = bitmap.width, H0 = bitmap.height;
  let quad = m.quad;

  if (!quad) {
    // Detection on a small copy; the live outline is the fallback when the sheet fills the frame.
    const s = Math.min(1, 320 / W0);
    const c = new OffscreenCanvas(Math.round(W0 * s), Math.round(H0 * s));
    const cx = c.getContext('2d', { willReadFrequently: true });
    cx.drawImage(bitmap, 0, 0, c.width, c.height);
    const img = cx.getImageData(0, 0, c.width, c.height);
    const detected = detectSheet(lumaFromRGBA(img.data, c.width, c.height));
    quad = detected.confidence === 'low' ? (m.hint || FULL_QUAD) : detected.quad;
  }

  // Keep a compressed original for later re-cropping, and a preview for the crop editor.
  let originalBlob = null, previewBlob = null;
  if (m.wantOriginal) {
    const oc = new OffscreenCanvas(W0, H0);
    oc.getContext('2d').drawImage(bitmap, 0, 0);
    originalBlob = await oc.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
  }
  if (m.wantPreview) {
    const s = Math.min(1, 1600 / Math.max(W0, H0));
    const pc = new OffscreenCanvas(Math.round(W0 * s), Math.round(H0 * s));
    pc.getContext('2d').drawImage(bitmap, 0, 0, pc.width, pc.height);
    previewBlob = await pc.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
  }

  // 1. Flatten
  let page = flatten(bitmap, isFull(quad) ? quad : quadInset(quad, 0.012), m.maxSide);
  bitmap.close?.();
  const t1 = performance.now();

  // 2. Shadows + enhancement
  let usedModel = false;
  if (m.filter !== 'original') {
    let gain = null;
    if (m.useModel !== false) {
      try { await loadModel(); gain = await modelGain(page); usedModel = true; }
      catch (e) { console.warn('Modèle indisponible, méthode classique', e); }
    }
    if (!gain) gain = classicGain(page);
    applyGainAndTone(page, gain, m.filter);
  }
  const t2 = performance.now();

  // 3. Rotation + encode
  let canvas = new OffscreenCanvas(page.width, page.height);
  canvas.getContext('2d').putImageData(page, 0, 0);
  page = null;
  const turns = ((m.rotation || 0) % 4 + 4) % 4;
  if (turns) canvas = rotateCanvas(canvas, turns);
  const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.86 });
  const ts = Math.min(1, 240 / canvas.width);
  const tc = new OffscreenCanvas(Math.round(canvas.width * ts), Math.round(canvas.height * ts));
  const tcx = tc.getContext('2d'); tcx.imageSmoothingQuality = 'high';
  tcx.drawImage(canvas, 0, 0, tc.width, tc.height);
  const thumb = await tc.convertToBlob({ type: 'image/jpeg', quality: 0.8 });

  post({ type: 'done', id: m.id, quad, blob, thumb, width: canvas.width, height: canvas.height,
         originalBlob, previewBlob, usedModel, backend,
         timings: { flatten: Math.round(t1 - t0), clean: Math.round(t2 - t1), total: Math.round(performance.now() - t0) } });
}

function rotateCanvas(src, turns) {
  const w = src.width, h = src.height, swap = turns % 2 === 1;
  const c = new OffscreenCanvas(swap ? h : w, swap ? w : h);
  const x = c.getContext('2d');
  x.translate(c.width / 2, c.height / 2);
  x.rotate(turns * Math.PI / 2);
  x.drawImage(src, -w / 2, -h / 2);
  return c;
}

// ───────────────────────── Perspective ─────────────────────────

/** Projective map from the unit square to the quad (Heckbert). */
function squareToQuad(p) {
  const [x0, y0, x1, y1, x2, y2, x3, y3] = [p[0].x, p[0].y, p[1].x, p[1].y, p[2].x, p[2].y, p[3].x, p[3].y];
  const sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
  if (Math.abs(sx) < 1e-9 && Math.abs(sy) < 1e-9) {
    return { a: x1 - x0, b: x3 - x0, c: x0, d: y1 - y0, e: y3 - y0, f: y0, g: 0, h: 0 };
  }
  const dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
  const den = dx1 * dy2 - dx2 * dy1;
  const g = (sx * dy2 - dx2 * sy) / den, h = (dx1 * sy - sx * dy1) / den;
  return { a: x1 - x0 + g * x1, b: x3 - x0 + h * x3, c: x0, d: y1 - y0 + g * y1, e: y3 - y0 + h * y3, f: y0, g, h };
}

/** Maps the 4 corners onto a flat rectangle. Areas of the sheet beyond the photo become white paper. */
function flatten(bitmap, quad, maxSide = MAX_SIDE) {
  const W0 = bitmap.width, H0 = bitmap.height;
  const P = quad.map(p => ({ x: p.x * W0, y: p.y * H0 }));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  let w = Math.max(dist(P[0], P[1]), dist(P[3], P[2]));
  let h = Math.max(dist(P[0], P[3]), dist(P[1], P[2]));
  const s = Math.min(1, maxSide / Math.max(w, h));
  w = Math.max(16, Math.round(w * s)); h = Math.max(16, Math.round(h * s));

  if (isFull(quad)) {
    const c = new OffscreenCanvas(w, h);
    const x = c.getContext('2d', { willReadFrequently: true });
    x.imageSmoothingQuality = 'high';
    x.drawImage(bitmap, 0, 0, w, h);
    return x.getImageData(0, 0, w, h);
  }

  // Source pixels: if the photo is much bigger than the output, pre-shrink it on the GPU (keeps sampling clean).
  const area = Math.abs((P[1].x - P[0].x) * (P[3].y - P[0].y) - (P[3].x - P[0].x) * (P[1].y - P[0].y));
  const pre = Math.min(1, Math.sqrt((w * h * 1.6) / Math.max(area, 1)));
  const sw = Math.round(W0 * pre), sh = Math.round(H0 * pre);
  const sc = new OffscreenCanvas(sw, sh);
  const sx = sc.getContext('2d', { willReadFrequently: true });
  sx.imageSmoothingQuality = 'high';
  sx.drawImage(bitmap, 0, 0, sw, sh);
  const src = sx.getImageData(0, 0, sw, sh).data;

  const M = squareToQuad(P.map(p => ({ x: p.x * pre - 0.5, y: p.y * pre - 0.5 })));
  const out = new ImageData(w, h);
  const o = out.data;
  let k = 0;
  for (let j = 0; j < h; j++) {
    const v = (j + 0.5) / h;
    let nx = M.b * v + M.c, ny = M.e * v + M.f, dn = M.h * v + 1;
    const du = 1 / w;
    nx += M.a * du * 0.5; ny += M.d * du * 0.5; dn += M.g * du * 0.5;
    const ax = M.a * du, ay = M.d * du, ag = M.g * du;
    for (let i = 0; i < w; i++, k += 4) {
      const X = nx / dn, Y = ny / dn;
      nx += ax; ny += ay; dn += ag;
      const x0 = Math.floor(X), y0 = Math.floor(Y);
      if (x0 < 0 || y0 < 0 || x0 >= sw - 1 || y0 >= sh - 1) {
        if (X < -1 || Y < -1 || X > sw || Y > sh) { o[k] = o[k + 1] = o[k + 2] = 255; o[k + 3] = 255; continue; }
        const cx = Math.min(sw - 1, Math.max(0, Math.round(X))), cy = Math.min(sh - 1, Math.max(0, Math.round(Y)));
        const q = (cy * sw + cx) * 4;
        o[k] = src[q]; o[k + 1] = src[q + 1]; o[k + 2] = src[q + 2]; o[k + 3] = 255;
        continue;
      }
      const fx = X - x0, fy = Y - y0;
      const q00 = (y0 * sw + x0) * 4, q10 = q00 + 4, q01 = q00 + sw * 4, q11 = q01 + 4;
      const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
      o[k] = src[q00] * w00 + src[q10] * w10 + src[q01] * w01 + src[q11] * w11;
      o[k + 1] = src[q00 + 1] * w00 + src[q10 + 1] * w10 + src[q01 + 1] * w01 + src[q11 + 1] * w11;
      o[k + 2] = src[q00 + 2] * w00 + src[q10 + 2] * w10 + src[q01 + 2] * w01 + src[q11 + 2] * w11;
      o[k + 3] = 255;
    }
  }
  return out;
}

// ───────────────────────── Shadow removal ─────────────────────────

/** Area-average downscale of RGBA → planar float RGB (0...1) of size w×h. */
function downscalePlanar(img, w, h) {
  const W = img.width, H = img.height, d = img.data;
  const out = new Float32Array(3 * w * h), plane = w * h;
  const xs = new Int32Array(w + 1), ys = new Int32Array(h + 1);
  for (let i = 0; i <= w; i++) xs[i] = Math.min(W, Math.round(i * W / w));
  for (let j = 0; j <= h; j++) ys[j] = Math.min(H, Math.round(j * H / h));
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      let r = 0, g = 0, b = 0, n = 0;
      const xa = xs[i], xb = Math.max(xs[i + 1], xa + 1);
      for (let y = ys[j], yb = Math.max(ys[j + 1], ys[j] + 1); y < yb; y++) {
        let q = (y * W + xa) * 4;
        for (let x = xa; x < xb; x++, q += 4) { r += d[q]; g += d[q + 1]; b += d[q + 2]; n++; }
      }
      const k = j * w + i, s = 1 / (255 * n);
      out[k] = r * s; out[plane + k] = g * s; out[2 * plane + k] = b * s;
    }
  }
  return out;
}

/** Reflect-pads a planar RGB image (avoids artefacts the network produces along image borders). */
function reflectPad(src, w, h, p) {
  const W = w + 2 * p, H = h + 2 * p, out = new Float32Array(3 * W * H);
  const rf = (v, n) => (v < 0 ? -v : v >= n ? 2 * n - 2 - v : v);
  for (let c = 0; c < 3; c++) {
    const so = c * w * h, oo = c * W * H;
    for (let y = 0; y < H; y++) {
      const sy = rf(y - p, h) * w;
      for (let x = 0; x < W; x++) out[oo + y * W + x] = src[so + sy + rf(x - p, w)];
    }
  }
  return out;
}

/** Swaps x and y of a planar RGB image of size w×h (result is h×w). */
function transposePlanar(src, w, h) {
  const out = new Float32Array(src.length), n = w * h;
  for (let c = 0; c < 3; c++) {
    const o = c * n;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[o + x * h + y] = src[o + y * w + x];
  }
  return out;
}

function crop(src, W, H, p) {
  const w = W - 2 * p, h = H - 2 * p, out = new Float32Array(3 * w * h);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < h; y++) {
      const so = c * W * H + (y + p) * W + p, oo = c * w * h + y * w;
      for (let x = 0; x < w; x++) { const v = src[so + x]; out[oo + x] = v < 0 ? 0 : v > 1 ? 1 : v; }
    }
  }
  return out;
}

/** Separable [1 4 6 4 1]/16 blur (σ ≈ 1) on each plane. */
function blurPlanar(src, w, h) {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  const k = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];
  for (let c = 0; c < 3; c++) {
    const o = c * w * h;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -2; t <= 2; t++) s += k[t + 2] * src[o + y * w + Math.min(w - 1, Math.max(0, x + t))];
      tmp[o + y * w + x] = s;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -2; t <= 2; t++) s += k[t + 2] * tmp[o + Math.min(h - 1, Math.max(0, y + t)) * w + x];
      out[o + y * w + x] = s;
    }
  }
  return out;
}

/**
 * Runs DocShadow on a small copy of the page (two passes: the second one erases what is left of very
 * dark shadows) and returns the per-pixel, per-channel gain "shadow-free / original" at that size.
 * The gain is smooth, so applying it to the full-resolution page keeps every pen and pencil stroke
 * at full resolution — the network never touches the fine detail.
 */
async function modelGain(page) {
  const landscape = page.width > page.height;
  const w = landscape ? MODEL_LONG : MODEL_SHORT, h = landscape ? MODEL_SHORT : MODEL_LONG;
  const small = downscalePlanar(page, w, h);
  // The exported graph has a fixed portrait input: landscape pages go through transposed.
  const mw = MODEL_SHORT, mh = MODEL_LONG;
  const W = mw + 2 * PAD, H = mh + 2 * PAD;
  let x = reflectPad(landscape ? transposePlanar(small, w, h) : small, mw, mh, PAD);
  // Very dark shadows sometimes survive one pass: a second pass on the network's own output removes them.
  // Done when the model is fast (GPU); on a slow CPU one pass keeps a scan within a few seconds.
  const passes = backend === 'webgpu' || passMs < 1500 ? 2 : 1;
  let clean;
  for (let pass = 0; pass < passes; pass++) {
    clean = crop(await runModel(x), W, H, PAD);
    if (pass + 1 < passes) x = reflectPad(clean, mw, mh, PAD);
  }
  if (landscape) clean = transposePlanar(clean, mw, mh);
  const a = blurPlanar(clean, w, h), b = blurPlanar(small, w, h);
  const gain = new Float32Array(a.length);
  for (let i = 0; i < gain.length; i++) {
    const g = (a[i] + 0.004) / (b[i] + 0.004);
    gain[i] = g < 0.5 ? 0.5 : g > 8 ? 8 : g;
  }
  return { gain, w, h, clean, small };
}

/** Fallback without the network: flat-field from a morphological closing of a small copy. */
function classicGain(page) {
  const landscape = page.width > page.height;
  const w = landscape ? MODEL_LONG : MODEL_SHORT, h = landscape ? MODEL_SHORT : MODEL_LONG;
  const small = downscalePlanar(page, w, h);
  const morph = (src, r, isMax) => {
    const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
    for (let c = 0; c < 3; c++) {
      const o = c * w * h;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let m = isMax ? 0 : 1;
        for (let t = Math.max(0, x - r); t <= Math.min(w - 1, x + r); t++) {
          const v = src[o + y * w + t]; m = isMax ? (v > m ? v : m) : (v < m ? v : m);
        }
        tmp[o + y * w + x] = m;
      }
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let m = isMax ? 0 : 1;
        for (let t = Math.max(0, y - r); t <= Math.min(h - 1, y + r); t++) {
          const v = tmp[o + t * w + x]; m = isMax ? (v > m ? v : m) : (v < m ? v : m);
        }
        out[o + y * w + x] = m;
      }
    }
    return out;
  };
  let bg = morph(morph(small, 4, true), 4, false);
  bg = blurPlanar(blurPlanar(bg, w, h), w, h);
  const gain = new Float32Array(bg.length);
  const clean = new Float32Array(bg.length);
  for (let i = 0; i < gain.length; i++) {
    const g = 0.85 / Math.max(bg[i], 0.05);
    gain[i] = g < 0.5 ? 0.5 : g > 8 ? 8 : g;
    clean[i] = Math.min(1, small[i] * gain[i]);
  }
  return { gain, w, h, clean };
}

/**
 * Applies the gain at full resolution, then: white balance on the paper, white point, and a gamma > 1 that
 * DARKENS mid-tones. That is what keeps light pencil readable — the old app pushed brightness up instead,
 * which washed pencil and ballpoint strokes out.
 */
function applyGainAndTone(page, G, filter) {
  const { gain, w, h, clean } = G;
  const plane = w * h;

  // Paper white per channel, measured on the shadow-free small image (brightest 40 %, 90th percentile).
  const lum = new Float32Array(plane);
  for (let i = 0; i < plane; i++) lum[i] = 0.299 * clean[i] + 0.587 * clean[plane + i] + 0.114 * clean[2 * plane + i];
  const sorted = Float32Array.from(lum).sort();
  const thr = sorted[Math.floor(plane * 0.6)];
  const white = [0, 1, 2].map(c => {
    const v = [];
    for (let i = 0; i < plane; i++) if (lum[i] >= thr) v.push(clean[c * plane + i]);
    v.sort((a, b) => a - b);
    return Math.max(0.2, v[Math.floor(v.length * 0.9)] || 1);
  });

  const gray = filter === 'gray';
  const whitePoint = gray ? 0.9 : 0.93, gamma = gray ? 1.6 : 1.35;
  const LUT_N = 2048;
  const lut = new Uint8ClampedArray(LUT_N + 1);
  for (let i = 0; i <= LUT_N; i++) lut[i] = Math.round(255 * Math.pow(Math.min(1, (i / LUT_N) / whitePoint), gamma));
  // Per-channel factor folds 1/255, white balance and the LUT index scale together.
  const f = white.map(wc => LUT_N / (255 * wc));

  const W = page.width, H = page.height, d = page.data;
  const sxr = w / W, syr = h / H;
  const g0 = new Float32Array(W), g1 = new Float32Array(W), g2 = new Float32Array(W);
  const xi = new Int32Array(W), xf = new Float32Array(W);
  for (let x = 0; x < W; x++) {
    const gx = Math.min(w - 1, Math.max(0, (x + 0.5) * sxr - 0.5));
    xi[x] = Math.min(w - 2, Math.floor(gx)); xf[x] = gx - xi[x];
  }
  let k = 0;
  for (let y = 0; y < H; y++) {
    const gy = Math.min(h - 1, Math.max(0, (y + 0.5) * syr - 0.5));
    const yi = Math.min(h - 2, Math.floor(gy)), yf = gy - yi;
    // Interpolate the gain row once (vertical), then horizontally per pixel.
    for (const [dst, c] of [[g0, 0], [g1, 1], [g2, 2]]) {
      const base = c * plane;
      for (let x = 0; x < W; x++) {
        const i0 = base + yi * w + xi[x], i1 = i0 + w, fx = xf[x];
        const top = gain[i0] + (gain[i0 + 1] - gain[i0]) * fx;
        const bot = gain[i1] + (gain[i1 + 1] - gain[i1]) * fx;
        dst[x] = top + (bot - top) * yf;
      }
    }
    for (let x = 0; x < W; x++, k += 4) {
      let r = d[k] * g0[x] * f[0], g = d[k + 1] * g1[x] * f[1], b = d[k + 2] * g2[x] * f[2];
      if (gray) { r = g = b = 0.299 * r + 0.587 * g + 0.114 * b; }
      d[k] = lut[r < LUT_N ? r | 0 : LUT_N];
      d[k + 1] = lut[g < LUT_N ? g | 0 : LUT_N];
      d[k + 2] = lut[b < LUT_N ? b | 0 : LUT_N];
    }
  }
}
