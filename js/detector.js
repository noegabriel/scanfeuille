// Sheet detection, ported from the iOS app (DocumentDetector.edgeScan).
// Coordinates are normalized 0...1 with origin top-left. A quad is [TL, TR, BR, BL], each {x, y}.

export const FULL_QUAD = Object.freeze([{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }]);

export function isFull(q) {
  return q.every((p, i) => Math.abs(p.x - FULL_QUAD[i].x) < 1e-6 && Math.abs(p.y - FULL_QUAD[i].y) < 1e-6);
}

export function quadArea(q) {
  let s = 0;
  for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4]; s += a.x * b.y - b.x * a.y; }
  return Math.abs(s) / 2;
}

export function quadDistance(a, b) {
  let m = 0;
  for (let i = 0; i < 4; i++) m = Math.max(m, Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y));
  return m;
}

export function quadLerp(a, b, t) {
  return a.map((p, i) => ({ x: p.x + (b[i].x - p.x) * t, y: p.y + (b[i].y - p.y) * t }));
}

/** Shrinks the quad toward its centre (removes table pixels leaking at the edges). */
export function quadInset(q, f) {
  const cx = q.reduce((s, p) => s + p.x, 0) / 4, cy = q.reduce((s, p) => s + p.y, 0) / 4;
  return q.map(p => ({ x: p.x + (cx - p.x) * f, y: p.y + (cy - p.y) * f }));
}

/** Re-orders 4 arbitrary corners into TL/TR/BR/BL (y down). */
export function orderQuad(pts) {
  const sum = pts.map(p => p.x + p.y), diff = pts.map(p => p.x - p.y);
  const tl = pts[sum.indexOf(Math.min(...sum))], br = pts[sum.indexOf(Math.max(...sum))];
  const tr = pts[diff.indexOf(Math.max(...diff))], bl = pts[diff.indexOf(Math.min(...diff))];
  return [tl, tr, br, bl];
}

/** Grayscale map (0...1, row 0 = top) from RGBA pixels. */
export function lumaFromRGBA(data, w, h) {
  const px = new Float32Array(w * h);
  for (let i = 0, j = 0; i < px.length; i++, j += 4) {
    px[i] = (0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]) / 255;
  }
  return { w, h, px };
}

/** Convex, big enough, and corner angles a photographed rectangle can produce. */
export function isPlausible(q, aspect) {
  if (quadArea(q) <= 0.12) return false;
  const p = q.map(c => ({ x: c.x * aspect, y: c.y }));
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = p[(i + 3) % 4], b = p[i], c = p[(i + 1) % 4];
    const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
    const cross = v1x * v2y - v1y * v2x;
    if (sign === 0) sign = cross; else if (sign * cross <= 0) return false;
    const cos = (v1x * v2x + v1y * v2y) / Math.max(Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y), 1e-6);
    const angle = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
    if (angle < 50 || angle > 130) return false;
  }
  return true;
}

/**
 * Edge scanner: from each side of the frame, find the dark-background → bright-paper transition on every
 * scanline and fit a robust (RANSAC) line. Sides where the sheet runs off the frame fall back to the frame border.
 * Returns { quad, confidence: 'low' | 'medium' }. 'low' = fewer than 2 real borders (sheet fills the frame).
 */
export function detectSheet(luma) {
  const left = fitSide(luma, 0), right = fitSide(luma, 1), top = fitSide(luma, 2), bottom = fitSide(luma, 3);
  const found = [left, right, top, bottom].filter(l => l.found).length;
  if (found < 2) return { quad: FULL_QUAD, confidence: 'low' };

  // Left/right: x = a·y + b ; top/bottom: y = a·x + b
  const clamp = v => Math.min(Math.max(v, -0.25), 1.25);
  const intersect = (v, hz) => {
    const x = (v.a * hz.b + v.b) / Math.max(1 - v.a * hz.a, 1e-3);
    return { x: clamp(x), y: clamp(hz.a * x + hz.b) };
  };
  const q = [intersect(left, top), intersect(right, top), intersect(right, bottom), intersect(left, bottom)];
  if (quadArea(q) <= 0.15 || !isPlausible(q, luma.w / luma.h)) return { quad: FULL_QUAD, confidence: 'low' };
  return { quad: q, confidence: 'medium' };
}

// side: 0 left, 1 right, 2 top, 3 bottom
function fitSide(L, side) {
  const vertical = side < 2;
  const lines = vertical ? L.h : L.w;
  const depth = vertical ? L.w : L.h;
  const reach = Math.floor(depth * 0.42);
  const outW = 10, inW = 4;
  const flip = side === 1 || side === 3;
  const px = L.px, W = L.w;
  const value = vertical
    ? (line, pos) => px[line * W + (flip ? depth - 1 - pos : pos)]
    : (line, pos) => px[(flip ? depth - 1 - pos : pos) * W + line];

  const row = new Float32Array(depth);
  const pts = [];   // {along, pos, edge}
  for (let line = 0; line < lines; line += 2) {
    for (let k = 0; k < depth; k++) row[k] = value(line, k);
    row.sort();
    const ref = row[Math.floor((depth - 1) * 0.9)];
    let bestPos = -1;
    let sumOut = 0;
    for (let k = 0; k < outW; k++) sumOut += value(line, k);
    // Between the frame side and the sheet border everything must be background: as soon as paper-bright
    // pixels show up there, the sheet reaches the frame on this scanline.
    const paperLevel = ref * 0.85;
    let brightCount = 0;
    for (let k = 0; k < outW - 2; k++) if (value(line, k) > paperLevel) brightCount++;
    for (let pos = outW; pos < Math.max(outW, reach); pos++) {
      if (pos > outW) sumOut += value(line, pos - 1) - value(line, pos - 1 - outW);
      if (value(line, pos - 2) > paperLevel) brightCount++;
      if (brightCount > Math.max(2, Math.floor(pos / 10))) break;
      const out = sumOut / outW;
      let inn = 0;
      for (let k = 1; k <= inW; k++) inn += value(line, Math.min(pos + k, depth - 1));
      inn /= inW;
      if (inn > out * 1.1 + 0.015 && inn > ref * 0.45 && out < ref * 0.9) {
        // Walk to the steepest step nearby so the edge is precise.
        let bp = pos, bd = 0;
        for (let q = Math.max(1, pos - 3); q <= Math.min(depth - 2, pos + inW); q++) {
          const d = value(line, q + 1) - value(line, q - 1);
          if (d > bd) { bd = d; bp = q; }
        }
        bestPos = bp;
        break;   // outermost transition = sheet border (text lies further inside)
      }
    }
    const along = (line + 0.5) / lines;
    pts.push(bestPos >= 0 ? { along, pos: bestPos / depth, edge: true } : { along, pos: 0, edge: false });
  }

  // RANSAC over (along, pos); frame-border points have pos = 0.
  const tol = 0.012;
  const score = l => { let s = 0; for (const p of pts) if (Math.abs(l.a * p.along + l.b - p.pos) < tol) s++; return s; };
  const frameLine = { a: 0, b: 0, found: false };
  let best = frameLine, bestScore = score(frameLine);
  const edgePts = pts.filter(p => p.edge);
  let rng = 0x9e3779b9;
  const rand = n => { rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5; return (rng >>> 0) % n; };
  if (edgePts.length >= 2) {
    for (let i = 0; i < 300; i++) {
      const p1 = edgePts[rand(edgePts.length)], p2 = edgePts[rand(edgePts.length)];
      if (Math.abs(p2.along - p1.along) <= 0.1) continue;
      const a = (p2.pos - p1.pos) / (p2.along - p1.along);
      if (Math.abs(a) >= 0.6) continue;
      const l = { a, b: p1.pos - a * p1.along, found: true };
      const sc = score(l);
      if (sc > bestScore) { bestScore = sc; best = l; }
    }
  }
  if (best.found) {
    // Least-squares refinement on inliers.
    const inl = pts.filter(p => Math.abs(best.a * p.along + best.b - p.pos) < tol);
    const n = inl.length;
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const p of inl) { sx += p.along; sy += p.pos; sxx += p.along * p.along; sxy += p.along * p.pos; }
    const den = n * sxx - sx * sx;
    if (n >= 8 && Math.abs(den) > 1e-6) {
      const a = (n * sxy - sx * sy) / den;
      best = { a, b: (sy - a * sx) / n, found: true };
    }
    // A real border must be supported by a decent share of scanlines.
    if (bestScore < pts.length * 0.25) best = frameLine;
  }
  best = { ...best };
  if (flip) { best.a = -best.a; best.b = 1 - best.b; }
  return best;
}
