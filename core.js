// core.js — 眼球追蹤的純計算部分（不碰畫面，可在 Node 測試）

// MediaPipe Face Landmarker 478 點中會用到的位置
export const LM = {
  rOuter: 33, rInner: 133, rUp: 159, rLow: 145, rIris: 468,
  lInner: 362, lOuter: 263, lUp: 386, lLow: 374, lIris: 473,
  nose: 1, chin: 152, forehead: 10, faceL: 234, faceR: 454,
};

const BLEND_KEYS = [
  'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft', 'eyeLookDownLeft',
  'eyeLookInRight', 'eyeLookOutRight', 'eyeLookUpRight', 'eyeLookDownRight',
];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const len = a => Math.hypot(a[0], a[1]);

// 把 0~1 的座標換成像素，避免畫面長寬比造成失真
export function px(lm, i, w, h) {
  const p = lm[i];
  return [p.x * w, p.y * h];
}

// 頭部姿態（從 4x4 column-major 矩陣取 yaw / pitch / roll，單位：度）
export function headPose(m) {
  if (!m || m.length < 16) return null;
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  const yaw = Math.asin(Math.max(-1, Math.min(1, -r20)));
  const pitch = Math.atan2(r21, r22);
  const roll = Math.atan2(r10, r00);
  const d = 180 / Math.PI;
  return { yaw: yaw * d, pitch: pitch * d, roll: roll * d, z: m[14] };
}

export function blendMap(categories) {
  const out = {};
  if (categories) for (const c of categories) out[c.categoryName] = c.score;
  return out;
}

// 一張臉 → 特徵：虹膜在眼眶中的相對位置、睜眼程度、頭部位置與姿態、MediaPipe 的眼球方向分數
export function eyeFeatures(lm, w, h, blend = {}, pose = null) {
  const P = i => px(lm, i, w, h);
  const axis = sub(P(LM.lOuter), P(LM.rOuter));          // 兩眼外眼角的連線（臉的水平軸）
  const ux = [axis[0] / len(axis), axis[1] / len(axis)];
  const uy = [-ux[1], ux[0]];
  const eye = (inner, outer, up, low, iris) => {
    const a = P(inner), b = P(outer);
    const wdt = len(sub(b, a)) || 1;
    const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const d = sub(P(iris), mid);
    return { h: dot(d, ux) / wdt, v: dot(d, uy) / wdt, open: len(sub(P(up), P(low))) / wdt };
  };
  const R = eye(LM.rInner, LM.rOuter, LM.rUp, LM.rLow, LM.rIris);
  const L = eye(LM.lInner, LM.lOuter, LM.lUp, LM.lLow, LM.lIris);
  const nose = P(LM.nose);
  const faceW = len(sub(P(LM.faceR), P(LM.faceL))) || 1;
  const yaw = pose ? pose.yaw : (nose[0] - (P(LM.faceL)[0] + P(LM.faceR)[0]) / 2) / faceW * 90;
  const pitch = pose ? pose.pitch : 0;
  const hA = (R.h + L.h) / 2, vA = (R.v + L.v) / 2;
  const vec = [
    R.h, R.v, L.h, L.v,
    hA * hA, vA * vA, hA * vA,
    yaw, pitch,
    nose[0] / w, nose[1] / h, faceW / w,
    ...BLEND_KEYS.map(k => blend[k] || 0),
  ];
  return { vec, open: (R.open + L.open) / 2, yaw, pitch, faceW: faceW / w };
}

// ---------- 嶺迴歸（校正模型）----------
function solve(A, b) {               // 高斯消去法，A 為 n×n
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const piv = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / piv;
      if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / (row[i] || 1e-12));
}

function fitRidge(X, y, lambda) {
  const n = X.length, p = X[0].length;
  const mu = Array(p).fill(0), sd = Array(p).fill(0);
  for (const r of X) r.forEach((v, j) => (mu[j] += v / n));
  for (const r of X) r.forEach((v, j) => (sd[j] += (v - mu[j]) ** 2 / n));
  for (let j = 0; j < p; j++) sd[j] = Math.sqrt(sd[j]) || 1;
  const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
  const ym = y.reduce((a, b) => a + b, 0) / n;
  const A = Array.from({ length: p }, () => Array(p).fill(0));
  const b = Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const z = Z[i], t = y[i] - ym;
    for (let j = 0; j < p; j++) {
      b[j] += z[j] * t;
      for (let k = j; k < p; k++) A[j][k] += z[j] * z[k];
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) A[j][k] = A[k][j];
    A[j][j] += lambda;
  }
  return { w: solve(A, b), mu, sd, ym };
}

const predict1 = (m, x) => m.ym + x.reduce((s, v, j) => s + m.w[j] * (v - m.mu[j]) / m.sd[j], 0);

// samples: [{vec, x, y, point}]，point 是第幾個校正點（交叉驗證時整點留出）
export function trainGaze(samples, screenW, screenH) {
  if (samples.length < 20) throw new Error('校正資料太少');
  const points = [...new Set(samples.map(s => s.point))];
  const lambdas = [0.3, 1, 3, 10, 30, 100];
  let best = null;
  for (const lam of lambdas) {
    let err = 0, cnt = 0;
    for (const pt of points) {
      const tr = samples.filter(s => s.point !== pt), te = samples.filter(s => s.point === pt);
      if (!tr.length || !te.length) continue;
      const mx = fitRidge(tr.map(s => s.vec), tr.map(s => s.x), lam);
      const my = fitRidge(tr.map(s => s.vec), tr.map(s => s.y), lam);
      for (const s of te) {
        err += Math.hypot(predict1(mx, s.vec) - s.x, predict1(my, s.vec) - s.y);
        cnt++;
      }
    }
    const e = err / Math.max(cnt, 1);
    if (!best || e < best.err) best = { lambda: lam, err: e };
  }
  const mx = fitRidge(samples.map(s => s.vec), samples.map(s => s.x), best.lambda);
  const my = fitRidge(samples.map(s => s.vec), samples.map(s => s.y), best.lambda);
  return { mx, my, lambda: best.lambda, cvError: best.err, screenW, screenH, created: Date.now() };
}

export function predictGaze(model, vec, screenW, screenH) {
  const sx = screenW / model.screenW, sy = screenH / model.screenH;  // 螢幕旋轉或大小改變時等比例換算
  return { x: predict1(model.mx, vec) * sx, y: predict1(model.my, vec) * sy };
}

// ---------- One Euro 平滑（停住時穩、移動時跟得上）----------
export class OneEuro {
  constructor(minCutoff = 1.2, beta = 0.01, dCutoff = 1) {
    Object.assign(this, { minCutoff, beta, dCutoff, x: null, dx: 0, t: null });
  }
  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(v, tMs) {
    if (this.x === null) { this.x = v; this.t = tMs; return v; }
    const dt = Math.max((tMs - this.t) / 1000, 1e-3);
    this.t = tMs;
    const dx = (v - this.x) / dt;
    this.dx += OneEuro.alpha(this.dCutoff, dt) * (dx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += OneEuro.alpha(cutoff, dt) * (v - this.x);
    return this.x;
  }
  reset() { this.x = null; this.dx = 0; }
}

// ---------- 眨眼偵測 ----------
// 回傳事件：'blink'（一般眨眼）、'longBlink'（刻意長眨，用來點擊）、'closedLong'（閉眼太久）
export class BlinkDetector {
  constructor() {
    this.closed = false; this.since = 0; this.firedLong = false;
  }
  update(score, tMs) {              // score: 0=睜開, 1=閉上
    const ev = [];
    if (!this.closed && score > 0.5) {
      this.closed = true; this.since = tMs; this.firedLong = false;
    } else if (this.closed && score < 0.3) {
      this.closed = false;
      const d = tMs - this.since;
      if (d >= 50 && d < 400) ev.push('blink');
      else if (d >= 400 && d < 1500) ev.push('longBlink');
    }
    if (this.closed && !this.firedLong && tMs - this.since >= 1500) {
      this.firedLong = true;
      ev.push('closedLong');
    }
    return ev;
  }
  closedFor(tMs) { return this.closed ? tMs - this.since : 0; }
}

export function blinkScore(blend, open, baselineOpen) {
  const b = ((blend.eyeBlinkLeft || 0) + (blend.eyeBlinkRight || 0)) / 2;
  if (blend.eyeBlinkLeft !== undefined) return b;
  if (!baselineOpen) return 0;
  return Math.max(0, Math.min(1, 1 - open / baselineOpen));
}

// ---------- 專注／疲勞統計 ----------
export class FocusTracker {
  constructor() { this.reset(0); }
  reset(t) {
    this.start = t; this.last = t;
    this.frames = [];          // [t, closed, away]
    this.blinks = [];
    this.awayEvents = 0; this.wasAway = false; this.awaySince = 0;
    this.totalClosed = 0; this.totalAway = 0; this.longest = 0;
  }
  update(t, { closed, away }) {
    const dt = Math.min(t - this.last, 200);
    this.last = t;
    if (closed) this.totalClosed += dt;
    if (away) this.totalAway += dt;
    if (away && !this.wasAway) { this.awaySince = t; }
    if (!away && this.wasAway && t - this.awaySince > 1500) this.awayEvents++;
    this.wasAway = away;
    this.frames.push([t, closed ? 1 : 0, away ? 1 : 0, dt]);
    while (this.frames.length && t - this.frames[0][0] > 60000) this.frames.shift();
  }
  addBlink(t) {
    this.blinks.push(t);
    while (this.blinks.length && t - this.blinks[0] > 60000) this.blinks.shift();
  }
  stats(t) {
    const elapsed = Math.max(t - this.start, 1);
    const win = Math.min(elapsed, 60000);
    let c = 0, a = 0, tot = 0;
    for (const f of this.frames) { tot += f[3]; c += f[1] * f[3]; a += f[2] * f[3]; }
    const perclos = tot ? c / tot : 0;
    const awayRatio = tot ? a / tot : 0;
    const blinkRate = this.blinks.length * 60000 / win;
    let score = 100 - perclos * 250 - awayRatio * 120;
    if (elapsed > 30000 && blinkRate < 6) score -= 10;      // 盯太久不眨眼
    if (blinkRate > 30) score -= 10;                        // 眨眼太頻繁，常見於疲勞
    score = Math.max(0, Math.min(100, Math.round(score)));
    return { elapsed, blinkRate, perclos, awayRatio, awayEvents: this.awayEvents, score };
  }
}

// ---------- 熱點圖 ----------
export function heatGrid(points, w, h, cell = 8, sigma = 28) {
  const gw = Math.ceil(w / cell), gh = Math.ceil(h / cell);
  const g = new Float32Array(gw * gh);
  const r = Math.ceil((sigma * 2.5) / cell);
  const s2 = 2 * (sigma / cell) ** 2;
  for (const p of points) {
    const cx = p.x / cell, cy = p.y / cell, wt = p.w || 1;
    const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(gw - 1, Math.ceil(cx + r));
    const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(gh - 1, Math.ceil(cy + r));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) g[y * gw + x] += wt * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s2);
  }
  let max = 0;
  for (const v of g) if (v > max) max = v;
  return { g, gw, gh, cell, max };
}

// 把畫面切成 3×3，算每格被看的時間比例
export function regionShares(points, w, h) {
  const cnt = Array(9).fill(0);
  let n = 0;
  for (const p of points) {
    if (p.x < 0 || p.y < 0 || p.x >= w || p.y >= h) continue;
    cnt[Math.min(2, Math.floor(p.y / h * 3)) * 3 + Math.min(2, Math.floor(p.x / w * 3))] += p.w || 1;
    n += p.w || 1;
  }
  return cnt.map(c => (n ? c / n : 0));
}

export function calibrationTargets(w, h, margin = 0.12) {
  const xs = [margin, 0.5, 1 - margin], ys = [margin + 0.04, 0.5, 1 - margin];
  const order = [4, 0, 1, 2, 5, 8, 7, 6, 3];   // 先中間，再繞一圈
  const pts = [];
  for (const y of ys) for (const x of xs) pts.push({ x: x * w, y: y * h });
  return order.map(i => pts[i]);
}

// ---------- 頭控：用鼻子相對於臉的位置（轉頭／點頭）----------
// 轉頭時鼻尖在臉上的左右位置會改變，抬頭低頭時鼻尖到兩眼的距離會改變。
// 用相對位置而不是角度，正負方向一定對，也不受手機遠近影響。
export function headFeatures(lm, w, h) {
  const P = i => px(lm, i, w, h);
  const L = P(LM.faceL), R = P(LM.faceR), nose = P(LM.nose);
  const eyeMid = [(P(LM.rOuter)[0] + P(LM.lOuter)[0]) / 2, (P(LM.rOuter)[1] + P(LM.lOuter)[1]) / 2];
  const top = P(LM.forehead), chin = P(LM.chin);
  const fw = len(sub(R, L)) || 1, fh = len(sub(chin, top)) || 1;
  return { hx: (nose[0] - (L[0] + R[0]) / 2) / fw, hy: (nose[1] - eyeMid[1]) / fh };
}

// 頭控游標：neutral 是看著螢幕中央時的頭部位置，sens 越大越靈敏
export function headPointer(hf, neutral, W, H, sens = 1) {
  const gx = (W / 2) / (0.075 / sens), gy = (H / 2) / (0.06 / sens);
  return { x: W / 2 - (hf.hx - neutral.hx) * gx, y: H / 2 + (hf.hy - neutral.hy) * gy };
}

// ---------- 中位數濾波：先去掉突然跳動的雜點，再交給 One Euro ----------
export class Median {
  constructor(n = 5) { this.n = n; this.a = []; }
  filter(v) {
    this.a.push(v);
    if (this.a.length > this.n) this.a.shift();
    const s = [...this.a].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)];
  }
  reset() { this.a = []; }
}

// 從一群候選目標裡挑最近的，加上「黏性」：要明顯更靠近另一個才換，避免在兩個按鈕間跳來跳去
export function stickyNearest(p, centers, current, maxDist = Infinity, stick = 0.75) {
  if (!p) return -1;
  let best = -1, bd = Infinity;
  centers.forEach((c, i) => { const d = Math.hypot(p.x - c.x, p.y - c.y); if (d < bd) { bd = d; best = i; } });
  if (bd > maxDist) return -1;
  if (current >= 0 && current !== best && centers[current]) {
    const dc = Math.hypot(p.x - centers[current].x, p.y - centers[current].y);
    if (bd > dc * stick && dc <= maxDist) return current;
  }
  return best;
}
