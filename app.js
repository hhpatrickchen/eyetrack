// app.js — 眼球追蹤網頁 app
import {
  eyeFeatures, headPose, blendMap, trainGaze, predictGaze, OneEuro, BlinkDetector,
  blinkScore, FocusTracker, heatGrid, regionShares, calibrationTargets,
  headFeatures, headPointer, Median, stickyNearest,
} from './core.js';

const $ = id => document.getElementById(id);
const Q = new URLSearchParams(location.search);
const MP_VER = '1.3.0';
const MP_BASE = Q.get('mp') || `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}`;
const MODEL_URL = Q.get('model') ||
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const now = () => performance.now();
const store = {
  get(k, d) { try { const v = localStorage.getItem('eyetrack.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('eyetrack.' + k, JSON.stringify(v)); } catch {} },
};

// ---------- 共用狀態 ----------
const S = {
  demo: false, running: false, landmarker: null,
  model: store.get('model', null),
  face: false, gaze: null, rawGaze: null, blinkScore: 0, yaw: 0, pitch: 0,
  baselineOpen: 0, fps: 0, view: 'cal',
  calib: null,               // 校正進行中的狀態
  fix: null,                 // 「🎯 修正」進行中的狀態
  ctrl: store.get('ctrl', 'head'),   // 'head' 頭控 / 'eye' 眼控
  head0: store.get('head0', null),   // 頭控：看著螢幕中央時的頭部位置
  headF: null, rawEye: null,
  listeners: new Set(),      // 每一幀會呼叫的函式
};
const fx = new OneEuro(), fy = new OneEuro();
const mx = new Median(5), my = new Median(5);
const blink = new BlinkDetector();
const ready = () => S.demo || (S.ctrl === 'head' ? !!S.head0 : !!S.model);
const setupMsg = () => S.ctrl === 'head' ? '先臉對著螢幕中央，按右上角「🎯 修正」' : '眼控要先到「設定」做一次校正';
function resetFilters() { fx.reset(); fy.reset(); mx.reset(); my.reset(); S.gaze = null; }

function setSmooth(v) { fx.minCutoff = fy.minCutoff = 2.4 / v; fx.beta = fy.beta = 0.004; }
$('optSmooth').value = store.get('stab', 6); setSmooth(+$('optSmooth').value);
$('optSmooth').oninput = e => { setSmooth(+e.target.value); store.set('stab', +e.target.value); };
$('optSens').value = store.get('sens', 1);
$('optSens').oninput = e => store.set('sens', +e.target.value);

function setCtrl(c) {
  S.ctrl = c; store.set('ctrl', c);
  document.querySelectorAll('#ctrlSeg button').forEach(b => b.classList.toggle('on', b.dataset.c === c));
  $('headBox').classList.toggle('hide', c !== 'head');
  $('eyeBox').classList.toggle('hide', c !== 'eye');
  resetFilters();
  updateStatus();
}
document.querySelectorAll('#ctrlSeg button').forEach(b => b.onclick = () => setCtrl(b.dataset.c));
$('optDot').checked = store.get('dot', true);
$('optDot').onchange = e => store.set('dot', e.target.checked);

let toastT = 0;
function toast(msg, ms = 2500) {
  const t = $('toast');
  t.textContent = msg; t.classList.remove('hide');
  clearTimeout(toastT); toastT = setTimeout(() => t.classList.add('hide'), ms);
}

let audioCtx = null;
function beep(freq = 880, ms = 250, times = 1) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    for (let i = 0; i < times; i++) {
      const o = audioCtx.createOscillator(), g = audioCtx.createGain();
      const t0 = audioCtx.currentTime + i * (ms / 1000 + 0.08);
      o.frequency.value = freq; o.connect(g); g.connect(audioCtx.destination);
      g.gain.setValueAtTime(0.25, t0); g.gain.exponentialRampToValueAtTime(0.001, t0 + ms / 1000);
      o.start(t0); o.stop(t0 + ms / 1000);
    }
  } catch {}
}
function speak(text) {
  try {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'zh-TW'; speechSynthesis.speak(u);
  } catch {}
}

// ---------- 分頁 ----------
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => showView(b.dataset.v));
function showView(v) {
  S.view = v;
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('on', s.id === 'v-' + v));
  if (v === 'heat') sizeHeat();
  if (v === 'game') sizeGame();
  if ((v === 'ctl' || v === 'heat' || v === 'game') && S.running && !ready()) toast(setupMsg());
}

// ---------- 啟動：相機 + MediaPipe ----------
$('btnStart').onclick = startCamera;
$('btnDemo').onclick = startDemo;

async function startCamera() {
  const msg = $('loadMsg');
  $('btnStart').disabled = $('btnDemo').disabled = true;
  try {
    beep(1, 1);                                     // 先在點擊時解鎖 iPhone 的聲音
    msg.textContent = '開啟相機…';
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('這個瀏覽器不能用相機（iPhone 請用 Safari 打開 https 網址）');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    const v = $('video');
    v.srcObject = stream;
    await v.play();
    msg.textContent = '載入臉部模型…（第一次約 5～10 秒）';
    S.landmarker = Q.get('mock') ? await (await import('./mock.js')).createMock(S) : await loadLandmarker();
    $('start').classList.add('hide');
    S.running = true;
    loop();
  } catch (e) {
    console.error(e);
    msg.textContent = '無法啟動：' + (e.name === 'NotAllowedError' ? '相機權限被拒絕，請到「設定 → Safari → 相機」允許' : e.message);
    $('btnStart').disabled = $('btnDemo').disabled = false;
  }
}

async function loadLandmarker() {
  const vision = await import(`${MP_BASE}/vision_bundle.mjs`);
  const fileset = await vision.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const opts = d => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate: d },
    runningMode: 'VIDEO', numFaces: 1,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  try { return await vision.FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
  catch { return await vision.FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
}

function startDemo() {
  S.demo = true;
  $('start').classList.add('hide');
  $('statMain').textContent = '手指模擬模式';
  $('statSub').textContent = '手指的位置＝視線，按住空白鍵＝閉眼';
  let held = false;
  const move = e => { const p = e.touches ? e.touches[0] : e; if (p) S.demoXY = { x: p.clientX, y: p.clientY }; };
  addEventListener('pointermove', move, { passive: true });
  addEventListener('pointerdown', move, { passive: true });
  addEventListener('touchmove', move, { passive: true });
  addEventListener('keydown', e => { if (e.code === 'Space') held = true; });
  addEventListener('keyup', e => { if (e.code === 'Space') held = false; });
  S.demoClosed = () => held;
  S.running = true;
  loop();
}

// ---------- 每一幀 ----------
let lastVideoTime = -1, frames = 0, fpsT = now();
function loop() {
  if (!S.running) return;
  requestAnimationFrame(loop);
  const t = now();
  if (S.demo) {
    processDemo(t);
  } else {
    const v = $('video');
    if (v.readyState < 2 || v.currentTime === lastVideoTime) return;
    lastVideoTime = v.currentTime;
    let res;
    try { res = S.landmarker.detectForVideo(v, t); } catch (e) { console.warn(e); return; }
    process(res, t, v.videoWidth, v.videoHeight);
    drawCam(res, v);
  }
  frames++;
  if (t - fpsT > 1000) { S.fps = frames * 1000 / (t - fpsT); frames = 0; fpsT = t; updateStatus(); }
}

function process(res, t, vw, vh) {
  const lm = res && res.faceLandmarks && res.faceLandmarks[0];
  let events = [];
  if (!lm) {
    S.face = false;
  } else {
    S.face = true;
    const blend = blendMap(res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories);
    const pose = headPose(res.facialTransformationMatrixes && res.facialTransformationMatrixes[0] && res.facialTransformationMatrixes[0].data);
    const f = eyeFeatures(lm, vw, vh, blend, pose);
    S.yaw = f.yaw; S.pitch = f.pitch;
    if (!S.baselineOpen) S.baselineOpen = f.open;
    const bs = blinkScore(blend, f.open, S.baselineOpen);
    if (bs < 0.3) S.baselineOpen = S.baselineOpen * 0.98 + f.open * 0.02;
    S.blinkScore = bs;
    events = blink.update(bs, t);
    if (S.calib) collectCalib(f.vec, t, bs);
    S.headF = headFeatures(lm, vw, vh);
    S.rawEye = S.model && bs < 0.45 ? predictGaze(S.model, f.vec, innerWidth, innerHeight) : null;
    if (S.fix) collectFix(t);
    let p = null;
    if (S.ctrl === 'head') {
      if (!S.head0) autoCenter();
      if (S.head0) p = headPointer(S.headF, S.head0, innerWidth, innerHeight, +$('optSens').value);
    } else if (S.rawEye) {
      const b = S.model.bias || { x: 0, y: 0 };
      p = { x: S.rawEye.x + b.x, y: S.rawEye.y + b.y };
    }
    if (p) {
      S.rawGaze = p;
      const W = innerWidth, H = innerHeight;
      let g = { x: fx.filter(mx.filter(p.x), t), y: fy.filter(my.filter(p.y), t) };
      if (S.ctrl === 'head') g = { x: Math.max(0, Math.min(W, g.x)), y: Math.max(0, Math.min(H, g.y)) };
      if (S.gaze && Math.hypot(g.x - S.gaze.x, g.y - S.gaze.y) < 5) g = S.gaze;   // 小晃動不動，游標停得住
      S.gaze = g;
    }
  }
  dispatch(t, events);
}

function processDemo(t) {
  S.face = true;
  const closed = S.demoClosed && S.demoClosed();
  S.blinkScore = closed ? 1 : 0;
  const events = blink.update(S.blinkScore, t);
  if (S.demoXY && !closed) S.gaze = { ...S.demoXY };
  if (S.calib) collectCalib(null, t, 0);
  dispatch(t, events);
}

function dispatch(t, events) {
  const g = $('gaze');
  const showDot = $('optDot').checked && S.gaze && !S.calib && !S.fix && S.face && ready();
  g.classList.toggle('hide', !showDot);
  if (showDot) g.style.transform = `translate(${S.gaze.x}px,${S.gaze.y}px)`;
  for (const fn of S.listeners) fn(t, events);
}

function updateStatus() {
  if (S.demo || !S.running) return;
  $('statMain').textContent = S.face ? (S.blinkScore > 0.5 ? '閉眼' : '追蹤中') : '找不到臉';
  $('statSub').textContent = `${Math.round(S.fps)} fps · ${S.ctrl === 'head' ? '頭控' : '眼控'}${ready() ? '' : '（未設定）'}`;
}

// 右上角小預覽：鏡像畫面 + 眼睛位置
function drawCam(res, v) {
  const c = $('cam'), x = c.getContext('2d');
  x.save(); x.translate(c.width, 0); x.scale(-1, 1);
  x.drawImage(v, 0, 0, c.width, c.height);
  const lm = res && res.faceLandmarks && res.faceLandmarks[0];
  if (lm) {
    x.fillStyle = '#ff6b4a';
    for (const i of [468, 473]) { x.beginPath(); x.arc(lm[i].x * c.width, lm[i].y * c.height, 3, 0, 7); x.fill(); }
  }
  x.restore();
}

// ---------- 校正 ----------
$('btnCal').onclick = startCalib;
function calibInfo() {
  const m = S.model;
  if (!m) { $('calInfo').textContent = '還沒有校正'; return; }
  const err = m.valError || m.cvError;
  const q = err < 60 ? '很好' : err < 100 ? '普通' : '偏差較大，建議重新校正，或改用頭控';
  const min = Math.round((Date.now() - m.created) / 60000);
  $('calInfo').textContent = `已校正（${min < 1 ? '剛剛' : min + ' 分鐘前'}），實測誤差約 ${Math.round(err)} 像素：${q}`;
}
calibInfo();

function startCalib() {
  if (!S.running) return;
  const pts = calibrationTargets(innerWidth, innerHeight);
  S.calib = { pts, i: 0, phase: 'move', t0: now(), samples: [], got: 0, per: 30 };
  $('calib').classList.remove('hide');
  $('cMsg').textContent = '看著紅點，頭不要動';
  placeDot();
}
function placeDot() {
  const c = S.calib, p = c.pts[c.i], d = $('cDot');
  d.classList.remove('rec');
  d.style.left = p.x + 'px'; d.style.top = p.y + 'px';
  $('cBar').style.width = (c.i / c.pts.length * 100) + '%';
}
const SETTLE = 800;
function collectCalib(vec, t, bs) {
  const c = S.calib, p = c.pts[c.i];
  if (c.phase === 'move') {
    if (t - c.t0 > SETTLE) { c.phase = 'rec'; c.got = 0; $('cDot').classList.add('rec'); }
    return;
  }
  if (S.demo) { c.got++; }
  else if (vec && bs < 0.4) {
    if (c.val) {
      const q = predictGaze(S.model, vec, innerWidth, innerHeight);
      c.offs.push({ dx: p.x - q.x, dy: p.y - q.y });
    } else c.samples.push({ vec, x: p.x, y: p.y, point: c.i });
    c.got++;
  }
  if (c.got >= c.per) {
    c.i++;
    if (c.i >= c.pts.length) return finishCalib();
    c.phase = 'move'; c.t0 = t; placeDot();
  }
}
function finishCalib() {
  const c = S.calib;
  if (S.demo) { S.calib = null; $('calib').classList.add('hide'); toast('模擬模式不需要校正'); return; }
  if (!c.val) {
    try {
      S.model = trainGaze(c.samples, innerWidth, innerHeight);
    } catch (e) {
      S.calib = null; $('calib').classList.add('hide');
      toast('校正失敗：' + e.message);
      return;
    }
    // 接著看 4 個檢查點，量出整體偏移並修正
    const W = innerWidth, H = innerHeight;
    S.calib = { val: true, pts: [{ x: W * .28, y: H * .3 }, { x: W * .72, y: H * .3 }, { x: W * .72, y: H * .72 }, { x: W * .28, y: H * .72 }],
                i: 0, phase: 'move', t0: now(), offs: [], got: 0, per: 20 };
    $('cMsg').textContent = '再看 4 個檢查點';
    placeDot();
    return;
  }
  S.calib = null;
  $('calib').classList.add('hide');
  const n = c.offs.length || 1;
  const bias = { x: c.offs.reduce((a, o) => a + o.dx, 0) / n, y: c.offs.reduce((a, o) => a + o.dy, 0) / n };
  S.model.bias = bias;
  S.model.valError = c.offs.reduce((a, o) => a + Math.hypot(o.dx - bias.x, o.dy - bias.y), 0) / n;
  store.set('model', S.model);
  resetFilters();
  calibInfo();
  setCtrl('eye');
  beep(1200, 120, 2);
  toast(S.model.valError < 100 ? '校正完成！' : '校正完成，但偏差較大，可以再做一次或改用頭控', 3500);
}
$('calib').addEventListener('click', () => {
  if (S.fix) { S.fix = null; $('calib').classList.add('hide'); return; }
  if (S.calib && confirm('要取消校正嗎？')) { S.calib = null; $('calib').classList.add('hide'); }
});

// ---------- 🎯 修正：看著中間的點 1 秒，自動置中／消除偏移 ----------
$('btnFix').onclick = startFix;
function startFix() {
  if (!S.running) { toast('先開啟相機'); return; }
  if (S.demo) { toast('模擬模式不需要修正'); return; }
  if (S.ctrl === 'eye' && !S.model) { toast('眼控要先到「設定」做一次校正'); return; }
  S.fix = { t0: now(), buf: [] };
  $('calib').classList.remove('hide');
  $('cBar').style.width = '0';
  $('cMsg').textContent = '看著紅點，保持 1 秒';
  const d = $('cDot');
  d.classList.remove('rec');
  d.style.left = innerWidth / 2 + 'px'; d.style.top = innerHeight / 2 + 'px';
}
function collectFix(t) {
  const f = S.fix;
  if (t - f.t0 < 700) return;
  $('cDot').classList.add('rec');
  if (S.ctrl === 'head') f.buf.push(S.headF);
  else if (S.rawEye) f.buf.push(S.rawEye);
  $('cBar').style.width = Math.min(100, f.buf.length / 20 * 100) + '%';
  if (f.buf.length < 20) return;
  const n = f.buf.length;
  if (S.ctrl === 'head') {
    S.head0 = { hx: f.buf.reduce((a, v) => a + v.hx, 0) / n, hy: f.buf.reduce((a, v) => a + v.hy, 0) / n };
    store.set('head0', S.head0);
  } else {
    const ax = f.buf.reduce((a, v) => a + v.x, 0) / n, ay = f.buf.reduce((a, v) => a + v.y, 0) / n;
    S.model.bias = { x: innerWidth / 2 - ax, y: innerHeight / 2 - ay };
    store.set('model', S.model);
  }
  S.fix = null;
  $('calib').classList.add('hide');
  resetFilters();
  beep(1200, 100);
  toast('已校準 ✓', 1500);
}
// 頭控第一次使用：臉穩定出現在鏡頭前 1 秒後，自動把當下位置當成中央
let centerBuf = [];
function autoCenter() {
  centerBuf.push(S.headF);
  if (centerBuf.length < 30) return;
  const n = centerBuf.length;
  S.head0 = { hx: centerBuf.reduce((a, v) => a + v.hx, 0) / n, hy: centerBuf.reduce((a, v) => a + v.hy, 0) / n };
  store.set('head0', S.head0);
  centerBuf = [];
  toast('游標已置中，偏掉時按「🎯 修正」', 2500);
}

// ---------- 眼控：按鈕板 ----------
const WORDS = ['好', '不要', '喝水', '吃東西', '上廁所', '請幫我'];
$('board').innerHTML = WORDS.map((w, i) => `<div class="tile" data-i="${i}"><span>${w}</span></div>`).join('');
const tiles = [...document.querySelectorAll('.tile')];
let dwell = { i: -1, t0: 0, done: false };
$('optDwell').oninput = e => { $('dwellV').textContent = (+e.target.value).toFixed(1) + ' 秒'; store.set('dwell', +e.target.value); };
$('optDwell').value = store.get('dwell', 1); $('dwellV').textContent = (+$('optDwell').value).toFixed(1) + ' 秒';
$('optBlink').checked = store.get('blinkClick', false);
$('optBlink').onchange = e => store.set('blinkClick', e.target.checked);
$('optSpeak').checked = store.get('speak', true);
$('optSpeak').onchange = e => store.set('speak', e.target.checked);

function tileAt(g) {
  if (!g) return -1;
  for (let i = 0; i < tiles.length; i++) {
    const r = tiles[i].getBoundingClientRect();
    if (g.x >= r.left - 8 && g.x <= r.right + 8 && g.y >= r.top - 8 && g.y <= r.bottom + 8) return i;
  }
  return -1;
}
function choose(i) {
  const el = tiles[i];
  el.classList.add('hit'); setTimeout(() => el.classList.remove('hit'), 500);
  $('said').textContent = '你選了：' + WORDS[i];
  if ($('optSpeak').checked) speak(WORDS[i]); else beep(990, 100);
}
S.listeners.add((t, ev) => {
  if (S.view !== 'ctl' || $('paneBoard').classList.contains('hide')) return;
  const blinking = S.face && S.blinkScore >= 0.5;
  if (blinking) { dwell.t0 += t - (dwell.lastT || t); }        // 眨眼時暫停計時
  dwell.lastT = t;
  const centers = tiles.map(el => { const r = el.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; });
  const i = blinking ? dwell.i : S.face && ready() ? stickyNearest(S.gaze, centers, dwell.i, Math.max(160, innerWidth * 0.42)) : -1;
  tiles.forEach((el, k) => el.classList.toggle('aim', k === i));
  if (i !== dwell.i) {
    if (dwell.i >= 0) tiles[dwell.i].style.setProperty('--p', 0);
    dwell = { i, t0: t, done: false, lastT: t };
  }
  if (i >= 0 && !dwell.done && !blinking) {
    const p = Math.min(1, (t - dwell.t0) / ($('optDwell').value * 1000));
    tiles[i].style.setProperty('--p', p);
    if (p >= 1) { dwell.done = true; tiles[i].style.setProperty('--p', 0); choose(i); }
  }
  if ($('optBlink').checked && ev.includes('longBlink') && dwell.i >= 0) choose(dwell.i);
});

// ---------- 眼控：閱讀捲動 ----------
const ARTICLE = [
  '眼球追蹤的原理，是用鏡頭找出你的臉，再找出眼睛裡虹膜的位置。虹膜在眼眶裡往哪邊偏，就代表你大概在看哪個方向。',
  '可是每個人的眼睛大小、坐姿和手機的拿法都不一樣，所以一開始要先校正：請你依序看幾個已知位置的點，程式記下當時虹膜的位置，學出一個「虹膜位置對應到螢幕座標」的公式。',
  '這個 app 用的是嶺迴歸。除了虹膜位置，它也參考頭部的轉動角度、臉離鏡頭的距離，以及模型估計的眼球方向。校正時會輪流把每一個點留下來當考題，挑出誤差最小的設定。',
  '算出來的視線位置會抖動，因為就算你盯著同一點，眼球也會有微小的跳動。所以畫面上的紅點會經過 One Euro 濾波器：你停住時它很穩，你移動視線時它又跟得上。',
  '用手機前鏡頭做的眼球追蹤，誤差通常在一兩公分左右，比專業的紅外線眼動儀差，但已經夠用來選大按鈕、捲動頁面，或是大致知道你看了畫面的哪一區。',
  '如果覺得紅點不準，可以試試這幾件事：讓臉部光線均勻、不要背光；手機固定在支架上；校正和使用時保持差不多的距離和角度；戴眼鏡時避免鏡片反光。',
  '眨眼也能被偵測。一般眨眼大約只有 0.1 到 0.3 秒，刻意閉眼半秒左右就可以當成「點擊」；閉眼超過 1.5 秒，在專注模式裡就會被當成打瞌睡。',
  '長時間盯著螢幕時，眨眼次數常常會從每分鐘十幾下降到個位數，眼睛就容易乾澀。這也是為什麼有「20-20-20」的建議：每 20 分鐘，看 6 公尺（20 英尺）外的地方 20 秒。',
  '讀到這裡，你應該已經發現：只要看著螢幕下方，文章就會自己往下捲；看上方，就會往上捲回去。',
];
$('read').innerHTML = ARTICLE.map(p => `<p>${p}</p>`).join('') + '<p style="color:var(--mut)">（文章結束）</p>';
$('subBoard').onclick = () => subPane('board');
$('subRead').onclick = () => subPane('read');
function subPane(w) {
  $('paneBoard').classList.toggle('hide', w !== 'board');
  $('paneRead').classList.toggle('hide', w !== 'read');
  $('subBoard').classList.toggle('pri', w === 'board');
  $('subRead').classList.toggle('pri', w === 'read');
}
S.listeners.add((t) => {
  const on = S.view === 'ctl' && !$('paneRead').classList.contains('hide') && S.gaze && S.face;
  const g = S.gaze, H = innerHeight;
  let v = 0;
  if (on && g.y > H * 0.82) v = Math.min(1, (g.y - H * 0.82) / (H * 0.14)) * 6;
  else if (on && g.y < H * 0.16) v = -Math.min(1, (H * 0.16 - g.y) / (H * 0.12)) * 6;
  $('read').scrollTop += v;
  $('zoneBot').style.background = v > 0 ? 'linear-gradient(transparent,rgba(91,140,255,.25))' : 'none';
  $('zoneTop').style.background = v < 0 ? 'linear-gradient(rgba(91,140,255,.25),transparent)' : 'none';
});

// ---------- 熱點圖 ----------
const SAMPLE_SVG = `<svg viewBox="0 0 390 520" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,PingFang TC,sans-serif">
<rect width="390" height="520" fill="#fff8ef"/><rect width="390" height="56" fill="#1d3557"/>
<text x="20" y="36" fill="#fff" font-size="20" font-weight="700">山海咖啡</text><text x="300" y="36" fill="#cfe0ff" font-size="15">選單　門市</text>
<circle cx="285" cy="200" r="96" fill="#e9c46a"/><rect x="230" y="160" width="110" height="100" rx="14" fill="#fff" stroke="#264653" stroke-width="6"/>
<path d="M340 185 q34 0 34 30 q0 30 -34 30" fill="none" stroke="#264653" stroke-width="6"/><path d="M255 140 q10 -18 0 -34 M285 140 q10 -18 0 -34 M315 140 q10 -18 0 -34" stroke="#264653" stroke-width="5" fill="none"/>
<text x="20" y="130" fill="#1d3557" font-size="30" font-weight="800">冬季限定</text><text x="20" y="168" fill="#1d3557" font-size="30" font-weight="800">黑糖拿鐵</text>
<text x="20" y="204" fill="#5b6470" font-size="15">現煮濃縮咖啡加上手炒黑糖</text><text x="20" y="226" fill="#5b6470" font-size="15">喝起來溫暖又不甜膩</text>
<text x="20" y="300" fill="#e76f51" font-size="40" font-weight="800">NT$ 95</text><text x="190" y="300" fill="#9aa1ab" font-size="18" text-decoration="line-through">NT$ 120</text>
<rect x="20" y="330" width="350" height="56" rx="28" fill="#e76f51"/><text x="195" y="366" text-anchor="middle" fill="#fff" font-size="20" font-weight="700">立即訂購</text>
<rect x="20" y="410" width="165" height="86" rx="14" fill="#fff" stroke="#eadfce"/><text x="36" y="446" fill="#1d3557" font-size="16" font-weight="700">買一送一</text><text x="36" y="472" fill="#5b6470" font-size="13">每週三全天</text>
<rect x="205" y="410" width="165" height="86" rx="14" fill="#fff" stroke="#eadfce"/><text x="221" y="446" fill="#1d3557" font-size="16" font-weight="700">外送免運</text><text x="221" y="472" fill="#5b6470" font-size="13">滿 300 元</text>
</svg>`;
$('stageImg').innerHTML = SAMPLE_SVG;
$('btnPick').onclick = () => $('file').click();
$('file').onchange = e => {
  const f = e.target.files[0];
  if (!f) return;
  const img = new Image();
  img.onload = () => { $('stageImg').innerHTML = ''; $('stageImg').appendChild(img); clearHeat(); sizeHeat(); };
  img.src = URL.createObjectURL(f);
};
let heatPts = [], rec = null;
function sizeHeat() {
  const c = $('heat'), r = $('stage').getBoundingClientRect();
  c.width = Math.max(1, Math.round(r.width * devicePixelRatio));
  c.height = Math.max(1, Math.round(r.height * devicePixelRatio));
  drawHeat();
}
addEventListener('resize', () => { if (S.view === 'heat') sizeHeat(); if (S.view === 'game') sizeGame(); });
function clearHeat() { heatPts = []; drawHeat(); $('bars').innerHTML = '<p>還沒有記錄</p>'; }
$('btnRec').onclick = () => {
  if (!S.running) return;
  if (!ready()) { toast(setupMsg()); return; }
  $('stage').scrollIntoView({ block: 'start', behavior: 'smooth' });
  heatPts = []; drawHeat();
  rec = { t0: now() + 3000, end: now() + 13000 };
  $('btnRec').disabled = true;
};
S.listeners.add((t) => {
  if (!rec) return;
  const cnt = $('count');
  if (t < rec.t0) { cnt.classList.remove('hide'); cnt.textContent = Math.ceil((rec.t0 - t) / 1000); return; }
  cnt.classList.add('hide');
  if (S.gaze && S.face && S.blinkScore < 0.5) {
    const r = $('stage').getBoundingClientRect();
    heatPts.push({ x: S.gaze.x - r.left, y: S.gaze.y - r.top, w: 1 });
  }
  if (t >= rec.end) {
    rec = null; $('btnRec').disabled = false; beep(1200, 120);
    drawHeat(); showShares();
  }
});
function drawHeat() {
  const c = $('heat'), x = c.getContext('2d');
  x.clearRect(0, 0, c.width, c.height);
  if (!heatPts.length) return;
  const r = $('stage').getBoundingClientRect(), k = c.width / r.width;
  const pts = heatPts.map(p => ({ x: p.x * k, y: p.y * k }));
  const hg = heatGrid(pts, c.width, c.height, Math.max(4, Math.round(6 * k)), 26 * k);
  if (!hg.max) return;
  const img = x.createImageData(hg.gw, hg.gh);
  for (let i = 0; i < hg.g.length; i++) {
    const v = hg.g[i] / hg.max;
    if (v < 0.05) continue;
    const [R, G, B] = v < 0.5 ? [60 + v * 2 * 195, 140 + v * 2 * 80, 255 - v * 2 * 255] : [255, 220 - (v - 0.5) * 2 * 190, 0];
    img.data.set([R, G, B, Math.round(60 + v * 150)], i * 4);
  }
  const tmp = document.createElement('canvas');
  tmp.width = hg.gw; tmp.height = hg.gh;
  tmp.getContext('2d').putImageData(img, 0, 0);
  x.imageSmoothingEnabled = true;
  x.drawImage(tmp, 0, 0, hg.gw * hg.cell, hg.gh * hg.cell);
}
const REGIONS = ['左上', '上方', '右上', '左邊', '中間', '右邊', '左下', '下方', '右下'];
function showShares() {
  const r = $('stage').getBoundingClientRect();
  const sh = regionShares(heatPts, r.width, r.height).map((v, i) => [REGIONS[i], v]).sort((a, b) => b[1] - a[1]).filter(e => e[1] >= 0.01).slice(0, 4);
  const out = heatPts.filter(p => p.x < 0 || p.y < 0 || p.x > r.width || p.y > r.height).length;
  $('bars').innerHTML = sh.map(([n, v]) => `<div class="bar"><span>${n}</span><i style="width:${Math.max(2, v * 100)}%"></i><span>${Math.round(v * 100)}%</span></div>`).join('') +
    (heatPts.length ? `<p style="margin-top:8px">共 ${heatPts.length} 個視線點${out ? `，其中 ${Math.round(out / heatPts.length * 100)}% 在圖片外` : ''}</p>` : '<p>沒有記錄到視線，請確認臉在鏡頭裡</p>');
}

// ---------- 專注／疲勞 ----------
const focus = new FocusTracker();
let focusOn = false, lastDryWarn = 0, last2020 = 0, alarmed = false, lastAlarmBeep = 0, lastFocusDraw = 0;
['optAlarm', 'optDry', 'opt2020'].forEach(id => {
  $(id).checked = store.get(id, true);
  $(id).onchange = e => store.set(id, e.target.checked);
});
$('btnFocus').onclick = () => {
  if (!S.running) return;
  focusOn = !focusOn;
  $('btnFocus').textContent = focusOn ? '停止' : '開始';
  $('btnFocus').classList.toggle('pri', !focusOn);
  if (focusOn) { focus.reset(now()); last2020 = now(); lastDryWarn = now(); beep(1, 1); }
};
const fmt = ms => { const s = Math.floor(ms / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
S.listeners.add((t, ev) => {
  if (!focusOn) return;
  const closed = S.face && S.blinkScore > 0.5;
  const offScreen = S.ctrl === 'eye' && S.model && S.gaze && (S.gaze.x < -innerWidth * 0.15 || S.gaze.x > innerWidth * 1.15 || S.gaze.y < -innerHeight * 0.15 || S.gaze.y > innerHeight * 1.15);
  const away = !S.face || Math.abs(S.yaw) > 28 || Math.abs(S.pitch) > 28 || !!offScreen;
  focus.update(t, { closed, away });
  if (ev.includes('blink') || ev.includes('longBlink')) focus.addBlink(t);
  if (ev.includes('closedLong') && $('optAlarm').checked) { alarmed = true; beep(660, 300, 3); toast('醒醒！眼睛閉上太久了', 3000); }
  if (!closed) alarmed = false;
  if (alarmed && blink.closedFor(t) > 4000 && t - lastAlarmBeep > 1500) { lastAlarmBeep = t; beep(520, 300, 2); }
  const st = focus.stats(t);
  if ($('optDry').checked && st.elapsed > 45000 && st.blinkRate < 6 && t - lastDryWarn > 90000) { lastDryWarn = t; toast('記得眨眨眼，讓眼睛休息一下'); }
  if ($('opt2020').checked && t - last2020 > 20 * 60000) { last2020 = t; beep(880, 200, 2); toast('已經 20 分鐘了：看看 6 公尺外的地方 20 秒', 6000); }
  if (t - lastFocusDraw < 250) return;   // 畫面每 0.25 秒更新一次就好
  lastFocusDraw = t;
  $('state').textContent = !S.face ? '找不到臉' : closed ? (blink.closedFor(t) > 1500 ? '閉眼中…' : '眨眼') : away ? '視線離開' : '專注中';
  $('state').style.color = !S.face || away ? 'var(--warn)' : closed && blink.closedFor(t) > 1500 ? 'var(--hot)' : 'var(--ok)';
  $('score').textContent = st.score;
  $('mTime').textContent = fmt(st.elapsed);
  $('mBlink').textContent = st.elapsed > 10000 ? Math.round(st.blinkRate) : '…';
  $('mClosed').textContent = Math.round(st.perclos * 100) + '%';
  $('mAway').textContent = st.awayEvents;
});

// ---------- 遊戲：戳氣球 ----------
const G = { on: false, balloons: [], score: 0, end: 0, best: store.get('best', 0), last: 0, pops: [] };
$('gBest').textContent = G.best ? `最高紀錄：${G.best} 個` : '';
function sizeGame() {
  const c = $('gc'), r = c.getBoundingClientRect();
  c.width = Math.round(r.width * devicePixelRatio); c.height = Math.round(r.height * devicePixelRatio);
}
$('btnGame').onclick = () => {
  if (!S.running) return;
  if (!ready()) { toast(setupMsg()); return; }
  sizeGame();
  Object.assign(G, { on: true, balloons: [], score: 0, end: now() + 30000, last: now(), pops: [] });
  $('gMsg').classList.add('hide');
};
const COLORS = ['#ff6b4a', '#ffc24b', '#3ccf8e', '#5b8cff', '#d16bff'];
S.listeners.add((t) => {
  if (S.view !== 'game') return;
  const c = $('gc'), x = c.getContext('2d'), r = c.getBoundingClientRect(), k = devicePixelRatio;
  const dt = Math.min(50, t - (G.last || t)); G.last = t;
  x.clearRect(0, 0, c.width, c.height);
  if (!G.on) return;
  if (G.balloons.length < 4 && Math.random() < dt / 700) {
    const rad = (36 + Math.random() * 14) * k;
    G.balloons.push({ x: rad + Math.random() * (c.width - 2 * rad), y: c.height + rad, r: rad, v: (30 + Math.random() * 30) * k, c: COLORS[Math.floor(Math.random() * 5)], hold: 0 });
  }
  const g = S.gaze && S.face && S.blinkScore < 0.5 ? { x: (S.gaze.x - r.left) * k, y: (S.gaze.y - r.top) * k } : null;
  let target = null, td = Infinity;
  if (g) for (const b of G.balloons) { const d = Math.hypot(g.x - b.x, g.y - b.y) - b.r; if (d < 60 * k && d < td) { td = d; target = b; } }
  for (const b of G.balloons) {
    b.y -= b.v * dt / 1000;
    const near = b === target;
    b.hold = near ? b.hold + dt : Math.max(0, b.hold - dt * 2);
    if (b.hold > 350) { b.dead = true; G.score++; G.pops.push({ x: b.x, y: b.y, t, c: b.c }); beep(700 + Math.random() * 500, 80); }
    if (b.y < -b.r * 2) b.dead = true;
  }
  G.balloons = G.balloons.filter(b => !b.dead);
  for (const b of G.balloons) {
    x.strokeStyle = 'rgba(255,255,255,.6)'; x.lineWidth = 1.5 * k;
    x.beginPath(); x.moveTo(b.x, b.y + b.r); x.quadraticCurveTo(b.x - 8 * k, b.y + b.r * 1.6, b.x, b.y + b.r * 2.1); x.stroke();
    x.fillStyle = b.c; x.beginPath(); x.ellipse(b.x, b.y, b.r * 0.86, b.r, 0, 0, 7); x.fill();
    x.fillStyle = 'rgba(255,255,255,.35)'; x.beginPath(); x.ellipse(b.x - b.r * 0.3, b.y - b.r * 0.35, b.r * 0.18, b.r * 0.28, -0.4, 0, 7); x.fill();
    if (b.hold > 0) { x.strokeStyle = '#fff'; x.lineWidth = 4 * k; x.beginPath(); x.arc(b.x, b.y, b.r + 8 * k, -1.57, -1.57 + 6.283 * Math.min(1, b.hold / 350)); x.stroke(); }
  }
  G.pops = G.pops.filter(p => t - p.t < 400);
  for (const p of G.pops) {
    const a = (t - p.t) / 400;
    x.strokeStyle = p.c; x.lineWidth = 3 * k;
    for (let i = 0; i < 8; i++) {
      const ang = i * 0.785, d0 = 20 * k + a * 40 * k;
      x.beginPath(); x.moveTo(p.x + Math.cos(ang) * d0, p.y + Math.sin(ang) * d0); x.lineTo(p.x + Math.cos(ang) * (d0 + 12 * k), p.y + Math.sin(ang) * (d0 + 12 * k)); x.stroke();
    }
  }
  $('gScore').textContent = G.score + ' 分';
  const left = Math.max(0, Math.ceil((G.end - t) / 1000));
  $('gTime').textContent = left;
  if (left === 0) {
    G.on = false;
    const nb = G.score > G.best;
    if (nb) { G.best = G.score; store.set('best', G.best); }
    $('gBest').textContent = `這次 ${G.score} 個${nb ? '，新紀錄！' : `（最高紀錄 ${G.best} 個）`}`;
    $('btnGame').textContent = '再玩一次';
    $('gMsg').classList.remove('hide');
    beep(nb ? 1320 : 880, 150, nb ? 3 : 1);
  }
});

setCtrl(S.ctrl);

// 測試用
window.__eyetrack = { S, G, focus, store };
