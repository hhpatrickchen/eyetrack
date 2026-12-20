// mock.js — 測試用：假的臉部偵測（?mock=1），視線跟著測試設定的目標或手指位置
const LMI = { rOuter: 33, rInner: 133, rUp: 159, rLow: 145, rIris: 468, lInner: 362, lOuter: 263, lUp: 386, lLow: 374, lIris: 473, nose: 1, faceL: 234, faceR: 454 };
export async function createMock(S) {
  let ptr = null;
  addEventListener('pointermove', e => (ptr = { x: e.clientX, y: e.clientY }));
  return {
    detectForVideo() {
      if (S.mockNoFace) return { faceLandmarks: [] };
      const tgt = S.calib ? S.calib.pts[S.calib.i] : (S.mockTarget || ptr || { x: innerWidth / 2, y: innerHeight / 2 });
      const W = innerWidth, H = innerHeight, n = 0.002;
      const lm = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
      const r = () => (Math.random() - 0.5) * n;
      const set = (i, x, y) => (lm[i] = { x: x + r() * 0.3, y: y + r() * 0.3, z: 0 });
      const ex = (tgt.x / W - 0.5) * 0.02, ey = (tgt.y / H - 0.5) * 0.012;
      set(LMI.rOuter, 0.38, 0.45); set(LMI.rInner, 0.46, 0.45); set(LMI.rUp, 0.42, 0.435); set(LMI.rLow, 0.42, 0.465);
      set(LMI.lInner, 0.54, 0.45); set(LMI.lOuter, 0.62, 0.45); set(LMI.lUp, 0.58, 0.435); set(LMI.lLow, 0.58, 0.465);
      set(LMI.rIris, 0.42 + ex + r(), 0.45 + ey + r()); set(LMI.lIris, 0.58 + ex + r(), 0.45 + ey + r());
      // 頭控：依目標位置移動鼻尖（反推 headPointer 的公式）
      const head = S.ctrl === 'head' && !S.calib && !S.fix ? tgt : { x: W / 2, y: H / 2 };
      const nx = 0.5 - 0.4 * (head.x / W * 2 - 1) * 0.075 / (S.mockSens || 1);
      const ny = 0.55 + 0.55 * (head.y / H * 2 - 1) * 0.06 / (S.mockSens || 1);
      set(LMI.nose, nx, ny); set(LMI.faceL, 0.3, 0.5); set(LMI.faceR, 0.7, 0.5);
      set(10, 0.5, 0.25); set(152, 0.5, 0.8);
      const b = S.mockClosed ? 0.95 : 0.05;
      return {
        faceLandmarks: [lm],
        faceBlendshapes: [{ categories: [{ categoryName: 'eyeBlinkLeft', score: b }, { categoryName: 'eyeBlinkRight', score: b }] }],
        facialTransformationMatrixes: [{ data: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,-30,1] }],
      };
    },
  };
}
