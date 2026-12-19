(() => {
  "use strict";

  // =========================================================================
  // 1. Float16 Decoder & Model Loader
  // =========================================================================
  const MODEL_DATA = JSON.parse(document.getElementById("lenet-model-data").textContent);

  function float16ToFloat32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function decodeBase64Bytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  function loadWeights(data) {
    const raw = decodeBase64Bytes(data.weightsFp16B64);
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const totalFloats = raw.byteLength / 2;
    const allF32 = new Float32Array(totalFloats);
    for (let i = 0; i < totalFloats; i++) {
      allF32[i] = float16ToFloat32(view.getUint16(i * 2, true));
    }
    const w = {};
    for (const [name, info] of Object.entries(data.manifest)) {
      w[name] = allF32.subarray(info.offset, info.offset + info.count);
    }
    return w;
  }

  const WEIGHTS = loadWeights(MODEL_DATA);
  const C1_RAW_LABELS = MODEL_DATA.meta.c1Labels || ["通道0", "通道1", "通道2", "通道3", "通道4", "通道5"];
  const C1_SHORT_LABELS = C1_RAW_LABELS.map((s) =>
    s.replace("斜向笔画 /", "斜笔画 /").replace("右下弧边 ╯", "右下弧 ╯")
  );

  // =========================================================================
  // 2. Pure-JS LeNet-5 Forward Inference Engine
  // =========================================================================
  function runForward(input32, mutedC1, mutedC3) {
    // C1: Conv2d(1 -> 6, k=5) -> 6 x 28 x 28
    const c1W = WEIGHTS["c1.weight"];
    const c1B = WEIGHTS["c1.bias"];
    const c1Pre = new Float32Array(6 * 28 * 28);
    const c1 = new Float32Array(6 * 28 * 28);

    for (let oc = 0; oc < 6; oc++) {
      const bias = c1B[oc];
      const wOff = oc * 25;
      const outOff = oc * 784;
      const isMuted = mutedC1 && mutedC1[oc];
      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          let sum = bias;
          for (let ky = 0; ky < 5; ky++) {
            const inRow = (y + ky) * 32 + x;
            const kRow = wOff + ky * 5;
            sum +=
              input32[inRow] * c1W[kRow] +
              input32[inRow + 1] * c1W[kRow + 1] +
              input32[inRow + 2] * c1W[kRow + 2] +
              input32[inRow + 3] * c1W[kRow + 3] +
              input32[inRow + 4] * c1W[kRow + 4];
          }
          const idx = outOff + y * 28 + x;
          c1Pre[idx] = sum;
          c1[idx] = isMuted ? 0 : (sum > 0 ? sum : 0);
        }
      }
    }

    // S2: MaxPool2d(2, 2) -> 6 x 14 x 14
    const s2 = new Float32Array(6 * 14 * 14);
    const s2Win = new Uint8Array(6 * 14 * 14);
    for (let c = 0; c < 6; c++) {
      const inOff = c * 784;
      const outOff = c * 196;
      for (let y = 0; y < 14; y++) {
        const iy = y * 2;
        for (let x = 0; x < 14; x++) {
          const ix = x * 2;
          const v0 = c1[inOff + iy * 28 + ix];
          const v1 = c1[inOff + iy * 28 + ix + 1];
          const v2 = c1[inOff + (iy + 1) * 28 + ix];
          const v3 = c1[inOff + (iy + 1) * 28 + ix + 1];
          let mv = v0, wi = 0;
          if (v1 > mv) { mv = v1; wi = 1; }
          if (v2 > mv) { mv = v2; wi = 2; }
          if (v3 > mv) { mv = v3; wi = 3; }
          s2[outOff + y * 14 + x] = mv;
          s2Win[outOff + y * 14 + x] = wi;
        }
      }
    }

    // C3: Conv2d(6 -> 16, k=5) -> 16 x 10 x 10
    const c3W = WEIGHTS["c3.weight"];
    const c3B = WEIGHTS["c3.bias"];
    const c3Pre = new Float32Array(16 * 10 * 10);
    const c3 = new Float32Array(16 * 10 * 10);
    for (let oc = 0; oc < 16; oc++) {
      const bias = c3B[oc];
      const outOff = oc * 100;
      const isMuted = mutedC3 && mutedC3[oc];
      for (let y = 0; y < 10; y++) {
        for (let x = 0; x < 10; x++) {
          let sum = bias;
          for (let ic = 0; ic < 6; ic++) {
            const inOff = ic * 196;
            const wOff = (oc * 6 + ic) * 25;
            for (let ky = 0; ky < 5; ky++) {
              const inRow = inOff + (y + ky) * 14 + x;
              const kRow = wOff + ky * 5;
              sum +=
                s2[inRow] * c3W[kRow] +
                s2[inRow + 1] * c3W[kRow + 1] +
                s2[inRow + 2] * c3W[kRow + 2] +
                s2[inRow + 3] * c3W[kRow + 3] +
                s2[inRow + 4] * c3W[kRow + 4];
            }
          }
          const idx = outOff + y * 10 + x;
          c3Pre[idx] = sum;
          c3[idx] = isMuted ? 0 : (sum > 0 ? sum : 0);
        }
      }
    }

    // S4: MaxPool2d(2, 2) -> 16 x 5 x 5
    const s4 = new Float32Array(16 * 5 * 5);
    const s4Win = new Uint8Array(16 * 5 * 5);
    for (let c = 0; c < 16; c++) {
      const inOff = c * 100;
      const outOff = c * 25;
      for (let y = 0; y < 5; y++) {
        const iy = y * 2;
        for (let x = 0; x < 5; x++) {
          const ix = x * 2;
          const v0 = c3[inOff + iy * 10 + ix];
          const v1 = c3[inOff + iy * 10 + ix + 1];
          const v2 = c3[inOff + (iy + 1) * 10 + ix];
          const v3 = c3[inOff + (iy + 1) * 10 + ix + 1];
          let mv = v0, wi = 0;
          if (v1 > mv) { mv = v1; wi = 1; }
          if (v2 > mv) { mv = v2; wi = 2; }
          if (v3 > mv) { mv = v3; wi = 3; }
          s4[outOff + y * 5 + x] = mv;
          s4Win[outOff + y * 5 + x] = wi;
        }
      }
    }

    // F5: Linear(400 -> 120) + ReLU
    const f5W = WEIGHTS["f5.weight"];
    const f5B = WEIGHTS["f5.bias"];
    const f5 = new Float32Array(120);
    for (let o = 0; o < 120; o++) {
      let sum = f5B[o];
      const row = o * 400;
      for (let i = 0; i < 400; i++) sum += s4[i] * f5W[row + i];
      f5[o] = sum > 0 ? sum : 0;
    }

    // F6: Linear(120 -> 84) + ReLU
    const f6W = WEIGHTS["f6.weight"];
    const f6B = WEIGHTS["f6.bias"];
    const f6 = new Float32Array(84);
    for (let o = 0; o < 84; o++) {
      let sum = f6B[o];
      const row = o * 120;
      for (let i = 0; i < 120; i++) sum += f5[i] * f6W[row + i];
      f6[o] = sum > 0 ? sum : 0;
    }

    // Out: Linear(84 -> 10) + Softmax
    const outW = WEIGHTS["out.weight"];
    const outB = WEIGHTS["out.bias"];
    const logits = new Float32Array(10);
    let maxLogit = -Infinity;
    for (let o = 0; o < 10; o++) {
      let sum = outB[o];
      const row = o * 84;
      for (let i = 0; i < 84; i++) sum += f6[i] * outW[row + i];
      logits[o] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }
    const probs = new Float32Array(10);
    let expSum = 0;
    for (let o = 0; o < 10; o++) {
      const e = Math.exp(logits[o] - maxLogit);
      probs[o] = e;
      expSum += e;
    }
    for (let o = 0; o < 10; o++) probs[o] /= expSum;

    return { c1Pre, c1, s2, s2Win, c3Pre, c3, s4, s4Win, f5, f6, logits, probs };
  }

  // =========================================================================
  // 3. Color Palettes & Canvas Utilities
  // =========================================================================
  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function fmtClean(v, digits) {
    const eps = 0.5 * Math.pow(10, -digits);
    const clean = Math.abs(v) < eps ? 0 : v;
    return clean.toFixed(digits);
  }

  function fmtSigned(v, digits) {
    const eps = 0.5 * Math.pow(10, -digits);
    const clean = Math.abs(v) < eps ? 0 : v;
    return (clean >= 0 ? "+" : "") + clean.toFixed(digits);
  }

  function findMax(arr) {
    let m = 0;
    for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    return m;
  }

  function mapActivationColor(t, palette) {
    t = Math.max(0, Math.min(1, t));
    if (palette === "gray") {
      const v = Math.round(248 - t * 228);
      return [v, v, v];
    }
    if (palette === "diverging") {
      if (t < 0.02) return [245, 247, 250];
      if (t < 0.45) {
        const u = t / 0.45;
        return [
          Math.round(lerp(232, 85, u)),
          Math.round(lerp(240, 146, u)),
          Math.round(lerp(248, 189, u)),
        ];
      }
      const u = (t - 0.45) / 0.55;
      return [
        Math.round(lerp(235, 196, u)),
        Math.round(lerp(156, 46, u)),
        Math.round(lerp(110, 32, u)),
      ];
    }
    // Warm editorial terracotta ramp
    if (t < 0.01) return [249, 246, 239];
    if (t < 0.4) {
      const u = t / 0.4;
      return [
        Math.round(lerp(249, 237, u)),
        Math.round(lerp(246, 179, u)),
        Math.round(lerp(239, 114, u)),
      ];
    }
    if (t < 0.78) {
      const u = (t - 0.4) / 0.38;
      return [
        Math.round(lerp(237, 200, u)),
        Math.round(lerp(179, 75, u)),
        Math.round(lerp(114, 49, u)),
      ];
    }
    const u = (t - 0.78) / 0.22;
    return [
      Math.round(lerp(200, 118, u)),
      Math.round(lerp(75, 22, u)),
      Math.round(lerp(49, 18, u)),
    ];
  }

  function mapBipolarColor(val, maxAbs) {
    const t = Math.max(-1, Math.min(1, maxAbs > 1e-6 ? val / maxAbs : 0));
    if (t >= 0) {
      return [
        Math.round(lerp(250, 198, t)),
        Math.round(lerp(248, 66, t)),
        Math.round(lerp(244, 46, t)),
      ];
    }
    const u = -t;
    return [
      Math.round(lerp(250, 36, u)),
      Math.round(lerp(248, 86, u)),
      Math.round(lerp(244, 132, u)),
    ];
  }

  function drawFeatureMap(canvas, data, offset, size, maxVal, palette, overlay) {
    const ctx = canvas.getContext("2d");
    const cw = canvas.width;
    const ch = canvas.height;
    const off = document.createElement("canvas");
    off.width = size;
    off.height = size;
    const octx = off.getContext("2d");
    const img = octx.createImageData(size, size);
    const scale = maxVal > 1e-5 ? maxVal : 1;

    for (let i = 0; i < size * size; i++) {
      const [r, g, b] = mapActivationColor(data[offset + i] / scale, palette);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(off, 0, 0, cw, ch);

    if (overlay) {
      const cellW = cw / size;
      const cellH = ch / size;
      if (overlay.box) {
        const [bx, by, bw, bh] = overlay.box;
        ctx.strokeStyle = overlay.boxColor || "#26547c";
        ctx.lineWidth = Math.max(2, cellW * 0.22);
        ctx.strokeRect(bx * cellW + 0.5, by * cellH + 0.5, bw * cellW - 1, bh * cellH - 1);
      }
      if (overlay.point) {
        const [px, py] = overlay.point;
        ctx.strokeStyle = "#111827";
        ctx.lineWidth = Math.max(2, cellW * 0.24);
        ctx.strokeRect(px * cellW + 0.5, py * cellH + 0.5, cellW - 1, cellH - 1);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.strokeRect(px * cellW + 2, py * cellH + 2, Math.max(1, cellW - 4), Math.max(1, cellH - 4));
      }
    }
  }

  function drawKernelMatrix(canvas, weights, offset) {
    const ctx = canvas.getContext("2d");
    let maxAbs = 0;
    for (let i = 0; i < 25; i++) {
      const a = Math.abs(weights[offset + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const off = document.createElement("canvas");
    off.width = 5;
    off.height = 5;
    const octx = off.getContext("2d");
    const img = octx.createImageData(5, 5);
    for (let i = 0; i < 25; i++) {
      const [r, g, b] = mapBipolarColor(weights[offset + i], maxAbs);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  function drawFCStrip(canvas, vec) {
    const ctx = canvas.getContext("2d");
    const n = vec.length;
    const maxV = findMax(vec) || 1;
    const w = canvas.width;
    const h = canvas.height;
    const colW = w / n;
    for (let i = 0; i < n; i++) {
      const [r, g, b] = mapActivationColor(vec[i] / maxV, state.palette);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(Math.floor(i * colW), 0, Math.ceil(colW), h);
    }
  }

  // =========================================================================
  // 4. App State
  // =========================================================================
  const state = {
    workspace: "explore", // 'explore' | 'demo'
    leftTab: "samples",   // 'samples' | 'transform'
    clickMode: "inspect", // 'inspect' | 'ablate'
    showValues: false,
    palette: "warm",
    tool: "pen",
    showGrid: false,
    hasDrawn: false,
    baseInput: new Float32Array(32 * 32),
    input: new Float32Array(32 * 32),
    transform: { dx: 0, dy: 0, rot: 0, scale: 1 },
    activeSampleId: null,
    mutedC1: new Array(6).fill(false),
    mutedC3: new Array(16).fill(false),
    selected: { layer: "c1", ch: 1, y: 12, x: 14, c3SrcCh: 0 },
    act: null,
    baseAct: null,
    demo: {
      mode: "conv", // 'conv' | 'pool'
      ch: 1,
      stepIdx: 28 * 9 + 14,
      playing: false,
      timer: null,
      speedMs: 48,
    },
  };

  function getInputReceptiveField(sel) {
    const { layer, x, y } = sel;
    if (layer === "c1") return [x, y, 5, 5];
    if (layer === "s2") return [2 * x, 2 * y, 6, 6];
    if (layer === "c3") return [2 * x, 2 * y, 14, 14];
    if (layer === "s4") return [4 * x, 4 * y, 16, 16];
    return [0, 0, 32, 32];
  }

  // =========================================================================
  // 5. Drawing Canvas & Tensor Sync
  // =========================================================================
  const drawCanvas = document.getElementById("draw-canvas");
  const drawCtx = drawCanvas.getContext("2d");
  const overlayCanvas = document.getElementById("draw-overlay");
  const overlayCtx = overlayCanvas.getContext("2d");

  function clearDrawCanvasSurface() {
    drawCtx.fillStyle = "#171a20";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  }

  function renderTensorToDrawCanvas(tensor32) {
    clearDrawCanvasSurface();
    const off = document.createElement("canvas");
    off.width = 32;
    off.height = 32;
    const octx = off.getContext("2d");
    const img = octx.createImageData(32, 32);
    for (let i = 0; i < 1024; i++) {
      const v = Math.max(0, Math.min(1, tensor32[i]));
      img.data[i * 4] = Math.round(lerp(23, 247, v));
      img.data[i * 4 + 1] = Math.round(lerp(26, 244, v));
      img.data[i * 4 + 2] = Math.round(lerp(32, 236, v));
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    drawCtx.imageSmoothingEnabled = true;
    drawCtx.imageSmoothingQuality = "high";
    drawCtx.drawImage(off, 0, 0, drawCanvas.width, drawCanvas.height);
  }

  function extractTensorFromDrawCanvas() {
    const img = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
    const out = new Float32Array(1024);
    const cell = drawCanvas.width / 32;
    for (let gy = 0; gy < 32; gy++) {
      const y0 = Math.floor(gy * cell);
      const y1 = Math.ceil((gy + 1) * cell);
      for (let gx = 0; gx < 32; gx++) {
        const x0 = Math.floor(gx * cell);
        const x1 = Math.ceil((gx + 1) * cell);
        let sum = 0, cnt = 0;
        for (let py = y0; py < y1; py++) {
          for (let px = x0; px < x1; px++) {
            const idx = (py * drawCanvas.width + px) * 4;
            const lum = (img[idx] + img[idx + 1] + img[idx + 2]) / 3;
            sum += Math.max(0, Math.min(1, (lum - 28) / 215));
            cnt++;
          }
        }
        out[gy * 32 + gx] = cnt > 0 ? sum / cnt : 0;
      }
    }
    return out;
  }

  function drawOverlayGuides() {
    const w = overlayCanvas.width;
    const h = overlayCanvas.height;
    overlayCtx.clearRect(0, 0, w, h);
    const cell = w / 32;

    if (state.showGrid) {
      overlayCtx.strokeStyle = "rgba(255, 255, 255, 0.14)";
      overlayCtx.lineWidth = 0.75;
      overlayCtx.beginPath();
      for (let i = 1; i < 32; i++) {
        overlayCtx.moveTo(i * cell, 0);
        overlayCtx.lineTo(i * cell, h);
        overlayCtx.moveTo(0, i * cell);
        overlayCtx.lineTo(w, i * cell);
      }
      overlayCtx.stroke();
    }

    // Show crisp receptive-field frame in explore mode
    if (state.workspace === "explore") {
      const [rx, ry, rw, rh] = getInputReceptiveField(state.selected);
      overlayCtx.save();
      overlayCtx.fillStyle = "rgba(200, 75, 49, 0.15)";
      overlayCtx.fillRect(rx * cell, ry * cell, rw * cell, rh * cell);
      overlayCtx.strokeStyle = "#f26b4e";
      overlayCtx.lineWidth = 2;
      overlayCtx.strokeRect(rx * cell + 1, ry * cell + 1, rw * cell - 2, rh * cell - 2);
      overlayCtx.restore();
    }
  }

  // Pointer drawing
  let isDrawing = false;
  let lastPt = null;

  function getCanvasPos(ev) {
    const rect = drawCanvas.getBoundingClientRect();
    return {
      x: ((ev.clientX - rect.left) / rect.width) * drawCanvas.width,
      y: ((ev.clientY - rect.top) / rect.height) * drawCanvas.height,
    };
  }

  function drawStrokeSegment(p0, p1) {
    drawCtx.save();
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
    if (state.tool === "pen") {
      drawCtx.strokeStyle = "#f7f4ec";
      drawCtx.lineWidth = 17;
      drawCtx.shadowColor = "rgba(247, 244, 236, 0.5)";
      drawCtx.shadowBlur = 4;
    } else {
      drawCtx.strokeStyle = "#171a20";
      drawCtx.lineWidth = 24;
      drawCtx.shadowBlur = 0;
    }
    drawCtx.beginPath();
    drawCtx.moveTo(p0.x, p0.y);
    drawCtx.lineTo(p1.x, p1.y);
    drawCtx.stroke();
    drawCtx.restore();
  }

  drawCanvas.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    drawCanvas.setPointerCapture(ev.pointerId);
    isDrawing = true;
    if (!state.hasDrawn) {
      state.hasDrawn = true;
      document.getElementById("draw-cue").classList.add("faded");
    }
    lastPt = getCanvasPos(ev);
    drawStrokeSegment(lastPt, { x: lastPt.x + 0.1, y: lastPt.y + 0.1 });
    onUserDrew();
  });

  drawCanvas.addEventListener("pointermove", (ev) => {
    if (!isDrawing) return;
    ev.preventDefault();
    const pt = getCanvasPos(ev);
    drawStrokeSegment(lastPt, pt);
    lastPt = pt;
    onUserDrew();
  });

  function stopDrawing(ev) {
    if (!isDrawing) return;
    isDrawing = false;
    lastPt = null;
    try { drawCanvas.releasePointerCapture(ev.pointerId); } catch (_) {}
  }
  drawCanvas.addEventListener("pointerup", stopDrawing);
  drawCanvas.addEventListener("pointercancel", stopDrawing);

  let rafPending = false;
  function onUserDrew() {
    state.activeSampleId = null;
    updateSampleButtonsUI();
    state.transform = { dx: 0, dy: 0, rot: 0, scale: 1 };
    updateTransformUI();
    if (!rafPending) {
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        state.input = extractTensorFromDrawCanvas();
        state.baseInput = new Float32Array(state.input);
        recomputeAndRender(false);
      });
    }
  }

  // =========================================================================
  // 6. Geometric Transforms (Shift / Rotate / Scale / Center)
  // =========================================================================
  function sampleBilinear(src, x, y) {
    if (x < 0 || x > 31 || y < 0 || y > 31) return 0;
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const x1 = Math.min(31, x0 + 1), y1 = Math.min(31, y0 + 1);
    const fx = x - x0, fy = y - y0;
    return lerp(
      lerp(src[y0 * 32 + x0], src[y0 * 32 + x1], fx),
      lerp(src[y1 * 32 + x0], src[y1 * 32 + x1], fx),
      fy
    );
  }

  function applyTransformFromBase() {
    const { dx, dy, rot, scale } = state.transform;
    const out = new Float32Array(1024);
    const cx = 15.5, cy = 15.5;
    const rad = (-rot * Math.PI) / 180;
    const cos = Math.cos(rad), sin = Math.sin(rad);
    const invS = 1 / scale;

    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const tx = x - dx - cx;
        const ty = y - dy - cy;
        const sx = (tx * cos - ty * sin) * invS + cx;
        const sy = (tx * sin + ty * cos) * invS + cy;
        if (rot === 0 && scale === 1) {
          const ix = Math.round(sx);
          const iy = Math.round(sy);
          out[y * 32 + x] = (ix >= 0 && ix < 32 && iy >= 0 && iy < 32) ? state.baseInput[iy * 32 + ix] : 0;
        } else {
          out[y * 32 + x] = sampleBilinear(state.baseInput, sx, sy);
        }
      }
    }
    state.input = out;
    renderTensorToDrawCanvas(state.input);
    updateTransformUI();
    recomputeAndRender(false);
  }

  function centerInputDigit() {
    const src = state.input;
    let sum = 0, mx = 0, my = 0;
    let minX = 32, maxX = -1, minY = 32, maxY = -1;
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const v = src[y * 32 + x];
        if (v > 0.08) {
          sum += v;
          mx += x * v;
          my += y * v;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (sum < 0.5) return;
    const cx = mx / sum, cy = my / sum;
    const sc = Math.min(1.35, Math.max(0.65, 20 / Math.max(maxX - minX + 1, maxY - minY + 1)));
    const out = new Float32Array(1024);
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        out[y * 32 + x] = sampleBilinear(src, (x - 15.5) / sc + cx, (y - 15.5) / sc + cy);
      }
    }
    state.input = out;
    state.baseInput = new Float32Array(out);
    state.transform = { dx: 0, dy: 0, rot: 0, scale: 1 };
    renderTensorToDrawCanvas(state.input);
    updateTransformUI();
    recomputeAndRender(false);
  }

  function updateTransformUI() {
    const { dx, dy, rot, scale } = state.transform;
    const parts = [`${dx >= 0 ? "+" : ""}${dx}, ${dy >= 0 ? "+" : ""}${dy}`];
    if (rot !== 0) parts.push(`${rot > 0 ? "+" : ""}${rot}°`);
    if (Math.abs(scale - 1) > 0.01) parts.push(`${Math.round(scale * 100)}%`);
    document.getElementById("shift-status").textContent = parts.join(" · ");

    const noteEl = document.getElementById("shift-note");
    if (dx === 0 && dy === 0 && rot === 0 && Math.abs(scale - 1) < 0.01) {
      noteEl.innerHTML = "连点 <strong>→</strong> 右移数字：观察 C1 边缘跟着移动，而池化后的预测仍保持稳定。";
    } else if (Math.abs(dx) <= 4 && Math.abs(dy) <= 4 && Math.abs(rot) <= 10) {
      noteEl.innerHTML = "小幅变形：C1 特征随之平移（等变性），S2/S4 最大池化吸收抖动，预测依旧稳健！";
    } else {
      noteEl.innerHTML = "大幅变形：超出池化容忍范围，全连接层空间模板开始失配，可点“复原位置”对比。";
    }
  }

  // =========================================================================
  // 7. Build Clean Visual Pipeline DOM
  // =========================================================================
  const c1Tiles = [];
  const s2Tiles = [];
  const c3Tiles = [];
  const s4Tiles = [];
  const probRows = [];

  function toggleChannelMute(layer, ch) {
    if (layer === "c1") {
      state.mutedC1[ch] = !state.mutedC1[ch];
      c1Tiles[ch].tile.classList.toggle("muted", state.mutedC1[ch]);
      s2Tiles[ch].tile.classList.toggle("muted", state.mutedC1[ch]);
    } else if (layer === "c3") {
      state.mutedC3[ch] = !state.mutedC3[ch];
      c3Tiles[ch].tile.classList.toggle("muted", state.mutedC3[ch]);
      s4Tiles[ch].tile.classList.toggle("muted", state.mutedC3[ch]);
    }
    recomputeAndRender(false);
  }

  function makeMapTile({ layer, ch, size, canvasPx, label, ablatable }) {
    const tile = document.createElement("div");
    tile.className = "fmap-tile" + (ablatable ? " ablatable" : "");

    const box = document.createElement("div");
    box.className = "fmap-box";

    const cv = document.createElement("canvas");
    cv.width = canvasPx;
    cv.height = canvasPx;
    box.appendChild(cv);
    tile.appendChild(box);

    if (label) {
      const lbl = document.createElement("span");
      lbl.className = "fmap-label";
      lbl.textContent = label;
      tile.appendChild(lbl);
    }

    box.addEventListener("click", (ev) => {
      if (state.clickMode === "ablate" && ablatable) {
        toggleChannelMute(layer, ch);
        return;
      }
      const rect = cv.getBoundingClientRect();
      const x = Math.min(size - 1, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * size)));
      const y = Math.min(size - 1, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * size)));
      selectNeuron(layer, ch, y, x);
    });

    return { tile, box, canvas: cv };
  }

  function updateTileTooltips() {
    const isAblate = state.clickMode === "ablate";
    for (let c = 0; c < 6; c++) {
      c1Tiles[c].box.title = isAblate
        ? `点击屏蔽 / 恢复 C1-${c}（${C1_SHORT_LABELS[c]}）`
        : `C1-${c} · ${C1_SHORT_LABELS[c]}（点击透视 5×5 卷积）`;
      s2Tiles[c].box.title = `S2-${c}（点击透视 2×2 最大池化）`;
    }
    for (let c = 0; c < 16; c++) {
      c3Tiles[c].box.title = isAblate
        ? `点击屏蔽 / 恢复 C3 通道 #${c}`
        : `C3 #${c}（点击透视 6 通道组合）`;
      s4Tiles[c].box.title = `S4 #${c}（点击查看 16×16 原图感受野）`;
    }
  }

  function buildPipelineDOM() {
    const c1Cont = document.getElementById("c1-container");
    const s2Cont = document.getElementById("s2-container");
    const c3Cont = document.getElementById("c3-container");
    const s4Cont = document.getElementById("s4-container");

    for (let c = 0; c < 6; c++) {
      const t1 = makeMapTile({
        layer: "c1", ch: c, size: 28, canvasPx: 84,
        label: C1_SHORT_LABELS[c], ablatable: true,
      });
      c1Tiles.push(t1);
      c1Cont.appendChild(t1.tile);

      const t2 = makeMapTile({
        layer: "s2", ch: c, size: 14, canvasPx: 56,
        label: null, ablatable: false,
      });
      s2Tiles.push(t2);
      s2Cont.appendChild(t2.tile);
    }

    for (let c = 0; c < 16; c++) {
      const t3 = makeMapTile({
        layer: "c3", ch: c, size: 10, canvasPx: 50,
        label: null, ablatable: true,
      });
      c3Tiles.push(t3);
      c3Cont.appendChild(t3.tile);

      const t4 = makeMapTile({
        layer: "s4", ch: c, size: 5, canvasPx: 40,
        label: null, ablatable: false,
      });
      s4Tiles.push(t4);
      s4Cont.appendChild(t4.tile);
    }

    // Probability bars (0..9)
    const probCont = document.getElementById("prob-list");
    for (let d = 0; d < 10; d++) {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-digit">${d}</span>
        <div class="prob-track">
          <div class="prob-ghost"></div>
          <div class="prob-fill" style="width:0%"></div>
        </div>
        <span class="prob-val">0.0%</span>
      `;
      probCont.appendChild(row);
      probRows.push({
        row,
        fill: row.querySelector(".prob-fill"),
        ghost: row.querySelector(".prob-ghost"),
        val: row.querySelector(".prob-val"),
      });
    }

    // Standard & tricky samples
    const stdCont = document.getElementById("std-samples");
    for (const s of MODEL_DATA.canonicalSamples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "digit-btn";
      btn.textContent = s.label;
      btn.dataset.sampleId = s.id;
      btn.title = s.note || `数字 ${s.label}`;
      btn.addEventListener("click", () => loadSample(s));
      stdCont.appendChild(btn);
    }

    const trickyCont = document.getElementById("tricky-samples");
    for (const s of MODEL_DATA.trickySamples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tricky-btn";
      btn.textContent = s.label;
      btn.dataset.sampleId = s.id;
      btn.title = s.note || s.label;
      btn.addEventListener("click", () => loadSample(s));
      trickyCont.appendChild(btn);
    }

    // Demo channel selector
    const demoSel = document.getElementById("demo-channel");
    for (let c = 0; c < 6; c++) {
      const opt = document.createElement("option");
      opt.value = String(c);
      opt.textContent = `C1-${c} ${C1_SHORT_LABELS[c]}`;
      if (c === state.demo.ch) opt.selected = true;
      demoSel.appendChild(opt);
    }

    // Footer accuracy label
    if (MODEL_DATA.meta && MODEL_DATA.meta.testAccuracy) {
      document.getElementById("studio-foot").textContent =
        `真实 MNIST 权重 · 测试准确率 ${MODEL_DATA.meta.testAccuracy.toFixed(2)}%`;
    }

    updateTileTooltips();
  }

  function updateSampleButtonsUI() {
    document.querySelectorAll("[data-sample-id]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sampleId === state.activeSampleId);
    });
  }

  function loadSample(sample) {
    const raw = decodeBase64Bytes(sample.data);
    const arr = new Float32Array(1024);
    for (let i = 0; i < 1024; i++) arr[i] = raw[i] / 255.0;
    state.input = arr;
    state.baseInput = new Float32Array(arr);
    state.transform = { dx: 0, dy: 0, rot: 0, scale: 1 };
    state.activeSampleId = sample.id;
    renderTensorToDrawCanvas(state.input);
    updateSampleButtonsUI();
    updateTransformUI();
    recomputeAndRender(true);
  }

  // =========================================================================
  // 8. Inference & Visual Rendering
  // =========================================================================
  function jumpToMaxInCurrentChannel() {
    const act = state.act;
    if (!act) return;
    const { layer, ch } = state.selected;
    let data, size;
    if (layer === "c1") { data = act.c1; size = 28; }
    else if (layer === "s2") { data = act.s2; size = 14; }
    else if (layer === "c3") { data = act.c3; size = 10; }
    else { data = act.s4; size = 5; }

    const off = ch * size * size;
    let bestV = -1, bestY = Math.floor(size / 2), bestX = Math.floor(size / 2);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const v = data[off + y * size + x];
        if (v > bestV) {
          bestV = v;
          bestY = y;
          bestX = x;
        }
      }
    }
    state.selected.y = bestY;
    state.selected.x = bestX;
    renderAllVisuals();
  }

  function selectNeuron(layer, ch, y, x) {
    state.selected.layer = layer;
    state.selected.ch = ch;
    state.selected.y = y;
    state.selected.x = x;
    if (layer === "c3" && state.act) {
      let bestIc = 0, bestAbs = -1;
      for (let ic = 0; ic < 6; ic++) {
        const c = Math.abs(computeC3ChannelDot(ch, ic, y, x));
        if (c > bestAbs) { bestAbs = c; bestIc = ic; }
      }
      state.selected.c3SrcCh = bestIc;
    }
    renderAllVisuals();
  }

  function recomputeAndRender(autoJumpStrongest) {
    const anyMuted = state.mutedC1.some(Boolean) || state.mutedC3.some(Boolean);
    state.act = runForward(state.input, state.mutedC1, state.mutedC3);
    state.baseAct = anyMuted ? runForward(state.input, null, null) : null;

    const mutedCount = state.mutedC1.filter(Boolean).length + state.mutedC3.filter(Boolean).length;
    const banner = document.getElementById("ablation-banner");
    banner.classList.toggle("hidden", mutedCount === 0);
    document.getElementById("ablation-count").textContent = `已关闭 ${mutedCount} 通道`;

    if (autoJumpStrongest) {
      jumpToMaxInCurrentChannel();
    } else {
      renderAllVisuals();
    }
    if (state.workspace === "demo") renderDemoStage();
  }

  function renderAllVisuals() {
    const act = state.act;
    if (!act) return;
    const sel = state.selected;

    drawOverlayGuides();

    // C1 maps
    const c1Max = findMax(act.c1) || 1;
    for (let c = 0; c < 6; c++) {
      const ov = {};
      if (sel.layer === "c1" && sel.ch === c) ov.point = [sel.x, sel.y];
      if (sel.layer === "s2" && sel.ch === c) {
        ov.box = [sel.x * 2, sel.y * 2, 2, 2];
        ov.boxColor = "#26547c";
      }
      drawFeatureMap(c1Tiles[c].canvas, act.c1, c * 784, 28, c1Max, state.palette, ov);
      const isSel = sel.layer === "c1" && sel.ch === c;
      c1Tiles[c].box.classList.toggle("selected", isSel);
      c1Tiles[c].tile.classList.toggle("is-selected", isSel);
    }

    // S2 maps
    const s2Max = findMax(act.s2) || 1;
    for (let c = 0; c < 6; c++) {
      const ov = {};
      if (sel.layer === "s2" && sel.ch === c) ov.point = [sel.x, sel.y];
      if (sel.layer === "c3" && sel.c3SrcCh === c) {
        ov.box = [sel.x, sel.y, 5, 5];
        ov.boxColor = "#c84b31";
      }
      drawFeatureMap(s2Tiles[c].canvas, act.s2, c * 196, 14, s2Max, state.palette, ov);
      s2Tiles[c].box.classList.toggle("selected", sel.layer === "s2" && sel.ch === c);
    }

    // C3 maps
    const c3Max = findMax(act.c3) || 1;
    for (let c = 0; c < 16; c++) {
      const ov = {};
      if (sel.layer === "c3" && sel.ch === c) ov.point = [sel.x, sel.y];
      if (sel.layer === "s4" && sel.ch === c) {
        ov.box = [sel.x * 2, sel.y * 2, 2, 2];
        ov.boxColor = "#26547c";
      }
      drawFeatureMap(c3Tiles[c].canvas, act.c3, c * 100, 10, c3Max, state.palette, ov);
      c3Tiles[c].box.classList.toggle("selected", sel.layer === "c3" && sel.ch === c);
    }

    // S4 maps
    const s4Max = findMax(act.s4) || 1;
    for (let c = 0; c < 16; c++) {
      const ov = {};
      if (sel.layer === "s4" && sel.ch === c) ov.point = [sel.x, sel.y];
      drawFeatureMap(s4Tiles[c].canvas, act.s4, c * 25, 5, s4Max, state.palette, ov);
      s4Tiles[c].box.classList.toggle("selected", sel.layer === "s4" && sel.ch === c);
    }

    // FC mini strips
    drawFCStrip(document.getElementById("f5-canvas"), act.f5);
    drawFCStrip(document.getElementById("f6-canvas"), act.f6);

    // Output probabilities
    const sorted = Array.from({ length: 10 }, (_, d) => ({ d, p: act.probs[d] }))
      .sort((a, b) => b.p - a.p);
    const top1 = sorted[0];
    const top2 = sorted[1];
    const inkEnergy = state.input.reduce((a, v) => a + v, 0);

    if (inkEnergy < 1.5) {
      document.getElementById("pred-digit").textContent = "—";
      document.getElementById("pred-conf").textContent = "请书写";
      document.getElementById("pred-runner").textContent = "空白画板";
    } else {
      document.getElementById("pred-digit").textContent = String(top1.d);
      document.getElementById("pred-conf").textContent = `${(top1.p * 100).toFixed(1)}%`;
      document.getElementById("pred-runner").textContent = `次选 ${top2.d} · ${(top2.p * 100).toFixed(1)}%`;
    }

    for (let d = 0; d < 10; d++) {
      const p = act.probs[d];
      const item = probRows[d];
      item.row.classList.toggle("top1", inkEnergy >= 1.5 && d === top1.d);
      item.row.classList.toggle("top2", inkEnergy >= 1.5 && d === top2.d && top2.p > 0.04);
      item.fill.style.width = `${Math.max(0.5, p * 100)}%`;
      item.val.textContent = `${(p * 100).toFixed(1)}%`;

      if (state.baseAct) {
        const bp = state.baseAct.probs[d];
        if (bp > 0.005) {
          item.ghost.classList.add("visible");
          item.ghost.style.width = `${bp * 100}%`;
        } else {
          item.ghost.classList.remove("visible");
        }
        item.row.title = `原始概率：${(bp * 100).toFixed(1)}%`;
      } else {
        item.ghost.classList.remove("visible");
        item.row.title = "";
      }
    }

    renderMicroscope();
  }

  // =========================================================================
  // 9. Visual-First Microscope
  // =========================================================================
  function computeC3ChannelDot(oc, ic, y, x) {
    const s2 = state.act.s2;
    const c3W = WEIGHTS["c3.weight"];
    const inOff = ic * 196;
    const wOff = (oc * 6 + ic) * 25;
    let sum = 0;
    for (let ky = 0; ky < 5; ky++) {
      for (let kx = 0; kx < 5; kx++) {
        sum += s2[inOff + (y + ky) * 14 + (x + kx)] * c3W[wOff + ky * 5 + kx];
      }
    }
    return sum;
  }

  function makeVisualMatrix(title, size, values, mode, maxScale, winnerIdx = -1) {
    const wrap = document.createElement("div");
    wrap.className = "eq-block";
    wrap.innerHTML = `<div class="eq-title">${title}</div>`;

    const grid = document.createElement("div");
    grid.className = `matrix-grid size-${size}`;

    for (let i = 0; i < size * size; i++) {
      const v = values[i];
      const cell = document.createElement("div");
      cell.className = "matrix-cell" + (i === winnerIdx ? " winner" : "");
      let rgb;
      if (mode === "bipolar") {
        rgb = mapBipolarColor(v, maxScale);
      } else if (mode === "input") {
        const g = Math.round(lerp(248, 28, Math.max(0, Math.min(1, v))));
        rgb = [g, g, g];
      } else {
        rgb = mapActivationColor(v / (maxScale || 1), state.palette);
      }
      const lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
      cell.style.background = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      cell.style.color = lum < 135 ? "#ffffff" : "#1e242d";
      cell.textContent = size === 2 ? fmtClean(v, 2) : fmtClean(v, 1);
      cell.title = fmtClean(v, 3);
      grid.appendChild(cell);
    }

    wrap.appendChild(grid);
    return wrap;
  }

  function renderMicroscope() {
    const act = state.act;
    if (!act) return;
    const { layer, ch, y, x, c3SrcCh } = state.selected;
    const [, , rfW, rfH] = getInputReceptiveField(state.selected);

    const badgeText =
      layer === "c1" ? `C1-${ch} · ${C1_SHORT_LABELS[ch]}` :
      layer === "s2" ? `S2-${ch} · 最大池化` :
      layer === "c3" ? `C3 #${ch} · 6通道组合` :
      `S4 #${ch} · 高层池化`;

    document.getElementById("micro-layer-badge").textContent = badgeText;
    document.getElementById("micro-rf-badge").textContent = `原图感受野 ${rfW}×${rfH}`;
    document.getElementById("micro-coord-badge").textContent = `(${y}, ${x})`;

    const c3Wrap = document.getElementById("c3-contrib-wrap");
    const stage = document.getElementById("micro-math-stage");
    const resBox = document.getElementById("micro-result-box");
    const explainEl = document.getElementById("micro-explain");
    stage.innerHTML = "";

    if (layer === "c1") {
      c3Wrap.classList.add("hidden");
      const patch = [];
      const kernel = [];
      const wOff = ch * 25;
      let dot = 0, kMaxAbs = 0;
      for (let ky = 0; ky < 5; ky++) {
        for (let kx = 0; kx < 5; kx++) {
          const pv = state.input[(y + ky) * 32 + (x + kx)];
          const wv = WEIGHTS["c1.weight"][wOff + ky * 5 + kx];
          patch.push(pv);
          kernel.push(wv);
          dot += pv * wv;
          if (Math.abs(wv) > kMaxAbs) kMaxAbs = Math.abs(wv);
        }
      }
      const bias = WEIGHTS["c1.bias"][ch];
      const z = dot + bias;
      const out = state.mutedC1[ch] ? 0 : Math.max(0, z);

      stage.appendChild(makeVisualMatrix("5×5 原图局部", 5, patch, "input", 1));
      stage.insertAdjacentHTML("beforeend", `<span class="eq-op">×</span>`);
      stage.appendChild(makeVisualMatrix("5×5 卷积核（红正蓝负）", 5, kernel, "bipolar", kMaxAbs));
      stage.insertAdjacentHTML("beforeend", `<span class="eq-op">→</span>`);

      resBox.innerHTML = `
        <span class="insight-out"><small>ReLU 输出</small>${fmtClean(out, 2)}</span>
        <span class="insight-formula">点积 ${fmtSigned(dot, 2)} ${fmtSigned(bias, 2)} = ${fmtClean(z, 2)}</span>
      `;

      if (state.mutedC1[ch]) {
        explainEl.innerHTML = `当前通道已被<strong>消融关闭</strong>，强制输出 0（原激活值 ${Math.max(0, z).toFixed(2)}）。`;
      } else if (z > 0.35) {
        explainEl.innerHTML = `笔画恰好对准红块（正权重）、避开蓝块（负权重），<strong>强烈点亮</strong>「${C1_SHORT_LABELS[ch]}」特征。`;
      } else if (z <= 0) {
        explainEl.innerHTML = `模板与该处笔画不匹配（线性值 ${z.toFixed(2)} ≤ 0），经 ReLU 截断归零，保持特征图干净稀疏。`;
      } else {
        explainEl.innerHTML = `处于笔画边缘的弱响应区，点右上角箭头微调 1 格即可看到激活强度快速变化。`;
      }
    } else if (layer === "s2" || layer === "s4") {
      c3Wrap.classList.add("hidden");
      const isS2 = layer === "s2";
      const srcArr = isS2 ? act.c1 : act.c3;
      const srcSize = isS2 ? 28 : 10;
      const dstSize = isS2 ? 14 : 5;
      const inOff = ch * srcSize * srcSize;
      const iy = y * 2, ix = x * 2;
      const vals = [
        srcArr[inOff + iy * srcSize + ix],
        srcArr[inOff + iy * srcSize + ix + 1],
        srcArr[inOff + (iy + 1) * srcSize + ix],
        srcArr[inOff + (iy + 1) * srcSize + ix + 1],
      ];
      const win = (isS2 ? act.s2Win : act.s4Win)[ch * dstSize * dstSize + y * dstSize + x];
      const out = (isS2 ? act.s2 : act.s4)[ch * dstSize * dstSize + y * dstSize + x];
      const maxS = findMax(srcArr) || 1;
      const posNames = ["左上", "右上", "左下", "右下"];

      stage.appendChild(makeVisualMatrix(`${isS2 ? "C1" : "C3"} 2×2 区域`, 2, vals, "act", maxS, win));
      stage.insertAdjacentHTML("beforeend", `<span class="eq-op">→</span>`);

      resBox.innerHTML = `
        <span class="insight-out"><small>MaxPool 输出</small>${out.toFixed(2)}</span>
        <span class="insight-formula">${posNames[win]}格胜出 · 视野 ${rfW}×${rfH}</span>
      `;
      explainEl.innerHTML = isS2
        ? `4 格中只保留最强的<strong>${posNames[win]}格</strong>，因此笔画抖动 1 像素也不会改变池化输出。`
        : `看左侧大红框：这里 1 个小格已覆盖原图 <strong>16×16（整图 1/4）</strong>，用来捕捉高层空间部件。`;
    } else if (layer === "c3") {
      c3Wrap.classList.remove("hidden");
      const pillsEl = document.getElementById("c3-contrib-pills");
      pillsEl.innerHTML = "";
      let totalDot = 0;
      const contribs = [];
      for (let ic = 0; ic < 6; ic++) {
        const d = computeC3ChannelDot(ch, ic, y, x);
        contribs.push(d);
        totalDot += d;
      }

      for (let ic = 0; ic < 6; ic++) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "contrib-pill" + (ic === c3SrcCh ? " active" : "");
        const d = contribs[ic];
        const cls = d >= 0 ? "contrib-pos" : "contrib-neg";
        btn.innerHTML = `<span>S2-${ic}</span><span class="${cls}">${fmtSigned(d, 1)}</span>`;
        btn.addEventListener("click", () => {
          state.selected.c3SrcCh = ic;
          renderAllVisuals();
        });
        pillsEl.appendChild(btn);
      }

      const ic = c3SrcCh;
      const patch = [];
      const kernel = [];
      const inOff = ic * 196;
      const wOff = (ch * 6 + ic) * 25;
      let kMaxAbs = 0;
      for (let ky = 0; ky < 5; ky++) {
        for (let kx = 0; kx < 5; kx++) {
          const pv = act.s2[inOff + (y + ky) * 14 + (x + kx)];
          const wv = WEIGHTS["c3.weight"][wOff + ky * 5 + kx];
          patch.push(pv);
          kernel.push(wv);
          if (Math.abs(wv) > kMaxAbs) kMaxAbs = Math.abs(wv);
        }
      }
      const s2Max = findMax(act.s2) || 1;
      const bias = WEIGHTS["c3.bias"][ch];
      const z = totalDot + bias;
      const out = state.mutedC3[ch] ? 0 : Math.max(0, z);

      stage.appendChild(makeVisualMatrix(`S2-${ic} 5×5 特征`, 5, patch, "act", s2Max));
      stage.insertAdjacentHTML("beforeend", `<span class="eq-op">×</span>`);
      stage.appendChild(makeVisualMatrix(`C3 #${ch} 对应核`, 5, kernel, "bipolar", kMaxAbs));
      stage.insertAdjacentHTML("beforeend", `<span class="eq-op">→</span>`);

      resBox.innerHTML = `
        <span class="insight-out"><small>ReLU 输出</small>${fmtClean(out, 2)}</span>
        <span class="insight-formula">6 通道合计 ${fmtSigned(totalDot, 2)} ${fmtSigned(bias, 2)}</span>
      `;
      explainEl.innerHTML = state.mutedC3[ch]
        ? `C3 #${ch} 已被<strong>消融关闭</strong>（原输出 ${Math.max(0, z).toFixed(2)}）。`
        : `C3 不再看像素，而是融合 S2 的全部 6 张边缘图拼出圆弧或拐角，感受野已扩大到 <strong>14×14</strong>。`;
    }
  }

  // =========================================================================
  // 10. Sliding-Window Demo Studio (Interactive Scrub + Play)
  // =========================================================================
  const demoSrcCanvas = document.getElementById("demo-src-canvas");
  const demoKernelCanvas = document.getElementById("demo-kernel-canvas");
  const demoDstCanvas = document.getElementById("demo-dst-canvas");

  function stopDemoPlayback() {
    state.demo.playing = false;
    if (state.demo.timer) {
      clearInterval(state.demo.timer);
      state.demo.timer = null;
    }
    document.getElementById("demo-play").textContent = "▶ 开始扫描";
  }

  function startDemoPlayback() {
    const total = state.demo.mode === "conv" ? 784 : 196;
    if (state.demo.stepIdx >= total - 1) state.demo.stepIdx = 0;
    state.demo.playing = true;
    document.getElementById("demo-play").textContent = "❚❚ 暂停";
    if (state.demo.timer) clearInterval(state.demo.timer);
    state.demo.timer = setInterval(() => {
      const adv = state.demo.speedMs <= 16 ? 4 : 1;
      stepDemo(adv);
    }, state.demo.speedMs);
  }

  function stepDemo(advance = 1) {
    const total = state.demo.mode === "conv" ? 784 : 196;
    state.demo.stepIdx += advance;
    if (state.demo.stepIdx >= total) {
      state.demo.stepIdx = total - 1;
      stopDemoPlayback();
    }
    renderDemoStage();
  }

  function renderDemoStage() {
    const act = state.act;
    if (!act) return;
    const { mode, ch, stepIdx } = state.demo;

    if (mode === "conv") {
      const total = 784;
      const idx = Math.max(0, Math.min(stepIdx, total - 1));
      const y = Math.floor(idx / 28);
      const x = idx % 28;

      document.getElementById("demo-left-title").textContent = "输入图像 (32×32)";
      document.getElementById("demo-left-sub").textContent = `5×5 滑窗 [${y}:${y + 4}, ${x}:${x + 4}]`;
      document.getElementById("demo-op-1").textContent = "×";
      document.getElementById("demo-mid-title").textContent = `C1-${ch} · ${C1_SHORT_LABELS[ch]}`;
      document.getElementById("demo-mid-sub").textContent = "5×5 卷积核（红正蓝负）";
      document.getElementById("demo-right-title").textContent = `生成 C1-${ch} (28×28)`;
      document.getElementById("demo-right-sub").textContent = `进度 ${idx + 1} / ${total}`;
      document.getElementById("demo-explain-text").innerHTML =
        "5×5 卷积核不能越界，每行每列各停靠 <strong>32 − 5 + 1 = 28</strong> 次；你可以直接点击或拖动左右画布任意位置！";

      drawFeatureMap(demoSrcCanvas, state.input, 0, 32, 1.0, "gray", {
        box: [x, y, 5, 5],
        boxColor: "#c84b31",
      });
      drawKernelMatrix(demoKernelCanvas, WEIGHTS["c1.weight"], ch * 25);

      const partial = new Float32Array(784);
      const off = ch * 784;
      const c1Max = findMax(act.c1) || 1;
      for (let i = 0; i <= idx; i++) partial[i] = act.c1[off + i];
      drawFeatureMap(demoDstCanvas, partial, 0, 28, c1Max, state.palette, { point: [x, y] });

      const dctx = demoDstCanvas.getContext("2d");
      const cell = demoDstCanvas.width / 28;
      dctx.fillStyle = "rgba(236, 229, 216, 0.72)";
      if (x < 27) dctx.fillRect((x + 1) * cell, y * cell, (27 - x) * cell, cell);
      if (y < 27) dctx.fillRect(0, (y + 1) * cell, demoDstCanvas.width, (27 - y) * cell);

      const z = act.c1Pre[off + idx];
      const out = act.c1[off + idx];
      document.getElementById("demo-formula").textContent =
        `位置 (${y}, ${x}) · Σ(输入 × 核) + 偏置 = ${z.toFixed(2)}  →  ReLU = ${out.toFixed(2)}`;
    } else {
      const total = 196;
      const idx = Math.max(0, Math.min(stepIdx, total - 1));
      const y = Math.floor(idx / 14);
      const x = idx % 14;
      const c1Max = findMax(act.c1) || 1;
      const s2Max = findMax(act.s2) || 1;

      document.getElementById("demo-left-title").textContent = `C1-${ch} 特征图 (28×28)`;
      document.getElementById("demo-left-sub").textContent = `2×2 步长 2 窗口 [${y * 2}:${y * 2 + 1}, ${x * 2}:${x * 2 + 1}]`;
      document.getElementById("demo-op-1").textContent = "→";
      document.getElementById("demo-mid-title").textContent = "2×2 取最大值";
      document.getElementById("demo-mid-sub").textContent = "白框 = 胜出格";
      document.getElementById("demo-right-title").textContent = `生成 S2-${ch} (14×14)`;
      document.getElementById("demo-right-sub").textContent = `进度 ${idx + 1} / ${total}`;
      document.getElementById("demo-explain-text").innerHTML =
        "2×2 最大池化以<strong>步长 2</strong> 不重叠扫过特征图，尺寸减半、数据量减少 75%，同时吸收 1 像素级手写偏移。";

      drawFeatureMap(demoSrcCanvas, act.c1, ch * 784, 28, c1Max, state.palette, {
        box: [x * 2, y * 2, 2, 2],
        boxColor: "#26547c",
      });

      const c1Off = ch * 784;
      const blk = new Float32Array([
        act.c1[c1Off + (y * 2) * 28 + x * 2],
        act.c1[c1Off + (y * 2) * 28 + x * 2 + 1],
        act.c1[c1Off + (y * 2 + 1) * 28 + x * 2],
        act.c1[c1Off + (y * 2 + 1) * 28 + x * 2 + 1],
      ]);
      const win = act.s2Win[ch * 196 + idx];
      drawFeatureMap(demoKernelCanvas, blk, 0, 2, c1Max, state.palette, {
        point: [win % 2, Math.floor(win / 2)],
      });

      const partial = new Float32Array(196);
      const s2Off = ch * 196;
      for (let i = 0; i <= idx; i++) partial[i] = act.s2[s2Off + i];
      drawFeatureMap(demoDstCanvas, partial, 0, 14, s2Max, state.palette, { point: [x, y] });

      const dctx = demoDstCanvas.getContext("2d");
      const cell = demoDstCanvas.width / 14;
      dctx.fillStyle = "rgba(236, 229, 216, 0.72)";
      if (x < 13) dctx.fillRect((x + 1) * cell, y * cell, (13 - x) * cell, cell);
      if (y < 13) dctx.fillRect(0, (y + 1) * cell, demoDstCanvas.width, (13 - y) * cell);

      const out = act.s2[s2Off + idx];
      document.getElementById("demo-formula").textContent =
        `位置 (${y}, ${x}) · max(${blk[0].toFixed(2)}, ${blk[1].toFixed(2)}, ${blk[2].toFixed(2)}, ${blk[3].toFixed(2)}) = ${out.toFixed(2)}`;
    }
  }

  function scrubDemoFromPointer(canvas, isSource, ev) {
    stopDemoPlayback();
    const rect = canvas.getBoundingClientRect();
    const rx = Math.max(0, Math.min(0.999, (ev.clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(0.999, (ev.clientY - rect.top) / rect.height));
    if (state.demo.mode === "conv") {
      const gx = isSource ? Math.max(0, Math.min(27, Math.floor(rx * 32) - 2)) : Math.floor(rx * 28);
      const gy = isSource ? Math.max(0, Math.min(27, Math.floor(ry * 32) - 2)) : Math.floor(ry * 28);
      state.demo.stepIdx = gy * 28 + gx;
    } else {
      const gx = Math.floor(rx * 14);
      const gy = Math.floor(ry * 14);
      state.demo.stepIdx = gy * 14 + gx;
    }
    renderDemoStage();
  }

  // =========================================================================
  // 11. Wire Up All Controls
  // =========================================================================
  function switchWorkspace(ws) {
    state.workspace = ws;
    const isExplore = ws === "explore";
    document.getElementById("nav-explore").classList.toggle("active", isExplore);
    document.getElementById("nav-explore").setAttribute("aria-selected", String(isExplore));
    document.getElementById("nav-demo").classList.toggle("active", !isExplore);
    document.getElementById("nav-demo").setAttribute("aria-selected", String(!isExplore));
    document.getElementById("workspace-explore").classList.toggle("hidden", !isExplore);
    document.getElementById("workspace-demo").classList.toggle("hidden", isExplore);

    drawOverlayGuides();
    if (isExplore) {
      stopDemoPlayback();
    } else {
      renderDemoStage();
    }
  }

  function switchLeftTab(tab) {
    state.leftTab = tab;
    const isSamples = tab === "samples";
    document.getElementById("left-tab-samples").classList.toggle("active", isSamples);
    document.getElementById("left-tab-transform").classList.toggle("active", !isSamples);
    document.getElementById("left-pane-samples").classList.toggle("hidden", !isSamples);
    document.getElementById("left-pane-transform").classList.toggle("hidden", isSamples);
  }

  function switchClickMode(mode) {
    state.clickMode = mode;
    const isAblate = mode === "ablate";
    document.getElementById("mode-inspect").classList.toggle("active", !isAblate);
    document.getElementById("mode-ablate").classList.toggle("active", isAblate);
    document.getElementById("pipeline-flow").classList.toggle("ablate-mode", isAblate);
    document.getElementById("pipeline-hint").textContent = isAblate
      ? "点击任意 C1 或 C3 通道即可屏蔽 / 恢复（蓝虚线 = 原始概率）"
      : "点击任意特征图，下方透视它的计算过程";
    updateTileTooltips();
  }

  function wireControls() {
    // Top workspace tabs
    document.getElementById("nav-explore").addEventListener("click", () => switchWorkspace("explore"));
    document.getElementById("nav-demo").addEventListener("click", () => switchWorkspace("demo"));

    // Palette swatches
    document.querySelectorAll("[data-palette]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.palette = btn.dataset.palette;
        document.querySelectorAll("[data-palette]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderAllVisuals();
        if (state.workspace === "demo") renderDemoStage();
      });
    });

    // Guide modal
    const modal = document.getElementById("guide-modal");
    document.getElementById("btn-open-guide").addEventListener("click", () => modal.classList.remove("hidden"));
    document.getElementById("btn-close-guide").addEventListener("click", () => modal.classList.add("hidden"));
    modal.addEventListener("click", (ev) => {
      if (ev.target === modal) modal.classList.add("hidden");
    });

    // Left sub-tabs
    document.getElementById("left-tab-samples").addEventListener("click", () => switchLeftTab("samples"));
    document.getElementById("left-tab-transform").addEventListener("click", () => switchLeftTab("transform"));

    // Pipeline click mode
    document.getElementById("mode-inspect").addEventListener("click", () => switchClickMode("inspect"));
    document.getElementById("mode-ablate").addEventListener("click", () => switchClickMode("ablate"));

    // Restore channels
    document.getElementById("btn-restore-channels").addEventListener("click", () => {
      state.mutedC1.fill(false);
      state.mutedC3.fill(false);
      document.querySelectorAll(".fmap-tile.muted").forEach((el) => el.classList.remove("muted"));
      recomputeAndRender(false);
    });

    // Draw tools
    const penBtn = document.getElementById("tool-pen");
    const eraserBtn = document.getElementById("tool-eraser");
    penBtn.addEventListener("click", () => {
      state.tool = "pen";
      penBtn.classList.add("is-active");
      eraserBtn.classList.remove("is-active");
    });
    eraserBtn.addEventListener("click", () => {
      state.tool = "eraser";
      eraserBtn.classList.add("is-active");
      penBtn.classList.remove("is-active");
    });
    document.getElementById("tool-clear").addEventListener("click", () => {
      state.input = new Float32Array(1024);
      state.baseInput = new Float32Array(1024);
      state.transform = { dx: 0, dy: 0, rot: 0, scale: 1 };
      state.activeSampleId = null;
      clearDrawCanvasSurface();
      updateSampleButtonsUI();
      updateTransformUI();
      recomputeAndRender(false);
    });
    document.getElementById("tool-center").addEventListener("click", centerInputDigit);

    const gridBtn = document.getElementById("tool-grid");
    gridBtn.addEventListener("click", () => {
      state.showGrid = !state.showGrid;
      gridBtn.classList.toggle("is-active", state.showGrid);
      drawOverlayGuides();
    });

    // Transforms
    document.querySelectorAll("[data-shift]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [sx, sy] = btn.dataset.shift.split(",").map(Number);
        state.transform.dx = Math.max(-10, Math.min(10, state.transform.dx + sx));
        state.transform.dy = Math.max(-10, Math.min(10, state.transform.dy + sy));
        applyTransformFromBase();
      });
    });
    document.querySelectorAll("[data-rot]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.transform.rot = Math.max(-40, Math.min(40, state.transform.rot + Number(btn.dataset.rot)));
        applyTransformFromBase();
      });
    });
    document.querySelectorAll("[data-scale]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.transform.scale = Math.max(0.6, Math.min(1.5, +(state.transform.scale * Number(btn.dataset.scale)).toFixed(2)));
        applyTransformFromBase();
      });
    });
    document.getElementById("btn-reset-transform").addEventListener("click", () => {
      state.transform = { dx: 0, dy: 0, rot: 0, scale: 1 };
      applyTransformFromBase();
    });

    // Microscope controls
    document.querySelectorAll("[data-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [dy, dx] = btn.dataset.step.split(",").map(Number);
        const lim = { c1: 27, s2: 13, c3: 9, s4: 4 }[state.selected.layer];
        selectNeuron(
          state.selected.layer,
          state.selected.ch,
          Math.max(0, Math.min(lim, state.selected.y + dy)),
          Math.max(0, Math.min(lim, state.selected.x + dx))
        );
      });
    });
    document.getElementById("btn-jump-max").addEventListener("click", jumpToMaxInCurrentChannel);

    document.getElementById("toggle-values").addEventListener("change", (ev) => {
      state.showValues = ev.target.checked;
      document.querySelector(".micro-body").classList.toggle("show-values", state.showValues);
    });

    // Demo controls
    document.getElementById("demo-play").addEventListener("click", () => {
      if (state.demo.playing) stopDemoPlayback();
      else startDemoPlayback();
    });
    document.getElementById("demo-step").addEventListener("click", () => {
      stopDemoPlayback();
      stepDemo(1);
    });
    document.getElementById("demo-reset").addEventListener("click", () => {
      stopDemoPlayback();
      state.demo.stepIdx = 0;
      renderDemoStage();
    });
    document.getElementById("demo-mode").addEventListener("change", (ev) => {
      stopDemoPlayback();
      state.demo.mode = ev.target.value;
      state.demo.stepIdx = state.demo.mode === "conv" ? 28 * 9 + 14 : 14 * 4 + 7;
      renderDemoStage();
    });
    document.getElementById("demo-channel").addEventListener("change", (ev) => {
      state.demo.ch = Number(ev.target.value);
      renderDemoStage();
    });
    document.getElementById("demo-speed").addEventListener("change", (ev) => {
      state.demo.speedMs = Number(ev.target.value);
      if (state.demo.playing) startDemoPlayback();
    });

    // Interactive pointer scrub on demo canvases
    for (const [cv, isSrc] of [[demoSrcCanvas, true], [demoDstCanvas, false]]) {
      let scrubbing = false;
      cv.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        scrubbing = true;
        cv.setPointerCapture(ev.pointerId);
        scrubDemoFromPointer(cv, isSrc, ev);
      });
      cv.addEventListener("pointermove", (ev) => {
        if (!scrubbing) return;
        scrubDemoFromPointer(cv, isSrc, ev);
      });
      const stopScrub = () => { scrubbing = false; };
      cv.addEventListener("pointerup", stopScrub);
      cv.addEventListener("pointercancel", stopScrub);
    }
  }

  // =========================================================================
  // 12. Boot
  // =========================================================================
  buildPipelineDOM();
  wireControls();
  runForward(new Float32Array(1024), null, null);
  const defaultSample = MODEL_DATA.canonicalSamples[8] || MODEL_DATA.canonicalSamples[0];
  loadSample(defaultSample);
})();
