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
    if (e === 0) {
      return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    }
    if (e === 31) {
      return f ? NaN : (s ? -Infinity : Infinity);
    }
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function decodeBase64Bytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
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
  const C1_LABELS = MODEL_DATA.meta.c1Labels || ["通道 0", "通道 1", "通道 2", "通道 3", "通道 4", "通道 5"];

  // =========================================================================
  // 2. Pure-JS LeNet-5 Forward Inference Engine
  // =========================================================================
  function runForward(input32, mutedC1, mutedC3) {
    const t0 = performance.now();

    // --- C1: Conv2d(1 -> 6, k=5, s=1, p=0) -> 6 x 28 x 28 ---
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

    // --- S2: MaxPool2d(2, 2) -> 6 x 14 x 14 ---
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

    // --- C3: Conv2d(6 -> 16, k=5, s=1, p=0) -> 16 x 10 x 10 ---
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

    // --- S4: MaxPool2d(2, 2) -> 16 x 5 x 5 ---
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

    // --- F5: Linear(400 -> 120) + ReLU ---
    const f5W = WEIGHTS["f5.weight"];
    const f5B = WEIGHTS["f5.bias"];
    const f5 = new Float32Array(120);
    for (let o = 0; o < 120; o++) {
      let sum = f5B[o];
      const row = o * 400;
      for (let i = 0; i < 400; i++) {
        sum += s4[i] * f5W[row + i];
      }
      f5[o] = sum > 0 ? sum : 0;
    }

    // --- F6: Linear(120 -> 84) + ReLU ---
    const f6W = WEIGHTS["f6.weight"];
    const f6B = WEIGHTS["f6.bias"];
    const f6 = new Float32Array(84);
    for (let o = 0; o < 84; o++) {
      let sum = f6B[o];
      const row = o * 120;
      for (let i = 0; i < 120; i++) {
        sum += f5[i] * f6W[row + i];
      }
      f6[o] = sum > 0 ? sum : 0;
    }

    // --- Out: Linear(84 -> 10) + Softmax ---
    const outW = WEIGHTS["out.weight"];
    const outB = WEIGHTS["out.bias"];
    const logits = new Float32Array(10);
    let maxLogit = -Infinity;
    for (let o = 0; o < 10; o++) {
      let sum = outB[o];
      const row = o * 84;
      for (let i = 0; i < 84; i++) {
        sum += f6[i] * outW[row + i];
      }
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
    for (let o = 0; o < 10; o++) {
      probs[o] /= expSum;
    }

    const elapsedMs = performance.now() - t0;
    return { c1Pre, c1, s2, s2Win, c3Pre, c3, s4, s4Win, f5, f6, logits, probs, elapsedMs };
  }

  // =========================================================================
  // 3. Color Palettes & Canvas Rendering Utilities
  // =========================================================================
  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function mapActivationColor(t, palette) {
    // t in [0, 1]
    t = Math.max(0, Math.min(1, t));
    if (palette === "gray") {
      const v = Math.round(248 - t * 228);
      return [v, v, v];
    }
    if (palette === "diverging") {
      // Cool light blue-gray -> vibrant coral/red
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
    // Default "warm": Editorial warm archival ivory -> ochre -> terracotta -> deep crimson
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
    } else {
      const u = -t;
      return [
        Math.round(lerp(250, 36, u)),
        Math.round(lerp(248, 86, u)),
        Math.round(lerp(244, 132, u)),
      ];
    }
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
        ctx.lineWidth = Math.max(1.5, cellW * 0.22);
        ctx.strokeRect(bx * cellW + 0.5, by * cellH + 0.5, bw * cellW - 1, bh * cellH - 1);
      }
      if (overlay.point) {
        const [px, py] = overlay.point;
        ctx.strokeStyle = "#111827";
        ctx.lineWidth = Math.max(1.5, cellW * 0.22);
        ctx.strokeRect(px * cellW + 0.5, py * cellH + 0.5, cellW - 1, cellH - 1);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.strokeRect(px * cellW + 2, py * cellH + 2, Math.max(1, cellW - 4), Math.max(1, cellH - 4));
      }
    }
  }

  function drawKernelMini(canvas, weights, offset) {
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
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  // =========================================================================
  // 4. App State
  // =========================================================================
  const state = {
    palette: "warm",
    tool: "pen", // 'pen' | 'eraser'
    showGrid: false,
    // Exact 32x32 model input and untouched base copy for clean transforms
    baseInput: new Float32Array(32 * 32),
    input: new Float32Array(32 * 32),
    transform: { dx: 0, dy: 0, rot: 0, scale: 1 },
    activeSampleId: null,
    activeSampleNote: "",
    mutedC1: new Array(6).fill(false),
    mutedC3: new Array(16).fill(false),
    // Selected neuron for microscope
    selected: { layer: "c1", ch: 0, y: 12, x: 14, c3SrcCh: 0 },
    // Latest inference outputs
    act: null,
    baseAct: null,
    // Sliding window demo state
    demo: {
      activeTab: "microscope", // 'microscope' | 'demo'
      mode: "conv",            // 'conv' | 'pool'
      ch: 0,
      stepIdx: 0,
      playing: false,
      timer: null,
      speedMs: 55,
    },
  };

  // =========================================================================
  // 5. Receptive Field Mapping
  // =========================================================================
  function getInputReceptiveField(sel) {
    // Returns [x, y, w, h] on the 32x32 input grid
    const { layer, x, y } = sel;
    if (layer === "c1") return [x, y, 5, 5];
    if (layer === "s2") return [2 * x, 2 * y, 6, 6];
    if (layer === "c3") return [2 * x, 2 * y, 14, 14];
    if (layer === "s4") return [4 * x, 4 * y, 16, 16];
    return [0, 0, 32, 32];
  }

  // =========================================================================
  // 6. Drawing Canvas & Tensor Synchronization
  // =========================================================================
  const drawCanvas = document.getElementById("draw-canvas");
  const drawCtx = drawCanvas.getContext("2d");
  const overlayCanvas = document.getElementById("draw-overlay");
  const overlayCtx = overlayCanvas.getContext("2d");
  const inputMiniCanvas = document.getElementById("input-mini");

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
      // Dark slate charcoal bg (#171a20) to crisp warm chalk white (#f7f4ec)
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
    // Box-average 240x240 -> 32x32 so thin strokes don't alias
    const img = drawCtx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
    const out = new Float32Array(1024);
    const cell = drawCanvas.width / 32; // 7.5
    for (let gy = 0; gy < 32; gy++) {
      const y0 = Math.floor(gy * cell);
      const y1 = Math.ceil((gy + 1) * cell);
      for (let gx = 0; gx < 32; gx++) {
        const x0 = Math.floor(gx * cell);
        const x1 = Math.ceil((gx + 1) * cell);
        let sum = 0;
        let cnt = 0;
        for (let py = y0; py < y1; py++) {
          for (let px = x0; px < x1; px++) {
            const idx = (py * drawCanvas.width + px) * 4;
            // Background luminance is ~26, chalk is ~245
            const lum = (img[idx] + img[idx + 1] + img[idx + 2]) / 3;
            const norm = Math.max(0, Math.min(1, (lum - 28) / 215));
            sum += norm;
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

    // Receptive field highlight on draw canvas
    const [rx, ry, rw, rh] = getInputReceptiveField(state.selected);
    overlayCtx.save();
    overlayCtx.fillStyle = "rgba(200, 75, 49, 0.16)";
    overlayCtx.fillRect(rx * cell, ry * cell, rw * cell, rh * cell);
    overlayCtx.strokeStyle = "#f26b4e";
    overlayCtx.lineWidth = 2;
    overlayCtx.strokeRect(rx * cell + 1, ry * cell + 1, rw * cell - 2, rh * cell - 2);
    overlayCtx.restore();
  }

  // Pointer drawing handlers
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
      drawCtx.shadowColor = "rgba(247, 244, 236, 0.55)";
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
    document.getElementById("sample-caption").textContent = "自由手写输入：画完后可点击“居中”或尝试平移/旋转，实时观察特征图变化。";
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
  // 7. Geometric Transforms (Shift / Rotate / Scale / Center)
  // =========================================================================
  function sampleBilinear(src, x, y) {
    if (x < 0 || x > 31 || y < 0 || y > 31) return 0;
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const x1 = Math.min(31, x0 + 1), y1 = Math.min(31, y0 + 1);
    const fx = x - x0, fy = y - y0;
    const v00 = src[y0 * 32 + x0];
    const v10 = src[y0 * 32 + x1];
    const v01 = src[y1 * 32 + x0];
    const v11 = src[y1 * 32 + x1];
    return lerp(lerp(v00, v10, fx), lerp(v01, v11, fx), fy);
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
        // Inverse mapping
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
    const cx = mx / sum;
    const cy = my / sum;
    const bw = Math.max(1, maxX - minX + 1);
    const bh = Math.max(1, maxY - minY + 1);
    const targetSpan = 20; // MNIST digits fit inside ~20x20 inside 32x32
    const sc = Math.min(1.35, Math.max(0.65, targetSpan / Math.max(bw, bh)));

    const out = new Float32Array(1024);
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        const sx = (x - 15.5) / sc + cx;
        const sy = (y - 15.5) / sc + cy;
        out[y * 32 + x] = sampleBilinear(src, sx, sy);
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
    const parts = [`偏移 ${dx >= 0 ? "+" : ""}${dx}, ${dy >= 0 ? "+" : ""}${dy}`];
    if (rot !== 0) parts.push(`${rot > 0 ? "+" : ""}${rot}°`);
    if (Math.abs(scale - 1) > 0.01) parts.push(`${Math.round(scale * 100)}%`);
    document.getElementById("shift-status").textContent = parts.join(" · ");

    const noteEl = document.getElementById("shift-note");
    if (dx === 0 && dy === 0 && rot === 0 && Math.abs(scale - 1) < 0.01) {
      noteEl.innerHTML = "提示：试着点 <strong>→</strong> 向右平移数字，看 C1 特征图跟着右移（<strong>平移等变性</strong>），但池化后的预测依然稳定（<strong>局部不变性</strong>）。";
    } else if (Math.abs(dx) <= 4 && Math.abs(dy) <= 4 && Math.abs(rot) <= 10) {
      noteEl.innerHTML = `已微调（${parts.join("，")}）：观察 C1 边缘图已同步移动，而经过 S2/S4 最大池化压缩后，分类结果仍能稳住！`;
    } else {
      noteEl.innerHTML = `已大幅变形（${parts.join("，")}）：超出小范围池化容忍度后，全连接层的空间位置模板开始失配，可点“复原位置”对比。`;
    }
  }

  // =========================================================================
  // 8. Pipeline DOM Construction
  // =========================================================================
  const c1Canvases = [];
  const s2Canvases = [];
  const c3Canvases = [];
  const s4Canvases = [];
  const probRows = [];

  function buildPipelineDOM() {
    // Metadata
    document.getElementById("model-badge").textContent =
      `现代教学版 · ReLU + MaxPool · MNIST ${MODEL_DATA.meta.testAccuracy}%`;
    document.getElementById("param-chip").textContent =
      `${MODEL_DATA.meta.totalParams.toLocaleString()} 参数`;
    document.getElementById("footer-acc").textContent = `${MODEL_DATA.meta.testAccuracy}%`;

    // C1 (6 rows) & S2 (6 aligned rows)
    const c1Cont = document.getElementById("c1-container");
    const s2Cont = document.getElementById("s2-container");
    const demoChanSel = document.getElementById("demo-channel");

    for (let c = 0; c < 6; c++) {
      // C1 row
      const row = document.createElement("div");
      row.className = "fmap-row";
      row.dataset.layer = "c1";
      row.dataset.ch = c;

      const frame = document.createElement("div");
      frame.className = "canvas-frame";
      const cv = document.createElement("canvas");
      cv.width = 56;
      cv.height = 56;
      cv.title = `点击查看 C1-${c} 任意像素的 5×5 点积计算`;
      frame.appendChild(cv);
      c1Canvases.push({ canvas: cv, frame, row });

      cv.addEventListener("click", (ev) => {
        const rect = cv.getBoundingClientRect();
        const x = Math.min(27, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * 28)));
        const y = Math.min(27, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * 28)));
        selectNeuron("c1", c, y, x);
      });

      const meta = document.createElement("div");
      meta.className = "fmap-meta";

      const titleLine = document.createElement("div");
      titleLine.className = "fmap-title-line";
      titleLine.innerHTML = `<span class="fmap-id">C1-${c}</span>`;

      const muteBtn = document.createElement("button");
      muteBtn.type = "button";
      muteBtn.className = "mute-btn";
      muteBtn.textContent = "开";
      muteBtn.title = "通道手术刀：点击屏蔽或恢复该 C1 通道";
      muteBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.mutedC1[c] = !state.mutedC1[c];
        muteBtn.textContent = state.mutedC1[c] ? "关" : "开";
        muteBtn.classList.toggle("is-muted", state.mutedC1[c]);
        row.classList.toggle("muted", state.mutedC1[c]);
        s2Canvases[c].row.classList.toggle("muted", state.mutedC1[c]);
        recomputeAndRender(false);
      });
      titleLine.appendChild(muteBtn);

      const desc = document.createElement("div");
      desc.className = "fmap-desc";
      desc.textContent = C1_LABELS[c];
      desc.title = C1_LABELS[c];

      const kRow = document.createElement("div");
      kRow.className = "kernel-mini-row";
      const kCv = document.createElement("canvas");
      kCv.className = "kernel-mini";
      kCv.width = 25;
      kCv.height = 25;
      kCv.title = `C1-${c} 的 5×5 卷积核（红=正权重，蓝=负权重）`;
      drawKernelMini(kCv, WEIGHTS["c1.weight"], c * 25);
      const kLbl = document.createElement("span");
      kLbl.style.cssText = "font-size:10px;color:var(--ink-3);";
      kLbl.textContent = "5×5 核";
      kRow.appendChild(kCv);
      kRow.appendChild(kLbl);

      meta.appendChild(titleLine);
      meta.appendChild(desc);
      meta.appendChild(kRow);

      row.appendChild(frame);
      row.appendChild(meta);
      c1Cont.appendChild(row);

      // S2 aligned row
      const s2Row = document.createElement("div");
      s2Row.className = "s2-row";
      const s2Lbl = document.createElement("div");
      s2Lbl.innerHTML = `<div class="fmap-id">S2-${c}</div><div style="font-size:10px;color:var(--ink-3);">14×14</div>`;
      const s2Frame = document.createElement("div");
      s2Frame.className = "canvas-frame";
      const s2Cv = document.createElement("canvas");
      s2Cv.width = 56;
      s2Cv.height = 56;
      s2Cv.title = `点击查看 S2-${c} 2×2 最大池化胜出像素`;
      s2Frame.appendChild(s2Cv);
      s2Canvases.push({ canvas: s2Cv, frame: s2Frame, row: s2Row });

      s2Cv.addEventListener("click", (ev) => {
        const rect = s2Cv.getBoundingClientRect();
        const x = Math.min(13, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * 14)));
        const y = Math.min(13, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * 14)));
        selectNeuron("s2", c, y, x);
      });

      s2Row.appendChild(s2Lbl);
      s2Row.appendChild(s2Frame);
      s2Cont.appendChild(s2Row);

      // Demo channel option
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = `通道 ${c} · ${C1_LABELS[c]}`;
      demoChanSel.appendChild(opt);
    }

    // C3 (16 tiles in 4x4)
    const c3Cont = document.getElementById("c3-container");
    for (let c = 0; c < 16; c++) {
      const card = document.createElement("div");
      card.className = "tile-card";

      const head = document.createElement("div");
      head.className = "tile-head";
      head.innerHTML = `<span>#${c}</span>`;

      const mBtn = document.createElement("button");
      mBtn.type = "button";
      mBtn.className = "tile-mute";
      mBtn.textContent = "×";
      mBtn.title = `屏蔽/恢复 C3-${c} 通道`;
      mBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.mutedC3[c] = !state.mutedC3[c];
        mBtn.classList.toggle("is-muted", state.mutedC3[c]);
        mBtn.textContent = state.mutedC3[c] ? "禁" : "×";
        card.classList.toggle("muted", state.mutedC3[c]);
        s4Canvases[c].card.classList.toggle("muted", state.mutedC3[c]);
        recomputeAndRender(false);
      });
      head.appendChild(mBtn);

      const frame = document.createElement("div");
      frame.className = "canvas-frame";
      const cv = document.createElement("canvas");
      cv.width = 40;
      cv.height = 40;
      cv.title = `点击查看 C3-${c} 的 6 通道融合点积`;
      frame.appendChild(cv);
      c3Canvases.push({ canvas: cv, frame, card, muteBtn: mBtn });

      cv.addEventListener("click", (ev) => {
        const rect = cv.getBoundingClientRect();
        const x = Math.min(9, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * 10)));
        const y = Math.min(9, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * 10)));
        selectNeuron("c3", c, y, x);
      });

      card.appendChild(head);
      card.appendChild(frame);
      c3Cont.appendChild(card);
    }

    // S4 (16 tiles in 4x4)
    const s4Cont = document.getElementById("s4-container");
    for (let c = 0; c < 16; c++) {
      const card = document.createElement("div");
      card.className = "tile-card";
      const head = document.createElement("div");
      head.className = "tile-head";
      head.innerHTML = `<span>#${c}</span>`;
      const frame = document.createElement("div");
      frame.className = "canvas-frame";
      const cv = document.createElement("canvas");
      cv.width = 35;
      cv.height = 35;
      cv.title = `点击查看 S4-${c} 的 16×16 原图感受野`;
      frame.appendChild(cv);
      s4Canvases.push({ canvas: cv, frame, card });

      cv.addEventListener("click", (ev) => {
        const rect = cv.getBoundingClientRect();
        const x = Math.min(4, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * 5)));
        const y = Math.min(4, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * 5)));
        selectNeuron("s4", c, y, x);
      });

      card.appendChild(head);
      card.appendChild(frame);
      s4Cont.appendChild(card);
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
      btn.title = s.note;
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
      btn.title = s.note;
      btn.addEventListener("click", () => loadSample(s));
      trickyCont.appendChild(btn);
    }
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
    state.activeSampleNote = sample.note;
    renderTensorToDrawCanvas(state.input);
    updateSampleButtonsUI();
    updateTransformUI();
    document.getElementById("sample-caption").textContent = sample.note;
    recomputeAndRender(true);
  }

  // =========================================================================
  // 9. Selection & Rendering All Pipeline Layers
  // =========================================================================
  function selectNeuron(layer, ch, y, x) {
    state.selected.layer = layer;
    state.selected.ch = ch;
    state.selected.y = y;
    state.selected.x = x;

    // For C3, pick the highest-magnitude contributing S2 channel automatically
    if (layer === "c3" && state.act) {
      let bestIc = 0;
      let bestMag = -1;
      for (let ic = 0; ic < 6; ic++) {
        const contrib = computeC3ChannelDot(ch, ic, y, x);
        if (Math.abs(contrib) > bestMag) {
          bestMag = Math.abs(contrib);
          bestIc = ic;
        }
      }
      state.selected.c3SrcCh = bestIc;
    }

    renderAllVisuals();
  }

  function jumpToMaxInCurrentChannel() {
    if (!state.act) return;
    const { layer, ch } = state.selected;
    let arr, size;
    if (layer === "c1") { arr = state.act.c1; size = 28; }
    else if (layer === "s2") { arr = state.act.s2; size = 14; }
    else if (layer === "c3") { arr = state.act.c3; size = 10; }
    else { arr = state.act.s4; size = 5; }
    const off = ch * size * size;
    let bestV = -1, bx = Math.floor(size / 2), by = Math.floor(size / 2);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const v = arr[off + y * size + x];
        if (v > bestV) {
          bestV = v;
          bx = x;
          by = y;
        }
      }
    }
    selectNeuron(layer, ch, by, bx);
  }

  function recomputeAndRender(autoFocusMax) {
    const anyMuted = state.mutedC1.some(Boolean) || state.mutedC3.some(Boolean);
    state.act = runForward(state.input, state.mutedC1, state.mutedC3);
    state.baseAct = anyMuted ? runForward(state.input, null, null) : null;

    if (autoFocusMax) {
      // Pick the most informative active pixel in C1 across channels if currently on C1
      const { layer, ch } = state.selected;
      if (layer === "c1") {
        let bestV = -1, bestC = 0, bx = 14, by = 14;
        for (let c = 0; c < 6; c++) {
          if (state.mutedC1[c]) continue;
          const off = c * 784;
          for (let y = 2; y < 26; y++) {
            for (let x = 2; x < 26; x++) {
              const v = state.act.c1[off + y * 28 + x];
              if (v > bestV) {
                bestV = v; bestC = c; bx = x; by = y;
              }
            }
          }
        }
        state.selected = { layer: "c1", ch: bestC, y: by, x: bx, c3SrcCh: 0 };
      } else {
        jumpToMaxInCurrentChannel();
        return;
      }
    }

    renderAllVisuals();
    if (state.demo.activeTab === "demo") {
      renderDemoStage();
    }
  }

  function findMax(arr) {
    let m = 0;
    for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    return m;
  }

  function drawFCStrip(canvas, values) {
    const ctx = canvas.getContext("2d");
    const n = values.length;
    const maxV = findMax(values) || 1;
    const off = document.createElement("canvas");
    off.width = n;
    off.height = 1;
    const octx = off.getContext("2d");
    const img = octx.createImageData(n, 1);
    for (let i = 0; i < n; i++) {
      const [r, g, b] = mapActivationColor(values[i] / maxV, state.palette);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  function renderAllVisuals() {
    const act = state.act;
    if (!act) return;

    const sel = state.selected;
    const [rfX, rfY, rfW, rfH] = getInputReceptiveField(sel);

    // Latency & ablation banner
    document.getElementById("latency-chip").textContent = `本地推理 ${act.elapsedMs.toFixed(1)} ms`;
    const mutedCnt = state.mutedC1.filter(Boolean).length + state.mutedC3.filter(Boolean).length;
    const abBanner = document.getElementById("ablation-banner");
    abBanner.classList.toggle("visible", mutedCnt > 0);
    document.getElementById("ablation-count").textContent = `已屏蔽 ${mutedCnt} 个通道`;

    // Input mini preview + RF box
    drawFeatureMap(inputMiniCanvas, state.input, 0, 32, 1.0, "gray", {
      box: [rfX, rfY, rfW, rfH],
      boxColor: "#c84b31",
    });
    document.getElementById("rf-size-chip").textContent = `感受野 ${rfW}×${rfH}`;
    drawOverlayGuides();

    // C1 maps (use global C1 max so channel relative strength is honest!)
    const c1Max = findMax(act.c1) || 1;
    for (let c = 0; c < 6; c++) {
      const ov = {};
      if (sel.layer === "c1" && sel.ch === c) {
        ov.point = [sel.x, sel.y];
      } else if (sel.layer === "s2" && sel.ch === c) {
        ov.box = [sel.x * 2, sel.y * 2, 2, 2];
        ov.boxColor = "#26547c";
      }
      drawFeatureMap(c1Canvases[c].canvas, act.c1, c * 784, 28, c1Max, state.palette, ov);
      c1Canvases[c].row.classList.toggle("selected", sel.layer === "c1" && sel.ch === c);
      c1Canvases[c].frame.classList.toggle("selected", sel.layer === "c1" && sel.ch === c);
    }

    // S2 maps
    const s2Max = findMax(act.s2) || 1;
    for (let c = 0; c < 6; c++) {
      const ov = {};
      if (sel.layer === "s2" && sel.ch === c) {
        ov.point = [sel.x, sel.y];
      } else if (sel.layer === "c3" && sel.c3SrcCh === c) {
        ov.box = [sel.x, sel.y, 5, 5];
        ov.boxColor = "#26547c";
      }
      drawFeatureMap(s2Canvases[c].canvas, act.s2, c * 196, 14, s2Max, state.palette, ov);
      s2Canvases[c].row.classList.toggle("selected", sel.layer === "s2" && sel.ch === c);
      s2Canvases[c].frame.classList.toggle("selected", sel.layer === "s2" && sel.ch === c);
    }

    // C3 maps
    const c3Max = findMax(act.c3) || 1;
    for (let c = 0; c < 16; c++) {
      const ov = {};
      if (sel.layer === "c3" && sel.ch === c) {
        ov.point = [sel.x, sel.y];
      } else if (sel.layer === "s4" && sel.ch === c) {
        ov.box = [sel.x * 2, sel.y * 2, 2, 2];
        ov.boxColor = "#26547c";
      }
      drawFeatureMap(c3Canvases[c].canvas, act.c3, c * 100, 10, c3Max, state.palette, ov);
      c3Canvases[c].card.classList.toggle("selected", sel.layer === "c3" && sel.ch === c);
      c3Canvases[c].frame.classList.toggle("selected", sel.layer === "c3" && sel.ch === c);
    }

    // S4 maps
    const s4Max = findMax(act.s4) || 1;
    for (let c = 0; c < 16; c++) {
      const ov = {};
      if (sel.layer === "s4" && sel.ch === c) {
        ov.point = [sel.x, sel.y];
      }
      drawFeatureMap(s4Canvases[c].canvas, act.s4, c * 25, 5, s4Max, state.palette, ov);
      s4Canvases[c].card.classList.toggle("selected", sel.layer === "s4" && sel.ch === c);
      s4Canvases[c].frame.classList.toggle("selected", sel.layer === "s4" && sel.ch === c);
    }

    // FC strips
    drawFCStrip(document.getElementById("f5-canvas"), act.f5);
    drawFCStrip(document.getElementById("f6-canvas"), act.f6);
    const f5Active = act.f5.reduce((a, v) => a + (v > 0.05 ? 1 : 0), 0);
    const f6Active = act.f6.reduce((a, v) => a + (v > 0.05 ? 1 : 0), 0);
    document.getElementById("f5-active-count").textContent = `${f5Active}/120 亮起`;
    document.getElementById("f6-active-count").textContent = `${f6Active}/84 亮起`;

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
      document.getElementById("pred-runner").textContent = `次选 ${top2.d} (${(top2.p * 100).toFixed(1)}%)`;
    }

    for (let d = 0; d < 10; d++) {
      const p = act.probs[d];
      const pct = (p * 100).toFixed(1);
      const item = probRows[d];
      item.row.classList.toggle("top1", inkEnergy >= 1.5 && d === top1.d);
      item.row.classList.toggle("top2", inkEnergy >= 1.5 && d === top2.d && top2.p > 0.04);
      item.fill.style.width = `${Math.max(0.4, p * 100)}%`;

      if (state.baseAct) {
        const bp = state.baseAct.probs[d];
        item.ghost.classList.add("visible");
        item.ghost.style.width = `${bp * 100}%`;
        const diff = (p - bp) * 100;
        if (Math.abs(diff) >= 1.0) {
          const sign = diff > 0 ? "+" : "";
          item.val.innerHTML = `${pct}%`;
          item.row.title = `原完整网络：${(bp * 100).toFixed(1)}%（变化 ${sign}${diff.toFixed(1)}%）`;
        } else {
          item.val.textContent = `${pct}%`;
          item.row.title = `原完整网络：${(bp * 100).toFixed(1)}%`;
        }
      } else {
        item.ghost.classList.remove("visible");
        item.val.textContent = `${pct}%`;
        item.row.title = "";
      }
    }

    renderMicroscope();
  }

  // =========================================================================
  // 10. Microscope (Dot-Product & Receptive Field Magnifier)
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

  function makeNumericMatrixCard(title, sub, size, values, mode, maxScale, winnerIdx = -1) {
    const card = document.createElement("div");
    card.className = "matrix-card";
    card.innerHTML = `<div class="matrix-title">${title}</div><div class="matrix-sub">${sub}</div>`;
    const grid = document.createElement("div");
    grid.className = "matrix-grid";
    grid.style.gridTemplateColumns = `repeat(${size}, 1fr)`;

    for (let i = 0; i < size * size; i++) {
      const v = values[i];
      const cell = document.createElement("div");
      cell.className = "matrix-cell" + (i === winnerIdx ? " winner" : "");
      let rgb;
      if (mode === "bipolar") {
        rgb = mapBipolarColor(v, maxScale);
      } else if (mode === "input") {
        const g = Math.round(lerp(249, 32, Math.max(0, Math.min(1, v))));
        rgb = [g, g, g];
      } else {
        rgb = mapActivationColor(v / (maxScale || 1), state.palette);
      }
      const lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
      cell.style.background = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      cell.style.color = lum < 135 ? "#ffffff" : "#1e242d";
      cell.textContent = (mode === "bipolar" && v >= 0 ? "+" : "") + v.toFixed(2);
      grid.appendChild(cell);
    }
    card.appendChild(grid);
    return card;
  }

  function renderMicroscope() {
    const act = state.act;
    if (!act) return;
    const { layer, ch, y, x, c3SrcCh } = state.selected;
    const [rfX, rfY, rfW, rfH] = getInputReceptiveField(state.selected);

    const layerNameMap = { c1: "C1 卷积层", s2: "S2 最大池化", c3: "C3 深层卷积", s4: "S4 最大池化" };
    document.getElementById("micro-layer-badge").textContent = `${layerNameMap[layer]} · 通道 ${ch}`;
    document.getElementById("micro-coord-badge").textContent = `输出像素 (y=${y}, x=${x})`;
    document.getElementById("micro-rf-badge").textContent = `原图感受野 ${rfW}×${rfH}`;

    const c3Wrap = document.getElementById("c3-contrib-wrap");
    const stage = document.getElementById("micro-math-stage");
    const explainEl = document.getElementById("micro-explain");
    stage.innerHTML = "";

    if (layer === "c1") {
      c3Wrap.classList.add("hidden");
      const patch = [];
      const kernel = [];
      const wOff = ch * 25;
      let dot = 0;
      let kMaxAbs = 0;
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

      stage.appendChild(makeNumericMatrixCard("输入 5×5 像素块", `原图 [${y}:${y+4}, ${x}:${x+4}]`, 5, patch, "input", 1));
      stage.insertAdjacentHTML("beforeend", `<div class="math-op">⊙</div>`);
      stage.appendChild(makeNumericMatrixCard(`C1-${ch} 真实 5×5 卷积核`, C1_LABELS[ch], 5, kernel, "bipolar", kMaxAbs));
      stage.insertAdjacentHTML("beforeend", `<div class="math-op">=</div>`);

      const res = document.createElement("div");
      res.className = "result-card";
      res.innerHTML = `
        <div class="result-line"><span>25 项逐位相乘求和</span><strong>${dot >= 0 ? "+" : ""}${dot.toFixed(3)}</strong></div>
        <div class="result-line"><span>加上偏置 bias</span><strong>${bias >= 0 ? "+" : ""}${bias.toFixed(3)}</strong></div>
        <div class="result-line"><span>ReLU 前线性值 z</span><strong>${z.toFixed(3)}</strong></div>
        <div class="result-final"><span>ReLU 输出${state.mutedC1[ch] ? " (已屏蔽)" : ""}</span><span>${out.toFixed(3)}</span></div>
      `;
      stage.appendChild(res);

      if (state.mutedC1[ch]) {
        explainEl.innerHTML = `你已使用“通道手术刀”<strong>屏蔽了 C1-${ch}</strong>，因此该处输出被强制置为 <code>0.000</code>（原计算值为 ${Math.max(0, z).toFixed(2)}）。`;
      } else if (z > 0.35) {
        explainEl.innerHTML = `<strong>高响应命中！</strong>当前 5×5 区域的笔画走向与 <strong>C1-${ch}（${C1_LABELS[ch]}）</strong> 的正权重（红色）高度吻合，负权重（蓝色）落在空白背景上，加权和为 <strong>+${z.toFixed(2)}</strong>，经 ReLU 完整保留。`;
      } else if (z <= 0) {
        explainEl.innerHTML = `<strong>被 ReLU 抑制归零：</strong>该窗口内笔画要么为空白，要么恰好落在了卷积核的负权重（蓝色）区域，导致线性输出 <code>z = ${z.toFixed(2)} ≤ 0</code>，经 ReLU 截断为 <code>0</code>，让特征图保持干净稀疏。`;
      } else {
        explainEl.innerHTML = `<strong>弱响应边缘：</strong>当前窗口有少量笔画落在正权重区，加权和为 <code>+${z.toFixed(2)}</code>，可以点下方方向键挪动一两格，看数值如何随笔画边缘剧烈起伏！`;
      }
    } else if (layer === "s2") {
      c3Wrap.classList.add("hidden");
      const vals = [];
      const inOff = ch * 784;
      const iy = y * 2, ix = x * 2;
      vals.push(act.c1[inOff + iy * 28 + ix]);
      vals.push(act.c1[inOff + iy * 28 + ix + 1]);
      vals.push(act.c1[inOff + (iy + 1) * 28 + ix]);
      vals.push(act.c1[inOff + (iy + 1) * 28 + ix + 1]);
      const win = act.s2Win[ch * 196 + y * 14 + x];
      const out = act.s2[ch * 196 + y * 14 + x];
      const c1Max = findMax(act.c1) || 1;

      stage.appendChild(makeNumericMatrixCard(`C1-${ch} 2×2 局部窗口`, `C1 [${iy}:${iy+1}, ${ix}:${ix+1}]`, 2, vals, "act", c1Max, win));
      stage.insertAdjacentHTML("beforeend", `<div class="math-op">→</div>`);

      const res = document.createElement("div");
      res.className = "result-card";
      const posNames = ["左上", "右上", "左下", "右下"];
      res.innerHTML = `
        <div class="result-line"><span>池化运算</span><strong>max(2×2)</strong></div>
        <div class="result-line"><span>胜出像素位置</span><strong>${posNames[win]}格</strong></div>
        <div class="result-line"><span>原图有效感受野</span><strong>6 × 6 像素</strong></div>
        <div class="result-final"><span>S2 输出值</span><span>${out.toFixed(3)}</span></div>
      `;
      stage.appendChild(res);

      explainEl.innerHTML = `<strong>为什么做最大池化？</strong>在 C1-${ch} 的这 4 个相邻像素里，<strong>${posNames[win]}格（${out.toFixed(2)}）</strong>信号最强并胜出。哪怕原图笔画稍微抖动 1 个像素，只要最强信号仍留在这 2×2 格内，S2 的输出就<strong>完全不变</strong>！`;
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
        const cls = d >= 0 ? "contrib-val-pos" : "contrib-val-neg";
        btn.innerHTML = `<span>S2-${ic}</span><span class="${cls}">${d >= 0 ? "+" : ""}${d.toFixed(2)}</span>`;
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
          patch.push(act.s2[inOff + (y + ky) * 14 + (x + kx)]);
          const wv = WEIGHTS["c3.weight"][wOff + ky * 5 + kx];
          kernel.push(wv);
          if (Math.abs(wv) > kMaxAbs) kMaxAbs = Math.abs(wv);
        }
      }
      const s2Max = findMax(act.s2) || 1;
      const bias = WEIGHTS["c3.bias"][ch];
      const z = totalDot + bias;
      const out = state.mutedC3[ch] ? 0 : Math.max(0, z);

      stage.appendChild(makeNumericMatrixCard(`来自 S2-${ic} 的 5×5 块`, `S2 [${y}:${y+4}, ${x}:${x+4}]`, 5, patch, "act", s2Max));
      stage.insertAdjacentHTML("beforeend", `<div class="math-op">⊙</div>`);
      stage.appendChild(makeNumericMatrixCard(`C3-${ch} 对 S2-${ic} 的卷积核`, "6 个核之一 (共 150 权重)", 5, kernel, "bipolar", kMaxAbs));
      stage.insertAdjacentHTML("beforeend", `<div class="math-op">⇒</div>`);

      const res = document.createElement("div");
      res.className = "result-card";
      res.innerHTML = `
        <div class="result-line"><span>当前 S2-${ic} 贡献</span><strong>${contribs[ic] >= 0 ? "+" : ""}${contribs[ic].toFixed(3)}</strong></div>
        <div class="result-line"><span>全部 6 通道总和</span><strong>${totalDot >= 0 ? "+" : ""}${totalDot.toFixed(3)}</strong></div>
        <div class="result-line"><span>加上偏置 bias</span><strong>${bias >= 0 ? "+" : ""}${bias.toFixed(3)}</strong></div>
        <div class="result-final"><span>ReLU 输出${state.mutedC3[ch] ? " (已屏蔽)" : ""}</span><span>${out.toFixed(3)}</span></div>
      `;
      stage.appendChild(res);

      explainEl.innerHTML = `<strong>深层特征组合：</strong>C3-${ch} 不再直接看原始像素，而是把 S2 的 <strong>6 张基础边缘图</strong> 同步做 5×5 卷积再求和。此时它的感受野已扩张到原图的 <strong>14×14</strong>（几乎覆盖半个数字），能够识别圆弧、折角或闭环等中级视觉零件！`;
    } else if (layer === "s4") {
      c3Wrap.classList.add("hidden");
      const vals = [];
      const inOff = ch * 100;
      const iy = y * 2, ix = x * 2;
      vals.push(act.c3[inOff + iy * 10 + ix]);
      vals.push(act.c3[inOff + iy * 10 + ix + 1]);
      vals.push(act.c3[inOff + (iy + 1) * 10 + ix]);
      vals.push(act.c3[inOff + (iy + 1) * 10 + ix + 1]);
      const win = act.s4Win[ch * 25 + y * 5 + x];
      const out = act.s4[ch * 25 + y * 5 + x];
      const c3Max = findMax(act.c3) || 1;
      const posNames = ["左上", "右上", "左下", "右下"];

      stage.appendChild(makeNumericMatrixCard(`C3-${ch} 2×2 局部窗口`, `C3 [${iy}:${iy+1}, ${ix}:${ix+1}]`, 2, vals, "act", c3Max, win));
      stage.insertAdjacentHTML("beforeend", `<div class="math-op">→</div>`);

      const res = document.createElement("div");
      res.className = "result-card";
      res.innerHTML = `
        <div class="result-line"><span>池化运算</span><strong>max(2×2)</strong></div>
        <div class="result-line"><span>胜出位置</span><strong>${posNames[win]}格</strong></div>
        <div class="result-line"><span>原图有效感受野</span><strong>16 × 16 像素</strong></div>
        <div class="result-final"><span>S4 输出值</span><span>${out.toFixed(3)}</span></div>
      `;
      stage.appendChild(res);

      explainEl.innerHTML = `<strong>高层空间零件摘要：</strong>看看左侧输入画板上的大红框！S4 里的这 1 个小格子，视野已经覆盖了原图 <strong>16×16（整幅图的四分之一）</strong>。全部 16×5×5 = 400 个这样的高层特征，随后被送入全连接层做最终数字表决。`;
    }
  }

  // =========================================================================
  // 11. Sliding Window Slow-Motion Demo (32x32 -> 28x28 & 28x28 -> 14x14)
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
    document.getElementById("demo-play").textContent = "开始扫描";
  }

  function renderDemoStage() {
    const act = state.act;
    if (!act) return;
    const { mode, ch, stepIdx } = state.demo;

    if (mode === "conv") {
      const totalSteps = 28 * 28;
      const idx = Math.min(stepIdx, totalSteps - 1);
      const y = Math.floor(idx / 28);
      const x = idx % 28;

      document.getElementById("demo-left-title").textContent = "输入图像 (32×32)";
      document.getElementById("demo-left-sub").textContent = `5×5 滑窗位于 [${y}:${y+4}, ${x}:${x+4}]`;
      document.getElementById("demo-mid-title").textContent = `C1-${ch} 卷积核 (5×5)`;
      document.getElementById("demo-mid-sub").textContent = `${C1_LABELS[ch]} · 红正蓝负`;
      document.getElementById("demo-right-title").textContent = `逐格生成的 C1-${ch} (28×28)`;
      document.getElementById("demo-right-sub").textContent = `已扫描 ${idx + 1} / ${totalSteps} 格`;
      document.getElementById("demo-explain-title").textContent = "为什么 32×32 卷积后变成 28×28？";
      document.getElementById("demo-explain-text").innerHTML =
        `5×5 卷积核不能越界，水平与垂直方向都只能停靠 <strong>32 − 5 + 1 = 28</strong> 个合法位置。每次停靠，把窗内 25 个像素与卷积核相乘求和、加偏置并过 ReLU，填进右侧对应的 1 个格子。`;

      // Left source canvas with 5x5 scanning window
      drawFeatureMap(demoSrcCanvas, state.input, 0, 32, 1.0, "gray", {
        box: [x, y, 5, 5],
        boxColor: "#c84b31",
      });

      // Middle kernel canvas
      drawKernelMini(demoKernelCanvas, WEIGHTS["c1.weight"], ch * 25);

      // Right partially painted feature map
      const partial = new Float32Array(784);
      const off = ch * 784;
      const c1Max = findMax(act.c1) || 1;
      for (let i = 0; i <= idx; i++) {
        partial[i] = act.c1[off + i];
      }
      drawFeatureMap(demoDstCanvas, partial, 0, 28, c1Max, state.palette, {
        point: [x, y],
      });
      // Shade unscanned portion subtly
      const dctx = demoDstCanvas.getContext("2d");
      const cell = demoDstCanvas.width / 28;
      dctx.fillStyle = "rgba(235, 229, 217, 0.72)";
      if (x < 27) {
        dctx.fillRect((x + 1) * cell, y * cell, (27 - x) * cell, cell);
      }
      if (y < 27) {
        dctx.fillRect(0, (y + 1) * cell, demoDstCanvas.width, (27 - y) * cell);
      }

      const z = act.c1Pre[off + idx];
      const out = act.c1[off + idx];
      document.getElementById("demo-formula").textContent =
        `当前位置 (y=${y}, x=${x})：Σ(输入×核) + b = ${z.toFixed(2)}  →  ReLU = ${out.toFixed(2)}`;
    } else {
      // S2 MaxPool 28x28 -> 14x14
      const totalSteps = 14 * 14;
      const idx = Math.min(stepIdx, totalSteps - 1);
      const y = Math.floor(idx / 14);
      const x = idx % 14;
      const c1Max = findMax(act.c1) || 1;
      const s2Max = findMax(act.s2) || 1;

      document.getElementById("demo-left-title").textContent = `C1-${ch} 特征图 (28×28)`;
      document.getElementById("demo-left-sub").textContent = `2×2 步长为 2 的池化窗 [${y*2}:${y*2+1}, ${x*2}:${x*2+1}]`;
      document.getElementById("demo-mid-title").textContent = "2×2 最大池化算子";
      document.getElementById("demo-mid-sub").textContent = "无参数 · 4 格里取最大值";
      document.getElementById("demo-right-title").textContent = `逐格生成的 S2-${ch} (14×14)`;
      document.getElementById("demo-right-sub").textContent = `已扫描 ${idx + 1} / ${totalSteps} 格`;
      document.getElementById("demo-explain-title").textContent = "为什么池化后长宽各减半（28×28 → 14×14）？";
      document.getElementById("demo-explain-text").innerHTML =
        `2×2 最大池化以<strong>步长 2</strong> 不重叠地扫过整张图，把每 4 个相邻像素合并成其中最强的 1 个值，数据量直接减少 75%，同时吸收 1 像素级的手写抖动。`;

      drawFeatureMap(demoSrcCanvas, act.c1, ch * 784, 28, c1Max, state.palette, {
        box: [x * 2, y * 2, 2, 2],
        boxColor: "#26547c",
      });

      // Draw enlarged 2x2 block in middle canvas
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
      drawFeatureMap(demoDstCanvas, partial, 0, 14, s2Max, state.palette, {
        point: [x, y],
      });
      const dctx = demoDstCanvas.getContext("2d");
      const cell = demoDstCanvas.width / 14;
      dctx.fillStyle = "rgba(235, 229, 217, 0.72)";
      if (x < 13) dctx.fillRect((x + 1) * cell, y * cell, (13 - x) * cell, cell);
      if (y < 13) dctx.fillRect(0, (y + 1) * cell, demoDstCanvas.width, (13 - y) * cell);

      const out = act.s2[s2Off + idx];
      document.getElementById("demo-formula").textContent =
        `位置 (y=${y}, x=${x})：max(${blk[0].toFixed(2)}, ${blk[1].toFixed(2)}, ${blk[2].toFixed(2)}, ${blk[3].toFixed(2)}) = ${out.toFixed(2)}`;
    }
  }

  function stepDemo(advance = 1) {
    const total = state.demo.mode === "conv" ? 28 * 28 : 14 * 14;
    state.demo.stepIdx += advance;
    if (state.demo.stepIdx >= total) {
      state.demo.stepIdx = total - 1;
      stopDemoPlayback();
    }
    renderDemoStage();
  }

  function startDemoPlayback() {
    const total = state.demo.mode === "conv" ? 28 * 28 : 14 * 14;
    if (state.demo.stepIdx >= total - 1) state.demo.stepIdx = 0;
    state.demo.playing = true;
    document.getElementById("demo-play").textContent = "暂停扫描";
    if (state.demo.timer) clearInterval(state.demo.timer);
    state.demo.timer = setInterval(() => {
      // Fast mode advances 4 pixels per tick for buttery speed
      const adv = state.demo.speedMs <= 20 ? 4 : 1;
      stepDemo(adv);
    }, state.demo.speedMs);
  }

  // =========================================================================
  // 12. Wire Up Controls & Tabs
  // =========================================================================
  function switchInspectorTab(tab) {
    state.demo.activeTab = tab;
    const isMicro = tab === "microscope";
    document.getElementById("tab-microscope").classList.toggle("active", isMicro);
    document.getElementById("tab-demo").classList.toggle("active", !isMicro);
    document.getElementById("view-microscope").classList.toggle("hidden", !isMicro);
    document.getElementById("view-demo").classList.toggle("hidden", isMicro);
    if (isMicro) {
      stopDemoPlayback();
      document.getElementById("inspector-hint").textContent =
        "在上方 C1 / S2 / C3 / S4 任意特征图上点击像素即可切换透视目标";
    } else {
      document.getElementById("inspector-hint").textContent =
        "适合课堂投屏慢放讲解：直观演示卷积核滑动与池化降维过程";
      renderDemoStage();
    }
  }

  function wireControls() {
    // Palette selector
    document.querySelectorAll("[data-palette]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.palette = btn.dataset.palette;
        document.querySelectorAll("[data-palette]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderAllVisuals();
        if (state.demo.activeTab === "demo") renderDemoStage();
      });
    });

    // Header shortcuts
    document.getElementById("btn-open-demo").addEventListener("click", () => {
      switchInspectorTab("demo");
      document.getElementById("inspector-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
      if (!state.demo.playing) {
        // Start from a visible active row near the top of the digit so it immediately looks lively
        if (state.demo.stepIdx === 0) state.demo.stepIdx = state.demo.mode === "conv" ? 28 * 6 : 14 * 2;
        startDemoPlayback();
      }
    });

    const modal = document.getElementById("guide-modal");
    document.getElementById("btn-open-guide").addEventListener("click", () => modal.classList.remove("hidden"));
    document.getElementById("btn-close-guide").addEventListener("click", () => modal.classList.add("hidden"));
    modal.addEventListener("click", (ev) => {
      if (ev.target === modal) modal.classList.add("hidden");
    });

    // Drawing tools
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
      document.getElementById("sample-caption").textContent = "画板已清空：用鼠标或手指画一个 0~9，或者点击下方样本。";
      recomputeAndRender(false);
    });
    document.getElementById("tool-center").addEventListener("click", centerInputDigit);
    const gridBtn = document.getElementById("tool-grid");
    gridBtn.addEventListener("click", () => {
      state.showGrid = !state.showGrid;
      gridBtn.classList.toggle("is-active", state.showGrid);
      drawOverlayGuides();
    });

    // Shift / Rotate / Scale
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

    // Restore all ablated channels
    document.getElementById("btn-restore-channels").addEventListener("click", () => {
      state.mutedC1.fill(false);
      state.mutedC3.fill(false);
      document.querySelectorAll(".mute-btn").forEach((b) => {
        b.textContent = "开";
        b.classList.remove("is-muted");
      });
      document.querySelectorAll(".tile-mute").forEach((b) => {
        b.textContent = "×";
        b.classList.remove("is-muted");
      });
      document.querySelectorAll(".muted").forEach((el) => el.classList.remove("muted"));
      recomputeAndRender(false);
    });

    // Inspector tabs
    document.getElementById("tab-microscope").addEventListener("click", () => switchInspectorTab("microscope"));
    document.getElementById("tab-demo").addEventListener("click", () => switchInspectorTab("demo"));

    // Microscope pixel steppers
    document.querySelectorAll("[data-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [dy, dx] = btn.dataset.step.split(",").map(Number);
        const maxMap = { c1: 27, s2: 13, c3: 9, s4: 4 };
        const lim = maxMap[state.selected.layer];
        const ny = Math.max(0, Math.min(lim, state.selected.y + dy));
        const nx = Math.max(0, Math.min(lim, state.selected.x + dx));
        selectNeuron(state.selected.layer, state.selected.ch, ny, nx);
      });
    });
    document.getElementById("btn-jump-max").addEventListener("click", jumpToMaxInCurrentChannel);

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
      state.demo.stepIdx = 0;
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
  }

  // =========================================================================
  // 13. Boot
  // =========================================================================
  buildPipelineDOM();
  wireControls();
  // Quick JIT warmup so displayed initial latency reflects real steady-state speed
  runForward(new Float32Array(1024), null, null);
  // Load canonical digit "8" on startup — rich loops, horizontal & vertical strokes!
  const defaultSample = MODEL_DATA.canonicalSamples[8] || MODEL_DATA.canonicalSamples[0];
  loadSample(defaultSample);
})();
