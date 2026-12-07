/**
 * FlocCare Web Worker — MobileSAM Neural Network Inference (ONNX Runtime Web WASM)
 *
 * Improvements:
 * - Preloads & caches MobileSAM ONNX models on startup with real % progress
 * - Auto-enhances dark/blurry/low-contrast photos before detection (keeping original for display)
 * - Supports dark/very dark skin tones and multi-wound detection (NMS over SAM masks)
 * - Tightens over-segmented halos and provides a strong Lab region-growing fallback
 */

/* global importScripts, ort */

importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.min.js");

const HF_ENCODER_URL =
  "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx";
const HF_DECODER_URL =
  "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_multi.onnx";
const MODEL_CACHE_NAME = "floccare-mobilesam-onnx-v1";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
ort.env.wasm.numThreads = 1;

let encoderSession = null;
let decoderSession = null;
let preloadPromise = null;

function postProgress(kind, pct, message) {
  self.postMessage({ type: kind, pct: Math.round(pct), message });
}

async function fetchWithProgress(url, label, basePct, spanPct) {
  if ("caches" in self) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        postProgress("preload-progress", basePct + spanPct, `Loaded cached ${label}`);
        return await cached.arrayBuffer();
      }
    } catch (_) {}
  }

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} while fetching ${label}`);

  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = await resp.arrayBuffer();
    if ("caches" in self) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        await cache.put(
          url,
          new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } })
        );
      } catch (_) {}
    }
    postProgress("preload-progress", basePct + spanPct, `Downloaded ${label}`);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const ratio = Math.min(1, received / total);
    const mbDone = (received / (1024 * 1024)).toFixed(1);
    const mbTot = (total / (1024 * 1024)).toFixed(1);
    postProgress(
      "preload-progress",
      basePct + ratio * spanPct,
      `Downloading ${label} (${mbDone} / ${mbTot} MB)...`
    );
  }

  const full = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    full.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if ("caches" in self) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      await cache.put(
        url,
        new Response(full.buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } })
      );
    } catch (_) {}
  }
  return full.buffer;
}

async function ensureLoaded() {
  if (encoderSession && decoderSession) return;
  if (preloadPromise) return preloadPromise;

  preloadPromise = (async () => {
    postProgress("preload-progress", 2, "Checking cached MobileSAM model...");
    const encBuf = await fetchWithProgress(HF_ENCODER_URL, "MobileSAM encoder", 5, 55);
    const decBuf = await fetchWithProgress(HF_DECODER_URL, "MobileSAM decoder", 60, 25);

    postProgress("preload-progress", 88, "Initializing MobileSAM WebAssembly runtime...");
    encoderSession = await ort.InferenceSession.create(encBuf, {
      executionProviders: ["wasm"],
    });
    postProgress("preload-progress", 95, "Initializing mask decoder...");
    decoderSession = await ort.InferenceSession.create(decBuf, {
      executionProviders: ["wasm"],
    });
    postProgress("preload-progress", 100, "MobileSAM ready — 100% (cached in browser).");
  })();

  try {
    await preloadPromise;
  } catch (err) {
    preloadPromise = null;
    throw err;
  }
}

// ---------- Image Enhancement & Quality Check ----------

function assessAndEnhanceImage(rgba, w, h) {
  const nPix = w * h;
  const lum = new Float32Array(nPix);
  let sumLum = 0;

  for (let i = 0; i < nPix; i++) {
    const l = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    lum[i] = l;
    sumLum += l;
  }
  const meanLum = sumLum / nPix;

  // Estimate focus sharpness via Laplacian variance
  let lapSum = 0;
  let lapSq = 0;
  let lapCnt = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const v = lum[idx - w] + lum[idx + w] + lum[idx - 1] + lum[idx + 1] - 4 * lum[idx];
      lapSum += v;
      lapSq += v * v;
      lapCnt++;
    }
  }
  const lapMean = lapSum / Math.max(1, lapCnt);
  const lapVar = lapSq / Math.max(1, lapCnt) - lapMean * lapMean;

  // Compute 2nd and 98th luminance percentiles for dynamic range check
  const sortedLum = Float32Array.from(lum).sort();
  const p02 = sortedLum[Math.floor(0.02 * (nPix - 1))];
  const p98 = sortedLum[Math.floor(0.98 * (nPix - 1))];
  const dynRange = p98 - p02;

  const needsEnhance = meanLum < 105 || dynRange < 95 || lapVar < 55;
  const isVeryPoor = meanLum < 22 || lapVar < 12;

  if (!needsEnhance) {
    return {
      detRGBA: rgba,
      enhanced: false,
      isVeryPoor,
      meanLum,
      lapVar,
    };
  }

  // Gentle 3x3 edge-preserving denoise + gamma + contrast stretch on detection copy
  const out = new Uint8ClampedArray(rgba.length);
  const gamma = meanLum < 95 ? 0.78 : 0.90;
  const stretchLo = p02;
  const stretchSpan = Math.max(40, dynRange);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      let r = 0, g = 0, b = 0, wSum = 0;
      const cr = rgba[idx], cg = rgba[idx + 1], cb = rgba[idx + 2];

      for (let dy = -1; dy <= 1; dy++) {
        const ny = Math.min(h - 1, Math.max(0, y + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const nx = Math.min(w - 1, Math.max(0, x + dx));
          const nIdx = (ny * w + nx) * 4;
          const dr = rgba[nIdx] - cr;
          const dg = rgba[nIdx + 1] - cg;
          const db = rgba[nIdx + 2] - cb;
          // Edge-preserving bilateral spatial weight
          const wt = dr * dr + dg * dg + db * db < 900 ? 1.0 : 0.15;
          r += rgba[nIdx] * wt;
          g += rgba[nIdx + 1] * wt;
          b += rgba[nIdx + 2] * wt;
          wSum += wt;
        }
      }
      r /= wSum;
      g /= wSum;
      b /= wSum;

      // Apply mild luminance contrast stretch + gamma boost while keeping hue ratio intact
      const ol = Math.max(1, 0.299 * r + 0.587 * g + 0.114 * b);
      const normL = Math.min(1, Math.max(0, (ol - stretchLo) / stretchSpan));
      const newL = Math.pow(normL, gamma) * 245.0;
      const scale = Math.min(2.2, Math.max(0.5, newL / ol));

      out[idx] = Math.min(255, Math.max(0, Math.round(r * scale)));
      out[idx + 1] = Math.min(255, Math.max(0, Math.round(g * scale)));
      out[idx + 2] = Math.min(255, Math.max(0, Math.round(b * scale)));
      out[idx + 3] = 255;
    }
  }

  return {
    detRGBA: out,
    enhanced: true,
    isVeryPoor,
    meanLum,
    lapVar,
  };
}

// ---------- Color Conversions & Morphological Ops ----------

function rgbToYCrCb(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cr = (r - y) * 0.713 + 128;
  const cb = (b - y) * 0.564 + 128;
  return [y, cr, cb];
}

function rgbToHsvHue180(r, g, b) {
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  if (d === 0) return 0;
  let h;
  if (max === r) h = ((g - b) / d) % 6;
  else if (max === g) h = (b - r) / d + 2;
  else h = (r - g) / d + 4;
  h *= 60;
  if (h < 0) h += 360;
  return h * 0.5;
}

function rgbToLabOpenCV(r, g, b) {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;
  sr = sr > 0.04045 ? Math.pow((sr + 0.055) / 1.055, 2.4) : sr / 12.92;
  sg = sg > 0.04045 ? Math.pow((sg + 0.055) / 1.055, 2.4) : sg / 12.92;
  sb = sb > 0.04045 ? Math.pow((sb + 0.055) / 1.055, 2.4) : sb / 12.92;

  const x = (sr * 0.4124564 + sg * 0.3575761 + sb * 0.1804375) / 0.95047;
  const y = (sr * 0.2126729 + sg * 0.7151522 + sb * 0.0721750) / 1.0;
  const z = (sr * 0.0193339 + sg * 0.1191920 + sb * 0.9503041) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return [(116 * fy - 16) * 2.55, 500 * (fx - fy) + 128, 200 * (fy - fz) + 128];
}

function boxBlur2D(src, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    let cnt = 0;
    for (let x = 0; x <= Math.min(radius, w - 1); x++) {
      sum += src[row + x];
      cnt++;
    }
    for (let x = 0; x < w; x++) {
      tmp[row + x] = sum / cnt;
      const addX = x + radius + 1;
      const remX = x - radius;
      if (addX < w) { sum += src[row + addX]; cnt++; }
      if (remX >= 0) { sum -= src[row + remX]; cnt--; }
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    let cnt = 0;
    for (let y = 0; y <= Math.min(radius, h - 1); y++) {
      sum += tmp[y * w + x];
      cnt++;
    }
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = sum / cnt;
      const addY = y + radius + 1;
      const remY = y - radius;
      if (addY < h) { sum += tmp[addY * w + x]; cnt++; }
      if (remY >= 0) { sum -= tmp[remY * w + x]; cnt--; }
    }
  }
  return dst;
}

function dilateBox(mask, w, h, radius) {
  const f = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) f[i] = mask[i] ? 1 : 0;
  const b = boxBlur2D(f, w, h, radius);
  const out = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (b[i] > 0) out[i] = 1;
  }
  return out;
}

function keepMainComponents(mask, w, h, mergeRadius = 14) {
  const nPix = w * h;
  const labels = new Int32Array(nPix);
  const stack = new Int32Array(nPix);
  const compSizes = [0];
  let curLabel = 0;

  for (let i = 0; i < nPix; i++) {
    if (!mask[i] || labels[i] !== 0) continue;
    curLabel++;
    let top = 0;
    let count = 0;
    stack[top++] = i;
    labels[i] = curLabel;

    while (top > 0) {
      const idx = stack[--top];
      count++;
      const x = idx % w;
      const y = (idx - x) / w;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const nIdx = ny * w + nx;
          if (mask[nIdx] && labels[nIdx] === 0) {
            labels[nIdx] = curLabel;
            stack[top++] = nIdx;
          }
        }
      }
    }
    compSizes.push(count);
  }

  if (curLabel === 0) return new Uint8Array(nPix);

  let bestLabel = 1;
  for (let l = 2; l <= curLabel; l++) {
    if (compSizes[l] > compSizes[bestLabel]) bestLabel = l;
  }

  const mainOnly = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) {
    if (labels[i] === bestLabel) mainOnly[i] = 1;
  }
  const nearMain = dilateBox(mainOnly, w, h, mergeRadius);
  const keepLabel = new Uint8Array(curLabel + 1);
  keepLabel[bestLabel] = 1;
  for (let i = 0; i < nPix; i++) {
    const l = labels[i];
    if (l > 0 && nearMain[i] && compSizes[l] >= Math.max(10, compSizes[bestLabel] * 0.04)) {
      keepLabel[l] = 1;
    }
  }

  const out = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) {
    if (labels[i] > 0 && keepLabel[labels[i]]) out[i] = 1;
  }
  return out;
}

function splitDistinctComponents(mask, w, h, minArea) {
  const nPix = w * h;
  const labels = new Int32Array(nPix);
  const stack = new Int32Array(nPix);
  const comps = [];
  let curLabel = 0;

  for (let i = 0; i < nPix; i++) {
    if (!mask[i] || labels[i] !== 0) continue;
    curLabel++;
    let top = 0;
    const indices = [];
    stack[top++] = i;
    labels[i] = curLabel;

    while (top > 0) {
      const idx = stack[--top];
      indices.push(idx);
      const x = idx % w;
      const y = (idx - x) / w;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const nIdx = ny * w + nx;
          if (mask[nIdx] && labels[nIdx] === 0) {
            labels[nIdx] = curLabel;
            stack[top++] = nIdx;
          }
        }
      }
    }
    if (indices.length >= minArea) {
      const cm = new Uint8Array(nPix);
      for (const idx of indices) cm[idx] = 1;
      comps.push({ area: indices.length, mask: cm });
    }
  }
  comps.sort((a, b) => b.area - a.area);
  return comps;
}

function tightenWoundMask(mask, w, h, labL, labA, rL, rA) {
  const nPix = w * h;
  const sig = new Float32Array(nPix);
  const maskSigs = [];
  for (let i = 0; i < nPix; i++) {
    sig[i] = (labA[i] - rA) + 0.30 * Math.max(0, rL - labL[i]);
  }
  const smoothSig = boxBlur2D(sig, w, h, 3);
  for (let i = 0; i < nPix; i++) {
    if (mask[i]) maskSigs.push(smoothSig[i]);
  }
  if (maskSigs.length < 20) return keepMainComponents(mask, w, h, 14);

  maskSigs.sort((a, b) => a - b);
  const p90 = maskSigs[Math.floor(0.90 * (maskSigs.length - 1))];
  const thresh = Math.max(4.8, 0.32 * p90);

  const tightened = new Uint8Array(nPix);
  let keptCount = 0;
  for (let i = 0; i < nPix; i++) {
    if (mask[i] && smoothSig[i] >= thresh) {
      tightened[i] = 1;
      keptCount++;
    }
  }

  if (keptCount < Math.max(18, 0.22 * maskSigs.length) || keptCount < 0.0015 * nPix) {
    return keepMainComponents(mask, w, h, 14);
  }

  const dil = dilateBox(tightened, w, h, 2);
  const closed = new Uint8Array(nPix);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!mask[idx] || !dil[idx]) continue;
      let all = true;
      for (let dy = -1; dy <= 1 && all; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx >= 0 && nx < w && !dil[ny * w + nx]) { all = false; break; }
        }
      }
      if (all) closed[idx] = 1;
    }
  }

  const finalMask = keepMainComponents(closed, w, h, 16);
  let fc = 0;
  for (let i = 0; i < nPix; i++) fc += finalMask[i];
  return fc >= 18 ? finalMask : keepMainComponents(mask, w, h, 14);
}

function computeOrientedGeometry(mask, w, h) {
  const xs = [];
  const ys = [];
  let minX = w, maxX = -1, minY = h, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) {
        xs.push(x);
        ys.push(y);
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  const n = xs.length;
  let meanX = 0, meanY = 0;
  for (let i = 0; i < n; i++) { meanX += xs[i]; meanY += ys[i]; }
  meanX /= n;
  meanY /= n;

  let cxx = 0, cyy = 0, cxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    cxx += dx * dx;
    cyy += dy * dy;
    cxy += dx * dy;
  }
  cxx /= Math.max(1, n - 1);
  cyy /= Math.max(1, n - 1);
  cxy /= Math.max(1, n - 1);

  const angleRad = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const ux = Math.cos(angleRad);
  const uy = Math.sin(angleRad);
  const vx = -uy;
  const vy = ux;

  let minMaj = Infinity, maxMaj = -Infinity;
  let minMin = Infinity, maxMin = -Infinity;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    const pm = dx * ux + dy * uy;
    const pn = dx * vx + dy * vy;
    if (pm < minMaj) minMaj = pm;
    if (pm > maxMaj) maxMaj = pm;
    if (pn < minMin) minMin = pn;
    if (pn > maxMin) maxMin = pn;
  }

  const midMaj = 0.5 * (minMaj + maxMaj);
  const midMin = 0.5 * (minMin + maxMin);
  const boxCenterX = meanX + midMaj * ux + midMin * vx;
  const boxCenterY = meanY + midMaj * uy + midMin * vy;

  const woundLength = maxMaj - minMaj + 1;
  const woundWidth = maxMin - minMin + 1;
  let angleDeg = (angleRad * 180) / Math.PI;
  if (angleDeg > 90) angleDeg -= 180;
  if (angleDeg <= -90) angleDeg += 180;

  return {
    bbox: [minX, minY, maxX - minX + 1, maxY - minY + 1],
    center: [meanX, meanY],
    boxCenter: [boxCenterX, boxCenterY],
    angleDeg,
    woundLength,
    woundWidth,
  };
}

function completeConnectedRedness(mask, w, h, labA, rA, closedSkin) {
  /**
   * Capture thin cut tails or adjacent bright-red edges directly touching a SAM mask
   * (e.g., thin tail on cut_56 or exposed red bed next to a flap on laseration_4).
   */
  const nPix = w * h;
  const searchZone = dilateBox(mask, w, h, 10);
  const out = new Uint8Array(mask);
  const stack = new Int32Array(nPix);
  let top = 0;

  for (let i = 0; i < nPix; i++) {
    if (out[i]) stack[top++] = i;
  }

  while (top > 0) {
    const idx = stack[--top];
    const x = idx % w;
    const y = (idx - x) / w;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= h) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= w) continue;
        const nIdx = ny * w + nx;
        if (!out[nIdx] && searchZone[nIdx] && closedSkin[nIdx] && labA[nIdx] - rA >= 5.5) {
          out[nIdx] = 1;
          stack[top++] = nIdx;
        }
      }
    }
  }
  return out;
}

function buildWoundRecord(mask, confidence, method, w, h, origRGBA, closedSkin, labL, labA, rL, rA) {
  let cleanMask = method.startsWith("MobileSAM")
    ? tightenWoundMask(mask, w, h, labL, labA, rL, rA)
    : keepMainComponents(mask, w, h, 14);

  if (method.startsWith("MobileSAM")) {
    cleanMask = completeConnectedRedness(cleanMask, w, h, labA, rA, closedSkin);
  }

  let area = 0;
  for (let i = 0; i < w * h; i++) area += cleanMask[i];
  if (area < 16) return null;

  const geom = computeOrientedGeometry(cleanMask, w, h);
  if (geom.woundLength / Math.max(geom.woundWidth, 1) < 1.30) {
    let skinPts = 0;
    for (let i = 0; i < w * h; i++) skinPts += closedSkin[i];
    if (skinPts > 200) {
      const skinGeom = computeOrientedGeometry(closedSkin, w, h);
      geom.angleDeg = skinGeom.angleDeg;
    }
  }

  // Sample surrounding healthy skin RGB from ORIGINAL untouched photo for true skin-tone match
  const skinRing = dilateBox(cleanMask, w, h, 18);
  let sr = 0, sg = 0, sb = 0, sc = 0;
  for (let i = 0; i < w * h; i++) {
    if (skinRing[i] && !cleanMask[i] && closedSkin[i]) {
      sr += origRGBA[i * 4];
      sg += origRGBA[i * 4 + 1];
      sb += origRGBA[i * 4 + 2];
      sc++;
    }
  }
  if (sc < 30) {
    for (let i = 0; i < w * h; i++) {
      if (skinRing[i] && !cleanMask[i]) {
        sr += origRGBA[i * 4];
        sg += origRGBA[i * 4 + 1];
        sb += origRGBA[i * 4 + 2];
        sc++;
      }
    }
  }
  const skinRGB = sc > 0 ? [sr / sc, sg / sc, sb / sc] : [180, 140, 110];

  return {
    mask: cleanMask,
    skinRGB,
    confidence,
    method,
    ...geom,
  };
}

// ---------- Main Multi-Wound Detection Routine ----------

async function runDetection({ workRGBA, w, h, samScale, encW, encH }) {
  await ensureLoaded();

  const nPix = w * h;
  postProgress("detect-progress", 6, "Checking brightness & clarity...");
  const { detRGBA, enhanced, isVeryPoor, meanLum, lapVar } = assessAndEnhanceImage(workRGBA, w, h);

  postProgress(
    "detect-progress",
    10,
    enhanced
      ? "Enhanced dim/low-contrast photo; finding skin & redness peaks..."
      : "Computing skin & CIE Lab contrast map..."
  );

  // Build encoder input from enhanced detection image (scaled to 1024 longest side)
  const skinMask = new Uint8Array(nPix);
  const labL = new Float32Array(nPix);
  const labA = new Float32Array(nPix);
  const labB = new Float32Array(nPix);
  const gray = new Float32Array(nPix);

  for (let i = 0; i < nPix; i++) {
    const r = detRGBA[i * 4];
    const g = detRGBA[i * 4 + 1];
    const b = detRGBA[i * 4 + 2];

    // Broad skin range supporting fair, tan, dark brown, and very dark brown skin under warm/cool light
    const [yy, cr, cb] = rgbToYCrCb(r, g, b);
    const hh = rgbToHsvHue180(r, g, b);
    skinMask[i] =
      yy > 18 && cr >= 122 && cr <= 198 && cb >= 62 && cb <= 148 && (hh <= 30 || hh >= 160)
        ? 1
        : 0;

    const [L, A, B] = rgbToLabOpenCV(r, g, b);
    labL[i] = L;
    labA[i] = A;
    labB[i] = B;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  const closedSkin = dilateBox(skinMask, w, h, 6);
  const blurL = boxBlur2D(labL, w, h, 24);
  const blurA = boxBlur2D(labA, w, h, 24);
  const rawAnomaly = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    // Emphasize local redness increase (+a*) with mild darkening support
    rawAnomaly[i] = (labA[i] - blurA[i]) + 0.20 * Math.max(0, blurL[i] - labL[i]);
  }
  const anomaly = boxBlur2D(rawAnomaly, w, h, 4);

  const lapEnergy = new Float32Array(nPix);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      lapEnergy[idx] = Math.abs(
        gray[idx - w] + gray[idx + w] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx]
      );
    }
  }

  // Bilinear resize detRGBA -> encFloat [encH, encW, 3]
  const encFloat = new Float32Array(encH * encW * 3);
  for (let ey = 0; ey < encH; ey++) {
    const sy = Math.min(h - 1, (ey + 0.5) / samScale - 0.5);
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(h - 1, y0 + 1);
    const wy = Math.max(0, sy - y0);
    for (let ex = 0; ex < encW; ex++) {
      const sx = Math.min(w - 1, (ex + 0.5) / samScale - 0.5);
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(w - 1, x0 + 1);
      const wx = Math.max(0, sx - x0);

      const i00 = (y0 * w + x0) * 4;
      const i10 = (y0 * w + x1) * 4;
      const i01 = (y1 * w + x0) * 4;
      const i11 = (y1 * w + x1) * 4;
      const dst = (ey * encW + ex) * 3;

      for (let c = 0; c < 3; c++) {
        const top = detRGBA[i00 + c] * (1 - wx) + detRGBA[i10 + c] * wx;
        const bot = detRGBA[i01 + c] * (1 - wx) + detRGBA[i11 + c] * wx;
        encFloat[dst + c] = top * (1 - wy) + bot * wy;
      }
    }
  }

  // Pick top 8 redness peaks inside skin + sparse grid prompts (fast & focused on all wounds)
  const pts = [];
  const sal = new Float32Array(anomaly);
  const bh = Math.floor(0.03 * h);
  const bw = Math.floor(0.03 * w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!closedSkin[idx] || y < bh || y >= h - bh || x < bw || x >= w - bw) sal[idx] = -999;
    }
  }

  const suppressR = Math.max(11, Math.floor(0.06 * Math.min(w, h)));
  for (let k = 0; k < 8; k++) {
    let bestIdx = -1;
    let bestVal = 0.4;
    for (let i = 0; i < nPix; i++) {
      if (sal[i] > bestVal) { bestVal = sal[i]; bestIdx = i; }
    }
    if (bestIdx < 0) break;
    const py = Math.floor(bestIdx / w);
    const px = bestIdx % w;
    pts.push([px, py]);
    for (let dy = -suppressR; dy <= suppressR; dy++) {
      const ny = py + dy;
      if (ny < 0 || ny >= h) continue;
      for (let dx = -suppressR; dx <= suppressR; dx++) {
        const nx = px + dx;
        if (nx >= 0 && nx < w && dx * dx + dy * dy <= suppressR * suppressR) sal[ny * w + nx] = -999;
      }
    }
  }

  for (let gy = 0; gy < 2; gy++) {
    const py = Math.floor((0.30 + 0.40 * gy) * h);
    for (let gx = 0; gx < 2; gx++) {
      const px = Math.floor((0.30 + 0.40 * gx) * w);
      if (!closedSkin[py * w + px]) continue;
      const tooClose = pts.some(([ox, oy]) => (ox - px) ** 2 + (oy - py) ** 2 < suppressR ** 2);
      if (!tooClose) pts.push([px, py]);
    }
  }

  if (pts.length === 0) {
    for (let gy = 0; gy < 3; gy++) {
      const py = Math.floor((0.25 + 0.25 * gy) * h);
      for (let gx = 0; gx < 3; gx++) {
        const px = Math.floor((0.25 + 0.25 * gx) * w);
        pts.push([px, py]);
      }
    }
  }

  postProgress("detect-progress", 18, "Running MobileSAM neural encoder...");
  const encTensor = new ort.Tensor("float32", encFloat, [encH, encW, 3]);
  const encOut = await encoderSession.run({ input_image: encTensor });
  const embeddings = encOut.image_embeddings;

  const maskInput = new ort.Tensor("float32", new Float32Array(256 * 256), [1, 1, 256, 256]);
  const hasMaskInput = new ort.Tensor("float32", new Float32Array([0]), [1]);
  const origImSize = new ort.Tensor("float32", new Float32Array([h, w]), [2]);
  const labelsTensor = new ort.Tensor("float32", new Float32Array([1, -1]), [1, 2]);

  const rawCandidates = [];
  for (let p = 0; p < pts.length; p++) {
    const pct = 48 + ((p + 1) / pts.length) * 38;
    postProgress("detect-progress", pct, `Scanning wound regions (${p + 1}/${pts.length})...`);

    const [px, py] = pts[p];
    const coordsTensor = new ort.Tensor(
      "float32",
      new Float32Array([px * samScale, py * samScale, 0, 0]),
      [1, 2, 2]
    );
    const decOut = await decoderSession.run({
      image_embeddings: embeddings,
      point_coords: coordsTensor,
      point_labels: labelsTensor,
      mask_input: maskInput,
      has_mask_input: hasMaskInput,
      orig_im_size: origImSize,
    });

    const iouData = decOut.iou_predictions.data;
    const maskData = decOut.masks.data;
    const numMasks = decOut.masks.dims[1];

    for (let mIdx = 0; mIdx < numMasks; mIdx++) {
      const iou = iouData[mIdx];
      if (iou < 0.62) continue;
      const offset = mIdx * nPix;
      let area = 0;
      const bin = new Uint8Array(nPix);
      for (let i = 0; i < nPix; i++) {
        if (maskData[offset + i] > 0) { bin[i] = 1; area++; }
      }
      const areaFrac = area / nPix;
      if (areaFrac >= 0.0012 && areaFrac <= 0.35) {
        rawCandidates.push({ iou, mask: bin, area });
      }
    }
  }

  postProgress("detect-progress", 88, "Scoring wound masks & checking multi-wound...");

  // Deduplicate overlapping SAM masks (IoU > 0.80)
  rawCandidates.sort((a, b) => b.iou - a.iou);
  const uniqueMasks = [];
  for (const cand of rawCandidates) {
    let dup = false;
    for (const kept of uniqueMasks) {
      let inter = 0, union = 0;
      for (let i = 0; i < nPix; i++) {
        const a = cand.mask[i], b = kept.mask[i];
        if (a && b) inter++;
        if (a || b) union++;
      }
      if (union > 0 && inter / union > 0.80) { dup = true; break; }
    }
    if (!dup) uniqueMasks.push(cand);
  }

  const scoredCandidates = [];
  const perimeterLen = 2 * (w + h);

  for (const { iou, mask } of uniqueMasks) {
    let edgePixels = 0;
    let marginTouches = 0;
    const mPad = Math.max(16, Math.floor(0.05 * Math.min(w, h)));
    for (let x = 0; x < w; x++) edgePixels += mask[x] + mask[(h - 1) * w + x];
    for (let y = 0; y < h; y++) edgePixels += mask[y * w] + mask[y * w + (w - 1)];
    if (edgePixels / perimeterLen > 0.22) continue;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (mask[y * w + x] && (x < mPad || x >= w - mPad || y < mPad || y >= h - mPad)) {
          marginTouches++;
        }
      }
    }

    const dilated = dilateBox(mask, w, h, 14);
    let ringCount = 0, ringSkinCount = 0, mCount = 0;
    let mL = 0, mA = 0, mB = 0, mTex = 0;
    let rL = 0, rA = 0, rB = 0, rTex = 0;

    for (let i = 0; i < nPix; i++) {
      if (mask[i]) {
        mCount++;
        mL += labL[i]; mA += labA[i]; mB += labB[i]; mTex += lapEnergy[i];
      } else if (dilated[i]) {
        ringCount++;
        rTex += lapEnergy[i];
        if (closedSkin[i]) {
          ringSkinCount++;
          rL += labL[i]; rA += labA[i]; rB += labB[i];
        }
      }
    }

    if (ringCount < 40 || mCount === 0) continue;
    if (ringSkinCount / ringCount < 0.55 || ringSkinCount === 0) continue;

    mL /= mCount; mA /= mCount; mB /= mCount;
    rL /= ringSkinCount; rA /= ringSkinCount; rB /= ringSkinCount;

    const deltaA = mA - rA;
    const deltaL = rL - mL;
    const deltaE = Math.hypot(mL - rL, mA - rA, mB - rB);
    const texRatio = (mTex / mCount + 1.0) / (rTex / ringCount + 1.0);

    // Check peak redness inside mask so blurry/dim wounds pass while uniform healthy skin rejects
    const maskA = [];
    for (let i = 0; i < nPix; i++) {
      if (mask[i]) maskA.push(labA[i]);
    }
    maskA.sort((a, b) => a - b);
    const p90A = maskA[Math.floor(0.90 * (maskA.length - 1))];
    const peakDeltaA = p90A - rA;

    const passesRedness = deltaA >= 4.2 || (deltaA >= 3.2 && peakDeltaA >= 7.0 && deltaE >= 10.0);
    if (!passesRedness || mL < 16.0) continue;

    const score =
      3.0 * deltaA +
      0.25 * minClamp(Math.max(0, deltaL), 35.0) +
      0.4 * deltaE +
      1.8 * minClamp(texRatio, 2.5) +
      6.0 * iou;

    scoredCandidates.push({
      score,
      iou,
      mask,
      area: mCount,
      edgePixels,
      marginTouches,
      ringSkinRatio: ringSkinCount / ringCount,
      mL,
      deltaA,
      peakDeltaA,
      rL,
      rA,
    });
  }

  function minClamp(v, hi) { return v > hi ? hi : v; }

  scoredCandidates.sort((a, b) => b.score - a.score);

  // Multi-wound Non-Maximum Suppression: collect up to 3 distinct non-overlapping wounds
  const selectedWounds = [];
  for (const cand of scoredCandidates) {
    if (selectedWounds.length >= 3) break;
    if (selectedWounds.length > 0) {
      // Secondary wounds must be genuinely strong interior red wounds, not creases/shadows/specks
      const topScore = scoredCandidates[0].score;
      if (
        cand.edgePixels > 5 ||
        cand.marginTouches > 25 ||
        cand.ringSkinRatio < 0.72 ||
        cand.area < 0.0014 * nPix ||
        cand.mL < 32.0 ||
        cand.deltaA < 8.5 ||
        cand.peakDeltaA < 13.0 ||
        cand.score < topScore * 0.42
      ) {
        continue;
      }

      let overlaps = false;
      for (const kept of selectedWounds) {
        let inter = 0, areaA = 0, areaB = 0;
        for (let i = 0; i < nPix; i++) {
          if (cand.mask[i]) areaA++;
          if (kept.mask[i]) areaB++;
          if (cand.mask[i] && kept.mask[i]) inter++;
        }
        const minArea = Math.min(areaA, areaB);
        if (minArea > 0 && inter / minArea > 0.12) { overlaps = true; break; }
      }
      if (overlaps) continue;
    }

    const rec = buildWoundRecord(
      cand.mask,
      cand.iou,
      "MobileSAM (ViT-Tiny WASM)",
      w,
      h,
      workRGBA,
      closedSkin,
      labL,
      labA,
      cand.rL,
      cand.rA
    );
    if (!rec) continue;

    // Also avoid placing a small second plaster overlapping an existing wound's padded box
    if (selectedWounds.length > 0) {
      const [bx, by, bw, bh] = rec.bbox;
      const pad = 18;
      const tooClose = selectedWounds.some((kept) => {
        const [kx, ky, kw, kh] = kept.bbox;
        return !(bx + bw + pad < kx || kx + kw + pad < bx || by + bh + pad < ky || ky + kh + pad < by);
      });
      if (tooClose) continue;
    }
    selectedWounds.push(rec);
  }

  // Secondary small-spot pass: if MobileSAM found 1 primary wound, check for a distinct
  // small bright-red secondary spot (<0.12% image area, too small for SAM's mask decoder)
  if (selectedWounds.length >= 1 && selectedWounds.length < 3) {
    const spotMask = new Uint8Array(nPix);
    for (let i = 0; i < nPix; i++) {
      if (closedSkin[i] && labA[i] - blurA[i] >= 11.5) spotMask[i] = 1;
    }
    const spots = splitDistinctComponents(spotMask, w, h, 45);
    const mPad = Math.max(20, Math.floor(0.06 * Math.min(w, h)));
    for (const sp of spots) {
      if (selectedWounds.length >= 3) break;
      if (sp.area > 0.10 * nPix) continue;

      let maxDiff = 0;
      let touchesMargin = false;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (!sp.mask[i]) continue;
          const d = labA[i] - blurA[i];
          if (d > maxDiff) maxDiff = d;
          if (x < mPad || x >= w - mPad || y < mPad || y >= h - mPad) touchesMargin = true;
        }
      }
      if (touchesMargin || maxDiff < 16.0) continue;

      const dilSpot = dilateBox(sp.mask, w, h, 2);
      const rec = buildWoundRecord(
        dilSpot,
        null,
        "Lab Secondary-Spot Fallback",
        w,
        h,
        workRGBA,
        closedSkin,
        labL,
        labA,
        150,
        138
      );
      if (!rec) continue;

      const [bx, by, bw, bh] = rec.bbox;
      const pad = 22;
      const tooClose = selectedWounds.some((kept) => {
        const [kx, ky, kw, kh] = kept.bbox;
        return !(bx + bw + pad < kx || kx + kw + pad < bx || by + bh + pad < ky || ky + kh + pad < by);
      });
      if (!tooClose) selectedWounds.push(rec);
    }
  }

  let fallbackReason = null;

  // Strong Hysteresis Lab Fallback ONLY if MobileSAM returned zero qualifying wounds
  if (selectedWounds.length === 0) {
    postProgress("detect-progress", 91, "Running Lab region-growing fallback...");
    const redDiff = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) redDiff[i] = labA[i] - blurA[i];

    // Seed with high-redness core (> 8.5) and grow into connected wound edges (> 3.8)
    const grown = new Uint8Array(nPix);
    const stack = new Int32Array(nPix);
    let top = 0;
    for (let i = 0; i < nPix; i++) {
      if (closedSkin[i] && redDiff[i] >= 8.5) {
        grown[i] = 1;
        stack[top++] = i;
      }
    }
    while (top > 0) {
      const idx = stack[--top];
      const x = idx % w;
      const y = (idx - x) / w;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const nIdx = ny * w + nx;
          if (!grown[nIdx] && closedSkin[nIdx] && redDiff[nIdx] >= 3.8) {
            grown[nIdx] = 1;
            stack[top++] = nIdx;
          }
        }
      }
    }

    // Dilate slightly (+3px margin) so full wound & tails are covered
    const margined = dilateBox(grown, w, h, 3);
    const comps = splitDistinctComponents(margined, w, h, Math.max(20, Math.floor(0.0018 * nPix)));
    for (const comp of comps.slice(0, 2)) {
      if (comp.area > 0.35 * nPix) continue;
      const rec = buildWoundRecord(
        comp.mask,
        null,
        "Lab Region-Growing Fallback",
        w,
        h,
        workRGBA,
        closedSkin,
        labL,
        labA,
        150,
        138
      );
      if (rec) selectedWounds.push(rec);
    }

    if (selectedWounds.length > 0) {
      fallbackReason =
        "MobileSAM did not produce a mask passing the skin-ring contrast threshold; Lab region-growing fallback was used instead.";
    }
  }

  postProgress("detect-progress", 96, "Placing skin-matched band-aid(s)...");

  return {
    found: selectedWounds.length > 0,
    wounds: selectedWounds,
    closedSkin,
    enhanced,
    isVeryPoor,
    meanLum: Math.round(meanLum),
    lapVar: Math.round(lapVar),
    fallbackReason,
  };
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "preload") {
      await ensureLoaded();
      self.postMessage({ type: "preload-done" });
    } else if (msg.type === "detect") {
      const result = await runDetection(msg.payload);
      const transfers = [result.closedSkin.buffer];
      for (const w of result.wounds) {
        if (w.mask) transfers.push(w.mask.buffer);
      }
      self.postMessage({ type: "detect-done", result }, transfers);
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err && err.message ? err.message : String(err),
    });
  }
};
