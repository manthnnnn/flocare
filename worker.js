/**
 * FlocCare Web Worker — MobileSAM Neural Network Inference (ONNX Runtime Web WASM)
 *
 * Implements the exact pipeline:
 * 1. Preload & cache MobileSAM ONNX models once on startup
 * 2. CLAHE on CIE L* + 5x5 bilateral denoise for dark/blurry/low-contrast photos
 * 3. Lab redness map + morphological closing to identify candidate wound regions
 * 4. Multi-point + negative-point + bounding-box MobileSAM prompting (2 point sets per region)
 * 5. Mask verification against the redness map (rejects wrist creases & healthy skin)
 * 6. Full-extent hysteresis + morphological closing Lab fallback (if MobileSAM finds nothing)
 * 7. Per-wound CIE Lab median skin sampling + fragment/partial-coverage diagnostics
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

// ---------- Color Conversions ----------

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

function labOpenCVToRgb(Lcv, acv, bcv) {
  const L = Lcv / 2.55;
  const a = acv - 128;
  const b = bcv - 128;

  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;

  const invf = (t) => (t > 0.2068965 ? t * t * t : (t - 16 / 116) / 7.787);
  const x = invf(fx) * 0.95047;
  const y = invf(fy) * 1.0;
  const z = invf(fz) * 1.08883;

  let sr = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  let sg = x * -0.969266 + y * 1.8760108 + z * 0.041556;
  let sb = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;

  const gamma = (u) => {
    const c = Math.max(0, Math.min(1, u));
    return c > 0.0031308 ? 1.055 * Math.pow(c, 1 / 2.4) - 0.055 : 12.92 * c;
  };
  return [
    Math.round(gamma(sr) * 255),
    Math.round(gamma(sg) * 255),
    Math.round(gamma(sb) * 255),
  ];
}

// ---------- Enhancement: 5x5 Bilateral Denoise + CLAHE on L* Channel ----------

function applyClaheOnL(labL, w, h, grid = 4, clipLimit = 2.4) {
  const nPix = w * h;
  const tileW = Math.ceil(w / grid);
  const tileH = Math.ceil(h / grid);
  const cdfs = [];

  for (let ty = 0; ty < grid; ty++) {
    const rowCdfs = [];
    for (let tx = 0; tx < grid; tx++) {
      const hist = new Float32Array(256);
      const x0 = tx * tileW;
      const x1 = Math.min(w, x0 + tileW);
      const y0 = ty * tileH;
      const y1 = Math.min(h, y0 + tileH);
      const count = Math.max(1, (x1 - x0) * (y1 - y0));

      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const bin = Math.min(255, Math.max(0, Math.round(labL[y * w + x])));
          hist[bin]++;
        }
      }

      // Clip histogram and redistribute excess uniformly
      const maxBin = Math.max(1, (clipLimit * count) / 256);
      let excess = 0;
      for (let b = 0; b < 256; b++) {
        if (hist[b] > maxBin) {
          excess += hist[b] - maxBin;
          hist[b] = maxBin;
        }
      }
      const add = excess / 256;
      const cdf = new Float32Array(256);
      let cum = 0;
      for (let b = 0; b < 256; b++) {
        cum += hist[b] + add;
        cdf[b] = (cum / count) * 255;
      }
      rowCdfs.push(cdf);
    }
    cdfs.push(rowCdfs);
  }

  // Bilinear tile interpolation
  const outL = new Float32Array(nPix);
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) / tileH - 0.5;
    const ty0 = Math.max(0, Math.min(grid - 1, Math.floor(fy)));
    const ty1 = Math.min(grid - 1, ty0 + 1);
    const wy = Math.max(0, Math.min(1, fy - ty0));
    for (let x = 0; x < w; x++) {
      const fx = (x + 0.5) / tileW - 0.5;
      const tx0 = Math.max(0, Math.min(grid - 1, Math.floor(fx)));
      const tx1 = Math.min(grid - 1, tx0 + 1);
      const wx = Math.max(0, Math.min(1, fx - tx0));
      const bin = Math.min(255, Math.max(0, Math.round(labL[y * w + x])));

      const v00 = cdfs[ty0][tx0][bin];
      const v10 = cdfs[ty0][tx1][bin];
      const v01 = cdfs[ty1][tx0][bin];
      const v11 = cdfs[ty1][tx1][bin];
      outL[y * w + x] =
        (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy;
    }
  }
  return outL;
}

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

  let lapSum = 0, lapSq = 0, lapCnt = 0;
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

  const sortedLum = Float32Array.from(lum).sort();
  const dynRange = sortedLum[Math.floor(0.98 * (nPix - 1))] - sortedLum[Math.floor(0.02 * (nPix - 1))];

  const needsEnhance = meanLum < 118 || dynRange < 115 || lapVar < 95;
  const isVeryPoor = meanLum < 20 || lapVar < 10;

  if (!needsEnhance) {
    return { detRGBA: rgba, enhanced: false, isVeryPoor, meanLum, lapVar };
  }

  // Step 1: 5x5 edge-preserving bilateral denoise
  const denoised = new Uint8ClampedArray(rgba.length);
  const inv2SigmaC = -1 / (2 * 26 * 26);
  const inv2SigmaS = -1 / (2 * 2.0 * 2.0);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const cr = rgba[idx], cg = rgba[idx + 1], cb = rgba[idx + 2];
      let sr = 0, sg = 0, sb = 0, sw = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const ny = Math.min(h - 1, Math.max(0, y + dy));
        for (let dx = -2; dx <= 2; dx++) {
          const nx = Math.min(w - 1, Math.max(0, x + dx));
          const nIdx = (ny * w + nx) * 4;
          const dc2 = (rgba[nIdx] - cr) ** 2 + (rgba[nIdx + 1] - cg) ** 2 + (rgba[nIdx + 2] - cb) ** 2;
          const wt = Math.exp(dc2 * inv2SigmaC + (dx * dx + dy * dy) * inv2SigmaS);
          sr += rgba[nIdx] * wt;
          sg += rgba[nIdx + 1] * wt;
          sb += rgba[nIdx + 2] * wt;
          sw += wt;
        }
      }
      denoised[idx] = Math.round(sr / sw);
      denoised[idx + 1] = Math.round(sg / sw);
      denoised[idx + 2] = Math.round(sb / sw);
      denoised[idx + 3] = 255;
    }
  }

  // Step 2: CLAHE on Lab L* channel + gentle a* redness clarity boost on dark frames
  const lArr = new Float32Array(nPix);
  const aArr = new Float32Array(nPix);
  const bArr = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    const [L, A, B] = rgbToLabOpenCV(denoised[i * 4], denoised[i * 4 + 1], denoised[i * 4 + 2]);
    lArr[i] = L;
    aArr[i] = A;
    bArr[i] = B;
  }

  const claheL = applyClaheOnL(lArr, w, h, 4, 2.3);
  const out = new Uint8ClampedArray(rgba.length);
  const gammaBoost = meanLum < 90 ? 0.85 : 0.96;

  for (let i = 0; i < nPix; i++) {
    // Blend 65% CLAHE L* + 35% original L* with mild brightness lift for dark photos
    const blendedL = Math.min(252, Math.pow((0.65 * claheL[i] + 0.35 * lArr[i]) / 255, gammaBoost) * 255);
    const [r, g, b] = labOpenCVToRgb(blendedL, aArr[i], bArr[i]);
    out[i * 4] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = 255;
  }

  return { detRGBA: out, enhanced: true, isVeryPoor, meanLum, lapVar };
}

// ---------- Morphological & Component Utilities ----------

function boxBlur2D(src, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0, cnt = 0;
    for (let x = 0; x <= Math.min(radius, w - 1); x++) { sum += src[row + x]; cnt++; }
    for (let x = 0; x < w; x++) {
      tmp[row + x] = sum / cnt;
      if (x + radius + 1 < w) { sum += src[row + x + radius + 1]; cnt++; }
      if (x - radius >= 0) { sum -= src[row + x - radius]; cnt--; }
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0, cnt = 0;
    for (let y = 0; y <= Math.min(radius, h - 1); y++) { sum += tmp[y * w + x]; cnt++; }
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = sum / cnt;
      if (y + radius + 1 < h) { sum += tmp[(y + radius + 1) * w + x]; cnt++; }
      if (y - radius >= 0) { sum -= tmp[(y - radius) * w + x]; cnt--; }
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

function erodeBox(mask, w, h, radius) {
  const f = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) f[i] = mask[i] ? 1 : 0;
  const b = boxBlur2D(f, w, h, radius);
  const out = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    if (b[i] >= 0.999) out[i] = 1;
  }
  return out;
}

function closeMorph(mask, w, h, radius) {
  return erodeBox(dilateBox(mask, w, h, radius), w, h, radius);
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
      let minX = w, maxX = -1, minY = h, maxY = -1;
      for (const idx of indices) {
        cm[idx] = 1;
        const x = idx % w;
        const y = (idx - x) / w;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
      comps.push({
        area: indices.length,
        mask: cm,
        bbox: [minX, minY, maxX - minX + 1, maxY - minY + 1],
      });
    }
  }
  comps.sort((a, b) => b.area - a.area);
  return comps;
}

function keepMainComponents(mask, w, h, mergeRadius = 16) {
  const comps = splitDistinctComponents(mask, w, h, 8);
  if (!comps.length) return new Uint8Array(w * h);

  const mainMask = comps[0].mask;
  const nearMain = dilateBox(mainMask, w, h, mergeRadius);
  const out = new Uint8Array(mainMask);
  for (let c = 1; c < comps.length; c++) {
    if (comps[c].area < Math.max(10, comps[0].area * 0.04)) continue;
    let touches = false;
    for (let i = 0; i < w * h; i++) {
      if (comps[c].mask[i] && nearMain[i]) { touches = true; break; }
    }
    if (touches) {
      for (let i = 0; i < w * h; i++) {
        if (comps[c].mask[i]) out[i] = 1;
      }
    }
  }
  return out;
}

function computeOrientedGeometry(mask, w, h) {
  const xs = [], ys = [];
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

  let angleDeg = (angleRad * 180) / Math.PI;
  if (angleDeg > 90) angleDeg -= 180;
  if (angleDeg <= -90) angleDeg += 180;

  return {
    bbox: [minX, minY, maxX - minX + 1, maxY - minY + 1],
    center: [meanX, meanY],
    boxCenter: [boxCenterX, boxCenterY],
    angleDeg,
    woundLength: maxMaj - minMaj + 1,
    woundWidth: maxMin - minMin + 1,
  };
}

function sampleRingMedianSkinRGB(origRGBA, mask, closedSkin, redMap, w, h) {
  /**
   * Sample healthy skin from a ring around the wound (excluding wound, redness halo,
   * and dark shadows/purple bruising on uneven arms) and take the MEDIAN in CIE Lab space.
   */
  const outer = dilateBox(mask, w, h, 38);
  const inner = dilateBox(mask, w, h, 6);
  const samples = [];

  for (let i = 0; i < w * h; i++) {
    if (!outer[i] || inner[i] || !closedSkin[i]) continue;
    if (redMap[i] >= 3.5) continue;
    const [L, A, B] = rgbToLabOpenCV(origRGBA[i * 4], origRGBA[i * 4 + 1], origRGBA[i * 4 + 2]);
    if (L < 24) continue;
    samples.push({ L, A, B });
  }

  if (samples.length < 25) {
    const wider = dilateBox(mask, w, h, 52);
    for (let i = 0; i < w * h; i++) {
      if (!wider[i] || mask[i] || !closedSkin[i] || redMap[i] >= 4.5) continue;
      const [L, A, B] = rgbToLabOpenCV(origRGBA[i * 4], origRGBA[i * 4 + 1], origRGBA[i * 4 + 2]);
      if (L < 22) continue;
      samples.push({ L, A, B });
    }
  }

  if (samples.length === 0) return [180, 140, 110];

  // Only exclude dark bruise/shadow outliers when luminance spread is wide (uneven/bruised medium arms),
  // never on uniform genuinely dark skin or dim/blurry dark photos.
  const lSorted = samples.map((s) => s.L).sort((x, y) => x - y);
  const n = lSorted.length;
  const l25 = lSorted[Math.floor((n - 1) * 0.25)];
  const l75 = lSorted[Math.floor((n - 1) * 0.75)];
  const l85 = lSorted[Math.floor((n - 1) * 0.85)];
  let filtered = samples;
  if (l85 - l25 >= 60 && l75 >= 145) {
    const minKeepL = Math.max(110, l75 - 24);
    const clean = samples.filter((s) => s.L >= minKeepL && s.A <= s.B + 2);
    if (clean.length >= 16) filtered = clean;
  }

  const ls = filtered.map((s) => s.L).sort((x, y) => x - y);
  const as = filtered.map((s) => s.A).sort((x, y) => x - y);
  const bs = filtered.map((s) => s.B).sort((x, y) => x - y);
  const mid = Math.floor(ls.length / 2);
  return labOpenCVToRgb(ls[mid], as[mid], bs[mid]);
}

function buildWoundRecord(mask, confidence, method, w, h, origRGBA, closedSkin, redMap) {
  let area = 0;
  for (let i = 0; i < w * h; i++) area += mask[i];
  if (area < 16) return null;

  const geom = computeOrientedGeometry(mask, w, h);
  if (geom.woundLength / Math.max(geom.woundWidth, 1) < 1.30) {
    let skinPts = 0;
    for (let i = 0; i < w * h; i++) skinPts += closedSkin[i];
    if (skinPts > 200) {
      const skinGeom = computeOrientedGeometry(closedSkin, w, h);
      geom.angleDeg = skinGeom.angleDeg;
    }
  }

  const skinRGB = sampleRingMedianSkinRGB(origRGBA, mask, closedSkin, redMap, w, h);

  return {
    mask,
    skinRGB,
    confidence,
    method,
    ...geom,
  };
}

// ---------- Candidate Redness Regions & Multi-Point/Box Prompt Generation ----------

function buildCandidateRedRegions(redMap, closedSkin, labL, labA, w, h) {
  const nPix = w * h;
  const nearSkin = dilateBox(closedSkin, w, h, 8);
  // Hysteresis region growing: allow bright red edge wounds touching arm borders (nearSkin + high labA),
  // keep grow at 3.6 so cut_7 thumb & laseration_4 bruises never merge into the wound.
  const grown = new Uint8Array(nPix);
  const stack = new Int32Array(nPix);
  let top = 0;
  for (let i = 0; i < nPix; i++) {
    const onArmOrBorder = closedSkin[i] || (nearSkin[i] && labA[i] >= 145 && labL[i] >= 35);
    if (onArmOrBorder && redMap[i] >= 7.8 && labL[i] >= 18) {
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
        const canGrowSkin = closedSkin[nIdx] || (nearSkin[nIdx] && labA[nIdx] >= 138);
        if (!grown[nIdx] && canGrowSkin && redMap[nIdx] >= 3.6 && labL[nIdx] >= 18) {
          grown[nIdx] = 1;
          stack[top++] = nIdx;
        }
      }
    }
  }

  // Morphological closing (radius=7) bridges small gaps without flooding unrelated regions
  const closed = closeMorph(grown, w, h, 7);
  const comps = splitDistinctComponents(closed, w, h, Math.max(35, Math.floor(0.0004 * nPix)));

  // Reject skinny full-width edge strips & huge limb sweeps while preserving large abrasions & edge wounds
  const perimeter = 2 * (w + h);
  const valid = [];
  for (const c of comps) {
    if (c.area > 0.28 * nPix) continue;
    const [cx0, cy0, cw, ch] = c.bbox;
    let edgePx = 0;
    for (let x = 0; x < w; x++) edgePx += c.mask[x] + c.mask[(h - 1) * w + x];
    for (let y = 0; y < h; y++) edgePx += c.mask[y * w] + c.mask[y * w + (w - 1)];
    if (edgePx / perimeter > 0.16) continue;

    let maxRed = 0, sumRed = 0, redCnt = 0, skinOverlap = 0;
    for (let i = 0; i < nPix; i++) {
      if (c.mask[i]) {
        if (closedSkin[i] || nearSkin[i]) skinOverlap++;
        if (grown[i]) {
          if (redMap[i] > maxRed) maxRed = redMap[i];
          sumRed += redMap[i];
          redCnt++;
        }
      }
    }
    if (skinOverlap / Math.max(1, c.area) < 0.25) continue;
    if (redCnt < 18 || maxRed < 10.2) continue;
    const meanRed = sumRed / redCnt;

    const spansHorizBoth = cx0 <= 2 && cx0 + cw >= w - 3;
    const spansVertBoth = cy0 <= 2 && cy0 + ch >= h - 3;
    const wideEdgeBand = (cy0 <= 2 || cy0 + ch >= h - 3) && cw >= 0.48 * w && ch < 0.14 * h && meanRed < 6.5;
    const tallEdgeBand = (cx0 <= 2 || cx0 + cw >= w - 3) && ch >= 0.48 * h && cw < 0.14 * w && meanRed < 6.5;
    if (spansHorizBoth || spansVertBoth || wideEdgeBand || tallEdgeBand) continue;

    const geom = computeOrientedGeometry(c.mask, w, h);
    valid.push({
      ...c,
      geom,
      maxRed,
      meanRed,
      strength: sumRed,
    });
  }

  valid.sort(
    (a, b) =>
      b.strength * (1 + 0.22 * b.meanRed + 0.06 * b.maxRed) -
      a.strength * (1 + 0.22 * a.meanRed + 0.06 * a.maxRed)
  );

  // Merge collinear fragments of the same long blurry/dark scrape or burn bed BEFORE SAM prompting
  const collinearMerged = [];
  for (const c of valid) {
    let absorbed = false;
    const rA = (c.geom.angleDeg * Math.PI) / 180;
    const uxA = Math.cos(rA), uyA = Math.sin(rA);
    for (let j = 0; j < collinearMerged.length; j++) {
      const m = collinearMerged[j];
      if (c.meanRed < 4.6 || m.meanRed < 4.6) continue;
      const [ax, ay, aw, ah] = c.bbox;
      const [bx, by, bw, bh] = m.bbox;
      const gap = 22;
      const closeBox = !(ax + aw + gap < bx || bx + bw + gap < ax || ay + ah + gap < by || by + bh + gap < ay);
      if (!closeBox) continue;

      const dx = c.geom.boxCenter[0] - m.geom.boxCenter[0];
      const dy = c.geom.boxCenter[1] - m.geom.boxCenter[1];
      const dist = Math.hypot(dx, dy);
      const rB = (m.geom.angleDeg * Math.PI) / 180;
      const uxB = Math.cos(rB), uyB = Math.sin(rB);
      const alongA = dist > 1 ? Math.abs(dx * uxA + dy * uyA) / dist : 1;
      const alongB = dist > 1 ? Math.abs(dx * uxB + dy * uyB) / dist : 1;
      let angDiff = Math.abs(c.geom.angleDeg - m.geom.angleDeg);
      if (angDiff > 90) angDiff = 180 - angDiff;
      const sameElongatedAxis =
        Math.max(alongA, alongB) >= 0.91 &&
        angDiff < 18 &&
        Math.max(m.geom.woundLength, c.geom.woundLength) >= 35 &&
        Math.max(m.geom.woundWidth, c.geom.woundWidth) <= 46;
      if (sameElongatedAxis) {
        const um = new Uint8Array(nPix);
        for (let i = 0; i < nPix; i++) if (m.mask[i] || c.mask[i]) um[i] = 1;
        const cu = closeMorph(um, w, h, 8);
        let minX = w, maxX = -1, minY = h, maxY = -1, area = 0, sR = 0, rC = 0, mxR = Math.max(m.maxRed, c.maxRed);
        for (let i = 0; i < nPix; i++) {
          if (cu[i]) {
            area++;
            const x = i % w, y = (i - x) / w;
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (grown[i]) { sR += redMap[i]; rC++; }
          }
        }
        collinearMerged[j] = {
          area,
          mask: cu,
          bbox: [minX, minY, maxX - minX + 1, maxY - minY + 1],
          geom: computeOrientedGeometry(cu, w, h),
          maxRed: mxR,
          meanRed: rC > 0 ? sR / rC : m.meanRed,
          strength: m.strength + c.strength,
        };
        absorbed = true;
        break;
      }
    }
    if (!absorbed) collinearMerged.push(c);
  }

  // Secondary region filter: keep genuine 2nd wounds and compact bright edge wounds while dropping edge noise
  const filtered = [];
  for (const c of collinearMerged) {
    if (filtered.length === 0) {
      filtered.push(c);
      continue;
    }
    if (filtered.length >= 4) break;
    const [cx0, cy0, cw, ch] = c.bbox;
    const touchesFrameEdge = cx0 <= 1 || cy0 <= 1 || cx0 + cw >= w - 1 || cy0 + ch >= h - 1;
    const hugsMarginSliver =
      ((cy0 <= 1 || cy0 + ch >= h - 2) && ch < 0.14 * h) ||
      ((cx0 <= 1 || cx0 + cw >= w - 2) && cw < 0.14 * w);
    const genuineEdgeWound = touchesFrameEdge && !hugsMarginSliver && c.maxRed >= 15.5 && c.meanRed >= 3.8;
    if ((touchesFrameEdge && !genuineEdgeWound) || c.area < Math.max(45, 0.0008 * nPix)) continue;
    if (filtered[0].maxRed >= 30.0 && c.maxRed < 15.2) continue;
    const minMeanRed = c.maxRed >= 16.5 ? 3.8 : 5.3;
    if (c.maxRed < 12.2 || c.meanRed < minMeanRed || c.strength < filtered[0].strength * 0.015) continue;
    filtered.push(c);
  }
  return { regions: filtered, grown, nearSkin };
}

function detectFaintSecondarySpots(redMap, closedSkin, labL, finalWounds, w, h) {
  const nPix = w * h;
  const covered = new Uint8Array(nPix);
  for (const wd of finalWounds) {
    for (let i = 0; i < nPix; i++) if (wd.mask[i]) covered[i] = 1;
  }
  const nearCovered = dilateBox(covered, w, h, 14);

  const grown = new Uint8Array(nPix);
  const stack = new Int32Array(nPix);
  let top = 0;
  for (let i = 0; i < nPix; i++) {
    if (!nearCovered[i] && closedSkin[i] && redMap[i] >= 5.2 && labL[i] >= 20) {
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
        if (!grown[nIdx] && !nearCovered[nIdx] && closedSkin[nIdx] && redMap[nIdx] >= 3.2) {
          grown[nIdx] = 1;
          stack[top++] = nIdx;
        }
      }
    }
  }

  const comps = splitDistinctComponents(closeMorph(grown, w, h, 4), w, h, 140);
  const spots = [];
  for (const c of comps) {
    if (c.area > 0.12 * nPix) continue;
    const [cx0, cy0, cw, ch] = c.bbox;
    if (cw > 0.55 * w && ch > 0.45 * h) continue;
    if (cx0 <= 2 || cy0 <= 2 || cx0 + cw >= w - 2 || cy0 + ch >= h - 2) continue;
    let maxRed = 0, sumRed = 0, cnt = 0;
    for (let i = 0; i < nPix; i++) {
      if (c.mask[i] && grown[i]) {
        if (redMap[i] > maxRed) maxRed = redMap[i];
        sumRed += redMap[i];
        cnt++;
      }
    }
    const meanRed = cnt > 0 ? sumRed / cnt : 0;
    if (cnt < 90 || maxRed < 7.2 || meanRed < 4.0) continue;
    const geom = computeOrientedGeometry(c.mask, w, h);
    spots.push({
      bbox: c.bbox,
      boxCenter: geom.boxCenter,
      woundLength: geom.woundLength,
      woundWidth: geom.woundWidth,
      maxRed: Number(maxRed.toFixed(1)),
      area: c.area,
    });
  }
  spots.sort((a, b) => b.area - a.area);
  return spots.slice(0, 2);
}

function samplePromptsForRegion(region, redMap, closedSkin, w, h) {
  const [bx, by, bw, bh] = region.bbox;
  // Use the FULL region bounding box so MobileSAM sees both ends of long scrapes & burn beds
  const pad = Math.max(6, Math.round(0.08 * Math.max(bw, bh)));
  const x0 = Math.max(0, bx - pad);
  const y0 = Math.max(0, by - pad);
  const x1 = Math.min(w - 1, bx + bw - 1 + pad);
  const y1 = Math.min(h - 1, by + bh - 1 + pad);

  // Collect pixels inside region sorted by redness strength
  const pts = [];
  for (let y = by; y < by + bh; y++) {
    for (let x = bx; x < bx + bw; x++) {
      const idx = y * w + x;
      if (region.mask[idx] && redMap[idx] >= 3.4) {
        pts.push({ x, y, r: redMap[idx] });
      }
    }
  }
  pts.sort((a, b) => b.r - a.r);

  // Pick up to 5 well-spread positive points spanning the full length of the region
  const posPts = [];
  const minSep = Math.max(8, Math.floor(0.18 * Math.max(bw, bh)));
  for (const p of pts) {
    if (posPts.length >= 5) break;
    const far = posPts.every((q) => (q.x - p.x) ** 2 + (q.y - p.y) ** 2 >= minSep ** 2);
    if (far) posPts.push(p);
  }
  if (posPts.length === 0 && pts.length > 0) posPts.push(pts[0]);

  // Sample 2 negative points on healthy skin outside region
  const outer = dilateBox(region.mask, w, h, 22);
  const inner = dilateBox(region.mask, w, h, 9);
  const negCandidates = [];
  for (let y = Math.max(0, by - 22); y < Math.min(h, by + bh + 22); y += 3) {
    for (let x = Math.max(0, bx - 22); x < Math.min(w, bx + bw + 22); x += 3) {
      const idx = y * w + x;
      if (outer[idx] && !inner[idx] && closedSkin[idx] && redMap[idx] < 3.0) {
        negCandidates.push({ x, y });
      }
    }
  }
  const negPts = [];
  if (negCandidates.length > 0) {
    negPts.push(negCandidates[0]);
    if (negCandidates.length > 1) negPts.push(negCandidates[Math.floor(negCandidates.length / 2)]);
  }

  return { posPts, negPts, box: [x0, y0, x1, y1] };
}

async function runDecoderPrompt(embeddings, pointList, samScale, w, h) {
  // pointList: [{x, y, label}]
  const n = pointList.length;
  const coords = new Float32Array(n * 2);
  const labels = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    coords[i * 2] = pointList[i].x * samScale;
    coords[i * 2 + 1] = pointList[i].y * samScale;
    labels[i] = pointList[i].label;
  }

  const decOut = await decoderSession.run({
    image_embeddings: embeddings,
    point_coords: new ort.Tensor("float32", coords, [1, n, 2]),
    point_labels: new ort.Tensor("float32", labels, [1, n]),
    mask_input: new ort.Tensor("float32", new Float32Array(256 * 256), [1, 1, 256, 256]),
    has_mask_input: new ort.Tensor("float32", new Float32Array([0]), [1]),
    orig_im_size: new ort.Tensor("float32", new Float32Array([h, w]), [2]),
  });

  return {
    masks: decOut.masks.data,
    numMasks: decOut.masks.dims[1],
    ious: decOut.iou_predictions.data,
  };
}

// ---------- Main Multi-Wound Detection Routine ----------

async function runDetection({ workRGBA, w, h, samScale, encW, encH }) {
  await ensureLoaded();

  const nPix = w * h;
  postProgress("detect-progress", 6, "Reading photo & checking clarity…");
  const { detRGBA, enhanced, isVeryPoor, meanLum, lapVar } = assessAndEnhanceImage(workRGBA, w, h);

  postProgress(
    "detect-progress",
    14,
    enhanced
      ? "Enhanced dark/blurry photo (CLAHE + bilateral); building redness map…"
      : "Building CIE Lab redness & skin maps…"
  );

  const skinMask = new Uint8Array(nPix);
  const labL = new Float32Array(nPix);
  const labA = new Float32Array(nPix);
  const labB = new Float32Array(nPix);

  for (let i = 0; i < nPix; i++) {
    const r = detRGBA[i * 4];
    const g = detRGBA[i * 4 + 1];
    const b = detRGBA[i * 4 + 2];

    const [yy, cr, cb] = rgbToYCrCb(r, g, b);
    const hh = rgbToHsvHue180(r, g, b);
    skinMask[i] =
      yy > 32 && cr >= 123 && cr <= 198 && cb >= 62 && cb <= 146 &&
      (cr - cb >= (yy > 95 ? 5 : 2) || (yy > 228 && r >= g && cr >= 126 && cr - cb >= 1)) &&
      (hh <= 30 || hh >= 160)
        ? 1
        : 0;

    const [L, A, B] = rgbToLabOpenCV(r, g, b);
    labL[i] = L;
    labA[i] = A;
    labB[i] = B;
  }

  const closedSkin = closeMorph(skinMask, w, h, 3);
  // Compute overall arm baseline a* and (a* - b*) so large uniform scrapes (e.g. abrasions_55)
  // that adapt local box blurs upward still keep strong wound contrast without triggering on healthy arms.
  const skinASamples = [];
  const skinABSamples = [];
  for (let i = 0; i < nPix; i += 4) {
    if (closedSkin[i]) {
      skinASamples.push(labA[i]);
      skinABSamples.push(labA[i] - labB[i]);
    }
  }
  skinASamples.sort((x, y) => x - y);
  skinABSamples.sort((x, y) => x - y);
  const skinP40A = skinASamples.length > 0 ? skinASamples[Math.floor((skinASamples.length - 1) * 0.40)] : 138;
  const skinMedAB = skinABSamples.length > 0 ? skinABSamples[Math.floor((skinABSamples.length - 1) * 0.50)] : 0;

  // Skin-normalized baseline Lab a* so background pixels (labA~128) next to fingers/arm edges
  // never deflate baselineA and create false redness along healthy limb borders.
  const skinF = new Float32Array(nPix);
  const skinLabA = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    if (closedSkin[i]) {
      skinF[i] = 1;
      skinLabA[i] = labA[i];
    }
  }
  const sBlurA26 = boxBlur2D(skinLabA, w, h, 26);
  const sBlurW26 = boxBlur2D(skinF, w, h, 26);
  const sBlurA56 = boxBlur2D(skinLabA, w, h, 56);
  const sBlurW56 = boxBlur2D(skinF, w, h, 56);
  const localBlurA = boxBlur2D(labA, w, h, 26);
  const wideBlurA = boxBlur2D(labA, w, h, 56);
  const redMap = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    const b26 = sBlurW26[i] > 0.08 ? sBlurA26[i] / sBlurW26[i] : localBlurA[i];
    const b56 = sBlurW56[i] > 0.08 ? sBlurA56[i] / sBlurW56[i] : wideBlurA[i];
    const baselineA = 0.72 * b26 + 0.28 * b56;
    const localDiff = Math.max(0, labA[i] - baselineA);
    const abExcess = labA[i] - labB[i] - skinMedAB;
    const broadBonus =
      enhanced && closedSkin[i] && abExcess >= 12.5 && labA[i] - labB[i] >= 14.0 && labA[i] > skinP40A + 12.0
        ? 0.55 * (labA[i] - (skinP40A + 4.5))
        : 0;
    redMap[i] = Math.max(localDiff, broadBonus);
  }

  // Find candidate wound regions from morphologically closed Lab redness map (including edge wounds)
  const { regions, grown, nearSkin } = buildCandidateRedRegions(redMap, closedSkin, labL, labA, w, h);

  // If no genuine redness regions exist (e.g. healthy arm normal_48), skip heavy SAM inference cleanly
  if (regions.length === 0) {
    postProgress("detect-progress", 100, "No redness wound region found — healthy skin.");
    return {
      found: false,
      wounds: [],
      closedSkin,
      redMap,
      enhanced,
      isVeryPoor,
      meanLum,
      lapVar,
      partialCoverageWarning: false,
      partialCoverageReason: null,
      fallbackReason: null,
    };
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

  postProgress("detect-progress", 25, "Running MobileSAM neural encoder…");
  const encOut = await encoderSession.run({
    input_image: new ort.Tensor("float32", encFloat, [encH, encW, 3]),
  });
  const embeddings = encOut.image_embeddings;

  const selectedWounds = [];
  const acceptedRegs = [];
  const rejectedSecondaryFaint = [];
  let usedFallback = false;
  let fallbackReasons = [];
  const perimeterLen = 2 * (w + h);

  // Prompt MobileSAM per candidate redness region with TWO point/box sets and verify against redness map
  for (let rIdx = 0; rIdx < regions.length; rIdx++) {
    const reg = regions[rIdx];
    const pct = 55 + ((rIdx + 1) / regions.length) * 30;
    postProgress(
      "detect-progress",
      pct,
      `Running MobileSAM multi-point + box prompt (${rIdx + 1}/${regions.length})…`
    );

    const { posPts, negPts, box } = samplePromptsForRegion(reg, redMap, closedSkin, w, h);
    if (posPts.length === 0) continue;

    // Prompt Set A: Multi-point (up to 4) + negative skin points + bounding box
    const promptSetA = [
      ...posPts.map((p) => ({ x: p.x, y: p.y, label: 1 })),
      ...negPts.map((p) => ({ x: p.x, y: p.y, label: 0 })),
      { x: box[0], y: box[1], label: 2 },
      { x: box[2], y: box[3], label: 3 },
    ];

    // Prompt Set B: Top 2 peak points + bounding box (without negative constraints)
    const promptSetB = [
      ...posPts.slice(0, 2).map((p) => ({ x: p.x, y: p.y, label: 1 })),
      { x: box[0], y: box[1], label: 2 },
      { x: box[2], y: box[3], label: 3 },
    ];

    const decA = await runDecoderPrompt(embeddings, promptSetA, samScale, w, h);
    const decB = await runDecoderPrompt(embeddings, promptSetB, samScale, w, h);

    // Evaluate all 8 returned masks and pick the one overlapping the redness map best
    let bestSamMask = null;
    let bestSamScore = -1e9;
    let bestSamIou = 0;
    const dilatedReg = dilateBox(reg.mask, w, h, 14);

    for (const dec of [decA, decB]) {
      const [rbx, rby, rbw, rbh] = reg.bbox;
      const boxPad = Math.max(12, Math.round(0.12 * Math.max(rbw, rbh)));
      const pMinX = rbx - boxPad, pMaxX = rbx + rbw - 1 + boxPad;
      const pMinY = rby - boxPad, pMaxY = rby + rbh - 1 + boxPad;

      for (let mIdx = 0; mIdx < dec.numMasks; mIdx++) {
        const iou = dec.ious[mIdx];
        const offset = mIdx * nPix;
        let area = 0, edgePx = 0, redInside = 0, strongRedInside = 0, nonSkinClothPx = 0, interRed = 0, unionRed = 0, outsideBoxPx = 0, outsideRegPx = 0;
        const bin = new Uint8Array(nPix);

        for (let i = 0; i < nPix; i++) {
          const inM = dec.masks[offset + i] > 0;
          const inReg = reg.mask[i] > 0;
          if (inM) {
            bin[i] = 1;
            area++;
            if (redMap[i] >= 3.8) redInside++;
            if (redMap[i] >= 7.0) strongRedInside++;
            const da = labA[i] - 128;
            const db = labB[i] - 128;
            if (!closedSkin[i] && redMap[i] < 6.0 && (labB[i] < 126 || (Math.hypot(da, db) < 16 && labL[i] > 155))) {
              nonSkinClothPx++;
            }
            if (!dilatedReg[i]) outsideRegPx++;
            const px = i % w;
            const py = (i - px) / w;
            if (px < pMinX || px > pMaxX || py < pMinY || py > pMaxY) outsideBoxPx++;
          }
          if (inM && inReg) interRed++;
          if (inM || inReg) unionRed++;
        }

        const areaFrac = area / nPix;
        if (areaFrac < 0.0005 || areaFrac > 0.28) continue;
        // Reject bloated MobileSAM masks grabbing surrounding healthy skin, fingers, or wide pale scars
        if (nonSkinClothPx / Math.max(1, area) > 0.14) continue;
        if (strongRedInside / Math.max(1, area) < 0.16) continue;
        if (outsideBoxPx / Math.max(1, area) > 0.20) continue;
        if (area > 1.85 * Math.max(1, reg.area) && (interRed / Math.max(1, unionRed)) < 0.48) continue;

        let bMinX = w, bMaxX = -1, bMinY = h, bMaxY = -1;
        for (let i = 0; i < nPix; i++) {
          if (!bin[i]) continue;
          const bx = i % w, by = (i - bx) / w;
          if (bx < bMinX) bMinX = bx;
          if (bx > bMaxX) bMaxX = bx;
          if (by < bMinY) bMinY = by;
          if (by > bMaxY) bMaxY = by;
        }
        const bwM = bMaxX - bMinX + 1, bhM = bMaxY - bMinY + 1;
        if (
          (bMinX <= 2 && bMaxX >= w - 3) ||
          (bMinY <= 2 && bMaxY >= h - 3) ||
          ((bMinX <= 2 || bMaxX >= w - 3) && bwM >= 0.58 * w && bhM < 0.24 * h) ||
          ((bMinY <= 2 || bMaxY >= h - 3) && bhM >= 0.58 * h && bwM < 0.24 * w)
        ) continue;

        for (let x = 0; x < w; x++) edgePx += bin[x] + bin[(h - 1) * w + x];
        for (let y = 0; y < h; y++) edgePx += bin[y * w] + bin[y * w + (w - 1)];
        if (edgePx / perimeterLen > 0.16) continue;

        // Verify mask against redness map: reject healthy skin / crease / limb-spillover masks
        const redOverlapFrac = redInside / Math.max(1, area);
        const redIoU = unionRed > 0 ? interRed / unionRed : 0;
        const outsideRegFrac = outsideRegPx / Math.max(1, area);
        if (outsideRegFrac > 0.36 && redIoU < 0.42) continue;

        // Ring skin & contrast check (allow arm-border edge wounds with skin on one side >= 22%)
        const outer = dilateBox(bin, w, h, 14);
        let ringCnt = 0, ringSkin = 0, mA = 0, rA = 0;
        for (let i = 0; i < nPix; i++) {
          if (bin[i]) mA += labA[i];
          else if (outer[i]) {
            ringCnt++;
            if (closedSkin[i]) { ringSkin++; rA += labA[i]; }
          }
        }
        if (ringCnt < 20 || ringSkin < 18 || ringSkin / ringCnt < 0.22) continue;
        mA /= area;
        rA /= ringSkin;
        const deltaA = mA - rA;

        // Reject masks sitting on healthy skin/creases or low-confidence without strong redness
        const passesRed = (redOverlapFrac >= 0.36 && redIoU >= 0.24) || (redIoU >= 0.38 && redOverlapFrac >= 0.26);
        if (!passesRed || deltaA < 5.5) continue;
        if (iou < 0.70 && !(redOverlapFrac >= 0.58 && deltaA >= 10.0)) continue;

        const score = 16.0 * redIoU + 8.0 * redOverlapFrac + 0.8 * deltaA + 4.0 * iou - 12.0 * outsideRegFrac;
        if (score > bestSamScore) {
          bestSamScore = score;
          bestSamMask = bin;
          bestSamIou = iou;
        }
      }
    }

    if (bestSamMask) {
      // Extend MobileSAM mask across the full length of connected redness in reg.mask (helps long/blurry/burn wounds),
      // then trim non-red healthy skin lobes inside the mask so only the wound stays filled.
      let merged = new Uint8Array(bestSamMask);
      const nearSam = dilateBox(bestSamMask, w, h, 28);
      for (let i = 0; i < nPix; i++) {
        if (!merged[i] && reg.mask[i] && nearSam[i] && (grown[i] || redMap[i] >= 3.2)) {
          merged[i] = 1;
        }
      }
      const redCore = new Uint8Array(nPix);
      for (let i = 0; i < nPix; i++) {
        if (merged[i] && (redMap[i] >= 3.8 || (reg.mask[i] && redMap[i] >= 3.4))) {
          redCore[i] = 1;
        }
      }
      const closedRed = closeMorph(redCore, w, h, 4);
      for (let i = 0; i < nPix; i++) {
        if (merged[i] && !closedRed[i]) merged[i] = 0;
      }
      merged = keepMainComponents(merged, w, h, 14);

      const rec = buildWoundRecord(
        merged,
        bestSamIou,
        "MobileSAM (ViT-Tiny WASM)",
        w,
        h,
        workRGBA,
        closedSkin,
        redMap
      );
      if (rec) {
        selectedWounds.push(rec);
        acceptedRegs.push(reg);
      }
    } else if (rIdx === 0 || selectedWounds.length === 0 || (reg.maxRed >= 14.5 && reg.meanRed >= 5.0) || (reg.maxRed >= 16.5 && reg.meanRed >= 3.8)) {
      // Full-extent closed + dilated Lab fallback covering full wound length on dark/blurry photos
      postProgress("detect-progress", pct, `Running Lab region-growing fallback (${rIdx + 1}/${regions.length})…`);
      const fbMask = dilateBox(closeMorph(reg.mask, w, h, 9), w, h, 4);
      const rec = buildWoundRecord(
        fbMask,
        null,
        "Lab Region-Growing Fallback",
        w,
        h,
        workRGBA,
        closedSkin,
        redMap
      );
      if (rec) {
        selectedWounds.push(rec);
        acceptedRegs.push(reg);
        usedFallback = true;
        fallbackReasons.push(
          `Region ${rIdx + 1}: MobileSAM mask failed redness/IoU verification; closed & dilated Lab fallback used`
        );
      }
    } else {
      const geom = computeOrientedGeometry(reg.mask, w, h);
      rejectedSecondaryFaint.push({
        bbox: reg.bbox,
        boxCenter: geom.boxCenter,
        woundLength: geom.woundLength,
        woundWidth: geom.woundWidth,
        maxRed: Number(reg.maxRed.toFixed(1)),
        area: reg.area,
      });
    }
  }

  // Merge any two resulting wounds that are close/collinear fragments of the same long wound
  const finalWounds = [];
  for (const wd of selectedWounds) {
    let mergedIntoExisting = false;
    for (let j = 0; j < finalWounds.length; j++) {
      const ex = finalWounds[j];
      const [ax, ay, aw, ah] = wd.bbox;
      const [bx, by, bw, bh] = ex.bbox;
      const gap = 6;
      const closeBox = !(ax + aw + gap < bx || bx + bw + gap < ax || ay + ah + gap < by || by + bh + gap < ay);
      if (closeBox && Math.abs(wd.angleDeg - ex.angleDeg) < 30) {
        const unionMask = new Uint8Array(nPix);
        for (let i = 0; i < nPix; i++) {
          if (wd.mask[i] || ex.mask[i]) unionMask[i] = 1;
        }
        const closedUnion = closeMorph(unionMask, w, h, 8);
        const rec = buildWoundRecord(
          closedUnion,
          ex.confidence !== null && wd.confidence !== null ? Math.min(ex.confidence, wd.confidence) : null,
          ex.method === wd.method ? ex.method : "MobileSAM + Lab Fallback",
          w,
          h,
          workRGBA,
          closedSkin,
          redMap
        );
        if (rec) finalWounds[j] = rec;
        mergedIntoExisting = true;
        break;
      }
    }
    if (!mergedIntoExisting) finalWounds.push(wd);
  }

  const candidateUnion = new Uint8Array(nPix);
  for (const wObj of finalWounds) {
    for (let i = 0; i < nPix; i++) if (wObj.mask[i]) candidateUnion[i] = 1;
  }

  // Truthful self-check audit mask: checks detected wounds + 22px adjacent strong redness
  // PLUS any unplastered high-redness secondary fragments so missing wound parts never report 0.
  const auditReach = dilateBox(candidateUnion, w, h, 22);
  const auditRedMask = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) {
    const r = detRGBA[i * 4];
    const g = detRGBA[i * 4 + 1];
    if ((closedSkin[i] || nearSkin[i]) && auditReach[i] && redMap[i] >= 7.2 && r - g >= 12) {
      auditRedMask[i] = 1;
    }
  }
  for (const rObj of regions) {
    if (rObj.maxRed < 12.0 || rObj.meanRed < 5.2) continue;
    for (let i = 0; i < nPix; i++) {
      if (rObj.mask[i] && redMap[i] >= 7.5 && detRGBA[i * 4] - detRGBA[i * 4 + 1] >= 12) {
        auditRedMask[i] = 1;
      }
    }
  }

  const faintSpots = [
    ...rejectedSecondaryFaint,
    ...detectFaintSecondarySpots(redMap, closedSkin, labL, finalWounds, w, h),
  ].slice(0, 3);

  postProgress("detect-progress", 94, "Placing skin-matched band-aid(s) & checking coverage…");

  return {
    found: finalWounds.length > 0,
    wounds: finalWounds,
    faintSpots,
    closedSkin,
    redMap,
    candidateUnion,
    auditRedMask,
    enhanced,
    isVeryPoor,
    meanLum: Math.round(meanLum),
    lapVar: Math.round(lapVar),
    fallbackReason: usedFallback ? fallbackReasons.join("; ") : null,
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
      const transfers = [result.closedSkin.buffer, result.redMap.buffer];
      if (result.candidateUnion) transfers.push(result.candidateUnion.buffer);
      if (result.auditRedMask) transfers.push(result.auditRedMask.buffer);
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
