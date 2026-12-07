/**
 * FlocCare Web Worker — MobileSAM Neural Network Inference (ONNX Runtime Web WASM)
 *
 * Runs model preloading, MobileSAM image encoding, prompt decoding, mask tightening,
 * and PCA orientation math off the main thread so the browser UI never freezes.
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
  // Check browser Cache API first so repeat visits load instantly
  if ("caches" in self) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        postProgress("preload-progress", basePct + spanPct, `Loaded cached ${label}`);
        return await cached.arrayBuffer();
      }
    } catch (_) {
      // Ignore cache read issues in restricted contexts
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} while fetching ${label}`);
  }

  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !total) {
    const buf = await resp.arrayBuffer();
    if ("caches" in self) {
      try {
        const cache = await caches.open(MODEL_CACHE_NAME);
        await cache.put(url, new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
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
        new Response(full.buffer.slice(0), {
          headers: { "Content-Type": "application/octet-stream" },
        })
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

    postProgress("preload-progress", 88, "Initializing MobileSAM WebAssembly sessions...");
    encoderSession = await ort.InferenceSession.create(encBuf, {
      executionProviders: ["wasm"],
    });
    postProgress("preload-progress", 95, "Initializing mask decoder...");
    decoderSession = await ort.InferenceSession.create(decBuf, {
      executionProviders: ["wasm"],
    });
    postProgress("preload-progress", 100, "MobileSAM ready (cached in browser).");
  })();

  try {
    await preloadPromise;
  } catch (err) {
    preloadPromise = null;
    throw err;
  }
}

// ---------- Fast Pixel & Color Math (matching OpenCV YCrCb / HSV / CIE Lab) ----------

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

  // Keep the primary component plus any minor sub-blobs close to it (e.g. slightly broken cut tail)
  const mainOnly = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) {
    if (labels[i] === bestLabel) mainOnly[i] = 1;
  }
  const nearMain = dilateBox(mainOnly, w, h, mergeRadius);
  const keepLabel = new Uint8Array(curLabel + 1);
  keepLabel[bestLabel] = 1;
  for (let i = 0; i < nPix; i++) {
    const l = labels[i];
    if (l > 0 && nearMain[i] && compSizes[l] >= Math.max(12, compSizes[bestLabel] * 0.04)) {
      keepLabel[l] = 1;
    }
  }

  const out = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) {
    if (labels[i] > 0 && keepLabel[labels[i]]) out[i] = 1;
  }
  return out;
}

function tightenWoundMask(mask, w, h, labL, labA, rL, rA) {
  /**
   * Refine an over-segmented SAM mask (such as abrasions_20 where SAM sweeps in a
   * wide healthy-skin patch above the abrasion) by keeping pixels whose local
   * redness/darkness signal clearly exceeds the surrounding healthy skin baseline.
   */
  const nPix = w * h;
  const sig = new Float32Array(nPix);
  const maskSigs = [];
  for (let i = 0; i < nPix; i++) {
    const s = (labA[i] - rA) + 0.30 * Math.max(0, rL - labL[i]);
    sig[i] = s;
  }
  const smoothSig = boxBlur2D(sig, w, h, 3);
  for (let i = 0; i < nPix; i++) {
    if (mask[i]) maskSigs.push(smoothSig[i]);
  }
  if (maskSigs.length < 25) return mask;

  maskSigs.sort((a, b) => a - b);
  const p90 = maskSigs[Math.floor(0.90 * (maskSigs.length - 1))];
  const thresh = Math.max(4.5, 0.28 * p90);

  const tightened = new Uint8Array(nPix);
  let keptCount = 0;
  for (let i = 0; i < nPix; i++) {
    if (mask[i] && smoothSig[i] >= thresh) {
      tightened[i] = 1;
      keptCount++;
    }
  }

  // Only accept tightening if a valid core remains (>= 20% of original mask & >= 0.18% frame)
  if (keptCount < Math.max(20, 0.20 * maskSigs.length) || keptCount < 0.0018 * nPix) {
    return keepMainComponents(mask, w, h, 14);
  }

  // Morphological close (dilate then erode r=2) to fill small internal scabs/gaps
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
  return fc >= 20 ? finalMask : keepMainComponents(mask, w, h, 14);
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

  // Geometric center of the oriented bounding rectangle covers forked/asymmetric cuts cleanly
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

// ---------- Main Detection Routine ----------

async function runDetection({ workRGBA, w, h, encFloat, encW, encH, samScale }) {
  await ensureLoaded();

  const nPix = w * h;
  postProgress("detect-progress", 8, "Computing skin & CIE Lab contrast map...");

  const skinMask = new Uint8Array(nPix);
  const labL = new Float32Array(nPix);
  const labA = new Float32Array(nPix);
  const labB = new Float32Array(nPix);
  const gray = new Float32Array(nPix);

  for (let i = 0; i < nPix; i++) {
    const r = workRGBA[i * 4];
    const g = workRGBA[i * 4 + 1];
    const b = workRGBA[i * 4 + 2];

    const [yy, cr, cb] = rgbToYCrCb(r, g, b);
    const hh = rgbToHsvHue180(r, g, b);
    skinMask[i] =
      yy > 30 && cr >= 128 && cr <= 190 && cb >= 70 && cb <= 140 && (hh <= 25 || hh >= 165) ? 1 : 0;

    const [L, A, B] = rgbToLabOpenCV(r, g, b);
    labL[i] = L;
    labA[i] = A;
    labB[i] = B;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  const closedSkin = dilateBox(skinMask, w, h, 5);
  const blurL = boxBlur2D(labL, w, h, 24);
  const blurA = boxBlur2D(labA, w, h, 24);
  const rawAnomaly = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    rawAnomaly[i] = labA[i] - blurA[i] + 0.25 * Math.max(0, blurL[i] - labL[i]);
  }
  const anomaly = boxBlur2D(rawAnomaly, w, h, 5);

  const lapEnergy = new Float32Array(nPix);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      lapEnergy[idx] = Math.abs(
        gray[idx - w] + gray[idx + w] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx]
      );
    }
  }

  // Generate smart candidate prompts: top 8 Lab anomaly peaks + sparse 3x3 skin grid (~12-16 pts)
  const pts = [];
  const sal = new Float32Array(anomaly);
  const bh = Math.floor(0.05 * h);
  const bw = Math.floor(0.05 * w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!closedSkin[idx] || y < bh || y >= h - bh || x < bw || x >= w - bw) sal[idx] = -999;
    }
  }

  const suppressR = Math.max(12, Math.floor(0.065 * Math.min(w, h)));
  for (let k = 0; k < 8; k++) {
    let bestIdx = -1;
    let bestVal = 0.5;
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

  for (let gy = 0; gy < 3; gy++) {
    const py = Math.floor((0.20 + (0.60 * gy) / 2) * h);
    for (let gx = 0; gx < 3; gx++) {
      const px = Math.floor((0.20 + (0.60 * gx) / 2) * w);
      if (!closedSkin[py * w + px]) continue;
      const tooClose = pts.some(([ox, oy]) => (ox - px) ** 2 + (oy - py) ** 2 < suppressR ** 2);
      if (!tooClose) pts.push([px, py]);
    }
  }

  if (pts.length === 0) {
    for (let gy = 0; gy < 3; gy++) {
      const py = Math.floor((0.25 + (0.50 * gy) / 2) * h);
      for (let gx = 0; gx < 3; gx++) {
        const px = Math.floor((0.25 + (0.50 * gx) / 2) * w);
        pts.push([px, py]);
      }
    }
  }

  postProgress("detect-progress", 15, "Running MobileSAM neural encoder (WASM)...");
  const encTensor = new ort.Tensor("float32", encFloat, [encH, encW, 3]);
  const encOut = await encoderSession.run({ input_image: encTensor });
  const embeddings = encOut.image_embeddings;

  const maskInput = new ort.Tensor("float32", new Float32Array(256 * 256), [1, 1, 256, 256]);
  const hasMaskInput = new ort.Tensor("float32", new Float32Array([0]), [1]);
  const origImSize = new ort.Tensor("float32", new Float32Array([h, w]), [2]);
  const labelsTensor = new ort.Tensor("float32", new Float32Array([1, -1]), [1, 2]);

  const rawCandidates = [];
  for (let p = 0; p < pts.length; p++) {
    const pct = 45 + ((p + 1) / pts.length) * 40;
    postProgress(
      "detect-progress",
      pct,
      `Decoding candidate regions (${p + 1}/${pts.length})...`
    );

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
      if (iou < 0.68) continue;
      const offset = mIdx * nPix;
      let area = 0;
      const bin = new Uint8Array(nPix);
      for (let i = 0; i < nPix; i++) {
        if (maskData[offset + i] > 0) { bin[i] = 1; area++; }
      }
      const areaFrac = area / nPix;
      if (areaFrac >= 0.002 && areaFrac <= 0.30) {
        rawCandidates.push({ iou, mask: bin });
      }
    }
  }

  postProgress("detect-progress", 88, "Scoring & tightening wound segmentation...");

  // Deduplicate overlapping SAM masks (IoU > 0.82)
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
      if (union > 0 && inter / union > 0.82) { dup = true; break; }
    }
    if (!dup) uniqueMasks.push(cand);
  }

  let bestScore = -1e9;
  let bestResult = null;

  for (const { iou, mask } of uniqueMasks) {
    let edgePixels = 0;
    for (let x = 0; x < w; x++) edgePixels += mask[x] + mask[(h - 1) * w + x];
    for (let y = 0; y < h; y++) edgePixels += mask[y * w] + mask[y * w + (w - 1)];
    if (edgePixels > 5) continue;

    const dilated = dilateBox(mask, w, h, 13);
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

    if (ringCount < 50 || mCount === 0) continue;
    if (ringSkinCount / ringCount < 0.72 || ringSkinCount === 0) continue;

    mL /= mCount; mA /= mCount; mB /= mCount;
    rL /= ringSkinCount; rA /= ringSkinCount; rB /= ringSkinCount;

    const deltaA = mA - rA;
    const deltaL = rL - mL;
    const deltaE = Math.hypot(mL - rL, mA - rA, mB - rB);
    const texRatio = (mTex / mCount + 1.0) / (rTex / ringCount + 1.0);

    if (deltaA < 6.0 || mL < 35.0) continue;

    const score =
      3.0 * deltaA +
      0.3 * Math.min(Math.max(0, deltaL), 40.0) +
      0.4 * deltaE +
      2.0 * Math.min(texRatio, 2.5) +
      6.0 * iou;

    if (score > bestScore) {
      bestScore = score;
      bestResult = {
        mask,
        confidence: iou,
        method: "MobileSAM (ViT-Tiny WASM)",
        rL,
        rA,
      };
    }
  }

  // Fallback ONLY if MobileSAM finds no qualifying wound mask
  if (!bestResult) {
    const fbMask = new Uint8Array(nPix);
    let fbCount = 0;
    for (let i = 0; i < nPix; i++) {
      if (closedSkin[i] && labA[i] - blurA[i] > 10.0) {
        fbMask[i] = 1;
        fbCount++;
      }
    }
    if (fbCount >= 0.002 * nPix) {
      const largestFb = keepMainComponents(fbMask, w, h, 14);
      let lc = 0;
      for (let i = 0; i < nPix; i++) lc += largestFb[i];
      if (lc >= 0.002 * nPix && lc <= 0.30 * nPix) {
        bestResult = {
          mask: largestFb,
          confidence: 0.50,
          method: "Lab Color Fallback",
          rL: 150,
          rA: 138,
        };
      }
    }
  }

  if (!bestResult) {
    postProgress("detect-progress", 100, "Done — no qualifying wound detected.");
    return { found: false, method: "None (No wound detected)", confidence: 0 };
  }

  // Tighten mask to trim any healthy skin halo around the wound
  const cleanMask =
    bestResult.method.startsWith("MobileSAM")
      ? tightenWoundMask(bestResult.mask, w, h, labL, labA, bestResult.rL, bestResult.rA)
      : bestResult.mask;

  const geom = computeOrientedGeometry(cleanMask, w, h);

  // For nearly circular wounds, align along the arm's skin axis
  if (geom.woundLength / Math.max(geom.woundWidth, 1) < 1.30) {
    let skinPts = 0;
    for (let i = 0; i < nPix; i++) skinPts += closedSkin[i];
    if (skinPts > 200) {
      const skinGeom = computeOrientedGeometry(closedSkin, w, h);
      geom.angleDeg = skinGeom.angleDeg;
    }
  }

  // Sample surrounding healthy skin RGB directly around the tightened wound mask
  const skinRing = dilateBox(cleanMask, w, h, 18);
  let sr = 0, sg = 0, sb = 0, sc = 0;
  for (let i = 0; i < nPix; i++) {
    if (skinRing[i] && !cleanMask[i] && closedSkin[i]) {
      sr += workRGBA[i * 4];
      sg += workRGBA[i * 4 + 1];
      sb += workRGBA[i * 4 + 2];
      sc++;
    }
  }
  if (sc < 30) {
    for (let i = 0; i < nPix; i++) {
      if (skinRing[i] && !cleanMask[i]) {
        sr += workRGBA[i * 4];
        sg += workRGBA[i * 4 + 1];
        sb += workRGBA[i * 4 + 2];
        sc++;
      }
    }
  }
  const skinRGB = sc > 0 ? [sr / sc, sg / sc, sb / sc] : [200, 160, 130];

  postProgress("detect-progress", 95, "Rendering skin-blended band-aid...");

  return {
    found: true,
    mask: cleanMask,
    skinRGB,
    confidence: bestResult.confidence,
    method: bestResult.method,
    ...geom,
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
      const transfer = result.mask ? [result.mask.buffer] : [];
      self.postMessage({ type: "detect-done", result }, transfer);
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err && err.message ? err.message : String(err),
    });
  }
};
