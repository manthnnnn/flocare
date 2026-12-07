/**
 * FlocCare — Wound Care Assistant (Static Browser Version for Netlify Drop)
 *
 * Runs MobileSAM (ViT-Tiny ONNX via onnxruntime-web WASM) directly in the browser,
 * selects the wound mask using the documented skin-ring CIE Lab contrast rule
 * (with an OpenCV-style Lab contour fallback), and renders a natural band-aid overlay.
 */

const HF_ENCODER_URL =
  "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx";
const HF_DECODER_URL =
  "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_multi.onnx";
const MODEL_CACHE_NAME = "floccare-mobilesam-onnx-v1";

// Configure ONNX Runtime Web single-threaded WASM so it runs on static hosts without COOP/COEP headers
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
ort.env.wasm.numThreads = 1;

let encoderSession = null;
let decoderSession = null;
let bandaidImg = null;
let activeSourceImg = null;
let activeFileName = "abrasions_14.png";

const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const sampleGrid = document.getElementById("sampleGrid");
const detectBtn = document.getElementById("detectBtn");
const statusPill = document.getElementById("statusPill");
const previewSection = document.getElementById("previewSection");
const previewImg = document.getElementById("previewImg");
const selectedName = document.getElementById("selectedName");
const resultsSection = document.getElementById("resultsSection");
const notFoundBanner = document.getElementById("notFoundBanner");
const panelsGrid = document.getElementById("panelsGrid");
const detailsCard = document.getElementById("detailsCard");
const detailsBody = document.getElementById("detailsBody");
const downloadBtn = document.getElementById("downloadBtn");

const canvasOriginal = document.getElementById("canvasOriginal");
const canvasDebug = document.getElementById("canvasDebug");
const canvasResult = document.getElementById("canvasResult");

function setStatus(msg) {
  statusPill.textContent = msg;
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(err);
    img.src = src;
  });
}

async function fetchModelBuffer(url, label) {
  // Check browser Cache API first so repeat runs load instantaneously
  if ("caches" in window) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        setStatus(`Loading cached ${label}...`);
        return await cached.arrayBuffer();
      }
      setStatus(`Downloading ${label} (cached for future runs)...`);
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${label}`);
      await cache.put(url, resp.clone());
      return await resp.arrayBuffer();
    } catch (_) {
      // Fall back to direct fetch if Cache API is blocked in private mode
    }
  }
  setStatus(`Downloading ${label}...`);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${label}`);
  return await resp.arrayBuffer();
}

async function ensureModelsLoaded() {
  if (!bandaidImg) {
    bandaidImg = await loadImage("assets/bandaid.png");
  }
  if (encoderSession && decoderSession) return;

  const [encBuf, decBuf] = await Promise.all([
    fetchModelBuffer(HF_ENCODER_URL, "MobileSAM encoder (~40 MB)"),
    fetchModelBuffer(HF_DECODER_URL, "MobileSAM decoder (~16 MB)"),
  ]);

  setStatus("Initializing MobileSAM WebAssembly runtime...");
  encoderSession = await ort.InferenceSession.create(encBuf, {
    executionProviders: ["wasm"],
  });
  decoderSession = await ort.InferenceSession.create(decBuf, {
    executionProviders: ["wasm"],
  });
}

// ---------- Color conversions (mirroring OpenCV BGR->YCrCb, HSV, CIE Lab) ----------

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
  return h * 0.5; // OpenCV 0..180 scale
}

function rgbToLabOpenCV(r, g, b) {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;
  sr = sr > 0.04045 ? Math.pow((sr + 0.055) / 1.055, 2.4) : sr / 12.92;
  sg = sg > 0.04045 ? Math.pow((sg + 0.055) / 1.055, 2.4) : sg / 12.92;
  sb = sb > 0.04045 ? Math.pow((sb + 0.055) / 1.055, 2.4) : sb / 12.92;

  // D65 sRGB -> XYZ
  const x = (sr * 0.4124564 + sg * 0.3575761 + sb * 0.1804375) / 0.95047;
  const y = (sr * 0.2126729 + sg * 0.7151522 + sb * 0.0721750) / 1.00000;
  const z = (sr * 0.0193339 + sg * 0.1191920 + sb * 0.9503041) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  const L = 116 * fy - 16;           // 0..100
  const a = 500 * (fx - fy);         // -128..127
  const bLab = 200 * (fy - fz);      // -128..127

  // Match OpenCV uint8 Lab scaling: L*2.55, a+128, b+128
  return [L * 2.55, a + 128, bLab + 128];
}

function boxBlur2D(src, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);
  // Horizontal pass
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
      if (addX < w) {
        sum += src[row + addX];
        cnt++;
      }
      if (remX >= 0) {
        sum -= src[row + remX];
        cnt--;
      }
    }
  }
  // Vertical pass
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
      if (addY < h) {
        sum += tmp[addY * w + x];
        cnt++;
      }
      if (remY >= 0) {
        sum -= tmp[remY * w + x];
        cnt--;
      }
    }
  }
  return dst;
}

function dilateDisk(mask, w, h, radius) {
  // Fast separable square-ish morphological dilation via distance threshold / passes
  const out = new Uint8Array(w * h);
  const r2 = radius * radius;
  // Find bounding box of mask to avoid scanning empty areas
  let minX = w, maxX = -1, minY = h, maxY = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX) return out;
  const x0 = Math.max(0, minX - radius);
  const x1 = Math.min(w - 1, maxX + radius);
  const y0 = Math.max(0, minY - radius);
  const y1 = Math.min(h - 1, maxY + radius);

  // Use box-blur > 0 approximation for speed, then verify within radius
  const f = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) f[i] = mask[i] ? 1 : 0;
  const b = boxBlur2D(f, w, h, radius);
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (b[y * w + x] > 0) out[y * w + x] = 1;
    }
  }
  void r2;
  return out;
}

function keepLargestComponent(mask, w, h) {
  const labels = new Int32Array(w * h);
  const stack = new Int32Array(w * h);
  let bestLabel = 0;
  let bestCount = 0;
  let curLabel = 0;

  for (let i = 0; i < w * h; i++) {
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
    if (count > bestCount) {
      bestCount = count;
      bestLabel = curLabel;
    }
  }

  const out = new Uint8Array(w * h);
  if (bestLabel === 0) return out;
  for (let i = 0; i < w * h; i++) {
    if (labels[i] === bestLabel) out[i] = 1;
  }
  return out;
}

function computePCA(mask, w, h) {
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
  let cx = 0, cy = 0;
  for (let i = 0; i < n; i++) {
    cx += xs[i];
    cy += ys[i];
  }
  cx /= n;
  cy /= n;

  let cxx = 0, cyy = 0, cxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - cx;
    const dy = ys[i] - cy;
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
    const dx = xs[i] - cx;
    const dy = ys[i] - cy;
    const pm = dx * ux + dy * uy;
    const pn = dx * vx + dy * vy;
    if (pm < minMaj) minMaj = pm;
    if (pm > maxMaj) maxMaj = pm;
    if (pn < minMin) minMin = pn;
    if (pn > maxMin) maxMin = pn;
  }
  const woundLength = maxMaj - minMaj + 1;
  const woundWidth = maxMin - minMin + 1;
  let angleDeg = (angleRad * 180) / Math.PI;
  if (angleDeg > 90) angleDeg -= 180;
  if (angleDeg <= -90) angleDeg += 180;

  return {
    bbox: [minX, minY, maxX - minX + 1, maxY - minY + 1],
    center: [cx, cy],
    angleDeg,
    woundLength,
    woundWidth,
  };
}

// ---------- MobileSAM Wound Detection Pipeline ----------

async function detectWound(imgElement) {
  await ensureModelsLoaded();

  // Work at up to 480 px longest side for crisp, fast browser scoring
  const origW = imgElement.naturalWidth;
  const origH = imgElement.naturalHeight;
  const workScale = Math.min(1.0, 480 / Math.max(origW, origH));
  const w = Math.max(32, Math.round(origW * workScale));
  const h = Math.max(32, Math.round(origH * workScale));

  const workCanvas = document.createElement("canvas");
  workCanvas.width = w;
  workCanvas.height = h;
  const wctx = workCanvas.getContext("2d");
  wctx.drawImage(imgElement, 0, 0, w, h);
  const workData = wctx.getImageData(0, 0, w, h).data;

  // Prepare 1024 longest-side input for MobileSAM image encoder
  const samScale = 1024 / Math.max(w, h);
  const encW = Math.round(w * samScale);
  const encH = Math.round(h * samScale);
  const encCanvas = document.createElement("canvas");
  encCanvas.width = encW;
  encCanvas.height = encH;
  const ectx = encCanvas.getContext("2d");
  ectx.drawImage(workCanvas, 0, 0, encW, encH);
  const encRGBA = ectx.getImageData(0, 0, encW, encH).data;

  const inputFloat = new Float32Array(encH * encW * 3);
  for (let i = 0, j = 0; i < encRGBA.length; i += 4, j += 3) {
    inputFloat[j] = encRGBA[i];
    inputFloat[j + 1] = encRGBA[i + 1];
    inputFloat[j + 2] = encRGBA[i + 2];
  }

  setStatus("Running MobileSAM neural encoder...");
  const encTensor = new ort.Tensor("float32", inputFloat, [encH, encW, 3]);
  const encOut = await encoderSession.run({ input_image: encTensor });
  const embeddings = encOut.image_embeddings;

  // Compute skin mask, CIE Lab channels, and grayscale Laplacian texture
  const nPix = w * h;
  const skinMask = new Uint8Array(nPix);
  const labL = new Float32Array(nPix);
  const labA = new Float32Array(nPix);
  const labB = new Float32Array(nPix);
  const gray = new Float32Array(nPix);

  for (let i = 0; i < nPix; i++) {
    const r = workData[i * 4];
    const g = workData[i * 4 + 1];
    const b = workData[i * 4 + 2];

    const [yy, cr, cb] = rgbToYCrCb(r, g, b);
    const hh = rgbToHsvHue180(r, g, b);
    const isSkin =
      yy > 30 && cr >= 128 && cr <= 190 && cb >= 70 && cb <= 140 && (hh <= 25 || hh >= 165);
    skinMask[i] = isSkin ? 1 : 0;

    const [L, A, B] = rgbToLabOpenCV(r, g, b);
    labL[i] = L;
    labA[i] = A;
    labB[i] = B;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  // Close small gaps in skin mask
  const closedSkin = dilateDisk(skinMask, w, h, 5);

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
      const lap =
        gray[idx - w] + gray[idx + w] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx];
      lapEnergy[idx] = Math.abs(lap);
    }
  }

  // Generate prompt points: 6x6 grid inside skin + top 6 Lab anomaly peaks
  const pts = [];
  for (let gy = 0; gy < 6; gy++) {
    const py = Math.floor((0.10 + (0.80 * gy) / 5) * h);
    for (let gx = 0; gx < 6; gx++) {
      const px = Math.floor((0.10 + (0.80 * gx) / 5) * w);
      if (closedSkin[py * w + px]) pts.push([px, py]);
    }
  }

  const sal = new Float32Array(anomaly);
  const bh = Math.floor(0.05 * h);
  const bw = Math.floor(0.05 * w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!closedSkin[idx] || y < bh || y >= h - bh || x < bw || x >= w - bw) {
        sal[idx] = -999;
      }
    }
  }
  const suppressR = Math.max(14, Math.floor(0.08 * Math.min(w, h)));
  for (let k = 0; k < 6; k++) {
    let bestIdx = -1;
    let bestVal = 0;
    for (let i = 0; i < nPix; i++) {
      if (sal[i] > bestVal) {
        bestVal = sal[i];
        bestIdx = i;
      }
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
        if (nx >= 0 && nx < w && dx * dx + dy * dy <= suppressR * suppressR) {
          sal[ny * w + nx] = -999;
        }
      }
    }
  }

  if (pts.length === 0) {
    for (let gy = 0; gy < 4; gy++) {
      const py = Math.floor((0.20 + (0.60 * gy) / 3) * h);
      for (let gx = 0; gx < 4; gx++) {
        const px = Math.floor((0.20 + (0.60 * gx) / 3) * w);
        pts.push([px, py]);
      }
    }
  }

  setStatus(`Segmenting ${pts.length} candidate regions with MobileSAM decoder...`);

  const maskInput = new ort.Tensor("float32", new Float32Array(256 * 256), [1, 1, 256, 256]);
  const hasMaskInput = new ort.Tensor("float32", new Float32Array([0]), [1]);
  const origImSize = new ort.Tensor("float32", new Float32Array([h, w]), [2]);
  const labelsTensor = new ort.Tensor("float32", new Float32Array([1, -1]), [1, 2]);

  const rawCandidates = [];
  for (let p = 0; p < pts.length; p++) {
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
        if (maskData[offset + i] > 0) {
          bin[i] = 1;
          area++;
        }
      }
      const areaFrac = area / nPix;
      if (areaFrac >= 0.002 && areaFrac <= 0.30) {
        rawCandidates.push({ iou, mask: bin });
      }
    }
  }

  // Deduplicate overlapping masks (IoU > 0.82)
  rawCandidates.sort((a, b) => b.iou - a.iou);
  const uniqueMasks = [];
  for (const cand of rawCandidates) {
    let dup = false;
    for (const kept of uniqueMasks) {
      let inter = 0;
      let union = 0;
      for (let i = 0; i < nPix; i++) {
        const a = cand.mask[i];
        const b = kept.mask[i];
        if (a && b) inter++;
        if (a || b) union++;
      }
      if (union > 0 && inter / union > 0.82) {
        dup = true;
        break;
      }
    }
    if (!dup) uniqueMasks.push(cand);
  }

  // Score each SAM mask against its dilated surrounding skin ring
  let bestScore = -1e9;
  let bestResult = null;

  for (const { iou, mask } of uniqueMasks) {
    let edgePixels = 0;
    for (let x = 0; x < w; x++) {
      edgePixels += mask[x] + mask[(h - 1) * w + x];
    }
    for (let y = 0; y < h; y++) {
      edgePixels += mask[y * w] + mask[y * w + (w - 1)];
    }
    if (edgePixels > 5) continue;

    const dilated = dilateDisk(mask, w, h, 13);
    let ringCount = 0;
    let ringSkinCount = 0;
    let mCount = 0;

    let mL = 0, mA = 0, mB = 0, mTex = 0;
    let rL = 0, rA = 0, rB = 0, rTex = 0;

    for (let i = 0; i < nPix; i++) {
      if (mask[i]) {
        mCount++;
        mL += labL[i];
        mA += labA[i];
        mB += labB[i];
        mTex += lapEnergy[i];
      } else if (dilated[i]) {
        ringCount++;
        rTex += lapEnergy[i];
        if (closedSkin[i]) {
          ringSkinCount++;
          rL += labL[i];
          rA += labA[i];
          rB += labB[i];
        }
      }
    }

    if (ringCount < 50 || mCount === 0) continue;
    const ringSkinRatio = ringSkinCount / ringCount;
    if (ringSkinRatio < 0.72 || ringSkinCount === 0) continue;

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
      bestResult = { mask, confidence: iou, method: "MobileSAM (ViT-Tiny WASM)" };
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
      const largestFb = keepLargestComponent(fbMask, w, h);
      let lc = 0;
      for (let i = 0; i < nPix; i++) lc += largestFb[i];
      if (lc >= 0.002 * nPix && lc <= 0.30 * nPix) {
        bestResult = { mask: largestFb, confidence: 0.50, method: "Lab Color Fallback" };
      }
    }
  }

  if (!bestResult) {
    return {
      found: false,
      workCanvas,
      w,
      h,
      method: "None (No wound detected)",
      confidence: 0,
    };
  }

  const cleanMask = keepLargestComponent(bestResult.mask, w, h);
  const geom = computePCA(cleanMask, w, h);

  // For nearly circular wounds, align band-aid along the arm's skin axis
  if (geom.woundLength / Math.max(geom.woundWidth, 1) < 1.30) {
    let skinPts = 0;
    for (let i = 0; i < nPix; i++) skinPts += closedSkin[i];
    if (skinPts > 200) {
      const skinGeom = computePCA(closedSkin, w, h);
      geom.angleDeg = skinGeom.angleDeg;
    }
  }

  return {
    found: true,
    workCanvas,
    workData,
    w,
    h,
    mask: cleanMask,
    closedSkin,
    confidence: bestResult.confidence,
    method: bestResult.method,
    ...geom,
  };
}

// ---------- Canvas Rendering (Debug Overlay & Natural Band-Aid Overlay) ----------

function renderOutputs(det) {
  const { w, h, workCanvas } = det;

  // 1. Original canvas
  canvasOriginal.width = w;
  canvasOriginal.height = h;
  canvasOriginal.getContext("2d").drawImage(workCanvas, 0, 0);

  if (!det.found) {
    panelsGrid.classList.add("hidden");
    detailsCard.classList.add("hidden");
    downloadBtn.classList.add("hidden");
    notFoundBanner.classList.remove("hidden");
    return;
  }

  panelsGrid.classList.remove("hidden");
  detailsCard.classList.remove("hidden");
  downloadBtn.classList.remove("hidden");
  notFoundBanner.classList.add("hidden");

  // 2. Debug highlighted canvas
  canvasDebug.width = w;
  canvasDebug.height = h;
  const dctx = canvasDebug.getContext("2d");
  dctx.drawImage(workCanvas, 0, 0);

  const imgData = dctx.getImageData(0, 0, w, h);
  const px = imgData.data;
  for (let i = 0; i < w * h; i++) {
    if (det.mask[i]) {
      // Calm teal-green tint: RGB(40, 210, 150)
      px[i * 4] = Math.round(0.58 * px[i * 4] + 0.42 * 40);
      px[i * 4 + 1] = Math.round(0.58 * px[i * 4 + 1] + 0.42 * 210);
      px[i * 4 + 2] = Math.round(0.58 * px[i * 4 + 2] + 0.42 * 150);
    }
  }
  dctx.putImageData(imgData, 0, 0);

  const [bx, by, bw, bh] = det.bbox;
  const [cx, cy] = det.center;
  dctx.strokeStyle = "#0F8C82";
  dctx.lineWidth = 2;
  dctx.strokeRect(bx, by, bw, bh);

  // Orientation line
  const axisLen = Math.max(18, 0.45 * Math.max(bw, bh));
  const rad = (det.angleDeg * Math.PI) / 180;
  dctx.strokeStyle = "#FFDC00";
  dctx.lineWidth = 2;
  dctx.beginPath();
  dctx.moveTo(cx - axisLen * Math.cos(rad), cy - axisLen * Math.sin(rad));
  dctx.lineTo(cx + axisLen * Math.cos(rad), cy + axisLen * Math.sin(rad));
  dctx.stroke();

  // Center dot
  dctx.fillStyle = "#EF4444";
  dctx.beginPath();
  dctx.arc(cx, cy, 4, 0, 2 * Math.PI);
  dctx.fill();

  // Label pill clamped within canvas bounds
  const label = `Wound | IoU ${det.confidence.toFixed(2)} | ${det.angleDeg >= 0 ? "+" : ""}${det.angleDeg.toFixed(1)} deg`;
  dctx.font = "12px sans-serif";
  const tw = dctx.measureText(label).width;
  const lx = Math.max(2, Math.min(bx, w - tw - 14));
  const ly = Math.max(22, by);
  dctx.fillStyle = "#0D9488";
  dctx.fillRect(lx, ly - 20, tw + 10, 20);
  dctx.fillStyle = "#FFFFFF";
  dctx.fillText(label, lx + 5, ly - 6);

  // 3. Band-Aid Applied canvas (with skin lighting adaptation + shadow + rotation)
  canvasResult.width = w;
  canvasResult.height = h;
  const rctx = canvasResult.getContext("2d");
  rctx.drawImage(workCanvas, 0, 0);

  // Adapt bandaid lighting toward surrounding skin ring
  const ring = dilateDisk(det.mask, w, h, 17);
  let sr = 0, sg = 0, sb = 0, sc = 0;
  for (let i = 0; i < w * h; i++) {
    if (ring[i] && !det.mask[i]) {
      sr += det.workData[i * 4];
      sg += det.workData[i * 4 + 1];
      sb += det.workData[i * 4 + 2];
      sc++;
    }
  }

  const baCanvas = document.createElement("canvas");
  baCanvas.width = bandaidImg.naturalWidth;
  baCanvas.height = bandaidImg.naturalHeight;
  const bctx = baCanvas.getContext("2d");
  bctx.drawImage(bandaidImg, 0, 0);

  if (sc >= 30) {
    sr /= sc; sg /= sc; sb /= sc;
    const skinLuma = 0.299 * sr + 0.587 * sg + 0.114 * sb;
    const lumaScale = Math.min(1.15, Math.max(0.55, 0.65 + 0.35 * (skinLuma / 165.0)));

    const bData = bctx.getImageData(0, 0, baCanvas.width, baCanvas.height);
    const bd = bData.data;
    let br = 0, bg = 0, bb = 0, bc = 0;
    for (let i = 0; i < bd.length; i += 4) {
      if (bd[i + 3] > 128) {
        br += bd[i]; bg += bd[i + 1]; bb += bd[i + 2]; bc++;
      }
    }
    br /= Math.max(1, bc); bg /= Math.max(1, bc); bb /= Math.max(1, bc);
    const tr = Math.min(1.22, Math.max(0.78, sr / Math.max(1, br)));
    const tg = Math.min(1.22, Math.max(0.78, sg / Math.max(1, bg)));
    const tb = Math.min(1.22, Math.max(0.78, sb / Math.max(1, bb)));

    const mr = 0.80 * lumaScale + 0.20 * tr;
    const mg = 0.80 * lumaScale + 0.20 * tg;
    const mb = 0.80 * lumaScale + 0.20 * tb;

    for (let i = 0; i < bd.length; i += 4) {
      bd[i] = Math.min(255, Math.round(bd[i] * mr));
      bd[i + 1] = Math.min(255, Math.round(bd[i + 1] * mg));
      bd[i + 2] = Math.min(255, Math.round(bd[i + 2] * mb));
    }
    bctx.putImageData(bData, 0, 0);
  }

  // Size band-aid slightly larger than wound & clamp within image frame
  const lenMult = det.woundLength < 0.35 * Math.min(w, h) ? 1.50 : 1.25;
  let targetLen = Math.max(det.woundLength * lenMult, det.woundWidth * 2.0, 56.0);
  let targetWid = Math.max(det.woundWidth * 1.25, targetLen * 0.36, 24.0);
  targetLen = Math.max(targetLen, targetWid * 2.05);
  targetWid = Math.max(targetWid, targetLen / 3.10);

  const cosA = Math.abs(Math.cos(rad));
  const sinA = Math.abs(Math.sin(rad));
  const rotHalfW = 0.5 * (targetLen * cosA + targetWid * sinA);
  const rotHalfH = 0.5 * (targetLen * sinA + targetWid * cosA);
  const availW = Math.max(24, Math.min(cx, w - cx) - 4);
  const availH = Math.max(24, Math.min(cy, h - cy) - 4);
  const scaleFit = Math.min(1.0, availW / Math.max(1, rotHalfW), availH / Math.max(1, rotHalfH));
  targetLen *= scaleFit;
  targetWid *= scaleFit;

  rctx.save();
  rctx.translate(cx, cy);
  rctx.rotate(rad);
  rctx.shadowColor = "rgba(0, 0, 0, 0.22)";
  rctx.shadowBlur = 6;
  rctx.shadowOffsetX = 2;
  rctx.shadowOffsetY = 2;
  rctx.drawImage(baCanvas, -targetLen / 2, -targetWid / 2, targetLen, targetWid);
  rctx.restore();

  detailsBody.innerHTML =
    `<strong>Wound Location:</strong> Center (${cx.toFixed(1)}, ${cy.toFixed(1)}) px &nbsp;|&nbsp; ` +
    `Bounding Box [x=${bx}, y=${by}, w=${bw}, h=${bh}]<br>` +
    `<strong>Wound Size &amp; Angle:</strong> ${det.woundLength.toFixed(1)} &times; ${det.woundWidth.toFixed(1)} px &nbsp;|&nbsp; ` +
    `Orientation ${det.angleDeg >= 0 ? "+" : ""}${det.angleDeg.toFixed(1)}&deg;<br>` +
    `<strong>Model Used:</strong> ${det.method} &nbsp;|&nbsp; ` +
    `<strong>Predicted IoU Confidence:</strong> ${det.confidence.toFixed(3)}`;
}

// ---------- UI Event Wiring ----------

async function selectImage(src, name) {
  activeFileName = name;
  selectedName.textContent = name;
  previewImg.src = src;
  previewSection.classList.remove("hidden");
  resultsSection.classList.add("hidden");
  activeSourceImg = await loadImage(src);
}

sampleGrid.addEventListener("click", async (e) => {
  const btn = e.target.closest(".sample-btn");
  if (!btn) return;
  document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  await selectImage(btn.dataset.src, btn.textContent.trim());
});

function handleFile(file) {
  if (!file) return;
  document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
  const url = URL.createObjectURL(file);
  selectImage(url, file.name);
}

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});

detectBtn.addEventListener("click", async () => {
  if (!activeSourceImg) return;
  detectBtn.disabled = true;
  const t0 = performance.now();
  try {
    const det = await detectWound(activeSourceImg);
    renderOutputs(det);
    resultsSection.classList.remove("hidden");
    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
    setStatus(
      det.found
        ? `Done in ${elapsed}s — wound detected via ${det.method}.`
        : `Completed in ${elapsed}s — no wound detected.`
    );
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`);
  } finally {
    detectBtn.disabled = false;
  }
});

downloadBtn.addEventListener("click", () => {
  const stem = activeFileName.replace(/\.[^/.]+$/, "");
  const link = document.createElement("a");
  link.download = `${stem}_bandaid.png`;
  link.href = canvasResult.toDataURL("image/png");
  link.click();
});

// Initialize default sample image
selectImage("test_images/abrasions_14.png", "abrasions_14.png").catch(console.error);
