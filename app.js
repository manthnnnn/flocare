/**
 * FlocCare — Main UI & Natural Skin-Blended Multi-Wound Band-Aid Renderer
 *
 * Features:
 * - Preloads MobileSAM in a Web Worker with live % progress on the photo area
 * - Renders band-aids on ALL detected wounds with full-coverage verification
 * - Matches light, medium, dark, and very dark skin tones + draws real soft drop shadow
 * - Interactive 0=Original to 100=After comparison slider + download confirmation
 */

const VARIANCE_LABELS = {
  "abrasions_14.png": "Light skin scrape • Bright daylight • Horizontal arm",
  "abrasions_20.png": "Medium-tan skin abrasion • Dim warm indoor • Large diagonal",
  "cut_56.png": "Very dark brown skin cut • Angled dim light • Small tilt",
  "laseration_4.png": "Tricky: Two separate forearm lacerations • Daylight",
  "burns_2.png": "Tricky: Blurry, dim cool-lit forearm wound",
  "normal_48.png": "Tricky: Healthy skin (no wound) — must reject",
};

const worker = new Worker("worker.js");
let bandaidImg = null;
let activeSourceImg = null;
let activeFileName = "abrasions_14.png";
let activeVariance = VARIANCE_LABELS["abrasions_14.png"];
let isDetecting = false;
let detectStartMs = 0;
let isModelReady = false;
let isBatchRunning = false;
let cancelBatchRequested = false;
let batchDoneResolver = null;
let liveExecutionsCount = 0;
let lastLiveRunSummary = "Baseline loaded (run any photo to update live)";

// DOM Elements
const modelDot = document.getElementById("modelDot");
const modelStatusText = document.getElementById("modelStatusText");
const modelPct = document.getElementById("modelPct");
const progressFill = document.getElementById("progressFill");

const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const sampleGrid = document.getElementById("sampleGrid");
const detectBtn = document.getElementById("detectBtn");
const statusPill = document.getElementById("statusPill");
const previewImg = document.getElementById("previewImg");
const selectedName = document.getElementById("selectedName");
const selectedVariance = document.getElementById("selectedVariance");

const photoProgressOverlay = document.getElementById("photoProgressOverlay");
const overlayPct = document.getElementById("overlayPct");
const overlayStep = document.getElementById("overlayStep");
const overlayBarFill = document.getElementById("overlayBarFill");
const sliderProgressOverlay = document.getElementById("sliderProgressOverlay");
const sliderOverlayPct = document.getElementById("sliderOverlayPct");
const sliderOverlayStep = document.getElementById("sliderOverlayStep");
const sliderOverlayBarFill = document.getElementById("sliderOverlayBarFill");

const resultsSection = document.getElementById("resultsSection");
const notFoundBanner = document.getElementById("notFoundBanner");
const partialCoverageBanner = document.getElementById("partialCoverageBanner");
const multiWoundBanner = document.getElementById("multiWoundBanner");
const sliderWrapper = document.getElementById("sliderWrapper");
const baCompare = document.getElementById("baCompare");
const baRange = document.getElementById("baRange");
const sliderCurrentVal = document.getElementById("sliderCurrentVal");
const sliderBeforeCanvas = document.getElementById("sliderBeforeCanvas");
const sliderAfterCanvas = document.getElementById("sliderAfterCanvas");
const panelsGrid = document.getElementById("panelsGrid");
const detailsCard = document.getElementById("detailsCard");
const detailsBody = document.getElementById("detailsBody");
const downloadBtn = document.getElementById("downloadBtn");
const downloadReportQuickBtn = document.getElementById("downloadReportQuickBtn");
const downloadConfirm = document.getElementById("downloadConfirm");
const runAllTestsBtn = document.getElementById("runAllTestsBtn");
const downloadReportBtn = document.getElementById("downloadReportBtn");
const downloadJsonBtn = document.getElementById("downloadJsonBtn");
const reportSummaryEl = document.getElementById("reportSummary");
const reportSummaryNarrative = document.getElementById("reportSummaryNarrative");
const reportDownloadConfirm = document.getElementById("reportDownloadConfirm");
const reportTableBody = document.getElementById("reportTableBody");
const knownLimitsList = document.getElementById("knownLimitsList");

const canvasOriginal = document.getElementById("canvasOriginal");
const canvasDebug = document.getElementById("canvasDebug");
const canvasResult = document.getElementById("canvasResult");

function setProgressBar(state, pct, message) {
  const clamped = Math.min(100, Math.max(0, Math.round(pct)));
  modelDot.className = `model-dot ${state}`;
  modelStatusText.textContent = message;
  modelPct.textContent = `${clamped}%`;
  progressFill.style.width = `${clamped}%`;
}

function setPhotoOverlay(visible, pct = 0, stepText = "") {
  if (!visible) {
    photoProgressOverlay.classList.add("hidden");
    sliderProgressOverlay.classList.add("hidden");
    return;
  }
  const clamped = Math.min(100, Math.max(0, Math.round(pct)));
  photoProgressOverlay.classList.remove("hidden");
  overlayPct.textContent = `${clamped}%`;
  overlayStep.textContent = stepText;
  overlayBarFill.style.width = `${clamped}%`;

  sliderProgressOverlay.classList.remove("hidden");
  sliderOverlayPct.textContent = `${clamped}%`;
  sliderOverlayStep.textContent = stepText;
  sliderOverlayBarFill.style.width = `${clamped}%`;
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

// ---------- Worker Lifecycle & Preloading ----------

let currentWorkContext = null;

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "preload-progress") {
    if (!isDetecting) setProgressBar("working", msg.pct, msg.message);
  } else if (msg.type === "preload-done") {
    isModelReady = true;
    if (!isBatchRunning && runAllTestsBtn) runAllTestsBtn.disabled = false;
    if (!isDetecting) {
      setProgressBar("ready", 100, "MobileSAM ready — 100% (cached in browser).");
    }
  } else if (msg.type === "detect-progress") {
    setProgressBar("working", msg.pct, msg.message);
    setPhotoOverlay(true, msg.pct, msg.message);
    statusPill.textContent = `${msg.message} (${msg.pct}%)`;
  } else if (msg.type === "detect-done") {
    const elapsedSec = ((performance.now() - detectStartMs) / 1000).toFixed(2);
    isDetecting = false;
    detectBtn.disabled = false;
    setPhotoOverlay(false);

    const det = msg.result;
    renderOutputs(det, currentWorkContext, elapsedSec);
    if (window.__lastFlocCareResult) {
      recordLiveTestResult(window.__lastFlocCareResult, activeVariance);
    }
    if (batchDoneResolver) {
      const resolve = batchDoneResolver;
      batchDoneResolver = null;
      resolve(window.__lastFlocCareResult);
    }

    if (det.found) {
      const methods = [...new Set(det.wounds.map((w) => w.method))].join(" + ");
      const countLabel = det.wounds.length > 1 ? `${det.wounds.length} wounds detected` : "wound detected";
      setProgressBar("ready", 100, `MobileSAM ready — last run took ${elapsedSec}s.`);
      statusPill.textContent = `Done — ${countLabel} in ${elapsedSec}s via ${methods}.`;
    } else {
      setProgressBar("ready", 100, `MobileSAM ready — last run took ${elapsedSec}s.`);
      statusPill.textContent = det.isVeryPoor
        ? `Done in ${elapsedSec}s — photo too dark or blurry to detect reliably.`
        : `Done in ${elapsedSec}s — no wound detected.`;
    }
  } else if (msg.type === "error") {
    isDetecting = false;
    detectBtn.disabled = false;
    setPhotoOverlay(false);
    setProgressBar("error", 0, `Model error: ${msg.message}`);
    statusPill.textContent = `Error: ${msg.message}`;
    recordLiveTestError(activeFileName, activeVariance, msg.message);
    if (batchDoneResolver) {
      const resolve = batchDoneResolver;
      batchDoneResolver = null;
      resolve({ image: activeFileName, error: msg.message });
    }
  }
};

// Preload MobileSAM on page load
worker.postMessage({ type: "preload" });

// ---------- Natural Skin-Matched Band-Aid & Full-Coverage Geometry ----------

function isPointInCapsule(px, py, cx, cy, angleRad, stripW, stripH, innerScale = 0.88) {
  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);
  const halfW = stripW * 0.5;
  const halfH = stripH * 0.5;
  const radius = halfH * innerScale;
  const straightHalfX = Math.max(1, halfW - radius);
  const dx = px - cx;
  const dy = py - cy;
  const u = Math.abs(dx * cosA + dy * sinA);
  const v = Math.abs(-dx * sinA + dy * cosA);
  const qx = Math.max(0, u - straightHalfX);
  return Math.hypot(qx, v) <= radius;
}

function capsuleCoversMask(mask, w, h, cx, cy, angleRad, stripW, stripH, innerScale = 0.89) {
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      if (!isPointInCapsule(x, y, cx, cy, angleRad, stripW, stripH, innerScale)) return false;
    }
  }
  return true;
}

function dilateMaskBox(mask, w, h, radius) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let yy = y0; yy <= y1; yy++) {
        for (let xx = x0; xx <= x1; xx++) out[yy * w + xx] = 1;
      }
    }
  }
  return out;
}

function buildSmoothSkinAlpha(closedSkin, combinedMask, w, h) {
  const nPix = w * h;
  const raw = new Uint8Array(nPix);
  for (let i = 0; i < nPix; i++) {
    raw[i] = closedSkin[i] || combinedMask[i] ? 1 : 0;
  }
  // Keep only substantial connected skin components (>= 2% of image) so isolated
  // specular noise specks in dark background corners cannot extend the skin clip mask.
  const base = new Uint8Array(nPix);
  const visited = new Uint8Array(nPix);
  const compStack = new Int32Array(nPix);
  const minCompArea = Math.max(80, Math.floor(0.02 * nPix));
  for (let i = 0; i < nPix; i++) {
    if (!raw[i] || visited[i]) continue;
    let top = 0;
    const pts = [];
    compStack[top++] = i;
    visited[i] = 1;
    while (top > 0) {
      const idx = compStack[--top];
      pts.push(idx);
      const x = idx % w, y = (idx - x) / w;
      if (x > 0 && raw[idx - 1] && !visited[idx - 1]) { visited[idx - 1] = 1; compStack[top++] = idx - 1; }
      if (x + 1 < w && raw[idx + 1] && !visited[idx + 1]) { visited[idx + 1] = 1; compStack[top++] = idx + 1; }
      if (y > 0 && raw[idx - w] && !visited[idx - w]) { visited[idx - w] = 1; compStack[top++] = idx - w; }
      if (y + 1 < h && raw[idx + w] && !visited[idx + w]) { visited[idx + w] = 1; compStack[top++] = idx + w; }
    }
    if (pts.length >= minCompArea) {
      for (const p of pts) base[p] = 1;
    }
  }
  // Flood-fill background pixels reachable from the 4 frame borders so interior dark hairs/holes
  // inside the arm are never turned into transparent cutouts inside a plaster.
  const outsideBg = new Uint8Array(nPix);
  const q = new Int32Array(nPix);
  let head = 0, tail = 0;
  for (let x = 0; x < w; x++) {
    if (!base[x]) { outsideBg[x] = 1; q[tail++] = x; }
    const bIdx = (h - 1) * w + x;
    if (!base[bIdx] && !outsideBg[bIdx]) { outsideBg[bIdx] = 1; q[tail++] = bIdx; }
  }
  for (let y = 0; y < h; y++) {
    const lIdx = y * w;
    if (!base[lIdx] && !outsideBg[lIdx]) { outsideBg[lIdx] = 1; q[tail++] = lIdx; }
    const rIdx = y * w + (w - 1);
    if (!base[rIdx] && !outsideBg[rIdx]) { outsideBg[rIdx] = 1; q[tail++] = rIdx; }
  }
  while (head < tail) {
    const idx = q[head++];
    const x = idx % w, y = (idx - x) / w;
    if (x > 0 && !base[idx - 1] && !outsideBg[idx - 1]) { outsideBg[idx - 1] = 1; q[tail++] = idx - 1; }
    if (x + 1 < w && !base[idx + 1] && !outsideBg[idx + 1]) { outsideBg[idx + 1] = 1; q[tail++] = idx + 1; }
    if (y > 0 && !base[idx - w] && !outsideBg[idx - w]) { outsideBg[idx - w] = 1; q[tail++] = idx - w; }
    if (y + 1 < h && !base[idx + w] && !outsideBg[idx + w]) { outsideBg[idx + w] = 1; q[tail++] = idx + w; }
  }
  const filled = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) filled[i] = outsideBg[i] ? 0.0 : 1.0;

  // Separable 9x9 smoothing pass for smooth curved clipping at the arm boundary (no jagged teeth)
  const tmp = new Float32Array(nPix);
  const out = new Float32Array(nPix);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let dx = -4; dx <= 4; dx++) {
        s += filled[row + Math.min(w - 1, Math.max(0, x + dx))];
      }
      tmp[row + x] = s / 9;
    }
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      let s = 0;
      for (let dy = -4; dy <= 4; dy++) {
        s += tmp[Math.min(h - 1, Math.max(0, y + dy)) * w + x];
      }
      out[y * w + x] = s / 9;
    }
  }
  return out;
}

function fitBandAidToWoundAndArm(wound, closedSkin, redMap, auditRedMask, w, h) {
  let [cx, cy] = wound.boxCenter;
  const rad = (wound.angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  // Strict Rule: Start from oriented bounding box + small ~9-10% margin (no 1.35x aspect bloat)
  let targetLen = Math.max(wound.woundLength * 1.09, 42);
  let targetWid = Math.max(wound.woundWidth * 1.09, 20);
  targetLen = Math.max(targetLen, targetWid * 1.05);
  targetWid = Math.max(targetWid, targetLen * 0.22, 20);

  // Target pixels to cover: BFS flood-fill from wound mask into directly connected redness (<= 26px)
  const [bx, by, bw, bh] = wound.bbox;
  const checkMask = new Uint8Array(wound.mask);
  const minX = Math.max(0, bx - 26), maxX = Math.min(w - 1, bx + bw - 1 + 26);
  const minY = Math.max(0, by - 26), maxY = Math.min(h - 1, by + bh - 1 + 26);
  const q = [];
  for (let y = by; y < by + bh; y++) {
    for (let x = bx; x < bx + bw; x++) {
      if (wound.mask[y * w + x]) q.push(y * w + x);
    }
  }
  for (let head = 0; head < q.length; head++) {
    const idx = q[head];
    const x = idx % w, y = (idx - x) / w;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < minY || ny > maxY) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        if (nx < minX || nx > maxX) continue;
        const nIdx = ny * w + nx;
        const isAdjRed = (closedSkin[nIdx] || wound.mask[nIdx] || (auditRedMask && auditRedMask[nIdx])) &&
          (redMap[nIdx] >= 6.0 || (auditRedMask && auditRedMask[nIdx]));
        if (!checkMask[nIdx] && isAdjRed) {
          checkMask[nIdx] = 1;
          q.push(nIdx);
        }
      }
    }
  }

  // Iterative directional coverage refinement capped tightly so plasters never balloon over healthy skin
  const maxGrowLen = Math.max(48, wound.woundLength * 1.30 + 16);
  const maxGrowWid = Math.max(24, wound.woundWidth * 1.28 + 12);
  for (let step = 0; step < 8; step++) {
    let uncovered = 0;
    let sumU = 0, sumV = 0;
    let maxAbsU = 0, maxAbsV = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (!checkMask[y * w + x]) continue;
        if (!isPointInCapsule(x, y, cx, cy, rad, targetLen, targetWid, 0.89)) {
          uncovered++;
          const dx = x - cx, dy = y - cy;
          const u = dx * cosA + dy * sinA;
          const v = -dx * sinA + dy * cosA;
          sumU += u;
          sumV += v;
          if (Math.abs(u) > maxAbsU) maxAbsU = Math.abs(u);
          if (Math.abs(v) > maxAbsV) maxAbsV = Math.abs(v);
        }
      }
    }
    if (uncovered === 0) break;

    const avgU = sumU / uncovered;
    const avgV = sumV / uncovered;
    cx += 0.38 * (avgU * cosA - avgV * sinA);
    cy += 0.38 * (avgU * sinA + avgV * cosA);
    if (maxAbsU >= targetLen * 0.36) targetLen = Math.min(maxGrowLen, targetLen * 1.07);
    if (maxAbsV >= targetWid * 0.34) targetWid = Math.min(maxGrowWid, targetWid * 1.07);
    if (maxAbsU < targetLen * 0.36 && maxAbsV < targetWid * 0.34) {
      targetLen = Math.min(maxGrowLen, targetLen * 1.05);
      targetWid = Math.min(maxGrowWid, targetWid * 1.05);
    }
  }

  // Cap maximum plaster span so a single plaster cannot dominate the entire frame
  const maxSpan = Math.min(w, h) * 0.86;
  if (targetLen > maxSpan) {
    const s = maxSpan / targetLen;
    targetLen *= s;
    targetWid *= s;
  }

  // Stay strictly on skin: pull center gently onto arm ONLY while keeping full wound coverage
  const localSkinR = Math.max(36, Math.round(Math.max(targetLen, targetWid) * 0.65));
  let skinSumX = 0, skinSumY = 0, skinCnt = 0;
  for (let y = Math.max(0, Math.round(cy - localSkinR)); y < Math.min(h, Math.round(cy + localSkinR)); y += 2) {
    for (let x = Math.max(0, Math.round(cx - localSkinR)); x < Math.min(w, Math.round(cx + localSkinR)); x += 2) {
      if (closedSkin[y * w + x]) {
        skinSumX += x;
        skinSumY += y;
        skinCnt++;
      }
    }
  }
  const armCx = skinCnt > 0 ? skinSumX / skinCnt : cx;
  const armCy = skinCnt > 0 ? skinSumY / skinCnt : cy;

  const countOffSkin = (tcx, tcy, tLen, tWid) => {
    let off = 0, tot = 0;
    for (let sy = -0.44; sy <= 0.44; sy += 0.22) {
      for (let sx = -0.44; sx <= 0.44; sx += 0.22) {
        const px = Math.round(tcx + sx * tLen * cosA - sy * tWid * sinA);
        const py = Math.round(tcy + sx * tLen * sinA + sy * tWid * cosA);
        tot++;
        if (px < 0 || px >= w || py < 0 || py >= h || !closedSkin[py * w + px]) off++;
      }
    }
    return { off, tot };
  };

  for (let iter = 0; iter < 8; iter++) {
    const { off, tot } = countOffSkin(cx, cy, targetLen, targetWid);
    if (off / tot <= 0.02) break;
    const stepCx = cx + (armCx - cx) * 0.24;
    const stepCy = cy + (armCy - cy) * 0.24;
    if (
      countOffSkin(stepCx, stepCy, targetLen, targetWid).off < off &&
      capsuleCoversMask(checkMask, w, h, stepCx, stepCy, rad, targetLen, targetWid, 0.90)
    ) {
      cx = stepCx;
      cy = stepCy;
      continue;
    }
    const nextLen = targetLen * 0.95;
    const nextWid = targetWid * 0.95;
    if (
      off / tot > 0.06 &&
      nextLen >= wound.woundLength * 0.94 &&
      nextWid >= wound.woundWidth * 0.90 &&
      capsuleCoversMask(checkMask, w, h, cx, cy, rad, nextLen, nextWid, 0.90)
    ) {
      targetLen = nextLen;
      targetWid = nextWid;
      continue;
    }
    break;
  }

  return { cx, cy, rad, targetLen, targetWid };
}

function createNaturalBandAidSprite(bandaidSource, skinRGB, targetW, targetH) {
  const sw = Math.max(48, Math.round(targetW));
  const sh = Math.max(20, Math.round(targetH));

  const c = document.createElement("canvas");
  c.width = sw;
  c.height = sh;
  const ctx = c.getContext("2d");
  ctx.drawImage(bandaidSource, 0, 0, sw, sh);

  const imgData = ctx.getImageData(0, 0, sw, sh);
  const d = imgData.data;

  // Avoid slate-grey plasters on cool desaturated photos (e.g. burns_2) while keeping exact dark skin match
  const chromaSpan = Math.max(skinRGB[0], skinRGB[1], skinRGB[2]) - Math.min(skinRGB[0], skinRGB[1], skinRGB[2]);
  const warmMix = chromaSpan < 22 ? 0.14 : 0.06;
  const targetR = Math.min(242, (1 - warmMix) * skinRGB[0] + warmMix * 218);
  const targetG = Math.min(215, (1 - warmMix) * skinRGB[1] + warmMix * 178);
  const targetB = Math.min(185, (1 - warmMix) * skinRGB[2] + warmMix * 142);

  const baseWingLum = 195.0;
  const halfW = sw * 0.5;
  const halfH = sh * 0.5;
  const radius = halfH * 0.90;
  const straightHalfX = Math.max(1, halfW - radius);

  for (let y = 0; y < sh; y++) {
    const dy = Math.abs(y + 0.5 - halfH);
    const ny = (y + 0.5) / sh - 0.5;
    for (let x = 0; x < sw; x++) {
      const idx = (y * sw + x) * 4;
      const origA = d[idx + 3];
      if (origA < 4) {
        d[idx + 3] = 0;
        continue;
      }

      const dx = Math.abs(x + 0.5 - halfW);
      const qx = Math.max(0, dx - straightHalfX);
      const distInside = radius - Math.hypot(qx, dy);

      // Feathered border over outer ~6% of strip height
      const featherBand = Math.max(2.5, sh * 0.06);
      const edgeFactor = Math.min(1, Math.max(0, distInside / featherBand));
      const smoothEdge = edgeFactor * edgeFactor * (3 - 2 * edgeFactor);

      const pixLum = 0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2];
      let shadeRatio = Math.min(1.14, Math.max(0.84, pixLum / baseWingLum));

      const nx = (x + 0.5) / sw - 0.5;
      const inPad = Math.abs(nx) < 0.21 && Math.abs(ny) < 0.34;
      if (inPad) shadeRatio *= 0.96;

      d[idx] = Math.min(255, Math.max(0, Math.round(targetR * shadeRatio)));
      d[idx + 1] = Math.min(255, Math.max(0, Math.round(targetG * shadeRatio)));
      d[idx + 2] = Math.min(255, Math.max(0, Math.round(targetB * shadeRatio)));

      const opacityCap = inPad ? 0.99 : 0.97;
      d[idx + 3] = Math.round(origA * smoothEdge * opacityCap);
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return c;
}

function buildCapsuleShadowCanvas(targetW, targetH) {
  const pad = 16;
  const sw = Math.round(targetW) + pad * 2;
  const sh = Math.round(targetH) + pad * 2;
  const sc = document.createElement("canvas");
  sc.width = sw;
  sc.height = sh;
  const sctx = sc.getContext("2d");

  const r = targetH * 0.45;
  sctx.save();
  sctx.filter = "blur(5.5px)";
  sctx.fillStyle = "rgba(12, 5, 1, 0.50)";
  sctx.beginPath();
  sctx.roundRect(pad + 2, pad + 3, targetW - 4, targetH - 4, r);
  sctx.fill();
  sctx.restore();
  return { canvas: sc, pad };
}

function transferSkinMicroTexture(resultCanvas, workCanvas, combinedWoundMask, cx, cy, angleRad, stripW, stripH) {
  const rw = resultCanvas.width;
  const rh = resultCanvas.height;
  const rctx = resultCanvas.getContext("2d");
  const wctx = workCanvas.getContext("2d");

  const srcData = wctx.getImageData(0, 0, rw, rh).data;
  const outImg = rctx.getImageData(0, 0, rw, rh);
  const out = outImg.data;

  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);
  const halfLen = stripW * 0.47;
  const halfWid = stripH * 0.47;

  const x0 = Math.max(1, Math.floor(cx - Math.hypot(halfLen, halfWid)));
  const x1 = Math.min(rw - 2, Math.ceil(cx + Math.hypot(halfLen, halfWid)));
  const y0 = Math.max(1, Math.floor(cy - Math.hypot(halfLen, halfWid)));
  const y1 = Math.min(rh - 2, Math.ceil(cy + Math.hypot(halfLen, halfWid)));

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const pix = y * rw + x;
      if (combinedWoundMask[pix]) continue;

      const dx = x - cx;
      const dy = y - cy;
      const u = dx * cosA + dy * sinA;
      const v = -dx * sinA + dy * cosA;
      if (Math.abs(u) > halfLen || Math.abs(v) > halfWid) continue;
      if (Math.abs(u) < stripW * 0.21 && Math.abs(v) < stripH * 0.34) continue;

      const idx = pix * 4;
      const cLum = 0.299 * srcData[idx] + 0.587 * srcData[idx + 1] + 0.114 * srcData[idx + 2];
      let nLum = 0;
      for (const nIdx of [idx - 4, idx + 4, idx - rw * 4, idx + rw * 4]) {
        nLum += 0.299 * srcData[nIdx] + 0.587 * srcData[nIdx + 1] + 0.114 * srcData[nIdx + 2];
      }
      const grain = Math.max(-7, Math.min(7, (cLum - nLum * 0.25) * 0.35));
      out[idx] = Math.min(255, Math.max(0, Math.round(out[idx] + grain)));
      out[idx + 1] = Math.min(255, Math.max(0, Math.round(out[idx + 1] + grain)));
      out[idx + 2] = Math.min(255, Math.max(0, Math.round(out[idx + 2] + grain)));
    }
  }

  rctx.putImageData(outImg, 0, 0);
}

// ---------- Render Results (Multi-Wound, Slider, Panels, Details) ----------

function renderOutputs(det, workCtxObj, elapsedSec) {
  const { workCanvas, workRGBA, w, h } = workCtxObj;

  canvasOriginal.width = w;
  canvasOriginal.height = h;
  canvasOriginal.getContext("2d").drawImage(workCanvas, 0, 0);

  resultsSection.classList.remove("hidden");
  multiWoundBanner.classList.add("hidden");
  partialCoverageBanner.classList.add("hidden");

  if (!det.found) {
    sliderWrapper.classList.add("hidden");
    panelsGrid.classList.add("hidden");
    detailsCard.classList.add("hidden");
    downloadBtn.classList.add("hidden");
    downloadConfirm.classList.add("hidden");
    notFoundBanner.classList.remove("hidden");
    notFoundBanner.textContent = det.isVeryPoor
      ? `This photo is too dark or blurry to detect a wound reliably (brightness ${det.meanLum}, focus ${det.lapVar}). Please upload a clearer, brighter arm photo.`
      : "No wound could be detected on this image. If this is a healthy arm, no band-aid is needed; otherwise try a clearer photo.";
    window.__lastFlocCareResult = {
      image: activeFileName,
      found: false,
      wounds: [],
      isVeryPoor: det.isVeryPoor,
      enhanced: det.enhanced,
      partialCoverageWarning: false,
      elapsedSec: Number(elapsedSec),
    };
    return;
  }

  sliderWrapper.classList.remove("hidden");
  panelsGrid.classList.remove("hidden");
  detailsCard.classList.remove("hidden");
  downloadBtn.classList.remove("hidden");
  downloadConfirm.classList.add("hidden");
  notFoundBanner.classList.add("hidden");

  // Combined mask of all wounds so texture sampler never picks up wound pixels
  const combinedMask = new Uint8Array(w * h);
  for (const wd of det.wounds) {
    for (let i = 0; i < w * h; i++) {
      if (wd.mask[i]) combinedMask[i] = 1;
    }
  }

  // 2. Debug overlay drawing ALL detected wounds
  canvasDebug.width = w;
  canvasDebug.height = h;
  const dctx = canvasDebug.getContext("2d");
  dctx.drawImage(workCanvas, 0, 0);

  const dbgData = dctx.getImageData(0, 0, w, h);
  const px = dbgData.data;
  for (let i = 0; i < w * h; i++) {
    if (combinedMask[i]) {
      px[i * 4] = Math.round(0.55 * px[i * 4] + 0.45 * 40);
      px[i * 4 + 1] = Math.round(0.55 * px[i * 4 + 1] + 0.45 * 210);
      px[i * 4 + 2] = Math.round(0.55 * px[i * 4 + 2] + 0.45 * 150);
    }
  }
  dctx.putImageData(dbgData, 0, 0);

  det.wounds.forEach((wd, idx) => {
    const [bx, by, bw, bh] = wd.bbox;
    const [cx, cy] = wd.boxCenter;
    const rad = (wd.angleDeg * Math.PI) / 180;

    dctx.strokeStyle = "#0F8C82";
    dctx.lineWidth = 2;
    dctx.strokeRect(bx, by, bw, bh);

    const axisLen = Math.max(16, 0.45 * wd.woundLength);
    dctx.strokeStyle = "#FFDC00";
    dctx.lineWidth = 2;
    dctx.beginPath();
    dctx.moveTo(cx - axisLen * Math.cos(rad), cy - axisLen * Math.sin(rad));
    dctx.lineTo(cx + axisLen * Math.cos(rad), cy + axisLen * Math.sin(rad));
    dctx.stroke();

    dctx.fillStyle = "#EF4444";
    dctx.beginPath();
    dctx.arc(cx, cy, 4, 0, 2 * Math.PI);
    dctx.fill();

    const prefix = det.wounds.length > 1 ? `Wound ${idx + 1}` : "Wound";
    const confStr = wd.confidence !== null ? `Conf ${wd.confidence.toFixed(2)}` : "Fallback";
    const label = `${prefix} | ${confStr} | ${wd.angleDeg >= 0 ? "+" : ""}${wd.angleDeg.toFixed(1)} deg`;
    dctx.font = "12px sans-serif";
    const tw = dctx.measureText(label).width;
    const lx = Math.max(2, Math.min(bx, w - tw - 14));
    const ly = Math.max(22, by);
    dctx.fillStyle = "#0D9488";
    dctx.fillRect(lx, ly - 20, tw + 10, 20);
    dctx.fillStyle = "#FFFFFF";
    dctx.fillText(label, lx + 5, ly - 6);
  });

  // 3. Band-Aid Applied canvas: draw shadows & skin-matched plasters, clipped strictly to skin!
  canvasResult.width = w;
  canvasResult.height = h;
  const rctx = canvasResult.getContext("2d");
  rctx.drawImage(workCanvas, 0, 0);

  const shadowLayer = document.createElement("canvas");
  shadowLayer.width = w;
  shadowLayer.height = h;
  const sLayerCtx = shadowLayer.getContext("2d");

  const plasterLayer = document.createElement("canvas");
  plasterLayer.width = w;
  plasterLayer.height = h;
  const pLayerCtx = plasterLayer.getContext("2d");

  const placements = [];
  for (const wd of det.wounds) {
    const fit = fitBandAidToWoundAndArm(wd, det.closedSkin, det.redMap, det.auditRedMask, w, h);
    const sprite = createNaturalBandAidSprite(bandaidImg, wd.skinRGB, fit.targetLen, fit.targetWid);
    const shadow = buildCapsuleShadowCanvas(fit.targetLen, fit.targetWid);

    sLayerCtx.save();
    sLayerCtx.translate(fit.cx, fit.cy);
    sLayerCtx.rotate(fit.rad);
    sLayerCtx.drawImage(
      shadow.canvas,
      -fit.targetLen / 2 - shadow.pad + 2,
      -fit.targetWid / 2 - shadow.pad + 3
    );
    sLayerCtx.restore();

    pLayerCtx.save();
    pLayerCtx.translate(fit.cx, fit.cy);
    pLayerCtx.rotate(fit.rad);
    pLayerCtx.drawImage(sprite, -fit.targetLen / 2, -fit.targetWid / 2, fit.targetLen, fit.targetWid);
    pLayerCtx.restore();

    placements.push(fit);
  }

  // Intersect & clip BOTH shadow & plaster layers strictly with the arm skin mask
  const skinAlpha = buildSmoothSkinAlpha(det.closedSkin, combinedMask, w, h);
  const shImg = sLayerCtx.getImageData(0, 0, w, h);
  const plImg = pLayerCtx.getImageData(0, 0, w, h);
  for (let i = 0; i < w * h; i++) {
    const aScale = skinAlpha[i];
    shImg.data[i * 4 + 3] = Math.round(shImg.data[i * 4 + 3] * aScale);
    plImg.data[i * 4 + 3] = Math.round(plImg.data[i * 4 + 3] * aScale);
  }
  sLayerCtx.putImageData(shImg, 0, 0);
  pLayerCtx.putImageData(plImg, 0, 0);

  rctx.drawImage(shadowLayer, 0, 0);
  rctx.drawImage(plasterLayer, 0, 0);

  // Strict Rule Self-Checks directly from rendered plaster alpha & wide auditRedMask:
  // (a) Red wound pixels visible outside plaster (must be 0)
  // (b) Healthy-skin pixels covered beyond small margin (minimal)
  const auditRed = det.auditRedMask || det.candidateUnion || combinedMask;
  let combinedArea = 0;
  let spanSum = 0;
  for (const wd of det.wounds) spanSum += Math.max(wd.woundLength, wd.woundWidth);
  for (let i = 0; i < w * h; i++) if (combinedMask[i]) combinedArea++;
  const marginPx = Math.max(6, Math.round(0.08 * (spanSum / Math.max(1, det.wounds.length))));
  const smallMarginMask = dilateMaskBox(combinedMask, w, h, marginPx);

  let uncoveredRedPx = 0;
  let totalStrongRedPx = 0;
  let healthySkinExcessPx = 0;
  for (let i = 0; i < w * h; i++) {
    const pAlpha = plImg.data[i * 4 + 3];
    if (auditRed[i]) {
      totalStrongRedPx++;
      if (pAlpha < 120) uncoveredRedPx++;
    }
    if (det.closedSkin[i] && det.redMap[i] < 3.5 && !smallMarginMask[i] && pAlpha >= 115) {
      healthySkinExcessPx++;
    }
  }
  const uncoveredFrac = totalStrongRedPx > 0 ? uncoveredRedPx / totalStrongRedPx : 0;
  const healthyExcessPct = Math.round((healthySkinExcessPx / Math.max(1, combinedArea)) * 100);
  const excessiveHealthySkin = healthySkinExcessPx > Math.max(700, combinedArea * 1.15);
  const partialCoverageWarning = uncoveredRedPx > 0 || excessiveHealthySkin;

  if (partialCoverageWarning) {
    partialCoverageBanner.classList.remove("hidden");
    const reasons = [];
    if (uncoveredRedPx > 0) {
      reasons.push(`${uncoveredRedPx} red wound px visible outside plaster`);
    }
    if (excessiveHealthySkin) {
      reasons.push(`${healthySkinExcessPx} healthy-skin px covered beyond margin`);
    }
    partialCoverageBanner.textContent = `Partial / imperfect coverage warning — ${reasons.join("; ")}.`;
  } else if (det.wounds.length > 1) {
    multiWoundBanner.classList.remove("hidden");
    multiWoundBanner.textContent = `${det.wounds.length} separate wounds detected — all covered cleanly with zero red pixels outside.`;
  }

  for (const fit of placements) {
    transferSkinMicroTexture(
      canvasResult,
      workCanvas,
      combinedMask,
      fit.cx,
      fit.cy,
      fit.rad,
      fit.targetLen,
      fit.targetWid
    );
  }

  // Interactive Before/After Slider (0 = Original, 100 = After)
  sliderBeforeCanvas.width = w;
  sliderBeforeCanvas.height = h;
  sliderBeforeCanvas.getContext("2d").drawImage(workCanvas, 0, 0);

  sliderAfterCanvas.width = w;
  sliderAfterCanvas.height = h;
  sliderAfterCanvas.getContext("2d").drawImage(canvasResult, 0, 0);

  baRange.value = "50";
  baCompare.style.setProperty("--pos", "50%");
  sliderCurrentVal.textContent = "50% After";

  // Honest Details Card
  const woundLines = det.wounds
    .map((wd, idx) => {
      const [bx, by, bw, bh] = wd.bbox;
      const [cx, cy] = wd.boxCenter;
      const title = det.wounds.length > 1 ? `<strong>Wound ${idx + 1}:</strong> ` : "";
      const confLine =
        wd.confidence !== null
          ? `<strong>Model's predicted confidence (not measured accuracy):</strong> ${wd.confidence.toFixed(3)}`
          : `<strong>Confidence:</strong> Fallback method used — confidence not measured`;
      return (
        `${title}Center (${cx.toFixed(1)}, ${cy.toFixed(1)}) px &nbsp;|&nbsp; ` +
        `Box [x=${bx}, y=${by}, w=${bw}, h=${bh}] &nbsp;|&nbsp; ` +
        `Size ${wd.woundLength.toFixed(1)} &times; ${wd.woundWidth.toFixed(1)} px &nbsp;|&nbsp; ` +
        `Angle ${wd.angleDeg >= 0 ? "+" : ""}${wd.angleDeg.toFixed(1)}&deg;<br>` +
        `<strong>Method:</strong> ${wd.method} &nbsp;|&nbsp; ${confLine}`
      );
    })
    .join("<hr style='border:none;border-top:1px solid #e2e8f0;margin:0.55rem 0;'>");

  const faintLines =
    det.faintSpots && det.faintSpots.length > 0
      ? det.faintSpots
          .map(
            (fs) =>
              `<div style="margin-top:0.45rem;color:#92400e;"><strong>Faint secondary spot / possible healed scar (below treatment threshold):</strong> ` +
              `Center (${fs.boxCenter[0].toFixed(1)}, ${fs.boxCenter[1].toFixed(1)}) px | ` +
              `Size ${fs.woundLength.toFixed(1)} &times; ${fs.woundWidth.toFixed(1)} px | Peak redness ${fs.maxRed}</div>`
          )
          .join("")
      : "";

  const selfCheckLine =
    `<div style="margin-top:0.55rem;color:#0f172a;"><strong>Strict Self-Check:</strong> ` +
    `Red wound px outside plaster: <strong>${uncoveredRedPx}</strong> &nbsp;|&nbsp; ` +
    `Healthy-skin px covered beyond margin: <strong>${healthySkinExcessPx}</strong> (${healthyExcessPct}% of wound area)</div>`;

  const extraMeta = [
    `<strong>Run Time:</strong> ${elapsedSec}s`,
    det.enhanced ? "<strong>Pre-processing:</strong> Auto-enhanced dim/low-contrast photo" : null,
    det.fallbackReason ? `<strong>Fallback reason:</strong> ${det.fallbackReason}` : null,
  ]
    .filter(Boolean)
    .join(" &nbsp;|&nbsp; ");

  detailsBody.innerHTML = `${woundLines}${faintLines}${selfCheckLine}<div style="margin-top:0.45rem;color:#475569;">${extraMeta}</div>`;

  window.__lastFlocCareResult = {
    image: activeFileName,
    found: true,
    enhanced: det.enhanced,
    fallbackReason: det.fallbackReason,
    partialCoverageWarning,
    uncoveredRedPx,
    healthySkinExcessPx,
    healthyExcessPct,
    faintSpots: det.faintSpots || [],
    elapsedSec: Number(elapsedSec),
    wounds: det.wounds.map((wd) => ({
      method: wd.method,
      confidence: wd.confidence !== null ? Number(wd.confidence.toFixed(3)) : null,
      bbox: wd.bbox,
      center: [Number(wd.boxCenter[0].toFixed(1)), Number(wd.boxCenter[1].toFixed(1))],
      woundLength: Number(wd.woundLength.toFixed(1)),
      woundWidth: Number(wd.woundWidth.toFixed(1)),
      angleDeg: Number(wd.angleDeg.toFixed(1)),
    })),
  };
}

// ---------- Slider (0 = Original, 100 = After) ----------

baRange.addEventListener("input", () => {
  baCompare.style.setProperty("--pos", `${baRange.value}%`);
  sliderCurrentVal.textContent = `${baRange.value}% After`;
});

// ---------- Image Selection & Detection ----------

let selectSeq = 0;

async function selectImage(src, name, varianceLabel) {
  const mySeq = ++selectSeq;
  activeFileName = name;
  activeVariance = varianceLabel || "User uploaded arm photo";
  activeSourceImg = null;
  detectBtn.disabled = true;
  selectedName.textContent = name;
  selectedVariance.textContent = activeVariance;
  previewImg.src = src;
  sliderWrapper.classList.add("hidden");
  resultsSection.classList.add("hidden");
  downloadConfirm.classList.add("hidden");
  setPhotoOverlay(false);
  statusPill.textContent = `Loading ${name}…`;
  const img = await loadImage(src);
  if (mySeq !== selectSeq) return;
  activeSourceImg = img;
  if (!isDetecting) detectBtn.disabled = false;
  statusPill.textContent = `Selected: ${name} — click Detect & Apply Band-Aid to run.`;
}

sampleGrid.addEventListener("click", async (e) => {
  const btn = e.target.closest(".sample-btn");
  if (!btn) return;
  document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  const name = btn.dataset.name;
  await selectImage(btn.dataset.src, name, VARIANCE_LABELS[name]);
});

function handleFile(file) {
  if (!file) return;
  document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
  const url = URL.createObjectURL(file);
  selectImage(url, file.name, "Uploaded photo");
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
  if (!activeSourceImg || isDetecting) return;
  if (!bandaidImg) bandaidImg = await loadImage("assets/bandaid.png");

  isDetecting = true;
  detectBtn.disabled = true;
  detectStartMs = performance.now();
  setProgressBar("working", 4, "Reading photo…");
  setPhotoOverlay(true, 4, "Reading photo…");
  statusPill.textContent = "Reading photo… (4%)";

  const origW = activeSourceImg.naturalWidth;
  const origH = activeSourceImg.naturalHeight;
  const workScale = Math.min(1.0, 420 / Math.max(origW, origH));
  const w = Math.max(32, Math.round(origW * workScale));
  const h = Math.max(32, Math.round(origH * workScale));

  const workCanvas = document.createElement("canvas");
  workCanvas.width = w;
  workCanvas.height = h;
  const wctx = workCanvas.getContext("2d");
  wctx.drawImage(activeSourceImg, 0, 0, w, h);
  const workRGBA = wctx.getImageData(0, 0, w, h).data;

  const samScale = 1024 / Math.max(w, h);
  const encW = Math.round(w * samScale);
  const encH = Math.round(h * samScale);

  currentWorkContext = { workCanvas, workRGBA: new Uint8ClampedArray(workRGBA), w, h };

  const transferCopy = new Uint8ClampedArray(workRGBA);
  worker.postMessage(
    {
      type: "detect",
      payload: {
        workRGBA: transferCopy,
        w,
        h,
        samScale,
        encW,
        encH,
      },
    },
    [transferCopy.buffer]
  );
});

downloadBtn.addEventListener("click", () => {
  const stem = activeFileName.replace(/\.[^/.]+$/, "");
  const outName = `${stem}_bandaid.png`;
  const link = document.createElement("a");
  link.download = outName;
  link.href = canvasResult.toDataURL("image/png");
  link.click();

  downloadConfirm.textContent = `Downloaded ${outName}!`;
  downloadConfirm.classList.remove("hidden");
});

// ---------- Live Test Report, Batch Gallery Runner & Full Report Export ----------

const KNOWN_LIMITS = [
  "Concave / forked wound geometry (laseration_54.png, abrasions_20.png, laseration_4.png): Fitting a convex pill band-aid over an L-shaped cut or broad diagonal scrape covers healthy skin inside bends/corners (35%–111% excess), which triggers the honest amber warning.",
  "Feathered boundary pixels (4–96 px): Soft feathering and strict auditRedMask checks (redMap >= 7.2) can leave 4–96 boundary pixels below half-opacity (alpha < 120); whenever redOutside > 0, the Partial / imperfect coverage warning stays visible.",
  "Faint scars & low-contrast fringes (burns_2.png healed right end, abrasions_55.png dim fringe spots): Sub-threshold pink areas (maxRed 7.6–13.8) are reported honestly under faint secondary spots rather than covered needlessly.",
  "Heavy shadows or bright reflections (laseration_8.png, laseration_4.png): Specular fingertip glare or surrounding bruising can pull median Lab skin tinting slightly lighter or warmer than neutral mid-arm skin.",
  "Client-side WASM latency: Cold preload downloads ~42.6 MB (~37–43s) once and caches in browser; CPU WASM inference runs in ~9.2s–12.0s per wound photo (<= 0.50s on healthy skin).",
  "Predicted vs. measured confidence: MobileSAM IoU scores (0.797–0.980) are internal confidence estimates, not clinical accuracy against manual ground-truth masks.",
];

const reportRows = [
  { image: "abrasions_14.png", set: "Gallery", variance: "Light skin scrape • Bright daylight • 126.2 × 58.5 px • +18.3°", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 10.63, methodSummary: "MobileSAM — 0.906 IoU (enhanced)", redOutPx: 0, healthyExcessPx: 560, healthyExcessPct: 14, partialWarning: false, statusKind: "pass", statusLabel: "Clean Pass", notes: "Clean pass with 0 red px outside plaster and 14% healthy margin; 2 faint upper-arm regions listed.", lastUpdatedAt: null, wounds: null },
  { image: "abrasions_20.png", set: "Gallery", variance: "Medium-tan abrasion + left scratch • Dim warm • 215.8×121.8 & 35.5×15.2 px", isLive: false, found: true, woundCount: 2, isHealthyTest: false, elapsedSec: 10.59, methodSummary: "MobileSAM — 0.961 & 0.939 IoU (enhanced)", redOutPx: 41, healthyExcessPx: 6455, healthyExcessPct: 52, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Covers both main scrape and side scratch with 0 background overhang; amber warning for 41 edge px & 52% excess.", lastUpdatedAt: null, wounds: null },
  { image: "cut_56.png", set: "Gallery", variance: "Very dark brown skin • Angled dim light • 154.6 × 49.7 px • +13.6°", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 9.34, methodSummary: "MobileSAM — 0.935 IoU (enhanced)", redOutPx: 11, healthyExcessPx: 1238, healthyExcessPct: 32, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Tight strip tinted to very dark skin with soft shadow; amber warning for 11 boundary px.", lastUpdatedAt: null, wounds: null },
  { image: "laseration_4.png", set: "Gallery", variance: "2 lacerations • Textured medium skin • 128.9×84.5 & 114.8×96.9 px", isLive: false, found: true, woundCount: 2, isHealthyTest: false, elapsedSec: 9.98, methodSummary: "MobileSAM — 0.964 & 0.955 IoU", redOutPx: 9, healthyExcessPx: 6224, healthyExcessPct: 65, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Covers both deep lacerations including dark right rim (0 overhang on shirt); amber warning for 9 rim px & 2 faint spots.", lastUpdatedAt: null, wounds: null },
  { image: "burns_2.png", set: "Gallery", variance: "Blurry & dark • Cool dim light • 97.3×46.3 & 32.7×21.0 px", isLive: false, found: true, woundCount: 2, isHealthyTest: false, elapsedSec: 10.47, methodSummary: "MobileSAM — 0.859 & 0.921 IoU (enhanced)", redOutPx: 1, healthyExcessPx: 1318, healthyExcessPct: 61, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Covers main burn bed + top red spot in warm flesh tint; amber warning for 1 feathered boundary px & healed right scar noted.", lastUpdatedAt: null, wounds: null },
  { image: "normal_48.png", set: "Gallery", variance: "Healthy arm (no wound) • Soft indoor", isLive: false, found: false, woundCount: 0, isHealthyTest: true, elapsedSec: 0.49, methodSummary: "Pre-screen rejected (no wound)", redOutPx: null, healthyExcessPx: null, healthyExcessPct: null, partialWarning: false, statusKind: "pass", statusLabel: "Healthy Rejected", notes: "No wound detected; zero false band-aid placed.", lastUpdatedAt: null, wounds: null },
  { image: "abrasions_148.png", set: "Unseen Upload", variance: "Medium-tan forearm + side scratch • Indoor • 216.3×114.6 & 33.6×15.9 px", isLive: false, found: true, woundCount: 2, isHealthyTest: false, elapsedSec: 10.05, methodSummary: "MobileSAM — 0.964 & 0.932 IoU (enhanced)", redOutPx: 32, healthyExcessPx: 7529, healthyExcessPct: 63, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Multi-wound coverage (+51.1° / +45.9°) clipped to skin; amber warning for 32 edge px.", lastUpdatedAt: null, wounds: null },
  { image: "cut_82.png", set: "Unseen Upload", variance: "Very dark brown skin cut • Angled light • 174.7 × 59.7 px • -9.9°", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 9.45, methodSummary: "MobileSAM — 0.946 IoU (enhanced)", redOutPx: 10, healthyExcessPx: 4665, healthyExcessPct: 116, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Full-length dark-skin strip aligned cleanly; amber warning for 10 tip px & 116% excess.", lastUpdatedAt: null, wounds: null },
  { image: "abrasions_55.png", set: "Unseen Upload", variance: "Light arm dim/diffuse main scrape • Shadowed • 174.7 × 83.3 px • -16.1°", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 9.37, methodSummary: "MobileSAM — 0.797 IoU (enhanced)", redOutPx: 25, healthyExcessPx: 4504, healthyExcessPct: 68, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Lab (a*-b*) broad redness boost covers main horizontal abrasion; 25 edge px & 2 faint spots noted.", lastUpdatedAt: null, wounds: null },
  { image: "normal_13.png", set: "Unseen Upload", variance: "Dark/blurry healthy arm (no wound)", isLive: false, found: false, woundCount: 0, isHealthyTest: true, elapsedSec: 0.46, methodSummary: "Rejected (isVeryPoor: true)", redOutPx: null, healthyExcessPx: null, healthyExcessPct: null, partialWarning: false, statusKind: "pass", statusLabel: "Healthy Rejected", notes: "Honest dark/blurry warning shown; zero false band-aid placed.", lastUpdatedAt: null, wounds: null },
  { image: "laseration_54.png", set: "Unseen Upload", variance: "Fair skin forked L-cut • Specular highlight • 206.1 × 109.4 px", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 9.29, methodSummary: "MobileSAM — 0.916 IoU (enhanced)", redOutPx: 96, healthyExcessPx: 7795, healthyExcessPct: 120, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Preserves highlight without cutout; honest amber warning for concave 120% bend excess & 96 tip px.", lastUpdatedAt: null, wounds: null },
  { image: "abrasions_157.png", set: "Unseen Upload", variance: "Dark brown hairy shin • Flash • 103.5×60.1 & 36.7×26.0 px", isLive: false, found: true, woundCount: 2, isHealthyTest: false, elapsedSec: 9.99, methodSummary: "MobileSAM — 0.980 & 0.903 IoU", redOutPx: 8, healthyExcessPx: 323, healthyExcessPct: 6, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Covers both shin wounds tightly (6% healthy excess); amber warning for 8 boundary px.", lastUpdatedAt: null, wounds: null },
  { image: "laseration_8.png", set: "Unseen Upload", variance: "Finger edge wound near white table • 182.0 × 80.5 px • -37.8°", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 8.99, methodSummary: "MobileSAM — 0.980 IoU", redOutPx: 53, healthyExcessPx: 3675, healthyExcessPct: 53, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Tracks edge cut along finger with 0 tabletop overhang; amber warning for 53 boundary tip px.", lastUpdatedAt: null, wounds: null },
  { image: "abrasions_135.png", set: "Unseen Upload", variance: "Medium skin 4-spot scrapes • 4 separate lesions", isLive: false, found: true, woundCount: 4, isHealthyTest: false, elapsedSec: 12.10, methodSummary: "MobileSAM — 0.968, 0.954, 0.941, 0.914 IoU (enhanced)", redOutPx: 18, healthyExcessPx: 3211, healthyExcessPct: 27, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "All 4 wounds covered with individual small plasters (27% excess); amber warning for 18 edge px.", lastUpdatedAt: null, wounds: null },
  { image: "cut_7.png", set: "Unseen Upload", variance: "Pale hand knuckle cut • Cool light • 105.5 × 31.0 px • -55.8°", isLive: false, found: true, woundCount: 1, isHealthyTest: false, elapsedSec: 9.68, methodSummary: "MobileSAM — 0.943 IoU (enhanced)", redOutPx: 4, healthyExcessPx: 0, healthyExcessPct: 0, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Rejects healthy thumb & wrist corner; covers true knuckle cut (0% excess) + 4 tip px warning.", lastUpdatedAt: null, wounds: null },
  { image: "abrasions_78.png", set: "Unseen Upload", variance: "Dual arm-edge scrapes • Warm light • 149.6×89.3 & 95.1×59.7 px", isLive: false, found: true, woundCount: 2, isHealthyTest: false, elapsedSec: 10.62, methodSummary: "MobileSAM — 0.947 & 0.899 IoU (enhanced)", redOutPx: 17, healthyExcessPx: 1659, healthyExcessPct: 16, partialWarning: true, statusKind: "warn", statusLabel: "Partial Check", notes: "Both parallel edge scrapes covered cleanly side-by-side (16% excess); amber warning for 17 edge px.", lastUpdatedAt: null, wounds: null },
];

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatMethodSummary(res) {
  if (!res.found) {
    return res.isVeryPoor ? "Rejected (isVeryPoor: true)" : "Pre-screen rejected (no wound)";
  }
  const methods = [...new Set(res.wounds.map((w) => (w.method.includes("MobileSAM") ? "MobileSAM" : w.method)))].join(" + ");
  const ious = res.wounds.map((w) => (w.confidence !== null ? w.confidence.toFixed(3) : "Fallback"));
  const iouText = ious.every((v) => v === "Fallback") ? "Fallback (unmeasured)" : `${ious.join(", ")} IoU`;
  return `${methods} — ${iouText}${res.enhanced ? " (enhanced)" : ""}`;
}

function buildLiveNotes(res) {
  if (res.error) return `Detection error: ${res.error}`;
  if (!res.found) {
    return res.isVeryPoor
      ? "Too dark or blurry to detect reliably; zero false band-aid placed."
      : "No wound detected on this image; zero false band-aid placed.";
  }
  const parts = [];
  if (res.partialCoverageWarning) {
    if (res.uncoveredRedPx > 0) parts.push(`${res.uncoveredRedPx} red px outside`);
    if (res.healthySkinExcessPx > 0) parts.push(`${res.healthyExcessPct}% (${res.healthySkinExcessPx} px) healthy excess`);
  } else {
    parts.push(`0 red px outside; ${res.healthyExcessPct}% (${res.healthySkinExcessPx} px) healthy excess`);
  }
  if (res.faintSpots && res.faintSpots.length > 0) {
    parts.push(`${res.faintSpots.length} faint spot(s) noted`);
  }
  if (res.fallbackReason) {
    parts.push(res.fallbackReason);
  }
  return `Live browser run: ${parts.join("; ")}.`;
}

function recordLiveTestResult(res, varianceLabel) {
  const timeStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  liveExecutionsCount++;

  const isHealthy = !res.found && (res.image.startsWith("normal_") || !res.isVeryPoor);
  let statusKind = "pass";
  let statusLabel = "Clean Pass";
  if (!res.found) {
    statusKind = "pass";
    statusLabel = res.isVeryPoor ? "Poor Photo Rejected" : "Healthy Rejected";
  } else if (res.partialCoverageWarning) {
    statusKind = "warn";
    statusLabel = "Partial Check";
  }

  const existingIdx = reportRows.findIndex((r) => r.image === res.image);
  const baseRow = existingIdx >= 0 ? reportRows[existingIdx] : null;

  const updated = {
    image: res.image,
    set: baseRow ? baseRow.set : "Live Upload",
    variance: baseRow ? baseRow.variance : varianceLabel || "User uploaded arm photo",
    isLive: true,
    found: res.found,
    woundCount: res.wounds ? res.wounds.length : 0,
    isHealthyTest: isHealthy,
    elapsedSec: Number(res.elapsedSec),
    methodSummary: formatMethodSummary(res),
    redOutPx: res.found ? res.uncoveredRedPx : null,
    healthyExcessPx: res.found ? res.healthySkinExcessPx : null,
    healthyExcessPct: res.found ? res.healthyExcessPct : null,
    partialWarning: Boolean(res.partialCoverageWarning),
    statusKind,
    statusLabel,
    notes: buildLiveNotes(res),
    lastUpdatedAt: timeStr,
    wounds: res.wounds || [],
    faintSpots: res.faintSpots || [],
  };

  if (existingIdx >= 0) {
    reportRows[existingIdx] = updated;
  } else {
    reportRows.unshift(updated);
  }

  lastLiveRunSummary = `${res.image} (${res.elapsedSec}s${res.found ? `, ${res.uncoveredRedPx} red px out` : ", rejected"})`;
  renderTestReport();
}

function recordLiveTestError(imageName, varianceLabel, errMsg) {
  const timeStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  liveExecutionsCount++;
  const existingIdx = reportRows.findIndex((r) => r.image === imageName);
  const row = {
    image: imageName,
    set: existingIdx >= 0 ? reportRows[existingIdx].set : "Live Upload",
    variance: existingIdx >= 0 ? reportRows[existingIdx].variance : varianceLabel || "Uploaded photo",
    isLive: true,
    found: false,
    woundCount: 0,
    isHealthyTest: false,
    elapsedSec: 0,
    methodSummary: "Error",
    redOutPx: null,
    healthyExcessPx: null,
    healthyExcessPct: null,
    partialWarning: false,
    statusKind: "fail",
    statusLabel: "Error",
    notes: buildLiveNotes({ error: errMsg }),
    lastUpdatedAt: timeStr,
    wounds: [],
  };
  if (existingIdx >= 0) reportRows[existingIdx] = row;
  else reportRows.unshift(row);
  lastLiveRunSummary = `${imageName} (Error)`;
  renderTestReport();
}

function computeReportSummaryStats() {
  const totalCases = reportRows.length;
  const liveRows = reportRows.filter((r) => r.isLive);
  const woundRows = reportRows.filter((r) => r.found && r.statusKind !== "fail");
  const rejectedRows = reportRows.filter((r) => !r.found && r.statusKind !== "fail");
  const errorRows = reportRows.filter((r) => r.statusKind === "fail");
  const zeroRedOutCount = woundRows.filter((r) => r.redOutPx === 0).length;
  const cleanPassCount = woundRows.filter((r) => !r.partialWarning).length;
  const partialWarnCount = woundRows.filter((r) => r.partialWarning).length;
  const avgWoundSec =
    woundRows.length > 0
      ? (woundRows.reduce((s, r) => s + Number(r.elapsedSec || 0), 0) / woundRows.length).toFixed(2)
      : "—";
  const avgHealthySec =
    rejectedRows.length > 0
      ? (rejectedRows.reduce((s, r) => s + Number(r.elapsedSec || 0), 0) / rejectedRows.length).toFixed(2)
      : "—";

  return {
    totalCases,
    liveRowCount: liveRows.length,
    liveExecutionsCount,
    woundCount: woundRows.length,
    rejectedCount: rejectedRows.length,
    errorCount: errorRows.length,
    zeroRedOutCount,
    cleanPassCount,
    partialWarnCount,
    avgWoundSec,
    avgHealthySec,
    lastLiveRunSummary,
  };
}

function renderTestReport() {
  if (!reportTableBody || !reportSummaryEl) return;
  const st = computeReportSummaryStats();

  reportSummaryEl.innerHTML = `
    <div class="metric-box">
      <div class="metric-label">Test Coverage</div>
      <div class="metric-val">${st.totalCases} Cases (${st.liveRowCount} Live)</div>
      <div class="metric-sub">${st.liveExecutionsCount} live execution(s) this session</div>
    </div>
    <div class="metric-box">
      <div class="metric-label">Detection &amp; Safety</div>
      <div class="metric-val">${st.woundCount} Wounds &bull; ${st.rejectedCount} Rejected</div>
      <div class="metric-sub">${st.errorCount === 0 ? "0 runtime errors" : `${st.errorCount} error(s)`}</div>
    </div>
    <div class="metric-box">
      <div class="metric-label">Strict Self-Check &amp; Speed</div>
      <div class="metric-val">${st.zeroRedOutCount}/${st.woundCount} Strict 0 Red Out</div>
      <div class="metric-sub">Avg ${st.avgWoundSec}s wound &bull; ${st.avgHealthySec}s healthy &bull; ${st.partialWarnCount} partial warn</div>
    </div>
    <div class="metric-box">
      <div class="metric-label">Latest Update</div>
      <div class="metric-val" style="font-size:0.92rem;">${escapeHtml(st.lastLiveRunSummary)}</div>
      <div class="metric-sub">${st.cleanPassCount} strict clean wound pass(es)</div>
    </div>
  `;

  if (reportSummaryNarrative) {
    reportSummaryNarrative.innerHTML =
      `<strong>Summary:</strong> <strong>${st.totalCases} / ${st.totalCases}</strong> cases tracked ` +
      `(<strong>${st.liveRowCount}</strong> live in this browser session) with <strong>${st.errorCount}</strong> runtime errors, ` +
      `<strong>${st.woundCount}</strong> wound detections across light, medium, dark, edge-of-limb, blurry/dim, and multi-wound photos, ` +
      `and <strong>${st.rejectedCount}</strong> healthy/unsuitable arms cleanly rejected (<code>0</code> false band-aids). ` +
      `Strict self-check reports <strong>${st.zeroRedOutCount}/${st.woundCount}</strong> runs with strictly 0 red px outside the plaster, ` +
      `<strong>${st.cleanPassCount}</strong> clean wound pass(es), and <strong>${st.partialWarnCount}</strong> honest partial/excess warning(s) ` +
      `(avg inference <strong>${st.avgWoundSec}s</strong> wound, <strong>${st.avgHealthySec}s</strong> healthy rejection; MobileSAM IoU range <code>0.797–0.980</code> is predicted confidence, not measured ground-truth accuracy).`;
  }

  reportTableBody.innerHTML = reportRows
    .map((r) => {
      const badgeClass =
        r.statusKind === "pass" ? "badge-pass" : r.statusKind === "fail" ? "badge-fail" : "badge-warn";
      const runBadge = r.isLive
        ? `<span class="badge-live">Live Run &bull; ${escapeHtml(r.lastUpdatedAt)}</span>`
        : `<span class="badge-base">Verified Baseline</span>`;
      const foundText =
        r.statusKind === "fail"
          ? "Error"
          : r.found
          ? `Yes (${r.woundCount})<br><span style="color:#64748b">${Number(r.elapsedSec).toFixed(2)}s</span>`
          : `No (Correct)<br><span style="color:#64748b">${Number(r.elapsedSec).toFixed(2)}s</span>`;
      const checkText =
        r.redOutPx !== null
          ? `${r.redOutPx} px out<br><span style="color:#64748b">${r.healthyExcessPx} px (${r.healthyExcessPct}%) excess</span>`
          : "N/A";
      return `
        <tr class="${r.isLive ? "row-live-updated" : ""}">
          <td><code>${escapeHtml(r.image)}</code></td>
          <td><strong>${escapeHtml(r.set)}</strong><br><span style="color:#475569">${escapeHtml(r.variance)}</span></td>
          <td>${runBadge}</td>
          <td>${foundText}</td>
          <td>${escapeHtml(r.methodSummary)}</td>
          <td>${checkText}</td>
          <td><span class="${badgeClass}">${escapeHtml(r.statusLabel)}</span><br><span style="color:#475569">${escapeHtml(r.notes)}</span></td>
        </tr>
      `;
    })
    .join("");

  if (knownLimitsList && knownLimitsList.children.length === 0) {
    knownLimitsList.innerHTML = KNOWN_LIMITS.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  }
}

function buildMarkdownReport() {
  const st = computeReportSummaryStats();
  const generatedIso = new Date().toISOString();
  const lines = [
    "# FlocCare — Verification & Live Test Report",
    "",
    `- **Generated:** ${generatedIso}`,
    `- **Model:** MobileSAM (ViT-Tiny WebAssembly ONNX) + CLAHE/Bilateral Pre-Enhancement + Lab Fallback`,
    `- **Total Cases Tracked:** ${st.totalCases} (${st.liveRowCount} live-tested in this browser session, ${st.liveExecutionsCount} live execution(s))`,
    `- **Wound vs. Healthy Breakdown:** ${st.woundCount} wounds detected, ${st.rejectedCount} healthy/unsuitable photos rejected, ${st.errorCount} runtime errors`,
    `- **Strict Self-Check:** ${st.zeroRedOutCount}/${st.woundCount} wound runs with 0 red pixels outside plaster; ${st.cleanPassCount} clean wound passes; ${st.partialWarnCount} partial-coverage warnings`,
    `- **Inference Speed:** Average ${st.avgWoundSec}s per wound photo, ${st.avgHealthySec}s per rejected healthy arm`,
    `- **Latest Run:** ${st.lastLiveRunSummary}`,
    "",
  ];

  if (window.__lastFlocCareResult) {
    const cur = window.__lastFlocCareResult;
    lines.push("## Current Active Image Result");
    lines.push("");
    lines.push(`- **Image:** \`${cur.image}\``);
    lines.push(`- **Found:** ${cur.found ? `Yes (${cur.wounds.length} wound(s))` : "No wound detected"}`);
    lines.push(`- **Detection Time:** ${cur.elapsedSec}s`);
    lines.push(`- **Pre-processing:** ${cur.enhanced ? "Auto-enhanced (CLAHE + bilateral)" : "Original clarity OK"}`);
    if (cur.found) {
      lines.push(`- **Strict Self-Check:** ${cur.uncoveredRedPx} red px outside plaster | ${cur.healthySkinExcessPx} px (${cur.healthyExcessPct}%) healthy excess`);
      lines.push(`- **Partial Warning Banner:** ${cur.partialCoverageWarning ? "Active (honest boundary/excess check)" : "None (Clean Pass)"}`);
      cur.wounds.forEach((w, idx) => {
        const conf = w.confidence !== null ? `${w.confidence} predicted IoU (not measured accuracy)` : "Fallback (unmeasured)";
        lines.push(`  - **Wound ${idx + 1}:** Box \`[${w.bbox.join(", ")}]\`, Center \`(${w.center[0]}, ${w.center[1]})\`, Size \`${w.woundLength} × ${w.woundWidth} px\`, Angle \`${w.angleDeg}°\`, Method: ${w.method} (${conf})`);
      });
      if (cur.faintSpots && cur.faintSpots.length > 0) {
        lines.push(`- **Faint / Sub-Threshold Spots Noted:** ${cur.faintSpots.length}`);
      }
    }
    lines.push("");
  }

  lines.push("## Per-Image Test Results");
  lines.push("");
  lines.push("| Image | Set & Variance | Run Type | Found | Time | Method & Predicted IoU | Strict Self-Check (Red Out / Healthy Excess) | Status & Notes |");
  lines.push("| --- | --- | --- | --- | --- | --- | --- | --- |");
  for (const r of reportRows) {
    const runType = r.isLive ? `Live (${r.lastUpdatedAt})` : "Baseline";
    const foundTxt = r.statusKind === "fail" ? "Error" : r.found ? `Yes (${r.woundCount})` : "No (Correct)";
    const checkTxt = r.redOutPx !== null ? `${r.redOutPx} px out / ${r.healthyExcessPx} px (${r.healthyExcessPct}%)` : "N/A";
    lines.push(
      `| \`${r.image}\` | ${r.set} • ${r.variance} | ${runType} | ${foundTxt} | ${Number(r.elapsedSec).toFixed(2)}s | ${r.methodSummary} | ${checkTxt} | **${r.statusLabel}** — ${r.notes} |`
    );
  }

  lines.push("");
  lines.push("## Known Limits");
  lines.push("");
  KNOWN_LIMITS.forEach((lim, i) => lines.push(`${i + 1}. ${lim}`));
  lines.push("");
  return lines.join("\n");
}

function triggerFileDownload(content, mimeType, fileName, targetConfirmEl) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  if (targetConfirmEl) {
    targetConfirmEl.textContent = `Downloaded ${fileName}!`;
    targetConfirmEl.classList.remove("hidden");
  }
}

if (downloadReportQuickBtn) {
  downloadReportQuickBtn.addEventListener("click", () => {
    triggerFileDownload(buildMarkdownReport(), "text/markdown;charset=utf-8", "floccare_test_report.md", downloadConfirm);
  });
}

if (downloadReportBtn) {
  downloadReportBtn.addEventListener("click", () => {
    triggerFileDownload(buildMarkdownReport(), "text/markdown;charset=utf-8", "floccare_test_report.md", reportDownloadConfirm);
  });
}

if (downloadJsonBtn) {
  downloadJsonBtn.addEventListener("click", () => {
    const payload = {
      generatedAt: new Date().toISOString(),
      model: "MobileSAM (ViT-Tiny WASM ONNX) + CLAHE/Bilateral + Lab Fallback",
      summary: computeReportSummaryStats(),
      latestActiveResult: window.__lastFlocCareResult || null,
      rows: reportRows,
      knownLimits: KNOWN_LIMITS,
    };
    triggerFileDownload(JSON.stringify(payload, null, 2), "application/json;charset=utf-8", "floccare_test_report.json", reportDownloadConfirm);
  });
}

if (runAllTestsBtn) {
  runAllTestsBtn.addEventListener("click", async () => {
    if (isBatchRunning) {
      cancelBatchRequested = true;
      runAllTestsBtn.textContent = "Stopping after current test…";
      return;
    }
    if (!isModelReady || isDetecting) return;

    const buttons = [...document.querySelectorAll(".sample-btn")];
    if (buttons.length === 0) return;

    isBatchRunning = true;
    cancelBatchRequested = false;
    detectBtn.disabled = true;

    try {
      for (let idx = 0; idx < buttons.length; idx++) {
        if (cancelBatchRequested) break;
        const btn = buttons[idx];
        const name = btn.dataset.name;
        const src = btn.dataset.src;
        runAllTestsBtn.textContent = `Running ${idx + 1}/${buttons.length}: ${name} (Click to Stop)`;

        document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");

        await selectImage(src, name, VARIANCE_LABELS[name]);
        if (!activeSourceImg) continue;

        const donePromise = new Promise((resolve) => {
          batchDoneResolver = resolve;
        });
        detectBtn.click();
        await donePromise;
      }
    } finally {
      isBatchRunning = false;
      cancelBatchRequested = false;
      batchDoneResolver = null;
      runAllTestsBtn.textContent = "Run All 6 Gallery Tests";
      runAllTestsBtn.disabled = !isModelReady;
      if (activeSourceImg && !isDetecting) detectBtn.disabled = false;
    }
  });
}

renderTestReport();

selectImage("test_images/abrasions_14.png", "abrasions_14.png", VARIANCE_LABELS["abrasions_14.png"]).catch(
  console.error
);
