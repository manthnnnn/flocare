# FlocCare Assignment — Wound Care Assistant

Client-side AI web application powered by **MobileSAM** (`ViT-Tiny` ONNX via ONNX Runtime Web / WebAssembly) running inside a dedicated Web Worker (`worker.js`), paired with automated skin-matched, angled band-aid placement and a live updating verification suite (`app.js`).

## Key Capabilities
- **Non-Blocking Preloaded Neural Network (`worker.js`):** Downloads and caches MobileSAM ONNX weights (`~42.6 MB`) in the browser Cache API on page load with real-time percentage progress.
- **Adaptive Enhancement & CIE Lab Contrast (`worker.js`):** Automatically detects dark, blurry, or low-dynamic-range photos and applies `5×5` bilateral denoising + CLAHE on luminance before building a skin-normalized CIE Lab redness map (plus a Lab `a* - b*` broad-scrape signal and collinear fragment merge).
- **Multi-Wound Verification & Fallback (`worker.js`):** Prompts MobileSAM with multi-point + bounding-box prompts per wound region, rejects bloated healthy-skin/finger masks and frame-edge artifacts, trims outer pale halos, and falls back to Lab region-growing without fabricating IoU confidence when verification fails.
- **Natural Skin-Matched Placement & Strict Self-Check (`app.js`):** Computes oriented PCA wound geometry (`center`, `length`, `width`, `angle`), shifts/fits pill bandages (`~9%` margin), clips strictly inside skin boundaries, tints toward median surrounding Lab skin color with contact drop shadow and skin micro-texture, and counts remaining uncovered red wound pixels and healthy-skin excess.
- **Live Test Report & Full Export (`index.html`, `app.js`):** Tracks all `16` verified benchmark runs on page load, updates the summary cards, narrative summary, and results table instantaneously as each gallery or custom uploaded image completes, includes a **Run All 6 Gallery Tests** runner, and exports complete Markdown (`.md`) and JSON (`.json`) reports.

## Repository Contents
- `index.html`, `styles.css`, `app.js`, `worker.js` — Application frontend & WebAssembly worker
- `test_images/`, `assets/` — 6-variance sample gallery and band-aid sprite asset
- `test_results/` — Latest verified 16-image outputs (`results.json`, visual comparison sheets, `_debug.jpg` / `_result.jpg`)
- `TEST_REPORT.md` — Full 16-image verification table, summary, and known limits
- `APPROACH_NOTE.md` — Concise technical approach note (`281` words)
- `RECORDING_CHECKLIST.md` — Walkthrough recording guide

## Run Locally
```bash
python -m http.server 8787
```
Open `http://localhost:8787` in Chrome or Edge.
