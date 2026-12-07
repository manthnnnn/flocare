# FlocCare — Wound Care Assistant

Static, zero-backend AI web app ready for **Vercel** deployment. Runs **MobileSAM** (`Acly/MobileSAM` ONNX, MIT license) directly in the browser via **ONNX Runtime Web (WebAssembly)** inside a non-blocking Web Worker.

## Features
- **Preloaded Web Worker (`worker.js`)**: Streams & caches MobileSAM ONNX weights in the browser Cache API on page load with real percentage progress and zero UI freezing.
- **Neural Wound Detection**: Prompts MobileSAM on skin-interior CIE Lab contrast peaks + grid points, selects the wound mask via skin-ring contrast + IoU scoring (with Lab fallback only if SAM finds nothing), and tightens away healthy-skin halos.
- **Natural Band-Aid Overlay (`app.js`)**: Samples surrounding skin colour to match light to very dark skin tones, softens edges with feathered alpha, adds a contact drop shadow and subtle skin micro-texture, and sizes/rotates via oriented PCA geometry to cover full/forked wounds.
- **Interactive UI (`index.html`, `styles.css`)**: Drag-and-drop photo upload, 6-variance test gallery (`rupeshsah/wound`, Apache-2.0), interactive Before/After comparison slider, 3 visual panels, honest confidence label, download confirmation, **My Approach**, **Test Report**, and **Demo Video** section.

## Run Locally
```bash
python -m http.server 8787
```
Then open `http://localhost:8787`.
