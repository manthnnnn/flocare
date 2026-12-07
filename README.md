# FlocCare — Wound Care Assistant

AI-powered wound detection and natural band-aid placement built by **Manthan Kadam**.

## Repository Contents

- **[`floccare-bandaid/`](./floccare-bandaid/)** — Python CLI, step-by-step demo, and Streamlit web UI using **MobileSAM** (`Acly/MobileSAM` ONNX) on CPU, plus Pillow/OpenCV band-aid blending, real test images (`rupeshsah/wound`, Apache-2.0), outputs, [approach note](./floccare-bandaid/approach_note.md), and [test report](./floccare-bandaid/test_report.md).
- **[`netlify-drop/`](./netlify-drop/)** — Zero-backend static web build running MobileSAM in the browser via `onnxruntime-web` (WebAssembly) for instant drag-and-drop deployment on Netlify Drop.

## Quick Start (Python / Streamlit)

```bash
cd floccare-bandaid
pip install -r requirements.txt
python demo.py
streamlit run app.py
```
