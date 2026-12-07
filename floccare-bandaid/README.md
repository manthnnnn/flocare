# FlocCare — Wound Care Assistant

An end-to-end Python application that detects a wound on an arm photo using a CPU-friendly neural network (**MobileSAM** via ONNX Runtime) and places a naturally scaled, angled, skin-blended band-aid over it. Includes both a CLI and a clean Streamlit web UI.

---

## Dataset & Model Credits

- **Test Images (`test_images/`):** 4 real arm wound photographs (`abrasions_14.png`, `abrasions_157.png`, `abrasions_20.png`, `laseration_54.png`) sourced from the public **Clinical Wound Image & Description Dataset** ([`rupeshsah/wound`](https://huggingface.co/datasets/rupeshsah/wound) on Hugging Face, **Apache-2.0 License**).
- **Neural Network (`wound_detector.py`):** Pre-trained **MobileSAM** ONNX weights ([`Acly/MobileSAM`](https://huggingface.co/Acly/MobileSAM) on Hugging Face, **MIT License** — distilled ViT-Tiny image encoder and mask decoder from Meta's Segment Anything Model). Weights download automatically on first run and cache locally.

---

## Project Structure

```text
floccare-bandaid/
├── main.py              # CLI: python main.py --input <image> --output <folder>
├── app.py               # Streamlit web UI (streamlit run app.py)
├── wound_detector.py    # MobileSAM neural-network wound detector (+ OpenCV fallback)
├── bandaid_overlay.py   # PIL band-aid generator + oriented/blended overlay
├── demo.py              # Step-by-step demo runner across all test images
├── requirements.txt     # Pinned CPU-friendly dependencies
├── assets/
│   └── bandaid.png      # Transparent RGBA band-aid strip created with Pillow
├── test_images/         # 4 public arm wound images covering skin/lighting/size/angle variances
├── outputs/             # Generated *_result.png, *_before_after.png, *_debug.png files
├── approach_note.md     # Concise approach summary
└── test_report.md       # Full-time variance table and real test results
```

---

## Installation (Windows, CPU-only)

1. Open PowerShell or Command Prompt inside `floccare-bandaid/`:
   ```bash
   cd floccare-bandaid
   pip install -r requirements.txt
   ```

*(First run downloads ~61 MB of MobileSAM ONNX weights from Hugging Face Hub and caches them locally; subsequent runs work offline.)*

---

## How to Run

### 1. Run on a single image (CLI)
```bash
python main.py --input test_images/abrasions_14.png --output outputs
```
**Expected output:**
- Prints wound coordinates, bounding box, angle, model used, and IoU confidence.
- Saves three files in `outputs/`:
  - `abrasions_14_result.png` — modified image with band-aid applied
  - `abrasions_14_before_after.png` — side-by-side Original vs. Band-Aid Applied
  - `abrasions_14_debug.png` — detected wound mask, bounding box, and orientation line

### 2. Run the full step-by-step demo on all test images
```bash
python demo.py
```
**Expected output:**
- Prints clear numbered steps (`Loading image -> Detecting wound -> Wound found at [...] -> Placing band-aid -> Saving outputs`) for every image in `test_images/`.
- Writes `*_result.png`, `*_before_after.png`, and `*_debug.png` for all 4 images into `outputs/`.

### 3. Launch the Streamlit Web UI
```bash
streamlit run app.py
```
**Expected output:**
- Opens the **FlocCare — Wound Care Assistant** web app in your browser (default `http://localhost:8501`).
- Lets you upload an arm photo or pick any test image in one click, run **Detect & Apply Band-Aid**, inspect the highlighted wound + before/after comparison + detection details card, and click **Download result**.
