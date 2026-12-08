# FlocCare Assignment — Video Walkthrough Checklist

Record the browser tab cleanly in one take (~90–120 seconds):

1. **Open the live app:**
   - Show **`FlocCare Assignment — Wound Care Assistant`** and wait for **`MobileSAM ready — 100%`**.
   - Briefly point out the upload dropzone (PNG / JPG / WEBP), the 6-variance test gallery, and the **Test Report & Live Verification Results** table below.
2. **Run Image 1 — `abrasions_14.png` (Light skin scrape):**
   - Click **`Detect & Apply Band-Aid`**.
   - Point out the live **progress bar & step name directly on the photo** during detection (`~10.6s`).
   - Drag the **Before / After Comparison** slider between **`0 — Original`** and **`100 — After`**.
   - Scroll to the 3 panels and **Detection Details** card, showing `"Model's predicted confidence (not measured accuracy)"` and **Strict Self-Check** (`0` red px outside), plus the `abrasions_14.png` row instantly updating to **`Live Run`** in the Test Report table.
3. **Run Image 2 — `cut_56.png` (Very dark brown skin cut):**
   - Click `cut_56.png` in the gallery and run **`Detect & Apply Band-Aid`**.
   - Point out that the band-aid **matches very dark brown skin** with a soft shadow, click **`Download Band-Aid Image`** (`Downloaded cut_56_bandaid.png!`), and show **`Download Full Test Report (.md)`**.
4. **Highlight tricky variances & live report summary:**
   - Run **`laseration_4.png`** (`2` separate angled band-aids including the dark right rim with `0` overhang onto the striped shirt) and **`burns_2.png`** (blurry/dark photo auto-enhanced with CLAHE + bilateral denoising).
   - Run **`normal_48.png`** (healthy arm rejected cleanly in `< 0.5s` with `"No wound could be detected on this image."` and zero false band-aid).
   - Point out the updated **Summary** cards, narrative summary, and **`Run All 6 Gallery Tests`** / export buttons in the Test Report section.
5. **Upload an unseen photo (e.g. `laseration_54.png` or `abrasions_148.png`):**
   - Drop an unseen arm photo to show generalization and a new live row appearing automatically in the Test Report table.
