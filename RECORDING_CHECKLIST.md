# FlocCare — One-Take Demo Video Recording Checklist

Record the browser tab cleanly in one take (~90–120 seconds):

1. **Open the live app:**
   - Show the clean page layout and the preloaded status banner reaching **`MobileSAM ready — 100%`**.
   - Briefly point out the upload dropzone (PNG / JPG / WEBP) and the 6-image variance test gallery.
2. **Run Image 1 — `abrasions_14.png` (Light skin scrape):**
   - Click **`Detect & Apply Band-Aid`**.
   - Point out the live **progress bar & step name directly on the photo** during detection (`~10.5s`).
   - Drag the **Before / After Comparison** slider between **`0 — Original`** and **`100 — After`**.
   - Scroll briefly to the 3 panels (Original / Detected Wound Mask & Box / Band-Aid Applied) and point out the **Detection Details** card, including `"Model's predicted confidence (not measured accuracy)"` and the two **Strict Self-Check** numbers (red wound px outside + healthy-skin px covered beyond margin), plus the honest amber warning for the 5 feathered edge pixels and faint spots.
3. **Run Image 2 — `cut_56.png` (Very dark brown skin cut):**
   - Click `cut_56.png` in the gallery and run **`Detect & Apply Band-Aid`**.
   - Point out that the band-aid **matches very dark brown skin** with a soft shadow, fits tightly along the cut, and click **`Download result`** to show the `Downloaded cut_56_bandaid.png!` confirmation.
4. **Highlight tricky variances from the gallery:**
   - Run **`laseration_4.png`** (`2` separate angled band-aids in warm natural tone with `0` overhang onto the striped shirt, plus honest self-check numbers).
   - Run **`burns_2.png`** (blurry/dark photo auto-enhanced with CLAHE + bilateral denoising; `0` red px outside, covering both open red spots in warm flesh tint while healed pink scar segments are noted honestly in Details).
   - Run **`normal_48.png`** (healthy arm rejected cleanly in `< 0.5s` with `"No wound could be detected on this image."` and zero false band-aid).
5. **Upload an unseen test image (optional quick check, e.g. `laseration_54.png` or `abrasions_148.png`):**
   - Drag/drop or browse an unseen arm photo to demonstrate generalisation beyond the gallery and honest warning banners when applicable.
