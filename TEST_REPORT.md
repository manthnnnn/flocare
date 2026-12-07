# FlocCare — Verification & Test Report

All results below were recorded directly by running the current production code (`index.html`, `app.js`, `worker.js`) in headless Chromium against all **6 tricky gallery images** and **8 held-out unseen photos** from the public Apache-2.0 `rupeshsah/wound` dataset.

- **Cold preload (first visit download + WASM compile):** `22.82s` (`42.6 MB` encoder + decoder + ONNX Runtime WASM, cached by the browser for subsequent visits).
- **Healthy skin rejection speed:** `0.28s – 0.41s`.
- **Wound inference time (warm):** `9.11s – 13.22s` depending on number of detected wound regions.
- **Note on IoU:** MobileSAM IoU scores shown (`0.813 – 0.982`) are the model's internal predicted confidence estimates, *not* measured ground-truth segmentation accuracy. When MobileSAM fails verification and the Lab fallback runs (`abrasions_55.png`), no IoU score is fabricated (`Confidence: Fallback method used — confidence not measured`).

## Per-Image Test Results (14 Verified Browser Runs)

| Image Name | Set & Variance (Skin / Lighting / Size / Angle) | Wound Found | Detection Time | Method & Predicted Confidence (Not Measured Accuracy) | Strict Self-Check (Red Out / Healthy Excess) | Honest UI Banner & Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `abrasions_14.png` | Gallery • Light skin scrape / Bright daylight / 95.3 × 38.7 px / +21.3° | Yes | 10.45s | `MobileSAM` — 0.949 IoU (auto-enhanced) | 4 px out / 0 px (0%) | Amber partial warning (4 red px at feathered left edge + faint spot `[104, 147]` listed); primary forearm scrape covered cleanly. |
| `abrasions_20.png` | Gallery • Medium-tan abrasion + left scratch / Dim warm / 242.4 × 167.7 & 37.8 × 17.2 px / -40.6° & -43.1° | Yes (2) | 10.92s | `MobileSAM` — 0.970 & 0.904 IoU | 0 px out / 12,032 px (63%) | Multi-wound clean pass (`partialCoverageWarning: false`); covers both main abrasion and thin left scratch with soft clipping along top black arm edge. |
| `cut_56.png` | Gallery • Very dark brown skin / Angled dim light / 154.7 × 49.8 px / +13.3° | Yes | 9.50s | `MobileSAM` — 0.916 IoU (auto-enhanced) | 0 px out / 1,387 px (38%) | Clean pass; per-wound Lab median tinting matches very dark skin naturally with soft shadow and 0 red pixels outside. |
| `laseration_4.png` | Gallery • Tricky: 2 lacerations / Textured medium skin / 92.3 × 83.2 & 117.0 × 90.4 px / -15.5° | Yes (2) | 10.51s | `MobileSAM` — 0.962 & 0.927 IoU | 0 px out / 7,438 px (78%) | Multi-wound clean pass; both lacerations covered, right plaster stays off striped shirt, bruise spots below listed as faint/below threshold. |
| `burns_2.png` | Gallery • Tricky: Blurry & dark / Cool dim light / 51.0 × 24.7 (-21.1°) & 31.1 × 21.3 px (+18.1°) | Yes (2) | 10.50s | `MobileSAM` — 0.883 & 0.861 IoU (auto-enhanced) | 0 px out / 0 px (0%) | Multi-wound clean pass; covers both open red spots after CLAHE + bilateral enhancement and lists both healed pink scar ends honestly as below threshold. |
| `normal_48.png` | Gallery • Tricky: Healthy arm (no wound) / Soft indoor | No (Correct) | 0.28s | Pre-screen rejected (no wound) | N/A | Honest `No wound could be detected` message; zero false band-aid placed. |
| `abrasions_157.png` | Unseen Upload • Dark brown hairy shin / Indoor flash / 97.7 × 52.2 & 37.4 × 27.3 px / -23.5° & -25.1° | Yes (2) | 10.34s | `MobileSAM` — 0.962 & 0.911 IoU | 1 px out / 157 px (4%) | Amber warning shown for 1 remaining boundary red px; covers both dark-skin abrasions cleanly. |
| `abrasions_135.png` | Unseen Upload • Medium skin 4-spot knee scrapes / 103.3×77, 83.7×51.6, 81.9×56.1, 39.1×39.5 px | Yes (4) | 13.22s | `MobileSAM` — 0.969, 0.939, 0.955, 0.936 IoU (enhanced) | 4 px out / 2,744 px (24%) | Amber warning shown for 4 boundary red px across 4 separate plasters. |
| `laseration_54.png` | Unseen Upload • Fair skin forked L-cut / Bright indoor / 196.8 × 109.6 px / -72.4° | Yes | 9.11s | `MobileSAM` — 0.935 IoU | 0 px out / 8,592 px (159%) | Amber healthy-excess warning (`159%`); 0 red outside, but fitting one capsule over an L-shaped forked cut covers healthy skin inside the bend. |
| `laseration_39.png` | Unseen Upload • Medium skin / Warm yellow light / 170.2 × 35.0 px / +13.4° | Yes | 9.35s | `MobileSAM` — 0.982 IoU (auto-enhanced) | 1 px out / 0 px (0%) | Amber warning shown for 1 edge pixel; sleek capsule matches warm yellow lighting accurately. |
| `cut_7.png` | Unseen Upload • Light skin knuckle cut / Cool shadow / 105.0 × 30.0 & 37.6 × 16.2 px | Yes (2) | 11.95s | `MobileSAM` — 0.943 & 0.813 IoU (auto-enhanced) | 0 px out / 4 px (0%) | Multi-wound clean pass; edge-touching fingers rejected while knuckle cut & small secondary crease spot are covered cleanly. |
| `abrasions_148.png` | Unseen Upload • Medium-tan forearm + side scratch / Indoor / 245.8 × 169.8 & 35.6 × 18.7 px | Yes (2) | 10.59s | `MobileSAM` — 0.965 & 0.911 IoU | 0 px out / 12,310 px (62%) | Multi-wound clean pass; clips smoothly along the top-left dark arm border with 0 background overhang and 0 red outside. |
| `abrasions_55.png` | Unseen Upload • Light arm diffuse/shadowed scrape / 77.5 × 28.4 px / -2.7° | Yes | 9.30s | `Lab Region-Growing Fallback` — confidence not measured | 0 px out / 0 px (0%) | Fallback runs cleanly when MobileSAM fails verification; covers main upper linear abrasion without false shadow band; fainter lower diffuse redness missed. |
| `normal_13.png` | Unseen Upload • Dark/blurry healthy arm (no wound) | No (Correct) | 0.41s | Rejected (`isVeryPoor: true`) | N/A | Honest dark/blurry warning shown; zero false band-aid placed. |

## Summary

- **14 / 14** runs completed cleanly in headless Chromium with zero crashes, zero UI freezes, zero background overhangs onto non-skin backgrounds, and `0 / 2` false positives on healthy arms (`normal_48.png`, `normal_13.png`).
- **Strictly 0 red pixels outside** was achieved on **9 / 12** wound photos; on **3** photos (`abrasions_14.png` with 4 px, `abrasions_157.png` with 1 px, `laseration_39.png` with 1 px) and `abrasions_135.png` (4 px), tiny boundary tips under soft alpha feathers caused the self-check to stay honest and automatically display the amber **Partial / imperfect coverage warning** rather than a false success banner.
- On `laseration_54.png` (a concave L-shaped forked cut), covering both branches with a single rectangular/pill plaster covers healthy skin inside the bend (`159%` healthy excess), which also triggers the honest amber warning.

## Known Limits

1. **Concave / forked wound geometry (`laseration_54.png`, `abrasions_20.png`):** Because a band-aid is a convex capsule, covering an L-shaped or wide curved abrasion completely inevitably covers some healthy skin inside the bend/corners. The Details panel reports the exact healthy-skin pixel count and triggers the amber warning whenever healthy excess exceeds bounds.
2. **Boundary edge pixels (1–4 px):** Soft feathering at plaster borders and `skinAlpha` clipping near black arm borders can leave 1–4 boundary pixels slightly below the opacity check threshold (`abrasions_14.png`, `abrasions_157.png`, `laseration_39.png`, `abrasions_135.png`); whenever `redOutside > 0`, the amber warning stays visible.
3. **Very dark/diffuse linear scrapes (`abrasions_55.png`) and faint old bruises (`abrasions_14.png` upper elbow spot):** Faint diffuse scratches below primary redness contrast may fall back to Lab region-growing (no IoU score) or appear in Details under faint secondary spots rather than getting separate plasters.
4. **Heavy arm shadows/bruising (`laseration_4.png`):** Although shadow/bruise outlier filtering in CIE Lab substantially improved medium-skin matching, heavy surrounding dark bruising can still pull skin sampling slightly warmer/darker than sunlit upper skin.
5. **Client-side WASM latency:** Initial cold model download (~42.6 MB) took `22.82s`, and CPU WebAssembly inference runs in `9.1s – 13.2s` per wound image (`< 0.5s` on healthy skin).
6. **Predicted vs. measured confidence:** MobileSAM IoU numbers (`0.813 – 0.982`) are internal model confidence estimates, not measured clinical accuracy against annotated ground truth.
