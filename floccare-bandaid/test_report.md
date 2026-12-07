# Test Report — FlocCare Wound Care Assistant (Full-Time Evaluation)

All test cases below were executed locally on Windows CPU (`onnxruntime` `CPUExecutionProvider`) using `python demo.py` on real clinical arm wound photos from the public Apache-2.0 [`rupeshsah/wound`](https://huggingface.co/datasets/rupeshsah/wound) dataset.

## Variance Matrix & Observed Results

| Case # | Image Name | Variances Tested (Skin Tone / Lighting / Wound Size / Arm Angle) | Detection Result | Overlay Quality | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `abrasions_14.png` | Light-medium skin / Bright outdoor daylight / Medium abrasion (79x48 px) / Horizontal arm (`+23.1 deg`) | **Found** (`MobileSAM (ViT-Tiny ONNX)`, IoU `0.954`, center `(184.3, 174.5)`) | **Looks natural** | Tightly covers the primary bright-red forearm abrasion at a natural arm-aligned angle; faint older upper mark left uncovered as single-wound design targets primary wound. |
| 2 | `abrasions_157.png` | Darker brown skin / Indoor flash with shadows / Small-medium compact wound (98x62 px) / Vertical forearm (`-22.8 deg`) | **Found** (`MobileSAM (ViT-Tiny ONNX)`, IoU `0.991`, center `(203.4, 152.8)`) | **Looks natural** | High-contrast segmentation on darker skin tone; band-aid brightness adapts cleanly to indoor lighting. |
| 3 | `abrasions_20.png` | Tan skin / Dim warm indoor lighting / Larger abrasion (173x192 px) / Diagonal arm (`-47.7 deg`) | **Found** (`MobileSAM (ViT-Tiny ONNX)`, IoU `0.927`, center `(167.0, 120.6)`) | **Looks natural** | SAM mask includes surrounding erythema halo; frame-clamped scaling keeps the angled bandage cleanly on the arm, though a tiny lower scratch tail remains outside the pad. |
| 4 | `laseration_54.png` | Fair-light skin / Bright soft indoor lighting / Small-thin curved laceration (113x160 px bbox) / Diagonal limb (`-59.5 deg`) | **Found** (`MobileSAM (ViT-Tiny ONNX)`, IoU `0.956`, center `(141.2, 179.3)`) | **Looks natural** | Segments the thin curved cut cleanly without needing the OpenCV fallback and aligns the bandage along the laceration axis. |

## Summary

- **Passed:** **4 / 4** test cases detected by the primary MobileSAM neural network (`OpenCV Fallback` was triggered **0 / 4** times) and produced natural-looking band-aid overlays saved to `outputs/`.
- **Failed / Limitations Observed:**
  - **0 complete failures**, but two practical edge behaviors were observed: (1) on multi-spot arms like `abrasions_14.png`, the single-wound selector intentionally covers only the primary wound; (2) on diffuse abrasions with wide redness halos (`abrasions_20.png`), MobileSAM sometimes includes part of the surrounding erythema in the mask, making the bandage larger.
  - All 4 dataset images are 350x350 cropped arm photos; full-body or heavily occluded scenes were not part of this test set.
- **What I Would Improve Next:**
  1. Fine-tune a lightweight wound-specific segmentation head (or LoRA on MobileSAM) so surrounding erythema is separated cleanly from the core wound bed.
  2. Support multi-wound detection when two distinct non-overlapping wounds appear on the same arm.
  3. Add subtle cylindrical perspective/mesh warping so large bandages curve around narrow forearms even more realistically.
