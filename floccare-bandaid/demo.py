"""
Step-by-step video demo runner for FlocCare Wound Care Assistant.

Runs the full neural-network detection + natural band-aid placement pipeline on all
arm photos in test_images/ and prints clear, readable step logs for screen recording.
"""

import os
import time

from bandaid_overlay import (
    DEFAULT_BANDAID_PATH,
    apply_bandaid,
    create_bandaid_asset,
    create_side_by_side,
    save_image_bgr,
)
from wound_detector import WoundDetector, load_image_bgr


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, "test_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def run_demo() -> None:
    print("=" * 68)
    print("  FlocCare — AI Wound Detection & Natural Band-Aid Placement Demo")
    print("=" * 68)

    # Step 1: Generate the transparent PIL band-aid asset if missing
    print("\n[Setup] Preparing transparent band-aid asset (assets/bandaid.png)...")
    create_bandaid_asset(DEFAULT_BANDAID_PATH)
    print("        -> Band-aid asset ready.")

    # Step 2: Initialize the MobileSAM neural network detector
    print("[Setup] Initializing MobileSAM neural network (CPU ONNX Runtime)...")
    detector = WoundDetector()
    print("        -> Detector ready.")

    # Step 3: Collect test images
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    image_files = sorted(
        f for f in os.listdir(TEST_DIR) if f.lower().endswith(valid_exts)
    )
    if not image_files:
        print(f"[Error] No images found in {TEST_DIR}")
        return

    print(f"\nFound {len(image_files)} test image(s) in test_images/.\n")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for idx, filename in enumerate(image_files, start=1):
        img_path = os.path.join(TEST_DIR, filename)
        stem = os.path.splitext(filename)[0]
        t_start = time.time()

        print(f"--- Case {idx}/{len(image_files)}: {filename} ---")
        print(f"  1. Loading image: {img_path}")
        original_bgr = load_image_bgr(img_path)
        h, w = original_bgr.shape[:2]
        print(f"     -> Image size: {w}x{h} px")

        print("  2. Detecting wound with MobileSAM neural network...")
        det = detector.detect(original_bgr)

        if det.found:
            bx, by, bw, bh = det.bbox
            print(
                f"  3. Wound found at [x={det.center[0]:.1f}, y={det.center[1]:.1f}, "
                f"size={bw}x{bh} px, angle={det.angle_deg:+.1f} deg] "
                f"(method={det.method}, IoU={det.confidence:.3f})"
            )
        else:
            print("  3. No wound found (skipping overlay).")

        print("  4. Placing scaled, rotated, and skin-blended band-aid...")
        result_bgr = apply_bandaid(original_bgr, det, bandaid_path=DEFAULT_BANDAID_PATH)
        comparison_bgr = create_side_by_side(original_bgr, result_bgr)

        result_path = os.path.join(OUTPUT_DIR, f"{stem}_result.png")
        comparison_path = os.path.join(OUTPUT_DIR, f"{stem}_before_after.png")
        debug_path = os.path.join(OUTPUT_DIR, f"{stem}_debug.png")

        print(f"  5. Saving outputs to outputs/ ...")
        save_image_bgr(result_path, result_bgr)
        save_image_bgr(comparison_path, comparison_bgr)
        save_image_bgr(debug_path, det.debug_image)

        elapsed = time.time() - t_start
        print(f"     -> Saved {os.path.basename(result_path)}")
        print(f"     -> Saved {os.path.basename(comparison_path)}")
        print(f"     -> Saved {os.path.basename(debug_path)}")
        print(f"  Done in {elapsed:.2f}s.\n")

    print("=" * 68)
    print(f"  Demo complete! All outputs saved to: {OUTPUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    run_demo()
