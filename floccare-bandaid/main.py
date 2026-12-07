"""
CLI entry point for FlocCare Wound Care Assistant.

Usage:
    python main.py --input test_images/abrasions_14.png --output outputs/
"""

import argparse
import os
import sys

from bandaid_overlay import (
    DEFAULT_BANDAID_PATH,
    apply_bandaid,
    create_bandaid_asset,
    create_side_by_side,
    save_image_bgr,
)
from wound_detector import WoundDetector, load_image_bgr


def process_single_image(
    input_path: str,
    output_dir: str,
    detector: WoundDetector,
    bandaid_path: str = DEFAULT_BANDAID_PATH,
) -> dict:
    """Run wound detection + band-aid overlay on one image and save all 3 outputs."""
    # Step 1: Ensure the PIL band-aid asset exists on disk
    if not os.path.exists(bandaid_path):
        create_bandaid_asset(bandaid_path)

    # Step 2: Load the input arm photo
    original_bgr = load_image_bgr(input_path)

    # Step 3: Detect the wound with the MobileSAM neural network (with OpenCV fallback)
    detection = detector.detect(original_bgr)

    # Step 4: Scale, rotate, and blend the band-aid onto the wound
    result_bgr = apply_bandaid(original_bgr, detection, bandaid_path=bandaid_path)
    comparison_bgr = create_side_by_side(original_bgr, result_bgr)

    # Step 5: Save modified image, side-by-side before/after, and debug detection overlay
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(input_path))[0]

    result_path = os.path.join(output_dir, f"{stem}_result.png")
    comparison_path = os.path.join(output_dir, f"{stem}_before_after.png")
    debug_path = os.path.join(output_dir, f"{stem}_debug.png")

    save_image_bgr(result_path, result_bgr)
    save_image_bgr(comparison_path, comparison_bgr)
    save_image_bgr(debug_path, detection.debug_image)

    return {
        "input": input_path,
        "detection": detection,
        "result_path": result_path,
        "comparison_path": comparison_path,
        "debug_path": debug_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FlocCare: Detect a wound on an arm photo and place a natural band-aid."
    )
    parser.add_argument("--input", required=True, help="Path to an input arm wound image.")
    parser.add_argument("--output", default="outputs", help="Output folder for saved images.")
    args = parser.parse_args()

    detector = WoundDetector()
    info = process_single_image(args.input, args.output, detector)
    det = info["detection"]

    if det.found:
        x, y, w, h = det.bbox
        print(
            f"[FlocCare] Wound found via {det.method} | "
            f"center=({det.center[0]:.1f}, {det.center[1]:.1f}) | "
            f"bbox=[x={x}, y={y}, w={w}, h={h}] | "
            f"angle={det.angle_deg:+.1f} deg | confidence={det.confidence:.3f}"
        )
    else:
        print(f"[FlocCare] No wound detected in {args.input}.")

    print(f"[FlocCare] Saved result:       {info['result_path']}")
    print(f"[FlocCare] Saved before/after: {info['comparison_path']}")
    print(f"[FlocCare] Saved debug box:    {info['debug_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
