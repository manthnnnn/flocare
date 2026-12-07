"""
Band-aid asset generator and natural skin-blended overlay module.

Creates a transparent RGBA band-aid sprite using Pillow (assets/bandaid.png) and
composites it onto the detected wound with:
- Automatic scaling slightly larger than the oriented wound dimensions
- Rotation to match the wound/arm orientation angle
- Ambient brightness/tint adaptation to match the local arm lighting
- Feathered border alpha + soft drop shadow so it looks naturally adhered to skin
"""

import os
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from wound_detector import WoundDetection


DEFAULT_BANDAID_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bandaid.png")


def create_bandaid_asset(
    save_path: str = DEFAULT_BANDAID_PATH,
    width: int = 640,
    height: int = 240,
) -> Image.Image:
    """
    Generate a clean beige rounded-rectangle band-aid sprite with a slightly darker
    center gauze pad and transparent RGBA background, saved to assets/bandaid.png.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # Create a transparent RGBA canvas with padding so edge feathering never clips
    pad = 16
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    outer_box = [pad, pad, width - pad, height - pad]
    radius = (height - 2 * pad) // 2

    # Step 1: Draw main warm-beige adhesive strip
    base_color = (224, 187, 152, 255)
    draw.rounded_rectangle(outer_box, radius=radius, fill=base_color)

    # Step 2: Apply subtle vertical cylindrical shading so the strip looks slightly curved on an arm
    arr = np.array(img, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, height)[:, None]
    # Brighter down the center ridge, slightly darker at top/bottom edges
    shading = 1.04 - 0.10 * (ys ** 2)
    arr[:, :, :3] = np.clip(arr[:, :, :3] * shading[:, :, None], 0, 255)

    # Step 3: Add subtle breathable micro-perforation dots on the left & right adhesive wings
    wing_img = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    wing_draw = ImageDraw.Draw(wing_img)
    pad_w = int((width - 2 * pad) * 0.42)
    pad_h = int((height - 2 * pad) * 0.72)
    px0 = (width - pad_w) // 2
    py0 = (height - pad_h) // 2
    px1 = px0 + pad_w
    py1 = py0 + pad_h

    for gx in range(pad + 32, width - pad - 28, 22):
        for gy in range(pad + 26, height - pad - 24, 22):
            # Skip dots inside the center gauze pad or outside rounded corners
            if px0 - 12 <= gx <= px1 + 12:
                continue
            if img.getpixel((gx, gy))[3] > 200:
                wing_draw.ellipse([gx - 2, gy - 2, gx + 2, gy + 2], fill=(196, 158, 126, 95))

    # Step 4: Draw the slightly darker center sterile gauze pad with a soft inner rim
    pad_radius = max(12, pad_h // 6)
    wing_draw.rounded_rectangle(
        [px0 - 3, py0 - 3, px1 + 3, py1 + 3],
        radius=pad_radius + 2,
        fill=(198, 158, 125, 255),
    )
    wing_draw.rounded_rectangle(
        [px0, py0, px1, py1],
        radius=pad_radius,
        fill=(206, 166, 132, 255),
    )

    # Step 5: Gently feather the outer alpha border so edges are soft, never razor-hard
    alpha = wing_img.split()[3]
    alpha_soft = alpha.filter(ImageFilter.GaussianBlur(radius=2.4))
    alpha_np = np.minimum(np.array(alpha, dtype=np.float32), np.array(alpha_soft, dtype=np.float32))
    # Keep uniform 96% opacity across the strip while outer blurred border fades smoothly
    wing_img.putalpha(Image.fromarray(np.clip(alpha_np * 0.96, 0, 255).astype(np.uint8)))

    wing_img.save(save_path, format="PNG")
    return wing_img


def _adapt_lighting_to_skin(
    bandaid_rgba: Image.Image,
    image_bgr: np.ndarray,
    detection: WoundDetection,
) -> Image.Image:
    """
    Gently adjust the band-aid brightness and color balance (~35% blend) toward the
    surrounding healthy skin ring so it matches indoor/outdoor lighting naturally.
    """
    mask_bin = (detection.mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    ring = (cv2.dilate(mask_bin, kernel, iterations=1) > 0) & (mask_bin == 0)
    if ring.sum() < 30:
        return bandaid_rgba

    # Compute mean RGB of the surrounding skin around the wound
    skin_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)[ring].mean(axis=0)
    # Use perceived luminance ratio relative to a neutral daylight skin baseline (~175)
    skin_luma = float(0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2])
    luma_scale = np.clip(0.65 + 0.35 * (skin_luma / 165.0), 0.55, 1.15)

    # Subtle ambient color tint (20% shift toward scene white-balance / skin warmth)
    arr = np.array(bandaid_rgba, dtype=np.float32)
    band_mean = arr[arr[:, :, 3] > 128][:, :3].mean(axis=0)
    tint_ratio = np.clip(skin_rgb / np.maximum(band_mean, 1.0), 0.78, 1.22)
    blend_scale = 0.80 * luma_scale + 0.20 * tint_ratio

    arr[:, :, :3] = np.clip(arr[:, :, :3] * blend_scale[None, None, :], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def apply_bandaid(
    image_bgr: np.ndarray,
    detection: WoundDetection,
    bandaid_path: str = DEFAULT_BANDAID_PATH,
) -> np.ndarray:
    """
    Scale, rotate, light-match, and feather-blend the band-aid onto the detected wound.
    Returns the modified BGR image.
    """
    if not detection.found:
        return image_bgr.copy()

    if not os.path.exists(bandaid_path):
        create_bandaid_asset(bandaid_path)

    bandaid = Image.open(bandaid_path).convert("RGBA")
    bandaid = _adapt_lighting_to_skin(bandaid, image_bgr, detection)

    img_h, img_w = image_bgr.shape[:2]

    # Step 1: Size the band-aid slightly larger than the oriented wound so the center pad covers it
    # Use a tighter multiplier when the wound already spans a large fraction of the frame
    len_mult = 1.50 if detection.wound_length < 0.35 * min(img_w, img_h) else 1.25
    target_len = max(detection.wound_length * len_mult, detection.wound_width * 2.0, 56.0)
    target_wid = max(detection.wound_width * 1.25, target_len * 0.36, 24.0)

    # Keep proportions like a real bandage strip (length/width between 2.05 and 3.10)
    target_len = max(target_len, target_wid * 2.05)
    target_wid = max(target_wid, target_len / 3.10)

    # Clamp size so the rotated band-aid stays cleanly inside the image frame around the wound center
    cx, cy = detection.center
    rad = abs(np.deg2rad(detection.angle_deg))
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    rot_half_w = 0.5 * (target_len * cos_a + target_wid * sin_a)
    rot_half_h = 0.5 * (target_len * sin_a + target_wid * cos_a)
    avail_half_w = max(24.0, min(cx, img_w - cx) - 4.0)
    avail_half_h = max(24.0, min(cy, img_h - cy) - 4.0)
    scale_fit = min(1.0, avail_half_w / max(rot_half_w, 1.0), avail_half_h / max(rot_half_h, 1.0))
    target_len *= scale_fit
    target_wid *= scale_fit

    sized = bandaid.resize((int(round(target_len)), int(round(target_wid))), resample=Image.Resampling.LANCZOS)

    # Step 2: Rotate counter-clockwise by -angle_deg (since image y points down, +angle is clockwise)
    rotated = sized.rotate(-detection.angle_deg, expand=True, resample=Image.Resampling.BICUBIC)

    # Step 3: Build a soft drop shadow under the band-aid for realistic depth
    rot_w, rot_h = rotated.size
    alpha_ch = rotated.split()[3]
    shadow_alpha = alpha_ch.filter(ImageFilter.GaussianBlur(radius=3.0))
    shadow_arr = np.zeros((rot_h, rot_w, 4), dtype=np.uint8)
    shadow_arr[:, :, 3] = (np.array(shadow_alpha, dtype=np.float32) * 0.22).astype(np.uint8)
    shadow_img = Image.fromarray(shadow_arr, mode="RGBA")

    # Step 4: Composite shadow then band-aid centered on the wound centroid
    base_rgba = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    cx, cy = detection.center
    paste_x = int(round(cx - rot_w / 2.0))
    paste_y = int(round(cy - rot_h / 2.0))

    shadow_offset = max(2, int(round(target_wid * 0.03)))
    base_rgba.paste(shadow_img, (paste_x + shadow_offset, paste_y + shadow_offset), shadow_img)
    base_rgba.paste(rotated, (paste_x, paste_y), rotated)

    result_rgb = np.array(base_rgba.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)


def create_side_by_side(
    original_bgr: np.ndarray,
    result_bgr: np.ndarray,
    left_label: str = "Original",
    right_label: str = "Band-Aid Applied",
) -> np.ndarray:
    """Create a clean side-by-side before/after comparison image with subtle top labels."""
    h1, w1 = original_bgr.shape[:2]
    h2, w2 = result_bgr.shape[:2]
    target_h = max(h1, h2)

    if h1 != target_h:
        original_bgr = cv2.resize(original_bgr, (int(w1 * target_h / h1), target_h))
    if h2 != target_h:
        result_bgr = cv2.resize(result_bgr, (int(w2 * target_h / h2), target_h))

    header_h = 34
    gap_w = 8
    total_w = original_bgr.shape[1] + gap_w + result_bgr.shape[1]
    canvas = np.full((target_h + header_h, total_w, 3), 248, dtype=np.uint8)

    # Put clean teal-slate header bar
    canvas[:header_h, :] = (240, 245, 245)
    cv2.line(canvas, (0, header_h - 1), (total_w, header_h - 1), (210, 222, 222), 1)

    cv2.putText(
        canvas,
        left_label,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (30, 55, 60),
        1,
        cv2.LINE_AA,
    )
    right_x = original_bgr.shape[1] + gap_w
    cv2.putText(
        canvas,
        right_label,
        (right_x + 12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (110, 118, 15),  # BGR teal accent
        2,
        cv2.LINE_AA,
    )

    canvas[header_h:, : original_bgr.shape[1]] = original_bgr
    canvas[header_h:, right_x : right_x + result_bgr.shape[1]] = result_bgr
    return canvas


def save_image_bgr(path: str, image_bgr: np.ndarray) -> None:
    """Save a BGR image safely (handles Windows paths with spaces or special characters)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, encoded = cv2.imencode(ext, image_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    encoded.tofile(path)
