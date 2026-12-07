"""
Neural-network wound detector using MobileSAM (distilled Segment Anything Model, ONNX).

Primary method:
    MobileSAM (ViT-Tiny image encoder + multi-mask decoder) via ONNX Runtime on CPU.
    Generates segmentation masks from skin-interior candidate prompts and selects the
    wound mask using a documented CIE Lab skin-ring contrast + texture + IoU rule.

Fallback method (used ONLY if the neural network finds no valid wound mask):
    Simple OpenCV Lab/HSV redness and contour thresholding.
"""

from dataclasses import dataclass
import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download


HF_MODEL_REPO = "Acly/MobileSAM"
ENCODER_FILENAME = "mobile_sam_image_encoder.onnx"
DECODER_FILENAME = "sam_mask_decoder_multi.onnx"


@dataclass
class WoundDetection:
    """Stores the detected wound mask, geometry, and detection metadata."""

    found: bool
    bbox: Tuple[int, int, int, int]          # (x, y, width, height)
    center: Tuple[float, float]              # (cx, cy) in original image pixels
    angle_deg: float                         # Orientation in degrees (-90 to +90, clockwise in image coords)
    wound_length: float                      # Major axis length in pixels
    wound_width: float                       # Minor axis width in pixels
    confidence: float                        # SAM predicted IoU (or fallback score)
    method: str                              # "MobileSAM (ViT-Tiny ONNX)" or "OpenCV Fallback"
    mask: np.ndarray                         # Binary uint8 mask (0 or 255)
    debug_image: np.ndarray                  # BGR image showing mask + bounding box + angle axis


class WoundDetector:
    """Detects a wound on an arm photo using MobileSAM on CPU, with OpenCV fallback."""

    def __init__(self, model_repo: str = HF_MODEL_REPO) -> None:
        self.model_repo = model_repo
        self._enc_sess: Optional[ort.InferenceSession] = None
        self._dec_sess: Optional[ort.InferenceSession] = None

    def _load_models(self) -> None:
        """Download (if needed) and load MobileSAM ONNX encoder and decoder onto CPU."""
        if self._enc_sess is not None and self._dec_sess is not None:
            return

        # Fetch pre-trained MobileSAM ONNX weights from Hugging Face Hub (cached locally after first run)
        enc_path = hf_hub_download(self.model_repo, ENCODER_FILENAME)
        dec_path = hf_hub_download(self.model_repo, DECODER_FILENAME)

        # Force CPUExecutionProvider so inference works reliably on Windows laptops without a GPU
        self._enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
        self._dec_sess = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])

    @staticmethod
    def _resize_longest_side(img_rgb: np.ndarray, target_length: int = 1024) -> Tuple[np.ndarray, float]:
        """Resize image so its longest side is 1024 px, matching SAM's expected input scale."""
        h, w = img_rgb.shape[:2]
        scale = target_length / float(max(h, w))
        new_h = int(h * scale + 0.5)
        new_w = int(w * scale + 0.5)
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return resized, scale

    @staticmethod
    def _get_skin_mask(img_bgr: np.ndarray) -> np.ndarray:
        """Estimate skin pixels across light to dark skin tones using YCrCb + HSV bounds."""
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # Inclusive YCrCb & hue bounds so darker skin tones and shadows are preserved
        m_ycrcb = (
            (ycrcb[:, :, 0] > 30)
            & (ycrcb[:, :, 1] >= 128) & (ycrcb[:, :, 1] <= 190)
            & (ycrcb[:, :, 2] >= 70) & (ycrcb[:, :, 2] <= 140)
        )
        m_hsv = (hsv[:, :, 0] <= 25) | (hsv[:, :, 0] >= 165)
        skin = (m_ycrcb & m_hsv).astype(np.uint8)

        # Fill small gaps inside the skin region caused by wounds, hair, or highlights
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)
        return skin > 0

    @staticmethod
    def _keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
        """Keep only the largest connected blob and fill tiny pinholes for a clean box & angle."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if num_labels <= 1:
            return mask_u8
        # Label 0 is background; find largest foreground label
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cleaned = (labels == largest_label).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        return cleaned

    @staticmethod
    def _compute_oriented_geometry(
        wound_mask: np.ndarray,
        skin_mask: np.ndarray,
    ) -> Tuple[Tuple[int, int, int, int], Tuple[float, float], float, float, float]:
        """Compute bbox, center, major/minor dimensions, and angle using PCA on mask pixels."""
        ys, xs = np.where(wound_mask > 0)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox = (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)

        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())

        # Compute wound principal axes via covariance eigenvectors
        centered = pts - np.array([cx, cy])
        cov = np.cov(centered, rowvar=False) if len(pts) > 2 else np.eye(2)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Largest eigenvalue corresponds to major axis (eigvals sorted ascending)
        major_vec = eigvecs[:, 1]
        minor_vec = eigvecs[:, 0]

        # Project mask pixels onto major and minor axes to measure oriented length & width
        proj_major = centered @ major_vec
        proj_minor = centered @ minor_vec
        wound_length = float(proj_major.max() - proj_major.min() + 1.0)
        wound_width = float(proj_minor.max() - proj_minor.min() + 1.0)

        # Keep angle normalized to (-90, +90] degrees in image coordinates (x right, y down)
        angle_rad = math.atan2(float(major_vec[1]), float(major_vec[0]))
        angle_deg = math.degrees(angle_rad)
        if angle_deg > 90.0:
            angle_deg -= 180.0
        elif angle_deg <= -90.0:
            angle_deg += 180.0

        # If wound is nearly circular (aspect < 1.30), align band-aid along the arm's skin axis
        aspect_ratio = wound_length / max(wound_width, 1.0)
        if aspect_ratio < 1.30 and skin_mask.sum() > 200:
            sys_ys, sys_xs = np.where(skin_mask)
            s_pts = np.column_stack([sys_xs.astype(np.float64), sys_ys.astype(np.float64)])
            s_cov = np.cov(s_pts - s_pts.mean(axis=0), rowvar=False)
            _, s_vecs = np.linalg.eigh(s_cov)
            arm_vec = s_vecs[:, 1]
            arm_angle = math.degrees(math.atan2(float(arm_vec[1]), float(arm_vec[0])))
            if arm_angle > 90.0:
                arm_angle -= 180.0
            elif arm_angle <= -90.0:
                arm_angle += 180.0
            angle_deg = arm_angle

        return bbox, (cx, cy), angle_deg, wound_length, wound_width

    def _detect_with_mobilesam(
        self,
        img_bgr: np.ndarray,
        skin_mask: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """
        Run MobileSAM neural network to segment candidate regions and pick the wound mask.

        Candidate prompting:
            - 6x6 uniform grid filtered to skin pixels (covers any wound anywhere on the arm)
            - Up to 6 local CIE Lab redness/darkness peak seeds inside skin (catches small cuts)

        Selection rule:
            - Ignore masks touching image edges (likely shirt/background cutouts)
            - Require >= 72% of the dilated surrounding ring to be skin (wound sits on skin)
            - Require genuine redness jump (delta a* >= 6.0) and non-shadow brightness (L* >= 35)
            - Rank surviving SAM masks by redness contrast, darkening, Lab delta-E, texture, and SAM IoU
        """
        self._load_models()
        assert self._enc_sess is not None and self._dec_sess is not None

        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized, scale = self._resize_longest_side(img_rgb, 1024)

        # Step 1: Run MobileSAM ViT-Tiny image encoder once to extract dense visual embeddings
        embeddings = self._enc_sess.run(None, {"input_image": resized.astype(np.float32)})[0]

        # Step 2: Build prompt points inside skin (grid + local Lab anomaly peaks)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        blur_lab = cv2.GaussianBlur(lab, (65, 65), 0)
        anomaly = (lab[:, :, 1] - blur_lab[:, :, 1]) + 0.25 * np.maximum(0.0, blur_lab[:, :, 0] - lab[:, :, 0])
        anomaly = cv2.GaussianBlur(anomaly, (11, 11), 0)

        prompt_points = []
        for y in np.linspace(0.10 * orig_h, 0.90 * orig_h, 6):
            for x in np.linspace(0.10 * orig_w, 0.90 * orig_w, 6):
                if skin_mask[int(y), int(x)]:
                    prompt_points.append((float(x), float(y)))

        saliency = anomaly.copy()
        saliency[~skin_mask] = -999.0
        bh, bw = int(0.05 * orig_h), int(0.05 * orig_w)
        saliency[:bh, :] = -999.0
        saliency[-bh:, :] = -999.0
        saliency[:, :bw] = -999.0
        saliency[:, -bw:] = -999.0
        for _ in range(6):
            idx = int(np.argmax(saliency))
            py, px = np.unravel_index(idx, saliency.shape)
            if saliency[py, px] <= 0:
                break
            prompt_points.append((float(px), float(py)))
            cv2.circle(saliency, (int(px), int(py)), max(14, int(0.08 * min(orig_h, orig_w))), -999.0, -1)

        if not prompt_points:
            # If skin mask was empty (extreme lighting), fall back to a central 4x4 grid for SAM
            for y in np.linspace(0.20 * orig_h, 0.80 * orig_h, 4):
                for x in np.linspace(0.20 * orig_w, 0.80 * orig_w, 4):
                    prompt_points.append((float(x), float(y)))

        # Step 3: Run MobileSAM mask decoder for each prompt point
        mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        has_mask = np.zeros((1,), dtype=np.float32)
        orig_im_size = np.array([orig_h, orig_w], dtype=np.float32)

        raw_candidates = []
        for px, py in prompt_points:
            coords = np.array([[[px * scale, py * scale], [0.0, 0.0]]], dtype=np.float32)
            labels = np.array([[1.0, -1.0]], dtype=np.float32)
            masks, iou_preds, _ = self._dec_sess.run(
                None,
                {
                    "image_embeddings": embeddings,
                    "point_coords": coords,
                    "point_labels": labels,
                    "mask_input": mask_input,
                    "has_mask_input": has_mask,
                    "orig_im_size": orig_im_size,
                },
            )
            for m_idx in range(masks.shape[1]):
                iou = float(iou_preds[0, m_idx])
                if iou < 0.68:
                    continue
                mask = (masks[0, m_idx] > 0.0).astype(np.uint8)
                area_frac = mask.sum() / float(orig_h * orig_w)
                if 0.002 <= area_frac <= 0.30:
                    raw_candidates.append((iou, mask))

        # Step 4: Deduplicate overlapping SAM masks (keep highest predicted IoU)
        raw_candidates.sort(key=lambda item: item[0], reverse=True)
        unique_masks = []
        for iou, mask in raw_candidates:
            is_dup = False
            for _, kept in unique_masks:
                inter = np.logical_and(mask, kept).sum()
                union = np.logical_or(mask, kept).sum()
                if union > 0 and (inter / union) > 0.82:
                    is_dup = True
                    break
            if not is_dup:
                unique_masks.append((iou, mask))

        # Step 5: Score each unique SAM mask against its surrounding skin ring
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap_energy = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))

        best_score = -1e9
        best_result: Optional[Tuple[np.ndarray, float]] = None

        for iou, mask in unique_masks:
            # Reject masks hugging the image border (background/shirt cutouts)
            edge_pixels = int(mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum())
            if edge_pixels > 5:
                continue

            dilated = cv2.dilate(mask, ring_kernel, iterations=1)
            ring = (dilated > 0) & (mask == 0)
            if ring.sum() < 50:
                continue

            ring_skin_ratio = float(skin_mask[ring].mean())
            if ring_skin_ratio < 0.72:
                continue

            m_bool = mask > 0
            m_lab = lab[m_bool].mean(axis=0)
            r_lab = lab[ring & skin_mask].mean(axis=0)

            delta_a = float(m_lab[1] - r_lab[1])   # Redness shift relative to surrounding skin
            delta_l = float(r_lab[0] - m_lab[0])   # Darkness relative to surrounding skin
            delta_e = float(np.linalg.norm(m_lab - r_lab))
            tex_ratio = float((lap_energy[m_bool].mean() + 1.0) / (lap_energy[ring].mean() + 1.0))

            # Must exhibit real redness contrast and not be a pure black shadow
            if delta_a < 6.0 or m_lab[0] < 35.0:
                continue

            score = (
                3.0 * delta_a
                + 0.3 * min(max(0.0, delta_l), 40.0)
                + 0.4 * delta_e
                + 2.0 * min(tex_ratio, 2.5)
                + 6.0 * iou
            )
            if score > best_score:
                best_score = score
                best_result = (mask, iou)

        return best_result

    @staticmethod
    def _detect_opencv_fallback(img_bgr: np.ndarray, skin_mask: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        """
        FALLBACK ONLY: Simple OpenCV Lab redness contour detector.
        Runs ONLY if the MobileSAM neural network returns no valid wound mask.
        """
        h, w = img_bgr.shape[:2]
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        blur_a = cv2.GaussianBlur(lab[:, :, 1], (65, 65), 0)
        red_diff = lab[:, :, 1] - blur_a
        binary = ((red_diff > 10.0) & skin_mask).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if 0.002 * h * w <= cv2.contourArea(c) <= 0.30 * h * w]
        if not valid:
            return None

        best_c = max(valid, key=cv2.contourArea)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [best_c], -1, 1, thickness=-1)
        return mask, 0.50

    @staticmethod
    def _build_debug_image(
        img_bgr: np.ndarray,
        mask_u8: np.ndarray,
        bbox: Tuple[int, int, int, int],
        center: Tuple[float, float],
        angle_deg: float,
        confidence: float,
        method: str,
    ) -> np.ndarray:
        """Draw a clean detection overlay (green mask tint, teal bbox, center, orientation line)."""
        vis = img_bgr.copy()
        m_bool = mask_u8 > 0
        if m_bool.any():
            tint = np.array([150, 210, 40], dtype=np.float32)  # calm teal-green tint in BGR
            vis[m_bool] = np.clip(0.58 * vis[m_bool].astype(np.float32) + 0.42 * tint, 0, 255).astype(np.uint8)

        x, y, bw, bh = bbox
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (180, 140, 15), 2)

        cx, cy = int(round(center[0])), int(round(center[1]))
        axis_len = max(18, int(0.45 * max(bw, bh)))
        rad = math.radians(angle_deg)
        dx = int(round(axis_len * math.cos(rad)))
        dy = int(round(axis_len * math.sin(rad)))
        cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 220, 255), 2)
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

        label = f"Wound | IoU {confidence:.2f} | {angle_deg:+.1f} deg"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        lx = max(2, min(x, vis.shape[1] - tw - 12))
        ly = max(th + 10, y)
        cv2.rectangle(vis, (lx, ly - th - 10), (lx + tw + 10, ly), (136, 148, 13), -1)
        cv2.putText(
            vis,
            label,
            (lx + 5, ly - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return vis

    def detect(self, image_bgr: np.ndarray) -> WoundDetection:
        """
        Detect the primary wound on an arm image.
        Tries MobileSAM neural network first; falls back to OpenCV only if SAM finds nothing.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or could not be decoded.")

        skin_mask = self._get_skin_mask(image_bgr)

        # Primary method: MobileSAM neural-network segmentation
        sam_result = self._detect_with_mobilesam(image_bgr, skin_mask)
        if sam_result is not None:
            raw_mask, confidence = sam_result
            method = "MobileSAM (ViT-Tiny ONNX)"
        else:
            # Fallback ONLY when the neural network produces no qualifying wound mask
            fb_result = self._detect_opencv_fallback(image_bgr, skin_mask)
            if fb_result is None:
                h, w = image_bgr.shape[:2]
                return WoundDetection(
                    found=False,
                    bbox=(0, 0, 0, 0),
                    center=(w / 2.0, h / 2.0),
                    angle_deg=0.0,
                    wound_length=0.0,
                    wound_width=0.0,
                    confidence=0.0,
                    method="None (No wound detected)",
                    mask=np.zeros((h, w), dtype=np.uint8),
                    debug_image=image_bgr.copy(),
                )
            raw_mask, confidence = fb_result
            method = "OpenCV Fallback"

        clean_mask = self._keep_largest_component(raw_mask)
        bbox, center, angle_deg, wound_length, wound_width = self._compute_oriented_geometry(
            clean_mask, skin_mask
        )
        debug_img = self._build_debug_image(
            image_bgr, clean_mask, bbox, center, angle_deg, confidence, method
        )

        return WoundDetection(
            found=True,
            bbox=bbox,
            center=center,
            angle_deg=angle_deg,
            wound_length=wound_length,
            wound_width=wound_width,
            confidence=confidence,
            method=method,
            mask=(clean_mask * 255).astype(np.uint8),
            debug_image=debug_img,
        )


def load_image_bgr(path: str) -> np.ndarray:
    """Read an image file safely into BGR uint8 format (handles non-ASCII Windows paths)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img
