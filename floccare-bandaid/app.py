"""
FlocCare — Wound Care Assistant (Streamlit Web UI).

Run locally on Windows with:
    streamlit run app.py
"""

import io
import os

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from bandaid_overlay import DEFAULT_BANDAID_PATH, apply_bandaid, create_bandaid_asset
from wound_detector import WoundDetector, load_image_bgr


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, "test_images")

st.set_page_config(
    page_title="FlocCare — Wound Care Assistant",
    page_icon="🩹",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean health-tech styling: white background, calm teal accent (#0D9488), generous spacing
st.markdown(
    """
    <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.2rem;
            max-width: 1120px;
        }
        .floc-header {
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 1.1rem;
            margin-bottom: 1.6rem;
        }
        .floc-title {
            font-size: 2.0rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }
        .floc-subtitle {
            font-size: 1.02rem;
            color: #475569;
            margin: 0;
        }
        .floc-accent {
            color: #0D9488;
        }
        .details-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0D9488;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-top: 1rem;
        }
        .details-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #0F766E;
            margin-bottom: 0.6rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div.stButton > button[kind="primary"] {
            background-color: #0D9488;
            border-color: #0D9488;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.55rem 1.4rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #0F766E;
            border-color: #0F766E;
        }
        .floc-footer {
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid #E2E8F0;
            color: #64748B;
            font-size: 0.85rem;
            text-align: center;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_detector() -> WoundDetector:
    """Cache MobileSAM ONNX session across Streamlit interactions for fast inference."""
    if not os.path.exists(DEFAULT_BANDAID_PATH):
        create_bandaid_asset(DEFAULT_BANDAID_PATH)
    detector = WoundDetector()
    detector._load_models()
    return detector


def bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


# Header
st.markdown(
    """
    <div class="floc-header">
        <div class="floc-title"><span class="floc-accent">FlocCare</span> — Wound Care Assistant</div>
        <p class="floc-subtitle">
            Detects a wound on an arm photo using a neural network and places a naturally scaled, angled band-aid over it.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Input section: Upload OR one-click test image picker
col_upload, col_sample = st.columns([1.2, 1.0], gap="large")

with col_upload:
    st.subheader("1. Upload arm photo")
    uploaded_file = st.file_uploader(
        "Upload arm photo",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
    )

with col_sample:
    st.subheader("Or pick a test image")
    sample_files = (
        sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if os.path.exists(TEST_DIR)
        else []
    )
    if "selected_sample" not in st.session_state:
        st.session_state.selected_sample = sample_files[0] if sample_files else None

    if sample_files:
        btn_cols = st.columns(2)
        for idx, fname in enumerate(sample_files):
            with btn_cols[idx % 2]:
                if st.button(
                    fname,
                    key=f"sample_{fname}",
                    use_container_width=True,
                    type="secondary",
                ):
                    st.session_state.selected_sample = fname
                    st.session_state.pop("last_result", None)
    else:
        st.info("No sample images found in test_images/.")

# Resolve active input image
active_name = None
active_bgr = None

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    active_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    active_name = uploaded_file.name
elif st.session_state.selected_sample:
    sample_path = os.path.join(TEST_DIR, st.session_state.selected_sample)
    if os.path.exists(sample_path):
        active_bgr = load_image_bgr(sample_path)
        active_name = st.session_state.selected_sample

st.write("")

# Action button
run_clicked = st.button("Detect & Apply Band-Aid", type="primary", disabled=(active_bgr is None))

if active_bgr is not None and not run_clicked and st.session_state.get("last_input_name") != active_name:
    st.caption(f"Selected image: **{active_name}** — click **Detect & Apply Band-Aid** to run.")
    st.image(bgr_to_pil(active_bgr), caption=f"Preview: {active_name}", width=340)

if run_clicked and active_bgr is not None:
    with st.spinner("Running MobileSAM wound detection and natural band-aid placement..."):
        detector = get_detector()
        detection = detector.detect(active_bgr)
        result_bgr = apply_bandaid(active_bgr, detection, bandaid_path=DEFAULT_BANDAID_PATH)

    st.session_state.last_input_name = active_name
    st.session_state.last_result = {
        "name": active_name,
        "original": active_bgr,
        "detection": detection,
        "result": result_bgr,
    }

# Display results
saved = st.session_state.get("last_result")
if saved is not None:
    det = saved["detection"]
    st.divider()

    if not det.found:
        st.warning("No wound could be detected on this image. Please try a clearer, well-lit arm photo.")
    else:
        st.subheader("Detection & Band-Aid Results")
        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            st.image(bgr_to_pil(saved["original"]), caption="1. Original Photo", use_container_width=True)
        with c2:
            st.image(bgr_to_pil(det.debug_image), caption="2. Detected Wound Highlighted", use_container_width=True)
        with c3:
            st.image(bgr_to_pil(saved["result"]), caption="3. Band-Aid Applied", use_container_width=True)

        bx, by, bw, bh = det.bbox
        cx, cy = det.center

        st.markdown(
            f"""
            <div class="details-card">
                <div class="details-title">Detection Details</div>
                <b>Wound Location:</b> Center ({cx:.1f}, {cy:.1f}) px &nbsp;|&nbsp; Bounding Box [x={bx}, y={by}, w={bw}, h={bh}]<br>
                <b>Wound Size &amp; Angle:</b> {det.wound_length:.1f} × {det.wound_width:.1f} px &nbsp;|&nbsp; Orientation {det.angle_deg:+.1f}°<br>
                <b>Model Used:</b> {det.method} &nbsp;|&nbsp; <b>Predicted IoU Confidence:</b> {det.confidence:.3f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Prepare PNG bytes for download
        out_pil = bgr_to_pil(saved["result"])
        buf = io.BytesIO()
        out_pil.save(buf, format="PNG")
        stem = os.path.splitext(saved["name"])[0]

        st.write("")
        st.download_button(
            label="Download result",
            data=buf.getvalue(),
            file_name=f"{stem}_bandaid.png",
            mime="image/png",
        )

st.markdown(
    '<div class="floc-footer">Demo build by Manthan Kadam — test images from a public dataset</div>',
    unsafe_allow_html=True,
)
