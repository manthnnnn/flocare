# Approach Note — FlocCare Wound Care Assistant

I built a Python pipeline and Streamlit web app that detects a wound on an arm photograph and places a realistic band-aid over it.

For wound detection, I use **MobileSAM** (`Acly/MobileSAM` ONNX weights, MIT license), a CPU-friendly distilled version of Meta's Segment Anything Model running locally via `onnxruntime`. I chose MobileSAM over simple colour thresholding because a neural encoder handles varied skin tones, lighting, and wound textures without relying on fragile RGB cutoffs. The detector computes image embeddings once, prompts the mask decoder across skin-interior grid points and local CIE Lab contrast peaks, and selects the wound mask using a transparent scoring rule: the mask must sit inside surrounding skin, show genuine redness and lightness contrast against the neighbouring skin ring, and achieve high predicted IoU. A simple OpenCV Lab redness contour detector is kept strictly as a fallback if the neural network returns no qualifying mask.

Using the winning mask, I compute the wound's centre, oriented length and width, and orientation angle via principal component analysis (falling back to the arm's skin axis for nearly circular wounds). I generate `assets/bandaid.png` programmatically with Pillow as an RGBA rounded strip with a darker gauze centre pad, scale it slightly larger than the wound, adapt its brightness to the surrounding skin, rotate it to the wound angle, and blend it with feathered borders and a soft shadow.

Key libraries used are `onnxruntime`, `huggingface_hub`, `opencv-python`, `numpy`, `pillow`, and `streamlit`. I assume one primary visible, uncovered wound per image, tested on real 350x350 wound photos from the public Apache-2.0 `rupeshsah/wound` dataset.
