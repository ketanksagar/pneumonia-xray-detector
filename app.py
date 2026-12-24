"""Web demo: streamlit run app.py"""
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
from PIL import Image

from src.data import build_transform
from src.model import grad_cam, load_checkpoint

MODEL_PATH = "models/model.pt"

st.title("Chest X-ray Pneumonia Detector")
st.warning("Educational demo only. Not a medical device. Do not use it for diagnosis.")

if not Path(MODEL_PATH).exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()


@st.cache_resource
def get_model():
    return load_checkpoint(MODEL_PATH)


file = st.file_uploader("Upload a chest X-ray", type=["jpg", "jpeg", "png"])
if file:
    model, threshold = get_model()
    image = Image.open(file).convert("RGB")
    prob, cam = grad_cam(model, build_transform()(image).unsqueeze(0))

    base = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = np.clip(0.6 * base + 0.4 * heat, 0, 1)

    left, right = st.columns(2)
    left.image(image, caption="Input")
    right.image(overlay, caption="Grad-CAM: areas pushing toward pneumonia")
    st.metric("Model score for pneumonia", f"{prob:.2f}")
    st.write("**Flagged**" if prob >= threshold else "**Not flagged**",
             f"(threshold {threshold:.2f}). The score is not a calibrated probability.")
