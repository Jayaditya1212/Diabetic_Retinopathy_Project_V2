from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image

BASE = Path(__file__).resolve().parent
NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

# model name, image size, weight files, prediction views
GROUPS = [
    ("convnextv2_tiny.fcmae_ft_in22k_in1k_384", 384,
     [BASE / "results" / "convnext" / f"fold{i}.pt" for i in range(5)],
     [[], [2], [3], [2, 3]]),
    ("tf_efficientnet_b3.ns_jft_in1k", 300,
     [BASE / "models" / "efficientnet_b3" / f"b3_fold{i}.pt" for i in range(5)],
     [[], [3]]),
]


@st.cache_resource
def load_models():
    loaded = []
    for name, size, files, views in GROUPS:
        models = []
        for f in files:
            model = timm.create_model(name, pretrained=False, num_classes=5)
            model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            models.append(model.eval())
        cfg = timm.get_pretrained_cfg(name)
        loaded.append((size, np.float32(cfg.mean), np.float32(cfg.std), views, models))
    return loaded


@torch.no_grad()
def predict(rgb):
    ys, xs = np.where(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 7)
    if len(ys):
        rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    group_probs = []
    for size, mean, std, views, models in load_models():
        img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        img = (img.astype(np.float32) / 255 - mean) / std
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        probs = [m(x.flip(v) if v else x).softmax(1) for m in models for v in views]
        group_probs.append(torch.cat(probs).mean(0).numpy())
    return np.mean(group_probs, axis=0)


st.title("👁️ Diabetic Retinopathy Detection")
st.write("ConvNeXt V2 + EfficientNet-B3 ensemble")

file = st.file_uploader("Upload a retinal fundus image", type=["jpg", "jpeg", "png"])
if file:
    rgb = np.array(Image.open(file).convert("RGB"))
    st.image(rgb)
    if st.button("Predict Severity", type="primary"):
        with st.spinner("Predicting..."):
            p = predict(rgb)
        grade = int(p.argmax())
        st.success(f"Grade {grade}: {NAMES[grade]}")
        st.bar_chart({"Probability": {f"{i} {n}": float(p[i]) for i, n in enumerate(NAMES)}})

st.caption("Research and educational demonstration only. Not for medical decisions.")
