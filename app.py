"""Démo Streamlit : charger une image, obtenir la carte d'anomalie (PaDiM ou autoencodeur).

    streamlit run app.py      (après python run_all.py, qui crée models/ et reports/metrics.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config as C  # noqa: E402
from data import to_tensor  # noqa: E402
from evaluate import EVAL_SIZE, ae_maps  # noqa: E402
from models import ConvAE, normalize_map  # noqa: E402
from padim import PaDiM  # noqa: E402

torch.set_num_threads(C.NUM_THREADS)
st.set_page_config(page_title="DefectVision", layout="wide")
st.title("DefectVision : détection de défauts de surface")

metrics_path = C.REPORTS_DIR / "metrics.json"
if not metrics_path.exists():
    st.error("Lancer d'abord `python run_all.py` (poids et seuils absents).")
    st.stop()
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["results"]

cat = st.sidebar.selectbox("Catégorie (modèle entraîné sur ses pièces good)", C.CATEGORIES)
method = st.sidebar.radio("Méthode", C.METHODS, format_func=C.METHOD_LABELS.get, index=2)
up = st.file_uploader("Image de la pièce (PNG/JPG)", type=["png", "jpg", "jpeg"])


@st.cache_resource
def load_model(cat: str, method: str):
    if method == "padim":
        return PaDiM().load_state_dict(torch.load(C.MODELS_DIR / f"{cat}_padim.pt"))
    m = ConvAE(C.AE_SIZE, C.AE_LATENT, C.AE_WIDTHS)
    m.load_state_dict(torch.load(C.MODELS_DIR / f"{cat}_{method}.pt"))
    return m.eval()


if up is not None:
    img = Image.open(up).convert("RGB")
    res = metrics[cat][method]
    model = load_model(cat, method)
    big = np.asarray(img.resize((EVAL_SIZE, EVAL_SIZE), Image.BILINEAR))
    if method == "padim":
        amap = model.anomaly_maps(to_tensor(big[None]), EVAL_SIZE)[0].numpy()
    else:
        small = np.asarray(img.resize((C.AE_SIZE, C.AE_SIZE), Image.BILINEAR))
        amap = ae_maps(model, to_tensor(small[None]), method)[0][0].numpy()
    score = float(amap.max())
    lo, thr = res["val_lo"], res["pixel_threshold"]
    heat = matplotlib.colormaps["inferno"](normalize_map(amap, lo, thr + (thr - lo)))[..., :3]
    overlay = (0.45 * big / 255 + 0.55 * heat).clip(0, 1)
    pred = amap > thr
    c1, c2, c3 = st.columns(3)
    c1.image(big, caption="Image", use_container_width=True)
    c2.image(overlay, caption="Carte d'anomalie", use_container_width=True)
    c3.image(np.where(pred[..., None], [220, 60, 61], big).astype(np.uint8), caption="Zones au-dessus du seuil pixel",
             use_container_width=True)
    verdict = "DÉFAUT" if score > res["image_threshold"] else "conforme"
    st.metric("Score d'anomalie", f"{score:.2f}".replace(".", ","),
              delta=f"seuil {res['image_threshold']:.2f} → {verdict}".replace(".", ","), delta_color="off")
    st.caption("Seuils fixés sur des images good de validation (quantile 99 %), sans étiquette de test.")
