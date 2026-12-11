"""Figures : grilles de cartes d'anomalie, courbes d'apprentissage, histogrammes, synthèse."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from models import normalize_map  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
RED = "#dc3c3d"
CMAP = "inferno"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
        "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def fr(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def _pick_samples(test, n_good: int = 2, n_bad: int = 4) -> list[int]:
    """Échantillons déterministes : n_good images good, puis un défaut par type."""
    defects = test.defects
    good = [i for i, d in enumerate(defects) if d == "good"][:n_good]
    bad, seen = [], []
    for d in sorted({d for d in defects if d != "good"}):
        idx = [i for i, t in enumerate(defects) if t == d]
        seen.append(idx)
    k = 0
    while len(bad) < n_bad and any(seen):
        for idx in seen:
            if k < len(idx) and len(bad) < n_bad:
                bad.append(idx[k])
        k += 1
    return good + bad


def heatmap_grid(cat: str, payload: dict, ae_kind: str, out: Path) -> None:
    """Lignes = échantillons ; colonnes = image | vérité terrain | AE (carte, masque) | PaDiM (carte, masque)."""
    test, maps, res = payload["test"], payload["maps"], payload["results"]
    rows = _pick_samples(test)
    cols = ["Image test", "Vérité terrain",
            f"{C.METHOD_LABELS[ae_kind]}\ncarte", f"{C.METHOD_LABELS[ae_kind]}\nmasque prédit",
            "PaDiM\ncarte", "PaDiM\nmasque prédit"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.75 * len(cols), 1.8 * len(rows) + 0.4))
    for r, i in enumerate(rows):
        img = test.images[i]
        panels = [("img", None), ("gt", None), ("map", ae_kind), ("mask", ae_kind), ("map", "padim"), ("mask", "padim")]
        for c, (kind, meth) in enumerate(panels):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if kind == "img":
                ax.imshow(img)
                lab = "good" if test.defects[i] == "good" else test.defects[i].replace("_", " ")
                ax.set_ylabel(lab, color=TEXT if lab == "good" else RED, fontsize=9)
            elif kind == "gt":
                ax.imshow(test.masks[i], cmap="gray", vmin=0, vmax=1)
            elif kind == "map":
                m = maps[meth][i].astype(np.float32)
                lo, thr = res[meth]["val_lo"], res[meth]["pixel_threshold"]
                # échelle fixée par la validation : le seuil pixel tombe au milieu de la palette
                norm = normalize_map(m, lo, thr + (thr - lo))
                ax.imshow(img)
                rgba = plt.get_cmap(CMAP)(norm)
                rgba[..., 3] = 0.15 + 0.75 * norm  # transparence : l'image reste lisible hors anomalie
                ax.imshow(rgba)
                score = float(m.max())
                thr_img = res[meth]["image_threshold"]
                flag = score > thr_img
                # score exprimé relativement au seuil image (1 = seuil) : comparable entre méthodes
                ax.set_xlabel(f"score/seuil {fr(score / thr_img, 2)}" + (" ▲" if flag else ""),
                              color=RED if flag else MUTED, fontsize=8, labelpad=2)
            else:
                pred = maps[meth][i].astype(np.float32) > res[meth]["pixel_threshold"]
                ax.imshow(img, alpha=0.35)
                ov = np.zeros((*pred.shape, 4))
                ov[pred] = [0.86, 0.235, 0.24, 0.85]
                ax.imshow(ov)
                if test.masks[i].any():
                    ax.contour(test.masks[i], levels=[0.5], colors=["#00b894"], linewidths=0.9)
            if r == 0:
                ax.set_title(cols[c], fontsize=9, color=TEXT)
    fig.suptitle(f"{cat} : cartes d'anomalie sur le test   (▲ = image signalée, score > seuil de validation ;"
                 " rouge = pixels au-dessus du seuil pixel ; contour vert = vérité terrain)",
                 fontsize=9, color=MUTED, y=1.0)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    fig.savefig(out)
    plt.close(fig)
    shrink_png(out)


def shrink_png(path: Path, colors: int = 256) -> None:
    """Palette 256 couleurs : divise la taille du PNG par ~3 sans perte visible."""
    from PIL import Image
    Image.open(path).convert("RGB").quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def training_curves(cats: list[str], out: Path) -> None:
    fig, axes = plt.subplots(2, len(cats), figsize=(3.0 * len(cats), 5.0), squeeze=False)
    for r, kind in enumerate(("ae_l2", "ae_ssim")):
        for c, cat in enumerate(cats):
            ax = axes[r, c]
            h = json.loads((C.MODELS_DIR / f"{cat}_{kind}_history.json").read_text(encoding="utf-8"))["history"]
            ax.plot(h["epoch"], h["train_loss"], color=SERIES[0], lw=2, label="train (augmenté)")
            ax.plot(h["epoch"], h["val_loss"], color=SERIES[1], lw=2, label="validation (good)")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.set_title(f"{cat} : {C.METHOD_LABELS[kind]}", fontsize=9.5)
            if r == 1:
                ax.set_xlabel("époque")
            if c == 0:
                ax.set_ylabel("perte")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def score_histograms(all_payload: dict, best_ae: dict, out: Path) -> None:
    cats = list(all_payload)
    fig, axes = plt.subplots(2, len(cats), figsize=(3.0 * len(cats), 5.0), squeeze=False)
    for c, cat in enumerate(cats):
        p = all_payload[cat]
        labels = p["test"].labels
        for r, meth in enumerate((best_ae[cat], "padim")):
            ax = axes[r, c]
            res = p["results"][meth]
            s = np.array(res["test_scores"])
            bins = np.linspace(s.min(), s.max(), 25)
            ax.hist(s[labels == 1], bins=bins, color=SERIES[1], alpha=0.45, label="défaut")
            ax.hist(s[labels == 1], bins=bins, color=SERIES[1], histtype="step", lw=1.4)
            ax.hist(s[labels == 0], bins=bins, color=SERIES[0], alpha=0.45, label="good")
            ax.hist(s[labels == 0], bins=bins, color=SERIES[0], histtype="step", lw=1.4)
            ax.axvline(res["image_threshold"], color=TEXT, ls="--", lw=1.2)
            ax.set_title(f"{cat} : {C.METHOD_LABELS[meth]}\nAUROC {fr(res['image_auroc'])}", fontsize=9)
            if r == 1:
                ax.set_xlabel("score d'anomalie (max de la carte)")
            if c == 0:
                ax.set_ylabel("nb d'images test")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.text(0.5, -0.01, "Tirets : seuil = quantile 99 % des scores de validation (images good du train, jamais vues à l'entraînement)",
             ha="center", color=MUTED, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def summary_bars(metrics: dict, cats: list[str], key: str, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    n = len(C.METHODS)
    w = 0.26
    x = np.arange(len(cats) + 1)
    for k, meth in enumerate(C.METHODS):
        vals = [metrics[cat][meth][key] for cat in cats]
        vals.append(float(np.mean(vals)))
        bars = ax.bar(x + (k - (n - 1) / 2) * w, vals, w * 0.92, color=SERIES[k], label=C.METHOD_LABELS[meth])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, fr(v, 2), ha="center", va="bottom",
                    fontsize=7, color=TEXT)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_xlim(-0.5, len(cats) + 0.5)
    ax.text(len(cats) + 0.52, 0.5, "hasard", color=MUTED, fontsize=7.5, ha="left", va="center", clip_on=False)
    ax.set_xticks(x, cats + ["moyenne"])
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel(title)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
