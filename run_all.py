"""Pipeline complet : téléchargement -> entraînement des AE -> évaluation (AE + PaDiM) -> rapports.

    python run_all.py                # tout
    python run_all.py --skip-train   # réutilise les poids présents dans models/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config as C  # noqa: E402
import download  # noqa: E402
import figures as FG  # noqa: E402
import train_ae  # noqa: E402
from evaluate import evaluate_category  # noqa: E402


def fr(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def write_markdown(metrics: dict, cats: list[str], path: Path) -> None:
    L = ["# DefectVision : résultats mesurés", "",
         "Test officiel MVTec AD. Seuils fixés sur une validation de "
         f"{int(C.VAL_FRACTION * 100)} % des images *good* du train (jamais d'étiquette de test).", "",
         "## AUROC image / pixel", "",
         "| Catégorie | " + " | ".join(f"{C.METHOD_LABELS[m]} image | {C.METHOD_LABELS[m]} pixel" for m in C.METHODS) + " |",
         "|---|" + "---:|" * (2 * len(C.METHODS))]
    for cat in cats + ["moyenne"]:
        row = []
        for m in C.METHODS:
            if cat == "moyenne":
                vi = np.mean([metrics[c][m]["image_auroc"] for c in cats])
                vp = np.mean([metrics[c][m]["pixel_auroc"] for c in cats])
            else:
                vi, vp = metrics[cat][m]["image_auroc"], metrics[cat][m]["pixel_auroc"]
            row += [fr(vi), fr(vp)]
        name = f"**{cat}**" if cat == "moyenne" else cat
        L.append(f"| {name} | " + " | ".join(row) + " |")
    L += ["", "## Détection au seuil de validation (quantile 99 % des scores good)", "",
          "| Catégorie | Méthode | Précision | Rappel | F1 | Défauts détectés | Fausses alertes (good) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for cat in cats:
        for m in C.METHODS:
            d = metrics[cat][m]["detection"]
            L.append(f"| {cat} | {C.METHOD_LABELS[m]} | {fr(d['precision'], 2)} | {fr(d['recall'], 2)} | "
                     f"{fr(d['f1'], 2)} | {d['tp']} / {d['tp'] + d['fn']} | {d['fp']} / {d['fp'] + d['tn']} |")
    L += ["", "## Défauts signalés par type (PaDiM, même seuil)", ""]
    for cat in cats:
        pdft = metrics[cat]["padim"]["per_defect"]
        txt = ", ".join(f"{k} {v['flagged']}/{v['n']}" for k, v in pdft.items() if k != "good")
        g = pdft.get("good", {"flagged": 0, "n": 0})
        L.append(f"- **{cat}** : {txt} (fausses alertes sur good : {g['flagged']}/{g['n']})")
    L += ["", "## Données et entraînement", "",
          "| Catégorie | Train good | Validation good | Test (dont défauts) | Époques AE MSE | Époques AE SSIM |",
          "|---|---:|---:|---:|---:|---:|"]
    for cat in cats:
        mt = metrics[cat]["meta"]
        L.append(f"| {cat} | {mt['n_train']} | {mt['n_val']} | {mt['n_test']} ({mt['n_test_defect']}) | "
                 f"{metrics[cat]['ae_l2'].get('epochs_run', '–')} | {metrics[cat]['ae_ssim'].get('epochs_run', '–')} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--categories", nargs="*", default=C.CATEGORIES)
    args = ap.parse_args()
    torch.set_num_threads(C.NUM_THREADS)
    cats = args.categories
    t0 = time.time()

    missing = [c for c in cats if not (C.DATA_DIR / c / "test").exists()]
    if missing:
        download.main(missing)

    if not args.skip_train:
        for cat in cats:
            for kind in ("ae_l2", "ae_ssim"):
                train_ae.train(cat, kind)

    FG.set_style()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics, payloads, best_ae = {}, {}, {}
    for cat in cats:
        print(f"évaluation {cat} ...", flush=True)
        res, payload = evaluate_category(cat)
        metrics[cat] = res
        best_ae[cat] = max(("ae_l2", "ae_ssim"), key=lambda k: res[k]["image_auroc"])
        FG.heatmap_grid(cat, payload, best_ae[cat], C.FIG_DIR / f"heatmaps_{cat}.png")
        payloads[cat] = {"test": payload["test"], "results": payload["results"]}  # cartes libérées
        print(f"  {cat}: " + "  ".join(f"{m} img {res[m]['image_auroc']:.3f} pix {res[m]['pixel_auroc']:.3f}"
                                      for m in C.METHODS), flush=True)

    FG.training_curves(cats, C.FIG_DIR / "training_curves.png")
    FG.score_histograms(payloads, best_ae, C.FIG_DIR / "score_histograms.png")
    FG.summary_bars(metrics, cats, "image_auroc", "AUROC image", C.FIG_DIR / "auroc_image.png")
    FG.summary_bars(metrics, cats, "pixel_auroc", "AUROC pixel", C.FIG_DIR / "auroc_pixel.png")

    out = {"config": {"categories": cats, "ae_size": C.AE_SIZE, "padim_size": C.PADIM_SIZE,
                      "eval_size": C.PADIM_SIZE, "val_fraction": C.VAL_FRACTION,
                      "image_thr_quantile": C.IMAGE_THR_QUANTILE, "pixel_thr_quantile": C.PIXEL_THR_QUANTILE,
                      "torch": torch.__version__, "threads": C.NUM_THREADS},
           "best_ae_variant": best_ae,
           "results": {c: {k: ({kk: vv for kk, vv in v.items() if kk not in ("test_scores", "val_scores")}
                               if k != "meta" else v) for k, v in metrics[c].items()} for c in cats}}
    for m in C.METHODS:
        out.setdefault("mean", {})[m] = {
            "image_auroc": float(np.mean([metrics[c][m]["image_auroc"] for c in cats])),
            "pixel_auroc": float(np.mean([metrics[c][m]["pixel_auroc"] for c in cats]))}
    C.REPORTS_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(metrics, cats, C.REPORTS_DIR / "metrics.md")
    print(f"terminé en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
