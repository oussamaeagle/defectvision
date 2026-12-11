"""Évaluation sur le test officiel : AUROC image / pixel, seuils fixés sur la validation."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from data import load_good, load_test, to_tensor, train_val_paths  # noqa: E402
from metrics import detection_report, image_auroc, pixel_auroc, threshold_from_good  # noqa: E402
from models import ConvAE, anomaly_map_l2, anomaly_map_ssim, image_score  # noqa: E402
from padim import PaDiM  # noqa: E402

EVAL_SIZE = C.PADIM_SIZE  # résolution commune des cartes et des masques pour l'AUROC pixel


@torch.no_grad()
def ae_maps(model: ConvAE, x: torch.Tensor, kind: str, batch: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Retourne (cartes à EVAL_SIZE, reconstructions) pour un lot d'images."""
    maps, recs = [], []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        rec = model(xb)
        m = anomaly_map_l2(xb, rec) if kind == "ae_l2" else anomaly_map_ssim(xb, rec)
        maps.append(F.interpolate(m[:, None], size=(EVAL_SIZE, EVAL_SIZE), mode="bilinear",
                                  align_corners=False)[:, 0])
        recs.append(rec)
    return torch.cat(maps), torch.cat(recs)


def summarize(method: str, val_maps: np.ndarray, test_maps: np.ndarray, test) -> dict:
    val_scores = val_maps.reshape(len(val_maps), -1).max(1)
    test_scores = test_maps.reshape(len(test_maps), -1).max(1)
    img_thr = threshold_from_good(val_scores, C.IMAGE_THR_QUANTILE)
    pix_thr = threshold_from_good(val_maps, C.PIXEL_THR_QUANTILE)
    det = detection_report(test.labels, test_scores, img_thr)
    per_defect = {}
    for d in sorted(set(test.defects)):
        sel = np.array([t == d for t in test.defects])
        per_defect[d] = {"n": int(sel.sum()), "flagged": int((test_scores[sel] > img_thr).sum())}
    return {
        "method": method,
        "image_auroc": image_auroc(test.labels, test_scores),
        "pixel_auroc": pixel_auroc(test.masks, test_maps),
        "image_threshold": img_thr,
        "pixel_threshold": pix_thr,
        "detection": det,
        "per_defect": per_defect,
        "val_lo": float(np.quantile(val_maps, 0.5)),
        "test_scores": test_scores.tolist(),
        "val_scores": val_scores.tolist(),
    }


def evaluate_category(cat: str) -> tuple[dict, dict]:
    """Retourne (résultats JSON-sérialisables, données pour les figures)."""
    tr_paths, va_paths = train_val_paths(cat)
    test_ae = load_test(cat, C.AE_SIZE)
    test = load_test(cat, EVAL_SIZE)
    val_ae = load_good(va_paths, C.AE_SIZE)
    xt_ae, xv_ae = to_tensor(test_ae.images), to_tensor(val_ae.images)

    results, maps, recs = {}, {}, {}
    for kind in ("ae_l2", "ae_ssim"):
        ckpt = C.MODELS_DIR / f"{cat}_{kind}.pt"
        model = ConvAE(C.AE_SIZE, C.AE_LATENT, C.AE_WIDTHS)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        vm, _ = ae_maps(model, xv_ae, kind)
        tm, tr = ae_maps(model, xt_ae, kind)
        results[kind] = summarize(kind, vm.numpy(), tm.numpy(), test)
        maps[kind] = tm.numpy().astype(np.float16)
        recs[kind] = (tr.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

    t0 = time.time()
    padim = PaDiM().fit(to_tensor(load_good(tr_paths, C.PADIM_SIZE).images))
    fit_s = time.time() - t0
    vm = padim.anomaly_maps(to_tensor(load_good(va_paths, C.PADIM_SIZE).images), EVAL_SIZE)
    tm = padim.anomaly_maps(to_tensor(test.images), EVAL_SIZE)
    results["padim"] = summarize("padim", vm.numpy(), tm.numpy(), test)
    results["padim"]["fit_seconds"] = fit_s
    maps["padim"] = tm.numpy().astype(np.float16)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(padim.state_dict(), C.MODELS_DIR / f"{cat}_padim.pt")
    del padim

    for kind in C.METHODS:
        hist = C.MODELS_DIR / f"{cat}_{kind}_history.json"
        if hist.exists():
            h = json.loads(hist.read_text(encoding="utf-8"))
            results[kind]["epochs_run"] = h["epochs_run"]
            results[kind]["train_minutes"] = h["train_minutes"]

    meta = {"n_test": int(len(test.labels)), "n_test_defect": int(test.labels.sum()),
            "n_train": len(tr_paths), "n_val": len(va_paths)}
    return {"meta": meta, **results}, {"test": test, "maps": maps, "recs": recs, "results": results}


if __name__ == "__main__":
    torch.set_num_threads(C.NUM_THREADS)
    for cat in sys.argv[1:] or C.CATEGORIES:
        res, _ = evaluate_category(cat)
        print(cat, {k: (round(v["image_auroc"], 3), round(v["pixel_auroc"], 3))
                    for k, v in res.items() if k != "meta"})
