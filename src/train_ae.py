"""Entraînement d'un autoencodeur par catégorie, sur les seules images « good »."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from data import augment, load_good, to_tensor, train_val_paths  # noqa: E402
from models import ConvAE, ssim_l1_loss  # noqa: E402


def loss_fn(kind: str):
    if kind == "ae_l2":
        return lambda rec, x: ((rec - x) ** 2).mean()
    if kind == "ae_ssim":
        return ssim_l1_loss
    raise ValueError(kind)


def train(category: str, kind: str, epochs: int = C.AE_EPOCHS, max_minutes: float = C.AE_MAX_MINUTES,
          verbose: bool = True) -> dict:
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    tr_paths, va_paths = train_val_paths(category)
    xtr = to_tensor(load_good(tr_paths, C.AE_SIZE).images)
    xva = to_tensor(load_good(va_paths, C.AE_SIZE).images)
    flips = category not in C.NO_FLIP

    model = ConvAE(C.AE_SIZE, C.AE_LATENT, C.AE_WIDTHS)
    opt = torch.optim.Adam(model.parameters(), lr=C.AE_LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = loss_fn(kind)
    gen = torch.Generator().manual_seed(C.SEED)

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    best, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(xtr), C.AE_BATCH):
            xb = augment(xtr[perm[i:i + C.AE_BATCH]], flips, gen)
            loss = crit(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(crit(model(xva), xva))
        history["epoch"].append(ep)
        history["train_loss"].append(tot / len(xtr))
        history["val_loss"].append(vl)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        elapsed = (time.time() - t0) / 60
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"  [{category}/{kind}] epoch {ep:3d}  train {tot / len(xtr):.4f}  val {vl:.4f}  ({elapsed:.1f} min)",
                  flush=True)
        if elapsed > max_minutes:
            if verbose:
                print(f"  [{category}/{kind}] budget temps atteint après {ep} époques", flush=True)
            break

    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, C.MODELS_DIR / f"{category}_{kind}.pt")
    info = {"epochs_run": len(history["epoch"]), "best_val_loss": best,
            "train_minutes": (time.time() - t0) / 60, "n_train": len(xtr), "n_val": len(xva),
            "history": history}
    (C.MODELS_DIR / f"{category}_{kind}_history.json").write_text(json.dumps(info), encoding="utf-8")
    return info


if __name__ == "__main__":
    torch.set_num_threads(C.NUM_THREADS)
    cats = sys.argv[1:] or C.CATEGORIES
    for cat in cats:
        for kind in ("ae_l2", "ae_ssim"):
            train(cat, kind)
