"""Chargement de MVTec AD (arborescence officielle) en mémoire, à basse résolution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import DATA_DIR, SEED, VAL_FRACTION


@dataclass
class Split:
    images: np.ndarray        # (N, H, W, 3) uint8
    masks: np.ndarray         # (N, H, W) bool (tout à False pour les images good)
    labels: np.ndarray        # (N,) 0 = good, 1 = défaut
    defects: list[str]        # type de défaut (« good » sinon)
    paths: list[str]


def _load_rgb(path: Path, size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _load_mask(path: Path, size: int) -> np.ndarray:
    m = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return np.asarray(m) > 127


def list_train(category: str, root: Path = DATA_DIR) -> list[Path]:
    return sorted((root / category / "train" / "good").glob("*.png"))


def train_val_paths(category: str, root: Path = DATA_DIR) -> tuple[list[Path], list[Path]]:
    """Découpe déterministe des images good du train en train / validation."""
    paths = list_train(category, root)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(paths))
    n_val = max(1, int(round(VAL_FRACTION * len(paths))))
    val = sorted(paths[i] for i in idx[:n_val])
    train = sorted(paths[i] for i in idx[n_val:])
    return train, val


def load_good(paths: list[Path], size: int) -> Split:
    imgs = np.stack([_load_rgb(p, size) for p in paths])
    n = len(paths)
    return Split(imgs, np.zeros((n, size, size), bool), np.zeros(n, int), ["good"] * n,
                 [str(p) for p in paths])


def load_test(category: str, size: int, root: Path = DATA_DIR) -> Split:
    imgs, masks, labels, defects, paths = [], [], [], [], []
    test_dir = root / category / "test"
    for d in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        for p in sorted(d.glob("*.png")):
            imgs.append(_load_rgb(p, size))
            if d.name == "good":
                masks.append(np.zeros((size, size), bool))
                labels.append(0)
            else:
                mp = root / category / "ground_truth" / d.name / f"{p.stem}_mask.png"
                masks.append(_load_mask(mp, size))
                labels.append(1)
            defects.append(d.name)
            paths.append(str(p))
    return Split(np.stack(imgs), np.stack(masks), np.array(labels), defects, paths)


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float dans [0, 1]."""
    return torch.from_numpy(np.array(images, copy=True)).permute(0, 3, 1, 2).float().div(255.0)


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def augment(batch: torch.Tensor, flips: bool, gen: torch.Generator) -> torch.Tensor:
    """Augmentation légère : symétries (si autorisées) et variation de luminosité ±5 %."""
    b = batch.clone()
    if flips:
        h = torch.rand(len(b), generator=gen) < 0.5
        v = torch.rand(len(b), generator=gen) < 0.5
        b[h] = b[h].flip(-1)
        b[v] = b[v].flip(-2)
    gain = 1 + (torch.rand(len(b), 1, 1, 1, generator=gen) - 0.5) * 0.1
    return (b * gain).clamp(0, 1)
