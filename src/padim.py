"""PaDiM (Defard et al., 2021) : référence à base de caractéristiques pré-entraînées.

Un ResNet18 ImageNet gelé fournit, en chaque position d'une grille 56×56, un vecteur
de caractéristiques (couches 1 à 3 concaténées, 448 dimensions, dont 100 tirées au
hasard). On modélise chaque position par une gaussienne multivariée apprise sur les
images « good » ; le score d'anomalie est la distance de Mahalanobis.

Pas d'entraînement par descente de gradient : seulement une moyenne et une
covariance par position, accumulées par lots pour limiter la mémoire.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from models import gaussian_blur  # noqa: E402


class FeatureExtractor(torch.nn.Module):
    def __init__(self, n_dims: int = C.PADIM_DIMS, seed: int = C.SEED):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.l1, self.l2, self.l3 = net.layer1, net.layer2, net.layer3
        for p in self.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("idx", torch.randperm(64 + 128 + 256, generator=g)[:n_dims].sort().values)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (N, 3, H, W) dans [0, 1] -> (N, D, H/4, W/4)."""
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        f1 = self.l1(self.stem(x))
        f2 = self.l2(f1)
        f3 = self.l3(f2)
        size = f1.shape[-2:]
        emb = torch.cat([f1, F.interpolate(f2, size, mode="nearest"),
                         F.interpolate(f3, size, mode="nearest")], 1)
        return emb[:, self.idx]


class PaDiM:
    def __init__(self, extractor: FeatureExtractor | None = None, eps: float = 0.01):
        self.fx = extractor or FeatureExtractor()
        self.eps = eps
        self.mean: torch.Tensor | None = None      # (P, D)
        self.cov_inv: torch.Tensor | None = None   # (P, D, D)
        self.grid: tuple[int, int] | None = None

    def fit(self, x: torch.Tensor, batch: int = 16) -> "PaDiM":
        n = len(x)
        s1 = s2 = shift = None
        for i in range(0, n, batch):
            e = self.fx(x[i:i + batch])                      # (B, D, h, w)
            self.grid = tuple(e.shape[-2:])
            e = e.flatten(2).permute(2, 0, 1)                # (P, B, D)
            if shift is None:                                # décalage : stabilité numérique en float32
                shift = e.mean(1)
                s1 = torch.zeros_like(shift)
                s2 = torch.zeros(shift.shape[0], shift.shape[1], shift.shape[1])
            e = e - shift[:, None]
            s1 += e.sum(1)
            s2 += torch.einsum("pbi,pbj->pij", e, e)
        m = s1 / n
        # opérations en place, par blocs de positions : la RAM disponible est limitée
        eye = self.eps * torch.eye(s2.shape[-1])
        for j in range(0, s2.shape[0], 256):
            blk = s2[j:j + 256]
            blk -= n * torch.einsum("pi,pj->pij", m[j:j + 256], m[j:j + 256])
            blk /= n - 1
            blk += eye
            blk.copy_(torch.linalg.inv(blk))
        self.mean = m + shift
        self.cov_inv = s2
        return self

    @torch.no_grad()
    def anomaly_maps(self, x: torch.Tensor, out_size: int, batch: int = 8, sigma: float = 4.0) -> torch.Tensor:
        """Distance de Mahalanobis par position, remise à l'échelle et lissée -> (N, S, S)."""
        out = []
        for i in range(0, len(x), batch):
            e = self.fx(x[i:i + batch])
            b = e.shape[0]
            d = e.flatten(2).permute(2, 0, 1) - self.mean[:, None]           # (P, B, D)
            md = torch.einsum("pbi,pij,pbj->pb", d, self.cov_inv, d).clamp_min(0).sqrt()
            md = md.T.reshape(b, 1, *self.grid)
            md = F.interpolate(md, size=(out_size, out_size), mode="bilinear", align_corners=False)
            out.append(gaussian_blur(md, sigma)[:, 0])
        return torch.cat(out)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "cov_inv": self.cov_inv.half(), "grid": self.grid, "idx": self.fx.idx}

    def load_state_dict(self, sd: dict) -> "PaDiM":
        self.mean, self.cov_inv, self.grid = sd["mean"], sd["cov_inv"].float(), tuple(sd["grid"])
        self.fx.idx = sd["idx"]
        return self
