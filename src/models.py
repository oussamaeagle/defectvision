"""Autoencodeur convolutif, SSIM et outils de cartes d'anomalie."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _down(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 4, stride=2, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True),
    )


def _up(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        # sur-échantillonnage + convolution : plus rapide sur CPU que ConvTranspose2d
        # et sans artefacts en damier
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True),
    )


class ConvAE(nn.Module):
    """Autoencodeur à goulot dense (vecteur latent) : 3×S×S -> latent -> 3×S×S.

    Le goulot dense (et non convolutif) empêche le réseau d'apprendre l'identité :
    il ne sait reconstruire que ce qu'il a vu, donc un défaut est mal reconstruit.
    """

    def __init__(self, size: int = 128, latent: int = 128, widths=(16, 32, 64, 128)):
        super().__init__()
        assert size % 16 == 0, "la taille doit être un multiple de 16"
        self.size, self.latent = size, latent
        self.s = size // 2 ** len(widths)
        chans = [3, *widths]
        self.encoder = nn.Sequential(*[_down(chans[i], chans[i + 1]) for i in range(len(widths))])
        self.to_z = nn.Linear(widths[-1] * self.s * self.s, latent)
        self.from_z = nn.Linear(latent, widths[-1] * self.s * self.s)
        rev = list(reversed(chans))
        self.decoder = nn.Sequential(*[_up(rev[i], rev[i + 1] if i + 1 < len(widths) else widths[0])
                                       for i in range(len(widths))])
        self.head = nn.Conv2d(widths[0], 3, 3, padding=1)
        self._w = widths[-1]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_z(self.encoder(x).flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_z(z).view(-1, self._w, self.s, self.s)
        return torch.sigmoid(self.head(self.decoder(h)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


# --------------------------------------------------------------------- SSIM
def gaussian_kernel(sigma: float, size: int | None = None) -> torch.Tensor:
    size = size or int(2 * round(3 * sigma) + 1)
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Flou gaussien séparable sur un tenseur (N, C, H, W), bords en réflexion."""
    if sigma <= 0:
        return x
    g = gaussian_kernel(sigma).to(x)
    k = g.numel()
    c = x.shape[1]
    pad = k // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    x = F.conv2d(x, g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def ssim_map(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.5, win: int = 11) -> torch.Tensor:
    """Carte SSIM (N, 1, H, W), moyennée sur les canaux, images dans [0, 1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    g = gaussian_kernel(sigma, win).to(x)
    c = x.shape[1]
    pad = win // 2

    def filt(t):
        t = F.pad(t, (pad, pad, pad, pad), mode="reflect")
        t = F.conv2d(t, g.view(1, 1, 1, win).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(t, g.view(1, 1, win, 1).repeat(c, 1, 1, 1), groups=c)

    mx, my = filt(x), filt(y)
    sxx = filt(x * x) - mx ** 2
    syy = filt(y * y) - my ** 2
    sxy = filt(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean(1, keepdim=True)


def ssim_l1_loss(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.84) -> torch.Tensor:
    """Perte SSIM + L1 (pondération de Zhao et al., 2017)."""
    return alpha * (1 - ssim_map(x, y)).mean() + (1 - alpha) * (x - y).abs().mean()


# --------------------------------------------------------- cartes d'anomalie
def anomaly_map_l2(x: torch.Tensor, rec: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Erreur quadratique par pixel (moyenne sur les canaux), lissée. -> (N, H, W)."""
    return gaussian_blur(((x - rec) ** 2).mean(1, keepdim=True), sigma)[:, 0]


def anomaly_map_ssim(x: torch.Tensor, rec: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Dissimilarité structurelle 1 - SSIM, lissée. -> (N, H, W)."""
    return gaussian_blur(1 - ssim_map(x, rec), sigma)[:, 0]


def image_score(maps: torch.Tensor) -> torch.Tensor:
    """Score image = maximum de la carte (déjà lissée)."""
    return maps.flatten(1).max(1).values


def normalize_map(m, lo: float, hi: float):
    """Ramène une carte dans [0, 1] avec des bornes fixées sur la validation (good)."""
    if hi <= lo:
        raise ValueError("hi doit être > lo")
    return ((m - lo) / (hi - lo)).clip(0, 1)
