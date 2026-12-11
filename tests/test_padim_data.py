import numpy as np
import torch

from data import augment, train_val_paths
from padim import PaDiM


class FakeExtractor(torch.nn.Module):
    """Remplace le ResNet : l'« embedding » est l'image sous-échantillonnée ×4."""
    idx = torch.arange(3)

    def forward(self, x):
        return torch.nn.functional.avg_pool2d(x, 4)


def test_padim_flags_outlier_region():
    g = torch.Generator().manual_seed(0)
    train = 0.5 + 0.02 * torch.randn(40, 3, 32, 32, generator=g)
    pd = PaDiM(extractor=FakeExtractor()).fit(train, batch=8)
    assert pd.mean.shape == (64, 3) and pd.cov_inv.shape == (64, 3, 3)
    test = 0.5 + 0.02 * torch.randn(2, 3, 32, 32, generator=g)
    test[1, :, 0:8, 24:32] = 0.9
    maps = pd.anomaly_maps(test, out_size=32, sigma=1.0)
    assert maps.shape == (2, 32, 32)
    assert maps[1].max() > 3 * maps[0].max()
    iy, ix = np.unravel_index(int(maps[1].argmax()), (32, 32))
    assert iy < 12 and ix > 20


def test_train_val_split_disjoint_and_deterministic(tmp_path):
    d = tmp_path / "cat" / "train" / "good"
    d.mkdir(parents=True)
    for i in range(40):
        (d / f"{i:03d}.png").write_bytes(b"")
    tr, va = train_val_paths("cat", root=tmp_path)
    tr2, va2 = train_val_paths("cat", root=tmp_path)
    assert tr == tr2 and va == va2
    assert not set(tr) & set(va)
    assert len(tr) + len(va) == 40 and len(va) == 6


def test_augment_keeps_range_and_shape():
    x = torch.rand(4, 3, 16, 16)
    y = augment(x, flips=True, gen=torch.Generator().manual_seed(0))
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1
