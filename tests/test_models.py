import numpy as np
import pytest
import torch

from models import (ConvAE, anomaly_map_l2, anomaly_map_ssim, gaussian_blur, image_score,
                    normalize_map, ssim_l1_loss, ssim_map)


@pytest.mark.parametrize("size", [64, 128])
def test_autoencoder_shapes(size):
    m = ConvAE(size=size, latent=32).eval()
    x = torch.rand(2, 3, size, size)
    with torch.no_grad():
        z = m.encode(x)
        y = m(x)
    assert z.shape == (2, 32)
    assert y.shape == x.shape
    assert float(y.min()) >= 0 and float(y.max()) <= 1


def test_ssim_identity_and_loss():
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(ssim_map(x, x), torch.ones(2, 1, 32, 32), atol=1e-4)
    assert float(ssim_l1_loss(x, x)) < 1e-4
    assert float(ssim_l1_loss(x, torch.rand_like(x))) > 0.1


def test_anomaly_maps_localise_defect():
    x = torch.full((1, 3, 64, 64), 0.5)
    rec = x.clone()
    rec[..., 40:48, 10:18] = 1.0  # « défaut » mal reconstruit
    for fn in (anomaly_map_l2, anomaly_map_ssim):
        m = fn(x, rec)
        assert m.shape == (1, 64, 64)
        iy, ix = np.unravel_index(int(m[0].argmax()), (64, 64))
        assert 36 <= iy <= 52 and 6 <= ix <= 22
    assert image_score(anomaly_map_l2(x, rec)).shape == (1,)


def test_gaussian_blur_preserves_mean_and_shape():
    x = torch.rand(1, 1, 32, 32)
    y = gaussian_blur(x, 2.0)
    assert y.shape == x.shape
    assert abs(float(y.mean() - x.mean())) < 0.02


def test_normalize_map():
    m = np.array([-1.0, 0.0, 0.5, 1.0, 3.0])
    n = normalize_map(m, 0.0, 1.0)
    assert n.min() == 0 and n.max() == 1
    np.testing.assert_allclose(n, [0, 0, 0.5, 1, 1])
    t = normalize_map(torch.tensor([2.0, 4.0]), 2.0, 6.0)
    assert torch.allclose(t, torch.tensor([0.0, 0.5]))
    with pytest.raises(ValueError):
        normalize_map(m, 1.0, 1.0)
