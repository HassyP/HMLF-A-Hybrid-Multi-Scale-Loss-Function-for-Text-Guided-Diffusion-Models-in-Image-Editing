"""Gradient flow from the LPIPS and multi-scale terms back to the latent z.

Uses a tiny random AutoencoderKL on CPU, so it runs offline. LPIPS uses
pnet_rand=True (no torchvision download); only gradient flow is checked.
"""

import pytest
import torch

from hmlf.losses import MultiScaleLoss
from hmlf.utils import decode_latents


def _tiny_vae():
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(8,),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        sample_size=64,
    )
    vae.eval()
    return vae


def test_decode_latents_is_differentiable():
    vae = _tiny_vae()
    z = torch.randn(1, 4, 64, 64, requires_grad=True)
    img = decode_latents(vae, z)
    assert img.requires_grad
    img.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert z.grad.abs().sum().item() > 0


def test_lpips_and_multiscale_give_nonzero_grad_on_latent():
    pytest.importorskip("lpips", reason="pip install lpips")
    from hmlf.perceptual import LPIPS

    vae = _tiny_vae()
    try:
        lpips_mod = LPIPS(net="alex", pnet_rand=True)
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"LPIPS construction failed in this environment: {e}")

    torch.manual_seed(1)
    with torch.no_grad():
        x_src = decode_latents(vae, torch.randn(1, 4, 64, 64))
    z = torch.randn(1, 4, 64, 64, requires_grad=True)
    x_hat = decode_latents(vae, z)

    reg = lpips_mod(x_src, x_hat).mean() + MultiScaleLoss()(x_src, x_hat)
    reg.backward()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad.abs().sum().item() > 0
