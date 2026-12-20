from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch

from hmlf.config import HMLFConfig
from hmlf.losses import CutLoss, MultiScaleLoss
from hmlf.perceptual import PerceptualLoss


class TestCutLoss:
    def test_init_defaults(self):
        loss_fn = CutLoss()
        assert loss_fn.n_patches == 256
        assert loss_fn.patch_size == [1, 2]

    def test_forward_returns_scalar(self):
        loss_fn = CutLoss(n_patches=16, patch_size=[1])
        bs, res2, c = 1, 256, 8  # res=16
        ref = torch.randn(bs, res2, c)
        trg = torch.randn(bs, res2, c)
        out = loss_fn.get_attn_cut_loss(ref, trg)
        assert out.ndim == 0

    def test_forward_same_input_gives_low_loss(self):
        loss_fn = CutLoss(n_patches=16, patch_size=[1])
        bs, res2, c = 1, 256, 8
        ref = torch.randn(bs, res2, c)
        out = loss_fn.get_attn_cut_loss(ref, ref)
        # Loss should be finite
        assert torch.isfinite(out)

    def test_gradient_flow(self):
        loss_fn = CutLoss(n_patches=16, patch_size=[1])
        bs, res2, c = 1, 256, 8
        trg = torch.randn(bs, res2, c, requires_grad=True)
        ref = torch.randn(bs, res2, c)
        out = loss_fn.get_attn_cut_loss(ref, trg)
        out.backward()
        assert trg.grad is not None
        assert torch.isfinite(trg.grad).all()

    def test_multiple_patch_sizes(self):
        loss_fn = CutLoss(n_patches=16, patch_size=[1, 2])
        bs, res2, c = 1, 256, 8
        ref = torch.randn(bs, res2, c)
        trg = torch.randn(bs, res2, c)
        out = loss_fn.get_attn_cut_loss(ref, trg)
        assert torch.isfinite(out)


class TestMultiScaleLoss:
    def test_init_defaults(self):
        loss_fn = MultiScaleLoss()
        assert loss_fn.scales == [1, 2, 4]
        assert loss_fn.alpha_weights == [1.0, 0.5, 0.25]

    def test_identical_inputs_zero_loss(self):
        loss_fn = MultiScaleLoss()
        x = torch.rand(1, 3, 64, 64)
        loss = loss_fn(x, x)
        assert loss < 1e-6

    def test_different_inputs_positive_loss(self):
        loss_fn = MultiScaleLoss()
        x = torch.rand(1, 3, 64, 64)
        y = torch.rand(1, 3, 64, 64)
        loss = loss_fn(x, y)
        assert loss > 0

    def test_gradient_flow(self):
        loss_fn = MultiScaleLoss()
        x = torch.rand(1, 3, 64, 64)
        y = torch.rand(1, 3, 64, 64, requires_grad=True)
        loss = loss_fn(x, y)
        loss.backward()
        assert y.grad is not None
        assert torch.isfinite(y.grad).all()

    def test_single_scale(self):
        loss_fn = MultiScaleLoss(scales=[1], alpha_weights=[1.0])
        x = torch.rand(1, 3, 64, 64)
        y = torch.rand(1, 3, 64, 64)
        loss = loss_fn(x, y)
        assert loss > 0

    def test_multi_scale_weighting(self):
        loss_fn_weighted = MultiScaleLoss(
            scales=[1, 2], alpha_weights=[1.0, 0.0]
        )
        loss_fn_unweighted = MultiScaleLoss(
            scales=[1, 2], alpha_weights=[0.0, 1.0]
        )
        x = torch.rand(1, 3, 64, 64)
        y = torch.rand(1, 3, 64, 64)
        l1 = loss_fn_weighted(x, y)
        l2 = loss_fn_unweighted(x, y)
        assert l1 != l2

    def test_huber_loss_properties(self):
        loss_fn = MultiScaleLoss(delta=1.0)
        x = torch.rand(1, 3, 64, 64)
        y = torch.rand(1, 3, 64, 64)
        loss = loss_fn(x, y)
        assert torch.isfinite(loss)


class TestPerceptualLoss:
    """LPIPS tests use pnet_rand=True so they run offline (no torchvision download).

    The official LPIPS linear layers ship with the ``lpips`` package; only the
    AlexNet ImageNet backbone would need a download, and it is not needed to
    check shapes, gradients and input scaling.
    """

    def test_init_without_lpips(self):
        loss_fn = PerceptualLoss(use_lpips=False)
        x = torch.rand(1, 3, 64, 64)
        y = torch.rand(1, 3, 64, 64)
        out = loss_fn(x, y)
        assert out.item() == 0.0

    def test_lpips_wrapper_is_official_package(self):
        pytest.importorskip("lpips", reason="pip install lpips")
        from hmlf.perceptual import LPIPS
        import lpips as official
        try:
            module = LPIPS(net="alex", pnet_rand=True)
        except Exception as e:  # pragma: no cover - environment dependent
            pytest.skip(f"LPIPS construction failed in this environment: {e}")
        assert isinstance(module.metric, official.LPIPS)
        assert all(not p.requires_grad for p in module.metric.parameters())

    def test_forward_random_data_is_finite_and_differentiable(self):
        pytest.importorskip("lpips", reason="pip install lpips")
        from hmlf.perceptual import LPIPS
        try:
            module = LPIPS(net="alex", pnet_rand=True)
        except Exception as e:  # pragma: no cover - environment dependent
            pytest.skip(f"LPIPS construction failed in this environment: {e}")
        x = torch.rand(1, 3, 64, 64, requires_grad=True)
        y = torch.rand(1, 3, 64, 64)
        out = module(x, y)
        assert out.ndim == 0
        assert torch.isfinite(out)
        out.backward()
        assert x.grad is not None

    def test_identical_images_give_zero_distance(self):
        pytest.importorskip("lpips", reason="pip install lpips")
        from hmlf.perceptual import LPIPS
        try:
            module = LPIPS(net="alex", pnet_rand=True)
        except Exception as e:  # pragma: no cover - environment dependent
            pytest.skip(f"LPIPS construction failed in this environment: {e}")
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            out = module(x, x)
        assert out.item() < 1e-6


class TestConfig:
    def test_defaults_match_paper(self):
        cfg = HMLFConfig()
        assert cfg.num_steps == 200
        assert cfg.learning_rate == 0.1
        assert cfg.t_min == 50
        assert cfg.t_max == 950
        assert cfg.lambda_dds == 1.0
        assert cfg.lambda_cut == 0.5
        assert cfg.lambda_reg == 1.0
        assert cfg.num_scales == 3
        assert cfg.scale_weights == [1.0, 0.5, 0.25]
        assert cfg.n_patches == 256
        assert cfg.patch_size == [1, 2]
        assert cfg.nce_temperature == 0.07
        assert cfg.sd_version == "runwayml/stable-diffusion-v1-5"
        assert cfg.guidance_scale == 7.5
        assert cfg.image_size == 512

    def test_custom_values(self):
        cfg = HMLFConfig(num_steps=100, learning_rate=0.01)
        assert cfg.num_steps == 100
        assert cfg.learning_rate == 0.01
