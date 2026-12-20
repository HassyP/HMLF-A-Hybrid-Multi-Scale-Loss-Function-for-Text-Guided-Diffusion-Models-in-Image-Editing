"""Perceptual loss term of HMLF (L_LPIPS in Eq. 5).

The LPIPS distance is computed with the official ``lpips`` package
(Zhang et al., 2018), using the AlexNet backbone as stated in the paper.
Inputs are expected in [0, 1] (the output range of ``decode_latents``) and
are rescaled to [-1, 1] internally, as the LPIPS package requires.
"""

import torch
import torch.nn as nn

try:
    import lpips as _lpips
except ImportError as exc:  # pragma: no cover - exercised only without the package
    _lpips = None
    _LPIPS_IMPORT_ERROR = exc
else:
    _LPIPS_IMPORT_ERROR = None


_INSTALL_HINT = (
    "The official 'lpips' package is required for the perceptual term. "
    "Install it with: pip install lpips"
)


class LPIPS(nn.Module):
    """Thin wrapper around ``lpips.LPIPS`` accepting [0, 1] inputs.

    Args:
        net: Backbone name passed to ``lpips.LPIPS``. The paper uses ``"alex"``.
        pretrained: Load the official pretrained LPIPS linear layers (shipped
            inside the ``lpips`` package, no download needed).
        pnet_rand: If True the ImageNet backbone is randomly initialised instead
            of downloaded from torchvision. Only for offline smoke tests; never
            use it for the paper results.
    """

    def __init__(self, net: str = "alex", pretrained: bool = True, pnet_rand: bool = False):
        super().__init__()
        if _lpips is None:
            raise ImportError(f"{_INSTALL_HINT} (original error: {_LPIPS_IMPORT_ERROR})")
        self.metric = _lpips.LPIPS(
            net=net, pretrained=pretrained, pnet_rand=pnet_rand, verbose=False
        )
        # The LPIPS network is a fixed perceptual metric: never update its weights.
        for p in self.metric.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # [0, 1] -> [-1, 1]; gradients flow through x (the edited image).
        out = self.metric(x * 2.0 - 1.0, y * 2.0 - 1.0)
        return out.mean()


class PerceptualLoss(nn.Module):
    """Perceptual term used inside the L_Reg term of Eq. (5).

    Wraps the LPIPS module and provides a unified interface for computing
    perceptual distance.
    """

    def __init__(self, net: str = "alex", use_lpips: bool = True):
        super().__init__()
        self.use_lpips = use_lpips
        if use_lpips:
            self.lpips = LPIPS(net=net)
        else:
            self.lpips = None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.lpips is None:
            return torch.tensor(0.0, device=x.device)
        return self.lpips(x, y)
