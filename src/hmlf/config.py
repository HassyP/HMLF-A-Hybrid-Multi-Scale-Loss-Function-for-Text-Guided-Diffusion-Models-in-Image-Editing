from dataclasses import dataclass, field
from typing import List


@dataclass
class HMLFConfig:
    """Hyperparameters for the HMLF framework, matching the paper exactly.

    All parameter values are from the paper:
      - Algorithm 1: N=200, eta=0.1 (plain SGD), t ~ U[50, 950)
      - Eq. (5): lambda_dds=1.0 (unit weight), lambda_cut=0.5, lambda_reg=1.0
      - Multi-scale: K=3 scales (1x, 0.5x, 0.25x average pooling),
        gamma_k=[1.0, 0.5, 0.25], Huber delta=1.0
      - LPIPS (AlexNet, official lpips package) and multi-scale term weight 1 each
      - CUT: PatchNCE on up-block self-attention features, n_patches=256,
        patch_size=[1,2], NCE temperature tau=0.07
      - DDS: gradient scaled by the constant dds_grad_scale=2000 and averaged over H*W
      - Model: SD v1.5 at 512x512, classifier-free guidance 7.5, VAE scale 0.18215
      - Seed: 0
    """

    # Optimization (plain SGD on the latent z_trg)
    num_steps: int = 200
    learning_rate: float = 0.1
    seed: int = 0

    # Timestep range: t ~ U[t_min, t_max) (5%-95% of 1000)
    t_min: int = 50
    t_max: int = 950

    # Loss weights (Eq. 5 in paper)
    lambda_dds: float = 1.0
    lambda_cut: float = 0.5
    lambda_reg: float = 1.0

    # Perceptual loss weights (inside lambda_reg term)
    lambda_lpips: float = 1.0
    lambda_ms: float = 1.0

    # Multi-scale pyramid parameters
    num_scales: int = 3
    scale_weights: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.25])
    huber_delta: float = 1.0

    # CUT / PatchNCE parameters
    n_patches: int = 256
    patch_size: List[int] = field(default_factory=lambda: [1, 2])
    nce_temperature: float = 0.07

    # Model settings
    sd_version: str = "runwayml/stable-diffusion-v1-5"
    vae_scale_factor: float = 0.18215
    guidance_scale: float = 7.5
    image_size: int = 512

    # DDS gradient scaling (preserves magnitude independent of latent size)
    dds_grad_scale: float = 2000.0
