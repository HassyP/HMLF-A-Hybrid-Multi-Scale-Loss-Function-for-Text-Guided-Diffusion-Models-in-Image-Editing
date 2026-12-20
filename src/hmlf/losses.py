from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CutLoss:
    """Contrastive Unpaired Translation (CUT) loss using PatchNCE.

    Operates on self-attention features A_l of the UNet, matching the
    formulation in Park et al. (2020) and Nam et al. (2024). In HMLF the
    layers l are the self-attention (``attn1``) modules of the UNet up-blocks
    (see ``HybridMultiScaleLoss.compute_cut_loss`` and ``HMLFPipeline``).
    Patch sizes {1, 2}, 256 sampled patches per layer, NCE temperature 0.07.
    """

    def __init__(self, n_patches: int = 256, patch_size: List[int] = None, nce_T: float = 0.07):
        if patch_size is None:
            patch_size = [1, 2]
        self.n_patches = n_patches
        self.patch_size = patch_size if isinstance(patch_size, list) else [patch_size]
        self.nce_T = nce_T

    def get_attn_cut_loss(self, ref_noise: torch.Tensor, trg_noise: torch.Tensor) -> torch.Tensor:
        loss = 0.0

        bs, res2, c = ref_noise.shape
        res = int(np.sqrt(res2))

        ref_noise_reshape = ref_noise.reshape(bs, res, res, c).permute(0, 3, 1, 2)
        trg_noise_reshape = trg_noise.reshape(bs, res, res, c).permute(0, 3, 1, 2)

        for ps in self.patch_size:
            if ps > 1:
                pooling = nn.AvgPool2d(kernel_size=(ps, ps))
                ref_pooled = pooling(ref_noise_reshape)
                trg_pooled = pooling(trg_noise_reshape)
            else:
                ref_pooled = ref_noise_reshape
                trg_pooled = trg_noise_reshape

            ref_pooled = F.normalize(ref_pooled, dim=1)
            trg_pooled = F.normalize(trg_pooled, dim=1)

            ref_pooled = ref_pooled.permute(0, 2, 3, 1).flatten(1, 2)
            patch_ids = np.random.permutation(ref_pooled.shape[1])
            patch_ids = patch_ids[: int(min(self.n_patches, ref_pooled.shape[1]))]
            patch_ids = torch.tensor(patch_ids, dtype=torch.long, device=ref_noise.device)

            ref_sample = ref_pooled[:1, patch_ids, :].flatten(0, 1)
            trg_pooled = trg_pooled.permute(0, 2, 3, 1).flatten(1, 2)
            trg_sample = trg_pooled[:1, patch_ids, :].flatten(0, 1)

            loss += self._patch_nce_loss(ref_sample, trg_sample).mean()

        return loss

    def _patch_nce_loss(
        self, ref_noise: torch.Tensor, trg_noise: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        cross_entropy_loss = nn.CrossEntropyLoss(reduction="none")

        num_patches = ref_noise.shape[0]
        dim = ref_noise.shape[1]
        ref_noise = ref_noise.detach()

        l_pos = torch.bmm(ref_noise.view(num_patches, 1, -1), trg_noise.view(num_patches, -1, 1))
        l_pos = l_pos.view(num_patches, 1)

        ref_noise = ref_noise.view(batch_size, -1, dim)
        trg_noise = trg_noise.view(batch_size, -1, dim)
        npatches = ref_noise.shape[1]
        l_neg_curbatch = torch.bmm(ref_noise, trg_noise.transpose(2, 1))

        diagonal = torch.eye(npatches, device=ref_noise.device, dtype=torch.bool)[None, :, :]
        l_neg_curbatch.masked_fill_(diagonal, -10.0)
        l_neg = l_neg_curbatch.view(-1, npatches)

        out = torch.cat((l_pos, l_neg), dim=1) / self.nce_T

        loss = cross_entropy_loss(
            out, torch.zeros(out.size(0), dtype=torch.long, device=ref_noise.device)
        )
        return loss


class DDSLoss:
    """Delta Denoising Score (DDS) loss from Hertz et al. (2023).

    Computes the gradient direction as the difference between target-
    conditioned and source-conditioned noise predictions.

    Normalisation used by HMLF (see ``HMLFPipeline.__call__``): the surrogate
    loss is the sum of z_trg * grad divided by H*W (mean over latent
    positions), then multiplied by the fixed constant
    ``HMLFConfig.dds_grad_scale`` = 2000.
    """

    def __init__(self, t_min: int, t_max: int, unet: nn.Module, scheduler, device: torch.device):
        self.t_min = t_min
        self.t_max = t_max
        self.unet = unet
        self.scheduler = scheduler
        self.device = device

    def noise_input(
        self, z: torch.Tensor, eps: Optional[torch.Tensor] = None, timestep: Optional[torch.Tensor] = None
    ):
        if timestep is None:
            b = z.shape[0]
            timestep = torch.randint(
                low=self.t_min,
                # torch.randint excludes `high`, so t ~ U[t_min, t_max) (half-open),
                # i.e. t in {50, ..., 949} with the default t_min = 50, t_max = 950.
                high=min(self.t_max, 999),
                size=(b,),
                device=z.device,
                dtype=torch.long,
            )

        if eps is None:
            eps = torch.randn_like(z)

        z_t = self.scheduler.add_noise(z, eps, timestep)
        return z_t, eps, timestep

    def get_epsilon_prediction(
        self,
        z_t: torch.Tensor,
        timestep: torch.Tensor,
        embedd: torch.Tensor,
        guidance_scale: float = 7.5,
    ):
        latent_input = torch.cat([z_t] * 2)
        timestep = torch.cat([timestep] * 2)
        embedd = embedd.permute(1, 0, 2, 3).reshape(-1, *embedd.shape[2:])

        e_t = self.unet(
            latent_input, timestep, embedd, cross_attention_kwargs=None
        ).sample
        e_t_uncond, e_t = e_t.chunk(2)
        e_t = e_t_uncond + guidance_scale * (e_t - e_t_uncond)

        return e_t


class MultiScaleLoss:
    """Multi-scale reconstruction loss using image pyramids.

    Computes Huber loss at multiple spatial resolutions to enforce
    hierarchical structural consistency, as described in Eq. (5).

    Default configuration (paper): scales [1, 2, 4] used as average-pooling
    kernels (i.e. 1x, 0.5x and 0.25x resolution), weights gamma = [1, 0.5, 0.25],
    Huber threshold delta = 1.0.
    """

    def __init__(self, scales: List[int] = None, alpha_weights: List[float] = None, delta: float = 1.0):
        if scales is None:
            scales = [1, 2, 4]
        if alpha_weights is None:
            alpha_weights = [1.0, 0.5, 0.25]
        self.scales = scales
        self.alpha_weights = alpha_weights
        self.delta = delta

    def huber_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        abs_diff = torch.abs(diff)
        quadratic = torch.clamp(abs_diff, max=self.delta)
        linear = abs_diff - quadratic
        return torch.mean(0.5 * quadratic ** 2 + self.delta * linear)

    def __call__(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        for i, scale in enumerate(self.scales):
            if scale == 1:
                img1_scaled = img1
                img2_scaled = img2
            else:
                pool = nn.AvgPool2d(kernel_size=scale, stride=scale)
                img1_scaled = pool(img1)
                img2_scaled = pool(img2)

            loss = self.huber_loss(img1_scaled, img2_scaled)
            total_loss += self.alpha_weights[i] * loss

        return total_loss


class HybridMultiScaleLoss:
    """Full HMLF objective combining DDS, CUT, LPIPS, and Multi-Scale losses.

    Implements Eq. (5) and Algorithm 1 from the paper.
    The total gradient is:
        ∇_z L_HMLF = ∇_z L_DDS
                   + λ_cut · ∇_z Σ L_NCE(A_trg, A_src)
                   + λ_reg · ∇_z (L_LPIPS + Σ γ_k · Huber(δ_k(x_src), δ_k(x̂_trg)))
    """

    def __init__(
        self,
        dds_loss: DDSLoss,
        cut_loss: CutLoss,
        perceptual_loss,
        multi_scale_loss: MultiScaleLoss,
        lambda_cut: float = 0.5,
        lambda_reg: float = 1.0,
        lambda_lpips: float = 1.0,
        lambda_ms: float = 1.0,
        dds_grad_scale: float = 2000.0,
    ):
        self.dds_loss = dds_loss
        self.cut_loss = cut_loss
        self.perceptual_loss = perceptual_loss
        self.multi_scale_loss = multi_scale_loss
        self.lambda_cut = lambda_cut
        self.lambda_reg = lambda_reg
        self.lambda_lpips = lambda_lpips
        self.lambda_ms = lambda_ms
        self.dds_grad_scale = dds_grad_scale

    def compute_dds_gradient(
        self, z_src: torch.Tensor, z_trg: torch.Tensor,
        prompt_embeds: torch.Tensor, trg_prompt_embeds: torch.Tensor,
    ):
        z_t_src, eps, timestep = self.dds_loss.noise_input(z_src, eps=None, timestep=None)
        z_t_trg, _, _ = self.dds_loss.noise_input(z_trg, eps, timestep)

        eps_pred = self.dds_loss.get_epsilon_prediction(
            torch.cat((z_t_src, z_t_trg)),
            torch.cat((timestep, timestep)),
            torch.cat((prompt_embeds, trg_prompt_embeds)),
        )
        eps_pred_src, eps_pred_trg = eps_pred.chunk(2)
        grad = eps_pred_trg - eps_pred_src

        loss = z_trg * grad.clone()
        dds_loss_value = loss.sum() / (z_trg.shape[2] * z_trg.shape[3])
        return self.dds_grad_scale * dds_loss_value, eps, timestep, z_t_trg, grad

    def compute_cut_loss(
        self, z_trg: torch.Tensor, eps: torch.Tensor, timestep: torch.Tensor,
        trg_prompt_embeds: torch.Tensor, unet: nn.Module, sa_attn: dict, device: torch.device,
    ):
        z_t_trg, _, _ = self.dds_loss.noise_input(z_trg, eps, timestep)
        _ = self.dds_loss.get_epsilon_prediction(
            z_t_trg, timestep, trg_prompt_embeds,
        )

        cutloss = 0.0
        for name, module in unet.named_modules():
            if type(module).__name__ == "Attention":
                if "attn1" in name and "up" in name:
                    curr = module.hs
                    ref = sa_attn[timestep.item()][name].detach().to(device)
                    cutloss += self.cut_loss.get_attn_cut_loss(ref, curr)

        return cutloss

    def compute_perceptual_regularization(
        self, x_src: torch.Tensor, x_hat_trg: torch.Tensor,
    ):
        lpips_loss = self.perceptual_loss(x_src, x_hat_trg) if self.perceptual_loss is not None else 0.0
        ms_loss = self.multi_scale_loss(x_src, x_hat_trg)
        return self.lambda_lpips * lpips_loss + self.lambda_ms * ms_loss
