from typing import Callable, Optional

import numpy as np
import torch
import torch.optim as optim
from PIL import Image

from .config import HMLFConfig
from .losses import CutLoss, DDSLoss, MultiScaleLoss
from .perceptual import PerceptualLoss
from .utils import decode_latents, encode_image, prep_unet


class HMLFPipeline:
    """HMLF text-guided image editing pipeline.

    Implements Algorithm 1 from the paper:
      "HMLF: A Hybrid Multi-Scale Loss Function for
       Text-Guided Diffusion Models in Image Editing"

    Combines four loss components:
      1. DDS          -- semantic alignment (Eq. 3)
      2. CUT/PatchNCE -- structural correspondence (Eq. 4)
      3. LPIPS        -- perceptual quality
      4. Multi-Scale  -- hierarchical consistency (Huber pyramid)
    """

    def __init__(self, vae, unet, tokenizer, text_encoder, scheduler,
                 config: Optional[HMLFConfig] = None,
                 device: Optional[torch.device] = None):
        self.vae = vae
        self.unet = unet
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.scheduler = scheduler
        self.config = config or HMLFConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _encode_prompt(self, prompt: str, negative_prompt: Optional[str] = None):
        tokenizer = self.tokenizer
        text_encoder = self.text_encoder
        device = self.device

        def _encode(text):
            inputs = tokenizer(text, padding="max_length",
                               max_length=tokenizer.model_max_length,
                               truncation=True, return_tensors="pt")
            return text_encoder(inputs.input_ids.to(device))[0]

        prompt_embeds = _encode(prompt)
        uncond_embeds = _encode(negative_prompt or "")
        return torch.stack([uncond_embeds, prompt_embeds], dim=1)

    def _decode_to_pixel(self, latents: torch.Tensor) -> torch.Tensor:
        return decode_latents(self.vae, latents, self.config.vae_scale_factor)

    @torch.no_grad()
    def __call__(self, img_path: str, prompt: str, trg_prompt: str,
                 negative_prompt: Optional[str] = None,
                 save_path: Optional[str] = None,
                 callback: Optional[Callable] = None):
        cfg = self.config
        device = self.device
        torch.manual_seed(cfg.seed)  # seed 0 by default (paper protocol)
        np.random.seed(cfg.seed)

        # Prepare UNet with custom attention processors
        self.unet = prep_unet(self.unet).to(device)
        self.vae = self.vae.to(device)
        # Gradients must reach z_trg through the VAE decoder, but the VAE weights
        # themselves are never optimised: freeze them to avoid accumulating .grad.
        self.vae.requires_grad_(False)

        # Encode prompts (CFG format: [uncond, cond])
        prompt_embeds = self._encode_prompt(prompt, negative_prompt)
        trg_prompt_embeds = self._encode_prompt(trg_prompt, negative_prompt)

        # Encode source image to latent space
        z_src = encode_image(self.vae, img_path, device, dtype=self.vae.dtype,
                             vae_scale_factor=cfg.vae_scale_factor)
        z_trg = z_src.clone().detach().requires_grad_(True)

        # Pre-decode source for perceptual / multi-scale reference
        x_src_pixel = self._decode_to_pixel(z_src)

        # Loss components
        dds_loss_obj = DDSLoss(cfg.t_min, cfg.t_max, self.unet, self.scheduler, device)
        cut_loss_obj = CutLoss(cfg.n_patches, cfg.patch_size, cfg.nce_temperature)
        perceptual_obj = PerceptualLoss(net="alex", use_lpips=True).to(device)
        # Multi-scale pyramid: scales [1, 2, 4] are average-pooling factors,
        # i.e. 1x, 0.5x and 0.25x resolution, weighted by gamma = [1, 0.5, 0.25].
        ms_loss_obj = MultiScaleLoss(scales=[1, 2, 4],
                                     alpha_weights=cfg.scale_weights,
                                     delta=cfg.huber_delta)

        # Plain gradient descent (SGD, no momentum), z <- z - eta * G (Algorithm 1)
        optimizer = optim.SGD([z_trg], lr=cfg.learning_rate)

        # ---- Main editing loop (Algorithm 1) ----
        for step in range(cfg.num_steps):
            optimizer.zero_grad()

            # -------- 1. DDS gradient + source attention --------
            # Timestep t ~ U[t_min, t_max); the same (eps, t) is shared by source and target.
            z_t_src, eps, timestep = dds_loss_obj.noise_input(z_src)
            z_t_trg, _, _ = dds_loss_obj.noise_input(z_trg, eps, timestep)

            eps_pred = dds_loss_obj.get_epsilon_prediction(
                torch.cat((z_t_src, z_t_trg)),
                torch.cat((timestep, timestep)),
                torch.cat((prompt_embeds, trg_prompt_embeds)),
                guidance_scale=cfg.guidance_scale,
            )
            eps_pred_src, eps_pred_trg = eps_pred.chunk(2)
            grad_dds = eps_pred_trg - eps_pred_src

            # Save source attention maps (from joint forward)
            sa_attn = {}
            ts = timestep.item()
            sa_attn[ts] = {}
            for name, module in self.unet.named_modules():
                if type(module).__name__ == "Attention":
                    if "attn1" in name and "up" in name:
                        hs = getattr(module, "hs", None)
                        if hs is not None:
                            sa_attn[ts][name] = hs.detach().cpu()

            # DDS backward
            with torch.enable_grad():
                dds_loss = z_trg * grad_dds.clone()
                # DDS term: mean over H*W, then the fixed scale dds_grad_scale (2000)
                dds_loss = dds_loss.sum() / (z_trg.shape[2] * z_trg.shape[3])
                (cfg.dds_grad_scale * cfg.lambda_dds * dds_loss).backward(retain_graph=True)

            # -------- 2. CUT loss (target attention vs source) --------
            # PatchNCE over self-attention (attn1) features of the UNet up-blocks,
            # summed over these layers, weighted by lambda_cut.
            with torch.enable_grad():
                z_t_trg_cut, _, _ = dds_loss_obj.noise_input(z_trg, eps, timestep)
                _ = dds_loss_obj.get_epsilon_prediction(
                    z_t_trg_cut, timestep, trg_prompt_embeds,
                    guidance_scale=cfg.guidance_scale,
                )

                cutloss = 0.0
                for name, module in self.unet.named_modules():
                    if type(module).__name__ == "Attention":
                        if "attn1" in name and "up" in name:
                            curr = getattr(module, "hs", None)
                            if curr is not None and name in sa_attn.get(ts, {}):
                                ref = sa_attn[ts][name].to(device)
                                cutloss += cut_loss_obj.get_attn_cut_loss(ref, curr)

                (cfg.lambda_cut * cutloss).backward(retain_graph=True)

            # -------- 3. Perceptual regularization (LPIPS + Multi-Scale) --------
            # LPIPS (official lpips package, AlexNet) + Huber multi-scale term, weight lambda_reg.
            with torch.enable_grad():
                x_hat_trg = self._decode_to_pixel(z_trg)
                lpips_val = perceptual_obj(x_src_pixel, x_hat_trg)
                ms_val = ms_loss_obj(x_src_pixel, x_hat_trg)
                reg_loss = cfg.lambda_reg * (cfg.lambda_lpips * lpips_val
                                            + cfg.lambda_ms * ms_val)
                reg_loss.backward(retain_graph=True)

            # -------- 4. Update --------
            optimizer.step()

            # Callback / progress
            if callback is not None and (step + 1) % 50 == 0:
                callback(step, z_src, z_trg)

            # Periodic save
            if save_path is not None and (step + 1) % 50 == 0:
                import os
                img_src_np = self._decode_to_pixel(z_src)
                img_src_np = img_src_np.squeeze().permute(1, 2, 0).cpu().numpy()
                img_trg_np = self._decode_to_pixel(z_trg)
                img_trg_np = img_trg_np.squeeze().permute(1, 2, 0).cpu().numpy()
                combined = np.concatenate((img_src_np, img_trg_np), axis=1)
                combined_img = Image.fromarray((combined * 255).astype(np.uint8))
                os.makedirs(save_path, exist_ok=True)
                combined_img.save(os.path.join(save_path, f"{str(step).zfill(3)}.png"))

        # ---- Decode final result ----
        x_final = self._decode_to_pixel(z_trg)
        x_final = x_final.squeeze().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((x_final * 255).astype(np.uint8))
