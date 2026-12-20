import os
from typing import Optional

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as tfms


class AttentionProcessor:
    """Custom attention processor that saves hidden states.

    Replaces the default cross-attention processor to capture
    self-attention maps for the CUT loss (Eq. 4).
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None):
        batch_size, sequence_length, _ = hidden_states.shape

        query = attn.to_q(hidden_states)
        encoder_hidden_states = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        # Save attention map: ref (batch=4) or trg (batch != 4)
        if hidden_states.shape[0] == 4:
            attn.hs = hidden_states[2:3]
        else:
            attn.hs = hidden_states[1:2]

        return hidden_states


def prep_unet(unet: nn.Module) -> nn.Module:
    """Prepare UNet for editing by freezing all except self-attention.

    Replaces attention processors with custom ones that capture
    hidden states for the CUT loss computation.
    """
    for name, params in unet.named_parameters():
        if "attn1" in name:
            params.requires_grad = True
        else:
            params.requires_grad = False

    for _, module in unet.named_modules():
        if type(module).__name__ == "Attention":
            module.set_processor(AttentionProcessor())

    return unet


def encode_image(
    vae, img_path: str, device: torch.device, dtype=torch.float32, image_size: int = 512,
    vae_scale_factor: float = 0.18215,
) -> torch.Tensor:
    """Encode an image to the VAE latent space."""
    img = Image.open(img_path).convert("RGB").resize((image_size, image_size))
    img = tfms.ToTensor()(img).unsqueeze(0).to(device, dtype)
    with torch.no_grad():
        latents = vae.encode(img.to(device) * 2 - 1)
    latents = latents["latent_dist"].mean * vae_scale_factor
    return latents


def decode_latents(vae, latents: torch.Tensor, vae_scale_factor: float = 0.18215) -> torch.Tensor:
    """Decode latents back to pixel space as a [0,1] float tensor.

    Differentiable with respect to ``latents``: the LPIPS and multi-scale terms
    back-propagate through this function into z_trg. Wrap the call in
    ``torch.no_grad()`` only for pure visualisation or saving.
    """
    latents = latents / vae_scale_factor
    img = vae.decode(latents).sample
    img = (img / 2 + 0.5).clamp(0, 1)
    return img
