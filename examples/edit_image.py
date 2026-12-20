"""Example script for HMLF text-guided image editing.

Usage:
    python edit_image.py --img_path /path/to/image.jpg --prompt "a cat" --trg_prompt "a dog"

This script loads a Stable Diffusion model and runs the HMLF editing
pipeline as described in Algorithm 1 of the paper.
"""

import argparse
import os

import torch

from hmlf import HMLFConfig, HMLFPipeline
from hmlf.utils import prep_unet
from diffusers import StableDiffusionPipeline


def main():
    parser = argparse.ArgumentParser(description="HMLF: Hybrid Multi-Scale Loss Image Editing")
    parser.add_argument("--img_path", type=str, required=True, help="Path to source image")
    parser.add_argument("--prompt", type=str, required=True, help="Source prompt")
    parser.add_argument("--trg_prompt", type=str, required=True, help="Target prompt")
    parser.add_argument("--save_path", type=str, default="results", help="Output directory")
    parser.add_argument("--steps", type=int, default=200, help="Optimization steps (N in paper)")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate (eta in paper)")
    parser.add_argument("--w_cut", type=float, default=0.5, help="CUT loss weight (lambda_cut)")
    parser.add_argument("--w_reg", type=float, default=1.0, help="Regularization weight (lambda_reg)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--sd_version", type=str, default="runwayml/stable-diffusion-v1-5",
                        help="Stable Diffusion model version")
    parser.add_argument("--torch_dtype", type=str, default="fp32", choices=["fp32", "fp16"],
                        help="Precision")
    parser.add_argument("--device", type=str, default=None, help="Device (e.g. 'cuda:0')")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if args.torch_dtype == "fp32" else torch.float16
    torch.manual_seed(args.seed)

    # Load Stable Diffusion components
    pipe = StableDiffusionPipeline.from_pretrained(
        args.sd_version, torch_dtype=dtype
    ).to(device)

    # Apply custom attention processors
    pipe.unet = prep_unet(pipe.unet)

    # Build config (paper defaults override with CLI)
    config = HMLFConfig(
        num_steps=args.steps,
        learning_rate=args.lr,
        lambda_cut=args.w_cut,
        lambda_reg=args.w_reg,
        sd_version=args.sd_version,
    )

    # Create HMLF pipeline
    hmlf = HMLFPipeline(
        vae=pipe.vae,
        unet=pipe.unet,
        tokenizer=pipe.tokenizer,
        text_encoder=pipe.text_encoder,
        scheduler=pipe.scheduler,
        config=config,
        device=device,
    )

    # Run editing
    os.makedirs(args.save_path, exist_ok=True)
    result = hmlf(
        img_path=args.img_path,
        prompt=args.prompt,
        trg_prompt=args.trg_prompt,
        save_path=args.save_path,
    )

    # Save final result
    output_path = os.path.join(args.save_path, os.path.basename(args.img_path))
    result.save(output_path)
    print(f"Saved edited image to {output_path}")


if __name__ == "__main__":
    main()
