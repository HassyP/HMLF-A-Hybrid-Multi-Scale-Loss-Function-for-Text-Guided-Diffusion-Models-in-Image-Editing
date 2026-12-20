<div align="center">

# HMLF: A Hybrid Multi-Scale Loss Function for Text-Guided Diffusion Models in Image Editing

**Hasseeb Ahmad Bhutta<sup>1</sup>, Muhammad Khuram Shahzad<sup>1</sup>, Muhammad Zeeshan<sup>2,1</sup>**

<sup>1</sup>School of Electrical Engineering and Computer Science (SEECS), National University of Sciences and Technology (NUST), Islamabad, Pakistan<br>
<sup>2</sup>Faculty of Computing and Information Technology, Sohar University, Sohar, Sultanate of Oman

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<img src="assets/overview.png" width="90%" alt="HMLF overview and horse-to-zebra example">

*Overview of HMLF: a training-free hybrid loss guides latent optimisation for text-guided editing, shown here with a horse-to-zebra edit.*

</div>

## Overview

HMLF is a training-free text-guided image editing framework. It optimises the latent of the edited image with a hybrid loss that combines semantic guidance from the target prompt, structural correspondence on attention features, perceptual regularisation and multi-scale reconstruction consistency.

## Method

<div align="center">
<img src="assets/hmlf_architecture.png" width="90%" alt="HMLF architecture">

*Overview of HMLF. DDS provides semantic guidance, contrastive (CUT) losses on U-Net self-attention features enforce structural correspondence, and LPIPS and multi-scale reconstruction terms regularise perceptual quality.*
</div>

## Installation

```bash
git clone https://github.com/HassyP/HMLF-A-Hybrid-Multi-Scale-Loss-Function-for-Text-Guided-Diffusion-Models-in-Image-Editing.git
cd HMLF-A-Hybrid-Multi-Scale-Loss-Function-for-Text-Guided-Diffusion-Models-in-Image-Editing
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
python examples/edit_image.py \
    --img_path data/cat2dog/cat_0001.jpg \
    --prompt "a cat" \
    --trg_prompt "a dog" \
    --save_path results/hmlf/cat2dog
```

## License

MIT. See [LICENSE](LICENSE).
