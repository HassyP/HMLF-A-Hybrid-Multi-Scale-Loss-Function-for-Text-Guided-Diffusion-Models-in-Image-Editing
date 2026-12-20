"""Compute the HMLF evaluation metrics for a folder of edited images.

Edited images are matched to their source images by file name (the example
script saves each result under the source file name).

Metrics (per image):
  - LPIPS (official ``lpips`` package, AlexNet backbone), lower is better
  - SSIM and PSNR (scikit-image, images in [0, 1]), SSIM/PSNR higher is better
  - DINO: cosine distance between the [CLS] tokens of a DINO ViT, lower is better
  - CLIP-S: cosine similarity between the edited image and the target prompt
  - CLIP-Dir: cosine similarity between the image change (source -> edited) and
    the text change (source prompt -> target prompt), higher is better

Optional paired tests (``--baseline_csv``): for every metric, the paired
Wilcoxon signed-rank test and the paired t-test between this run and a baseline
run (e.g. CDS) over the images present in both CSV files.

Example:
    python scripts/evaluate.py --src_dir data/cat2dog --edit_dir results/hmlf/cat2dog \\
        --src_prompt "a cat" --trg_prompt "a dog" --out_csv results/metrics_hmlf.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
METRICS = ["lpips", "ssim", "psnr", "dino", "clip_s", "clip_dir"]
DINO_MODEL = "dino_vits8"  # torch.hub facebookresearch/dino:main, ViT-S/8 (as in the FPSL repo)
CLIP_MODEL = "openai/clip-vit-base-patch32"


def list_pairs(src_dir, edit_dir):
    """Return (name, source_path, edited_path) for every edited image found."""
    src_dir, edit_dir = Path(src_dir), Path(edit_dir)
    sources = {
        p.name: p for p in sorted(src_dir.iterdir())
        if p.suffix.lower() in IMAGE_EXTENSIONS
    }
    pairs = []
    for name, src_path in sources.items():
        edit_path = edit_dir / name
        if edit_path.exists():
            pairs.append((name, src_path, edit_path))
    if not pairs:
        raise SystemExit(f"No matching image names between {src_dir} and {edit_dir}")
    return pairs


def load_rgb(path, size=None):
    """Load an image as float32 RGB in [0, 1], resized to ``size`` (W, H) if given."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def to_tensor(arr, device):
    import torch

    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def ssim_psnr(src, edit):
    """SSIM and PSNR for two HxWx3 float arrays in [0, 1]."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    ssim = structural_similarity(src, edit, channel_axis=2, data_range=1.0)
    psnr = peak_signal_noise_ratio(src, edit, data_range=1.0)
    return float(ssim), float(psnr)


def _as_tensor(output):
    """Normalise transformers outputs (tensor or model-output object) to a tensor."""
    import torch

    if torch.is_tensor(output):
        return output
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        value = getattr(output, attr, None)
        if torch.is_tensor(value):
            return value
    raise TypeError(f"Unexpected model output type: {type(output)}")


class Scorers:
    """Loads the metric networks once and scores image pairs."""

    def __init__(self, device, dino_model=DINO_MODEL, clip_model=CLIP_MODEL):
        import lpips
        import torch
        from torchvision import transforms
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.dino = torch.hub.load("facebookresearch/dino:main", dino_model).to(device).eval()
        self.dino_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.clip = CLIPModel.from_pretrained(clip_model).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(clip_model)

    def _dino_cls(self, arr):
        x = to_tensor(arr, self.device)  # [1, 3, H, W] in [0, 1], as in the FPSL repo
        with self.torch.no_grad():
            return self.dino(self.dino_tf(x))

    def _clip_image(self, arr):
        from PIL import Image

        inputs = self.clip_proc(images=Image.fromarray((arr * 255).astype(np.uint8)),
                                return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            return _as_tensor(self.clip.get_image_features(**inputs))

    def _clip_text(self, text):
        inputs = self.clip_proc(text=[text], return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            return _as_tensor(self.clip.get_text_features(**inputs))

    def score(self, src_arr, edit_arr, src_text_feat, trg_text_feat):
        torch = self.torch
        with torch.no_grad():
            lp = self.lpips(to_tensor(src_arr, self.device) * 2 - 1,
                            to_tensor(edit_arr, self.device) * 2 - 1).mean().item()
            cls_src, cls_edit = self._dino_cls(src_arr), self._dino_cls(edit_arr)
            dino = 1.0 - torch.nn.functional.cosine_similarity(cls_src, cls_edit).item()
            img_src = torch.nn.functional.normalize(self._clip_image(src_arr), dim=-1)
            img_edit = torch.nn.functional.normalize(self._clip_image(edit_arr), dim=-1)
        ssim, psnr = ssim_psnr(src_arr, edit_arr)
        clip_s = float((img_edit * trg_text_feat).sum().item())
        clip_dir = float(torch.nn.functional.cosine_similarity(
            img_edit - img_src, trg_text_feat - src_text_feat, dim=-1).item())
        return {"lpips": lp, "ssim": ssim, "psnr": psnr, "dino": dino,
                "clip_s": clip_s, "clip_dir": clip_dir}

    def text_features(self, text):
        import torch

        with torch.no_grad():
            return torch.nn.functional.normalize(self._clip_text(text), dim=-1)


def evaluate(args):
    import pandas as pd
    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pairs = list_pairs(args.src_dir, args.edit_dir)
    scorers = Scorers(device)
    src_feat = scorers.text_features(args.src_prompt)
    trg_feat = scorers.text_features(args.trg_prompt)

    rows = []
    for name, src_path, edit_path in pairs:
        edit_arr = load_rgb(edit_path)
        h, w = edit_arr.shape[:2]
        src_arr = load_rgb(src_path, size=(w, h))  # the model works at the edited resolution
        row = {"name": name}
        row.update(scorers.score(src_arr, edit_arr, src_feat, trg_feat))
        rows.append(row)
        print(f"[{len(rows)}/{len(pairs)}] {name}")

    df = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
    print("Mean +- std over images:")
    for m in METRICS:
        print(f"  {m:8s} {df[m].mean():.4f} +- {df[m].std():.4f}")
    return df


def paired_tests(run_csv, baseline_csv, tests_csv=None):
    """Paired Wilcoxon signed-rank and paired t-test per metric (two-sided)."""
    import pandas as pd
    from scipy import stats

    run = pd.read_csv(run_csv)
    base = pd.read_csv(baseline_csv)
    merged = run.merge(base, on="name", suffixes=("_run", "_base"))
    if merged.empty:
        raise SystemExit("No common image names between the two CSV files")

    rows = []
    for m in METRICS:
        a = merged[f"{m}_run"].to_numpy(dtype=float)
        b = merged[f"{m}_base"].to_numpy(dtype=float)
        diff = a - b
        try:
            p_wil = float(stats.wilcoxon(a, b, alternative="two-sided").pvalue)
        except ValueError:  # all differences are zero
            p_wil = float("nan")
        p_t = float(stats.ttest_rel(a, b).pvalue)
        rows.append({"metric": m, "n": len(diff), "mean_diff": float(diff.mean()),
                     "wilcoxon_p": p_wil, "ttest_p": p_t})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    if tests_csv:
        Path(tests_csv).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(tests_csv, index=False)
        print(f"Wrote paired tests to {tests_csv}")
    return res


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src_dir", required=True, help="Folder with source images")
    parser.add_argument("--edit_dir", required=True, help="Folder with edited images (same file names)")
    parser.add_argument("--src_prompt", required=True, help="Source text prompt (for CLIP-Dir)")
    parser.add_argument("--trg_prompt", required=True, help="Target text prompt (for CLIP-S and CLIP-Dir)")
    parser.add_argument("--out_csv", required=True, help="Per-image metrics CSV to write")
    parser.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
    parser.add_argument("--baseline_csv", default=None,
                        help="Per-image metrics CSV of a baseline run for paired tests")
    parser.add_argument("--tests_csv", default=None, help="Where to write the paired test table")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    evaluate(args)
    if args.baseline_csv:
        paired_tests(args.out_csv, args.baseline_csv, args.tests_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
