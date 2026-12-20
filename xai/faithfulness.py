"""Image patch deletion/insertion faithfulness curves for Grad-CAM and random order."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import image_forward, image_test_loader, load_model, native_target, reconstruction_32, save_json
from gradcam_image import attribution


def perturb(image, order, count, insertion=False):
    """Replace 32x32 input patches with the per-image channel mean."""
    changed = image.clone()
    mean = image.mean(dim=(-2, -1), keepdim=True)
    selected = set(int(i) for i in order[:count])
    for patch_id in range(49):
        y, x = divmod(patch_id, 7)
        replace = (patch_id in selected) if not insertion else (patch_id not in selected)
        if replace:
            changed[:, :, y * 32:(y + 1) * 32, x * 32:(x + 1) * 32] = mean
    return changed


def mse(model, image, original_target, snr, channel, seed):
    np.random.seed(seed)
    with torch.no_grad():
        pred = reconstruction_32(image_forward(model, image, snr, channel, cbr=1.0)["outputs"])
        return float(F.mse_loss(pred.clamp(0, 1), original_target).cpu())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--snr", type=float, default=10)
    p.add_argument("--channel", choices=["AWGN", "Rayleigh", "Rician"], default="AWGN")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    model = load_model(a.checkpoint, a.device)
    loader = image_test_loader(a.data_path, batch_size=1)
    rows = []
    fractions = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    for sample_id, batch in enumerate(loader):
        if sample_id >= a.samples:
            break
        image = batch[0].to(a.device)
        sample_seed = a.seed + sample_id
        scores = attribution(model, image, a.snr, a.channel, sample_seed)["patch_scores"][0]
        orders = {"gradcam": np.argsort(scores)[::-1],
                  "random": np.random.default_rng(1300 + sample_id).permutation(49)}
        curves = {}
        target = native_target(image)
        for name, order in orders.items():
            curves[name] = {"deletion_mse": [], "insertion_mse": []}
            for frac in fractions:
                count = int(round(frac * 49))
                curves[name]["deletion_mse"].append(mse(model, perturb(image, order, count), target, a.snr, a.channel, sample_seed))
                curves[name]["insertion_mse"].append(mse(model, perturb(image, order, count, insertion=True), target, a.snr, a.channel, sample_seed))
        rows.append({"sample_id": sample_id, "fractions": fractions,
                     "replacement": "per-image channel mean on 32x32 input patches", "curves": curves})
    save_json(a.output_dir / "faithfulness.json", {"task": "imgr", "checkpoint": str(Path(a.checkpoint).resolve()),
        "split": "CIFAR test", "snr_db_es_n0": a.snr, "channel": a.channel,
        "perturbation_grid": "7x7 non-overlapping 32x32 image regions", "seed": a.seed, "samples": rows,
        "proxy_comparison": "not emitted: demo proxy is not a validated image-attribution baseline"})


if __name__ == "__main__":
    main()
