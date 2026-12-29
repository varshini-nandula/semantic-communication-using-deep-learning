"""Image patch deletion/insertion faithfulness curves for XAI and cheap controls."""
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


def cheap_patch_rankings(image, seed):
    """Return per-patch variance and Sobel edge-energy rankings for a 7x7 image grid."""
    variance, edge_energy = [], []
    gray = image.mean(dim=1, keepdim=True)
    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=image.device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2)
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
    for patch_id in range(49):
        y, x = divmod(patch_id, 7)
        region = image[:, :, y * 32:(y + 1) * 32, x * 32:(x + 1) * 32]
        edges = magnitude[:, :, y * 32:(y + 1) * 32, x * 32:(x + 1) * 32]
        variance.append(float(region.var(unbiased=False).cpu()))
        edge_energy.append(float(edges.mean().cpu()))
    rng = np.random.default_rng(seed)
    return {"patch_variance": np.argsort(variance)[::-1],
            "edge_energy": np.argsort(edge_energy)[::-1],
            "random": rng.permutation(49)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--snr", type=float, default=10)
    p.add_argument("--channel", choices=["AWGN", "Rayleigh", "Rician"], default="AWGN")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    if a.samples <= 0:
        p.error("--samples must be positive")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(a.checkpoint, a.device)
    loader = image_test_loader(a.data_path, batch_size=1)
    rows = []
    fractions = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    for sample_id, batch in enumerate(loader):
        if sample_id >= a.samples:
            break
        image = batch[0].to(a.device)
        score_seed = a.seed + sample_id
        evaluation_seed = a.seed + 1_000_000 + sample_id
        scores = attribution(model, image, a.snr, a.channel, score_seed)["patch_scores"][0]
        orders = {"gradcam": np.argsort(scores)[::-1],
                  **cheap_patch_rankings(image, score_seed)}
        curves = {}
        target = native_target(image)
        for name, order in orders.items():
            curves[name] = {"deletion_mse": [], "insertion_mse": []}
            for frac in fractions:
                count = int(round(frac * 49))
                curves[name]["deletion_mse"].append(mse(model, perturb(image, order, count), target, a.snr, a.channel, evaluation_seed))
                curves[name]["insertion_mse"].append(mse(model, perturb(image, order, count, insertion=True), target, a.snr, a.channel, evaluation_seed))
        rows.append({"sample_id": sample_id, "fractions": fractions,
                     "score_pass_seed": score_seed, "evaluation_seed": evaluation_seed,
                     "replacement": "per-image channel mean on 32x32 input patches", "curves": curves})
    summary = {}
    def curve_auc(values, fractions):
        values = np.asarray(values, dtype=float)
        fractions = np.asarray(fractions, dtype=float)
        return float(np.sum((values[:-1] + values[1:]) * 0.5 * np.diff(fractions)))

    for method in (rows[0]["curves"] if rows else []):
        deletion_areas = [curve_auc(row["curves"][method]["deletion_mse"], row["fractions"]) for row in rows]
        insertion_areas = [curve_auc(row["curves"][method]["insertion_mse"], row["fractions"]) for row in rows]
        def stats(values):
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            half_width = 1.96 * std / np.sqrt(len(values)) if len(values) > 1 else 0.0
            return {"mean": mean, "std": std, "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width}

        deletion_stats, insertion_stats = stats(deletion_areas), stats(insertion_areas)
        summary[method] = {"deletion_auc_mean": float(np.mean(deletion_areas)),
                           "deletion_auc_std": float(np.std(deletion_areas, ddof=1)) if len(deletion_areas) > 1 else 0.0,
                           "insertion_auc_mean": float(np.mean(insertion_areas)),
                           "insertion_auc_std": float(np.std(insertion_areas, ddof=1)) if len(insertion_areas) > 1 else 0.0,
                           "deletion_auc_ci95": [deletion_stats["ci95_low"], deletion_stats["ci95_high"]],
                           "insertion_auc_ci95": [insertion_stats["ci95_low"], insertion_stats["ci95_high"]]}
    if summary:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        names = list(summary)
        positions = np.arange(len(names))
        axes[0].bar(positions, [summary[n]["deletion_auc_mean"] for n in names],
                    yerr=[summary[n]["deletion_auc_std"] for n in names], capsize=3)
        axes[1].bar(positions, [summary[n]["insertion_auc_mean"] for n in names],
                    yerr=[summary[n]["insertion_auc_std"] for n in names], capsize=3)
        for ax, title in zip(axes, ("Deletion AUC (MSE)", "Insertion AUC (MSE)")):
            ax.set_xticks(positions, names, rotation=25, ha="right")
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(a.output_dir / "faithfulness_auc.png", dpi=180)
        plt.close(fig)
    save_json(a.output_dir / "faithfulness.json", {"task": "imgr", "checkpoint": str(Path(a.checkpoint).resolve()),
        "split": "CIFAR test", "snr_db_es_n0": a.snr, "channel": a.channel,
        "perturbation_grid": "7x7 non-overlapping 32x32 image regions", "seed": a.seed, "samples": rows,
        "auc_summary": summary,
        "rankings": ["Grad-CAM", "patch pixel variance", "mean Sobel gradient magnitude", "random"],
        "proxy_comparison": "demo proxy is not used; it is not a validated image-attribution baseline"})


if __name__ == "__main__":
    main()
