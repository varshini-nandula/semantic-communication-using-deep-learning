"""Reconstruction-target Grad-CAM-style image attribution at CBR=1."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import image_forward, image_test_loader, load_model, native_target, reconstruction_32, save_json


def attribution(model, image: torch.Tensor, snr: float, channel: str = "AWGN", seed: int = 0) -> dict:
    """Return 49 patch scores plus separately reported CLS/task scores."""
    model.eval()
    encoder = model.img_encoder
    hook_layer = encoder.blocks[encoder.depth - encoder.num_FSM - 1]
    captured = {}

    def capture(_module, _inputs, output):
        captured["activation"] = output
        output.register_hook(lambda grad: captured.__setitem__("gradient", grad))

    handle = hook_layer.register_forward_hook(capture)
    try:
        np.random.seed(seed)
        image = image.detach().requires_grad_(False)
        result = image_forward(model, image, snr, channel, cbr=1.0)
        pred = reconstruction_32(result["outputs"])
        target = native_target(image)
        scalar = -F.mse_loss(pred, target)
        model.zero_grad(set_to_none=True)
        scalar.backward()
    finally:
        handle.remove()

    act, grad = captured.get("activation"), captured.get("gradient")
    if act is None or grad is None:
        raise RuntimeError("Could not capture image block activation and gradient")
    weights = grad.mean(dim=1, keepdim=True)
    scores = torch.relu((act * weights).sum(dim=-1)).detach()
    if scores.shape[1] != 51:
        raise ValueError(f"Expected CLS + 49 patches + task token; got {scores.shape[1]} tokens")
    patch = scores[:, 1:50]
    grid = patch.reshape(-1, 7, 7)
    return {"scores": scores.cpu().numpy(), "patch_scores": patch.cpu().numpy(),
            "patch_grid": grid.cpu().numpy(), "cls_score": scores[:, 0].cpu().numpy(),
            "task_score": scores[:, 50].cpu().numpy(), "target_scalar_neg_mse": float(scalar.detach())}


def rank_correlation(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable")
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable")
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 1 else float("nan")


@contextmanager
def randomized_weights(model, seed=7421):
    """Temporarily randomize model parameters, then restore them exactly.

    Avoids deepcopy because the legacy baseline stores non-leaf positional tensors.
    """
    original = {key: value.detach().clone() for key, value in model.state_dict().items()}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for _name, param in model.named_parameters():
            if param.is_floating_point():
                fresh = torch.empty(param.shape, dtype=param.dtype, device="cpu").normal_(generator=generator)
                param.copy_(fresh.to(param.device, dtype=param.dtype) * 0.02)
    try:
        yield model
    finally:
        model.load_state_dict(original, strict=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--snr", type=float, default=10)
    p.add_argument("--channel", choices=["AWGN", "Rayleigh", "Rician"], default="AWGN")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--randomization-check", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    if a.samples <= 0:
        p.error("--samples must be positive")
    model = load_model(a.checkpoint, a.device)
    loader = image_test_loader(a.data_path, batch_size=1)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    meta = {"task": "imgr", "checkpoint": str(Path(a.checkpoint).resolve()), "split": "CIFAR test",
            "snr_db_es_n0": a.snr, "channel": a.channel, "attribution_cbr": 1.0,
            "target": "negative MSE against input resized bilinearly to decoder-native 32x32",
            "method": "reconstruction-target Grad-CAM-style adaptation; VQ straight-through surrogate gradient",
            "spatial_tokens": 49, "separate_tokens": ["CLS", "task"]}
    rows = []
    for sample_id, batch in enumerate(loader):
        if sample_id >= a.samples:
            break
        image = batch[0].to(a.device)
        sample_seed = a.seed + sample_id
        cam = attribution(model, image, a.snr, a.channel, sample_seed)
        row = {"sample_id": sample_id, "target_scalar_neg_mse": cam["target_scalar_neg_mse"]}
        arrays = {key: cam[key] for key in ("scores", "patch_scores", "patch_grid", "cls_score", "task_score")}
        if a.randomization_check:
            with randomized_weights(model, seed=a.seed + 7421):
                rand = attribution(model, image, a.snr, a.channel, sample_seed)
            row["randomized_map_spearman"] = rank_correlation(cam["patch_scores"], rand["patch_scores"])
            row["randomized_map_cosine"] = float(F.cosine_similarity(
                torch.tensor(cam["patch_scores"]).flatten(), torch.tensor(rand["patch_scores"]).flatten(), dim=0))
            arrays["randomized_patch_scores"] = rand["patch_scores"]
        np.savez_compressed(a.output_dir / f"image_cam_{sample_id:04d}.npz", **arrays)
        rows.append(row)
    save_json(a.output_dir / "gradcam_image_metadata.json", {**meta, "seed": a.seed, "samples": rows})


if __name__ == "__main__":
    main()
