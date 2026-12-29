"""One-image random-weight checks for decoder geometry and XAI instrumentation."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from common import image_forward, image_test_loader, load_model, reconstruction_32, save_json
from gradcam_image import attribution, randomized_weights, rank_correlation
from fsm_alignment import capture_fsm
from selector import run_selector, selector_scores


def engine_reconstruction(output):
    """Use the same rearrangement as UDeepSC_FSM/engine.py::evaluate(imgr)."""
    output = rearrange(output, "b n (p c) -> b n p c", c=3)
    return rearrange(output, "b (h w) (p1 p2) c -> b c (h p1) (w p2)",
                     p1=4, p2=4, h=8, w=8)


def engine_psnr(prediction, target):
    """Match utils.calc_psnr: clamp to [0,1], round to byte values, data max 255."""
    prediction = torch.round(prediction.clamp(0, 1) * 255.0)
    target = torch.round(target.clamp(0, 1) * 255.0)
    mse = torch.mean((prediction - target) ** 2)
    if float(mse) == 0.0:
        return 100.0
    return float(20.0 * torch.log10(torch.tensor(255.0, device=prediction.device) / torch.sqrt(mse)))


def random_weight_model(device):
    """Build the image model without downloading pretrained BERT assets."""
    from transformers import BertConfig, BertModel
    from model import UDeepSC_model

    had_local_descriptor = "from_pretrained" in BertModel.__dict__
    original_descriptor = BertModel.__dict__.get("from_pretrained")
    config = BertConfig(vocab_size=30522, hidden_size=512, num_hidden_layers=1,
                        num_attention_heads=8, intermediate_size=2048,
                        max_position_embeddings=512, type_vocab_size=2)

    def make_random_bert(cls, *_args, **_kwargs):
        return cls(config)

    BertModel.from_pretrained = classmethod(make_random_bert)
    try:
        model = UDeepSC_model(pretrained=False)
    finally:
        if had_local_descriptor:
            BertModel.from_pretrained = original_descriptor
        else:
            delattr(BertModel, "from_pretrained")
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", required=True, help="baseline CIFAR data root")
    p.add_argument("--checkpoint", help="optional task checkpoint; omit for random-weight plumbing only")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--snr", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.checkpoint:
        model = load_model(args.checkpoint, args.device)
        model_kind = "checkpoint"
    else:
        model = random_weight_model(args.device)
        model_kind = "random-weight plumbing only (local random BERT embeddings; no pretrained downloads)"

    batch = next(iter(image_test_loader(args.data_path, batch_size=1)))
    image = batch[0].to(args.device)
    np.random.seed(args.seed)
    with torch.no_grad():
        out = image_forward(model, image, args.snr, "AWGN", cbr=1.0)["outputs"]
        baseline_image = engine_reconstruction(out)
        adapter_image = reconstruction_32(out)
        target = F.interpolate(image, size=(32, 32), mode="bilinear", align_corners=False)
        engine_metric = engine_psnr(baseline_image, target)
        adapter_metric = engine_psnr(adapter_image, target)
    same_tensor = torch.equal(baseline_image, adapter_image)
    if not same_tensor or not math.isclose(engine_metric, adapter_metric, rel_tol=0.0, abs_tol=0.0):
        raise RuntimeError("XAI reconstruction helper differs from the baseline engine geometry/PSNR")

    cam = attribution(model, image, args.snr, "AWGN", seed=args.seed + 1)
    if not np.isfinite(cam["scores"]).all() or cam["patch_scores"].shape != (1, 49):
        raise RuntimeError("Grad-CAM scores are non-finite or have an unexpected patch shape")
    with randomized_weights(model, seed=args.seed + 7421):
        random_cam = attribution(model, image, args.snr, "AWGN", seed=args.seed + 1)
    randomized_corr = rank_correlation(cam["patch_scores"], random_cam["patch_scores"])
    if not math.isfinite(randomized_corr) or randomized_corr >= 0.999:
        raise RuntimeError("Randomized-weight Grad-CAM sanity check did not change the patch ranking")

    selector_counts = {}
    stage_counts_by_cbr = {}
    for cbr_index, cbr in enumerate((0.25, 0.5, 0.75, 1.0)):
        stages = capture_fsm(model, image, args.snr, cbr=cbr, channel="AWGN")
        native_counts = [int(stage["retained_ids"].shape[1]) for stage in stages]
        stage_counts_by_cbr[str(cbr)] = native_counts
        for method in ("gradcam_oracle", "patch_variance", "edge_energy", "random"):
            scores = selector_scores(image, method, cam["patch_scores"][0], float(cam["task_score"][0]), args.seed + 9)
            _, counts, _ = run_selector(model, image, args.snr, cbr, "AWGN", scores, args.seed + 10 + cbr_index)
            if counts != native_counts:
                raise RuntimeError(f"{method} at CBR {cbr} stage budgets differ from native: {counts} vs {native_counts}")
            selector_counts.setdefault(str(cbr), {})[method] = counts
    result = {"mode": model_kind, "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
              "sample_index": 0, "snr_db_es_n0": args.snr, "channel": "AWGN", "seed": args.seed,
              "decoder_geometry_equal": same_tensor, "engine_psnr_db": engine_metric,
              "adapter_psnr_db": adapter_metric, "attribution_finite": bool(np.isfinite(cam["scores"]).all()),
              "patch_score_shape": list(cam["patch_scores"].shape), "cls_score_shape": list(cam["cls_score"].shape),
              "task_score_shape": list(cam["task_score"].shape),
              "randomized_map_rank_correlation": randomized_corr,
              "fsm_stage_retained_counts_by_cbr": stage_counts_by_cbr,
              "selector_stage_counts": selector_counts,
              "fsm_native_feature_order_parity": "passed (capture_fsm raises on any stage mismatch)"}
    save_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
