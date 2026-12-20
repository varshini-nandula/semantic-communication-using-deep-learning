"""Compare all-token Grad-CAM rankings with learned FSM probabilities/selections."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from common import image_forward, image_test_loader, load_model, save_json
from gradcam_image import attribution


def capture_fsm(model, image, snr, cbr, channel="AWGN"):
    """Capture native logits and reproduce its sequential argsort/top-k IDs."""
    modules = list(model.img_encoder.FSM_Dict["imgr"])
    captured = []
    native_stage_outputs = []
    handles = []
    for stage, fsm in enumerate(modules):
        def hook(_module, _inputs, output, stage=stage):
            # Keep raw log probabilities for exactly the native argsort ordering.
            raw = output.detach().reshape(output.shape[0], -1, 2)[:, :, 0]
            captured.append((stage, raw))
        handles.append(fsm.mask_generator.register_forward_hook(hook))
        def fsm_hook(_module, inputs, output, stage=stage):
            native_stage_outputs.append((stage, inputs[0].detach(), output[0].detach()))
        handles.append(fsm.register_forward_hook(fsm_hook))
    try:
        with torch.no_grad():
            out = image_forward(model, image, snr, channel, cbr=cbr)
    finally:
        for handle in handles:
            handle.remove()
    captured.sort(key=lambda item: item[0])
    native_stage_outputs.sort(key=lambda item: item[0])
    if len(captured) != len(modules):
        raise RuntimeError(f"Captured {len(captured)} FSM stages, expected {len(modules)}")

    candidate_ids = torch.arange(captured[0][1].shape[1], device=image.device).unsqueeze(0).expand(image.shape[0], -1)
    history = []
    stage_rhos = out["rho"]["img"]
    parity_checks = []
    for stage, (_, logits) in enumerate(captured):
        if logits.shape[1] != candidate_ids.shape[1]:
            raise RuntimeError(f"Stage {stage}: candidate alignment mismatch")
        # Native FSM uses argsort(prob_kept) then rounds current length * stage rho.
        ratio = float(stage_rhos[stage].detach().cpu())
        keep_n = max(1, int(np.round(candidate_ids.shape[1] * ratio)))
        local_idx = torch.argsort(logits, dim=1, descending=True)[:, :keep_n]
        retained_ids = torch.gather(candidate_ids, 1, local_idx)
        stage_input, native_output = native_stage_outputs[stage][1:]
        cls = stage_input[:, :1, :]
        candidates = stage_input[:, 1:, :]
        expected = torch.cat([cls, torch.gather(candidates, 1,
            local_idx.unsqueeze(-1).expand(-1, -1, candidates.shape[-1]))], dim=1)
        parity = torch.equal(expected, native_output)
        parity_checks.append(parity)
        if not parity:
            max_diff = float((expected - native_output).abs().max().cpu())
            raise RuntimeError(f"Stage {stage}: reconstructed native top-k feature order differs (max diff {max_diff})")
        history.append({"candidate_ids": candidate_ids.detach().cpu().numpy(),
                        "keep_probabilities": logits.exp().detach().cpu().numpy(),
                        "retained_ids": retained_ids.detach().cpu().numpy()})
        candidate_ids = retained_ids

    native_count = out["mask"]["img"][-1].shape[1] + 1
    if candidate_ids.shape[1] + 1 != native_count:
        raise RuntimeError("Reconstructed FSM top-k count does not match native encoder output token count")
    if not all(parity_checks):
        raise RuntimeError("Native FSM parity check failed")
    return history


def overlap_metrics(attr_ids, keep_ids):
    a, k = set(map(int, attr_ids)), set(map(int, keep_ids))
    inter = len(a & k)
    return {"jaccard": inter / max(len(a | k), 1), "precision": inter / max(len(a), 1),
            "recall": inter / max(len(k), 1)}


def spearman_value(a, b):
    value = float(spearmanr(a, b).statistic)
    return value if np.isfinite(value) else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--snrs", type=float, nargs="+", default=[-6, 0, 6, 10, 14])
    p.add_argument("--cbrs", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--channel", choices=["AWGN", "Rayleigh", "Rician"], default="AWGN")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    model = load_model(a.checkpoint, a.device)
    loader = image_test_loader(a.data_path, batch_size=1)
    rows = []
    for sample_id, batch in enumerate(loader):
        if sample_id >= a.samples:
            break
        image = batch[0].to(a.device)
        for snr in a.snrs:
            sample_seed = a.seed + sample_id * 1000 + round((snr + 100.0) * 10)
            cam = attribution(model, image, snr, a.channel, sample_seed)
            # FSM candidates are 49 patches plus task token. Compare patch ranks separately.
            scores = cam["scores"][0, 1:]
            for cbr in a.cbrs:
                stages = capture_fsm(model, image, snr, cbr, a.channel)
                first = stages[0]
                ids = first["candidate_ids"][0].astype(int)
                probs = first["keep_probabilities"][0]
                if len(ids) != len(scores):
                    raise RuntimeError("Attribution/FSM candidate lengths differ (expected 49 patches + task)")
                patch_order = np.argsort(scores[:49])[::-1]
                final_keep = stages[-1]["retained_ids"][0]
                patch_keep = final_keep
                patch_keep = [int(i) for i in patch_keep if int(i) < 49]
                top_k = max(1, min(len(patch_keep), 49))
                kept_patch_prob = probs[:49]
                stage_correlations = []
                for stage in stages:
                    stage_ids = stage["candidate_ids"][0].astype(int)
                    patch_ids = stage_ids[stage_ids < 49]
                    if len(patch_ids):
                        stage_correlations.append(spearman_value(
                            scores[patch_ids], stage["keep_probabilities"][0][stage_ids < 49]))
                    else:
                        stage_correlations.append(None)
                random_order = np.random.default_rng(a.seed + 9100 + sample_id * 100 + round((snr + 100.0) * 10)).permutation(49)
                row = {"sample_id": sample_id, "snr_db_es_n0": snr, "channel": a.channel,
                       "controlled_cbr": cbr, "candidate_order": "patch IDs 0-48; task ID 49",
                       "first_stage_patch_spearman": spearman_value(scores[:49], kept_patch_prob),
                       "first_stage_all_candidate_spearman": spearman_value(scores, probs),
                       "per_stage_candidate_patch_spearman": stage_correlations,
                       "patch_topk": top_k,
                       "patch_overlap": overlap_metrics(patch_order[:top_k], patch_keep[:top_k]),
                       "random_patch_overlap": overlap_metrics(random_order[:top_k], patch_keep[:top_k]),
                       "task_token_kept": bool(49 in final_keep)}
                rows.append(row)
    save_json(a.output_dir / "fsm_alignment.json", {
        "task": "imgr", "checkpoint": str(Path(a.checkpoint).resolve()), "split": "CIFAR test",
        "attribution_cbr": 1.0, "seed": a.seed,
        "comparison": "first-stage keep probabilities and native sequential top-k decisions",
        "limits": ["patch scores exclude CLS and task tokens; task token is reported separately",
                   "later-stage probabilities are candidate-conditional and require candidate-ID filtering",
                   "VQ uses a straight-through surrogate gradient"], "rows": rows})


if __name__ == "__main__":
    main()
