"""Hook-based image selector experiments for Phase 3.

Grad-CAM is an oracle condition: its score pass uses the original image and
decoder. Score-pass channel seeds are averaged and kept separate from matched
evaluation channel seeds.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import image_forward, image_test_loader, load_model, native_target, reconstruction_32, save_json
from faithfulness import cheap_patch_rankings
from gradcam_image import attribution


def task_scores(patch_scores, task_score, method, seed):
    """Build scores for original candidates 0..48 (patches) and 49 (task token)."""
    patch_scores = np.asarray(patch_scores, dtype=np.float64).reshape(49)
    if method == "gradcam_oracle":
        task_value = float(task_score)
    elif method in {"patch_variance", "edge_energy"}:
        # The task token has no image region. Use the median patch score as a
        # neutral score, and report its retention separately.
        task_value = float(np.median(patch_scores))
    elif method == "random":
        order = np.random.default_rng(seed).permutation(50)
        rank = np.empty(50, dtype=np.float64)
        rank[order] = np.arange(50, dtype=np.float64)
        return rank
    else:
        raise ValueError(f"Unknown selector method {method!r}")
    return np.concatenate([patch_scores, [task_value]])


def selector_scores(image, method, gradcam_scores=None, task_score=None, seed=0):
    if method == "gradcam_oracle":
        if gradcam_scores is None or task_score is None:
            raise ValueError("Grad-CAM method requires patch and task attribution scores")
        return task_scores(gradcam_scores, task_score, method, seed)
    if method in {"patch_variance", "edge_energy"}:
        rankings = cheap_patch_rankings(image, seed)
        order = rankings[method]
        scores = np.empty(49, dtype=np.float64)
        scores[order] = np.linspace(1.0, 0.0, 49)
        return task_scores(scores, None, method, seed)
    if method == "random":
        return task_scores(np.zeros(49), None, method, seed)
    raise ValueError(f"Unknown selector method {method!r}")


def native_stage_candidate_counts(output):
    return [int(mask.shape[1]) for mask in output["mask"]["img"]]


def run_selector(model, image, snr, cbr, channel, original_scores, evaluation_seed):
    """Run one external selector pass, preserving IDs through native FSM stages."""
    modules = list(model.img_encoder.FSM_Dict["imgr"])
    num_stages = len(modules)
    exponent = num_stages * (num_stages + 1) / 2
    base_ratio = torch.tensor(float(cbr), dtype=torch.float32).pow(1.0 / exponent).item()
    ratios = [base_ratio ** (stage + 1) for stage in range(num_stages)]
    score_tensor = torch.as_tensor(original_scores, dtype=torch.float32, device=image.device).view(1, -1)
    candidate_ids = torch.arange(score_tensor.shape[1], device=image.device).view(1, -1)
    state = {"candidate_ids": candidate_ids, "counts": [], "shapes": [], "orders": {},
             "parity": {}, "ids_by_stage": {}}
    handles = []

    for stage, fsm in enumerate(modules):
        def hook(_module, inputs, raw_output, stage=stage):
            ids = state["candidate_ids"]
            if ids.shape[1] != raw_output.shape[1]:
                raise RuntimeError(f"Selector stage {stage}: candidate-ID count differs from mask-generator input")
            score_table = score_tensor.expand(raw_output.shape[0], -1)
            keep_score = torch.gather(score_table, 1, ids)
            drop_score = torch.zeros_like(keep_score)
            valid_log_probs = F.log_softmax(torch.stack([keep_score, drop_score], dim=-1), dim=-1)
            if valid_log_probs.shape != raw_output.shape or not torch.isfinite(valid_log_probs).all():
                raise RuntimeError("Selector must return finite [B,N,2] log-probabilities")
            normalization_error = torch.logsumexp(valid_log_probs, dim=-1).abs().max()
            if float(normalization_error) > 1e-6:
                raise RuntimeError("Selector hook output is not normalized log-probability data")
            count = max(1, int(np.round(ids.shape[1] * ratios[stage])))
            local_order = torch.argsort(valid_log_probs[:, :, 0], dim=1, descending=True)[:, :count]
            state["orders"][stage] = local_order.detach()
            state["ids_by_stage"][stage] = ids.detach()
            state["candidate_ids"] = torch.gather(ids, 1, local_order)
            state["counts"].append(count)
            state["shapes"].append(tuple(valid_log_probs.shape))
            return valid_log_probs
        handles.append(fsm.mask_generator.register_forward_hook(hook))
        def parity_hook(_module, inputs, output, stage=stage):
            local_order = state["orders"][stage]
            source = inputs[0]
            expected = torch.cat([source[:, :1], torch.gather(source[:, 1:], 1,
                local_order.unsqueeze(-1).expand(-1, -1, source.shape[-1]))], dim=1)
            if not torch.equal(expected, output[0]):
                max_diff = float((expected - output[0]).abs().max().detach().cpu())
                raise RuntimeError(f"Selector stage {stage} selected feature order mismatch (max diff {max_diff})")
            state["parity"][stage] = True
        handles.append(fsm.register_forward_hook(parity_hook))

    try:
        np.random.seed(evaluation_seed)
        with torch.no_grad():
            output = image_forward(model, image, snr, channel, cbr=cbr)
    finally:
        for handle in handles:
            handle.remove()
    native_counts = native_stage_candidate_counts(output)
    if state["counts"] != native_counts:
        raise RuntimeError(f"Selector stage counts {state['counts']} differ from native {native_counts}")
    if state["candidate_ids"].shape[1] != native_counts[-1]:
        raise RuntimeError("Selector final candidate IDs do not match the final native count")
    if len(state["parity"]) != num_stages or not all(state["parity"].values()):
        raise RuntimeError("Selector did not pass selected-feature parity at every FSM stage")
    return output, state["counts"], state["candidate_ids"].detach().cpu().numpy()


def psnr_db(prediction, target):
    prediction = torch.round(prediction.clamp(0.0, 1.0) * 255.0)
    target = torch.round(target.clamp(0.0, 1.0) * 255.0)
    mse = torch.mean((prediction - target) ** 2)
    if float(mse) == 0.0:
        return 100.0
    return float(20.0 * torch.log10(torch.tensor(255.0, device=prediction.device) / torch.sqrt(mse)))


def score_ensemble(model, image, snr, channel, seeds):
    maps, tasks = [], []
    start = time.perf_counter()
    for seed in seeds:
        cam = attribution(model, image, snr, channel, seed)
        maps.append(cam["patch_scores"][0])
        tasks.append(float(cam["task_score"][0]))
    elapsed = time.perf_counter() - start
    return np.mean(np.stack(maps), axis=0), float(np.mean(tasks)), elapsed


def plot_summary(rows, methods, snrs, cbrs, output_path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(snrs), figsize=(5 * len(snrs), 4), squeeze=False)
    for col, snr in enumerate(snrs):
        ax = axes[0, col]
        for method in methods:
            means, stds = [], []
            for cbr in cbrs:
                values = [r["psnr_db"] for r in rows if r["method"] == method and r["snr_db_es_n0"] == snr and r["requested_cbr"] == cbr]
                means.append(float(np.mean(values)) if values else np.nan)
                stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            ax.errorbar(cbrs, means, yerr=stds, marker="o", capsize=2, label=method)
        ax.set_title(f"SNR {snr:g} dB")
        ax.set_xlabel("Requested final CBR")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.25)
    axes[0, -1].legend(fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def aggregate_rows(rows):
    """Summarize paired selector metrics by method, SNR, and requested CBR."""
    summary = []
    keys = sorted({(row["method"], row["snr_db_es_n0"], row["requested_cbr"]) for row in rows})
    metrics = ("psnr_db", "payload_cbr", "physical_symbol_ratio", "qam_symbols", "bits",
               "inference_seconds", "total_oracle_seconds")
    for method, snr, cbr in keys:
        group = [row for row in rows if row["method"] == method and
                 row["snr_db_es_n0"] == snr and row["requested_cbr"] == cbr]
        entry = {"method": method, "snr_db_es_n0": snr, "requested_cbr": cbr,
                 "sample_count": len(group)}
        for metric in metrics:
            values = np.asarray([row[metric] for row in group], dtype=np.float64)
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(entry)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--snrs", type=float, nargs="+", default=[-6, 0, 6, 10, 14])
    p.add_argument("--cbrs", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--score-draws", type=int, default=5)
    p.add_argument("--channel", choices=["AWGN", "Rayleigh", "Rician"], default="AWGN")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.samples <= 0 or args.score_draws <= 0:
        p.error("--samples and --score-draws must be positive")
    if any(not 0.0 < rate <= 1.0 for rate in args.cbrs):
        p.error("every CBR must be in (0,1]")
    model = load_model(args.checkpoint, args.device)
    loader = image_test_loader(args.data_path, batch_size=1)
    methods = ["native_fsm", "gradcam_oracle", "patch_variance", "edge_energy", "random"]
    rows = []

    for sample_id, batch in enumerate(loader):
        if sample_id >= args.samples:
            break
        image = batch[0].to(args.device)
        target = native_target(image)
        for snr_index, snr in enumerate(args.snrs):
            score_seeds = [args.seed + sample_id * 10000 + snr_index * 100 + draw for draw in range(args.score_draws)]
            score_map, task_score, score_seconds = score_ensemble(model, image, snr, args.channel, score_seeds)
            for cbr_index, cbr in enumerate(args.cbrs):
                eval_seed = args.seed + 10_000_000 + sample_id * 10000 + snr_index * 100 + cbr_index
                candidates = {
                    "gradcam_oracle": selector_scores(image, "gradcam_oracle", score_map, task_score, eval_seed),
                    "patch_variance": selector_scores(image, "patch_variance", seed=eval_seed),
                    "edge_energy": selector_scores(image, "edge_energy", seed=eval_seed),
                    "random": selector_scores(image, "random", seed=eval_seed),
                }
                native_counts = None
                for method in methods:
                    start = time.perf_counter()
                    if method == "native_fsm":
                        np.random.seed(eval_seed)
                        with torch.no_grad():
                            output = image_forward(model, image, snr, args.channel, cbr=cbr)
                        stage_counts = native_stage_candidate_counts(output)
                        selected_ids = None
                    else:
                        output, stage_counts, selected_ids = run_selector(
                            model, image, snr, cbr, args.channel, candidates[method], eval_seed)
                    infer_seconds = time.perf_counter() - start
                    if native_counts is None:
                        native_counts = stage_counts
                    elif stage_counts != native_counts:
                        raise RuntimeError(f"{method} token counts {stage_counts} differ from native {native_counts}")
                    pred = reconstruction_32(output["outputs"])
                    stats = output["tx_stats"]["img"]
                    rows.append({"sample_id": sample_id, "method": method, "snr_db_es_n0": float(snr),
                                 "channel": args.channel, "requested_cbr": float(cbr),
                                 "stage_candidate_counts": stage_counts,
                                 "selected_candidate_ids": selected_ids[0].tolist() if selected_ids is not None else None,
                                 "task_token_kept": (49 in selected_ids[0].tolist()) if selected_ids is not None else None,
                                 "psnr_db": psnr_db(pred, target),
                                 "payload_cbr": stats["payload_cbr"],
                                 "physical_symbol_ratio": stats["physical_symbol_ratio"],
                                 "qam_symbols": stats["qam_symbols"], "bits": stats["bits"],
                                 "evaluation_seed": eval_seed, "score_pass_seeds": score_seeds,
                                 "score_pass_seconds_total": score_seconds if method == "gradcam_oracle" else 0.0,
                                 "inference_seconds": infer_seconds,
                                 "total_oracle_seconds": infer_seconds + score_seconds if method == "gradcam_oracle" else infer_seconds})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate_rows(rows)
    save_json(args.output_dir / "selector_summary.json", {"groups": summary})
    if summary:
        with (args.output_dir / "selector_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    save_json(args.output_dir / "selector_results.json", {
        "task": "imgr", "checkpoint": str(Path(args.checkpoint).resolve()), "split": "CIFAR test",
        "channel": args.channel, "methods": methods, "snrs": args.snrs, "cbrs": args.cbrs,
        "score_draws": args.score_draws, "seed": args.seed,
        "task_token_policy": "Grad-CAM uses task attribution; cheap heuristics use median patch score; random uses independent random score. All compete in the same stage budget and task retention is recorded.",
        "noise_policy": "Grad-CAM score-pass seeds are disjoint from evaluation seeds; all methods share the same evaluation seed for each paired condition.",
        "oracle_limit": "Grad-CAM requires original image and decoder; selector is an oracle research condition.",
        "summary": summary,
        "rows": rows})
    plot_summary(rows, methods, args.snrs, args.cbrs, args.output_dir / "selector_psnr_vs_cbr.png")


if __name__ == "__main__":
    main()
