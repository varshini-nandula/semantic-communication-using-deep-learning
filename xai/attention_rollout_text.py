"""External text attention capture and residual attention rollout.

Input is a NumPy array of already-tokenized IDs shaped [batch, sequence]. This
keeps tokenizer/data split decisions explicit for the caller.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from common import load_model, save_json


def capture_rollout(model, token_ids: torch.Tensor, task: str = "textc"):
    if task not in {"textc", "textr"}:
        raise ValueError("Only single-modality textc/textr encoder paths are supported")
    attention, handles = [], []
    blocks = model.text_encoder.blocks
    for index, block in enumerate(blocks):
        def hook(module, inputs, output, index=index):
            x = inputs[0]
            b, n, c = x.shape
            qkv = module.qkv(x).reshape(b, n, 3, module.num_heads, c // module.num_heads).permute(2, 0, 3, 1, 4)
            q, k = qkv[0], qkv[1]
            weights = ((q @ k.transpose(-2, -1)) * module.scale).softmax(dim=-1)
            reconstructed = (weights @ qkv[2]).transpose(1, 2).reshape(b, n, c)
            reconstructed = module.proj_drop(module.proj(reconstructed))
            err = (reconstructed - output).abs().max().detach()
            attention.append((index, weights.mean(dim=1).detach().cpu(), float(err.cpu())))
        handles.append(block.attn.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(text=token_ids, ta_perform=task, test_snr=10.0, cbr=1.0)
    finally:
        for handle in handles:
            handle.remove()
    attention.sort(key=lambda item: item[0])
    if len(attention) != len(blocks):
        raise RuntimeError("Failed to capture all text encoder layers")
    rollout = torch.eye(attention[0][1].shape[-1]).unsqueeze(0).expand(token_ids.shape[0], -1, -1).clone()
    parity_errors = []
    for _, matrix, err in attention:
        parity_errors.append(err)
        augmented = matrix + torch.eye(matrix.shape[-1]).unsqueeze(0)
        augmented = augmented / augmented.sum(dim=-1, keepdim=True)
        rollout = augmented @ rollout
    return rollout, parity_errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokens", required=True, help=".npy token IDs [batch, sequence]")
    p.add_argument("--task", choices=["textc", "textr"], default="textc")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    token_ids = torch.as_tensor(np.load(a.tokens), dtype=torch.long, device=a.device)
    if token_ids.ndim != 2:
        p.error("--tokens must contain a [batch, sequence] array")
    model = load_model(a.checkpoint, a.device)
    rollout, parity = capture_rollout(model, token_ids, a.task)
    # Text encoder appends a task token; content scores exclude the task token.
    scores = rollout[:, 0, 1:-1]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output_dir / "attention_rollout.npz", token_ids=token_ids.cpu().numpy(),
                        rollout=rollout.cpu().numpy(), content_scores=scores.cpu().numpy())
    save_json(a.output_dir / "attention_rollout_metadata.json", {"task": a.task,
        "checkpoint": str(Path(a.checkpoint).resolve()), "token_source": str(Path(a.tokens).resolve()),
        "method": "mean-head attention with residual identity, row normalization, and layer multiplication",
        "max_attention_output_parity_error_by_layer": parity,
        "display_note": "padding and special-token masking must be supplied from the tokenization metadata"})


if __name__ == "__main__":
    main()
