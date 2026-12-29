"""Shared, strict adapters for the UDeepSC_FSM baseline."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "UDeepSC_FSM"
if str(BASELINE) not in sys.path:
    sys.path.insert(0, str(BASELINE))


def load_model(checkpoint: str | Path, device: str | torch.device = "cpu"):
    """Build the base model and strictly load a model state dict."""
    from model import UDeepSC_model

    model = UDeepSC_model(pretrained=False)
    try:
        raw: Any = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    except TypeError:  # compatibility with PyTorch releases predating weights_only
        raw = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(raw, dict):
        state = next((raw[k] for k in ("model", "module", "state_dict")
                      if k in raw and isinstance(raw[k], dict)), raw)
    else:
        raise TypeError(f"Checkpoint must contain a state dictionary, got {type(raw).__name__}")
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def image_test_loader(data_path: str | Path, batch_size: int = 1, workers: int = 0):
    """Return the baseline CIFAR image reconstruction test loader."""
    from types import SimpleNamespace
    from datasets import build_dataset_test

    args = SimpleNamespace(input_size=224, data_path=str(data_path), ta_perform="imgr",
                           train_interpolation="bicubic",
                           batch_size=batch_size, num_workers=workers, pin_mem=False)
    ds = build_dataset_test(is_train=False, args=args)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False, drop_last=False)


def reconstruction_32(output: torch.Tensor) -> torch.Tensor:
    """Map the 64x 4x4 RGB patch output to Bx3x32x32, matching the baseline decoder."""
    if output.ndim != 3 or output.shape[1] != 64 or output.shape[2] != 48:
        raise ValueError(f"Expected decoder output [B,64,48], received {tuple(output.shape)}")
    patches = output.reshape(output.shape[0], 8, 8, 4, 4, 3)
    return patches.permute(0, 5, 1, 3, 2, 4).reshape(output.shape[0], 3, 32, 32)


def native_target(image: torch.Tensor) -> torch.Tensor:
    return F.interpolate(image, size=(32, 32), mode="bilinear", align_corners=False)


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def image_forward(model, image, snr: float, channel: str = "AWGN", cbr: float | None = None):
    return model(img=image, ta_perform="imgr", test_snr=float(snr), channel_type=channel,
                 cbr=cbr)
