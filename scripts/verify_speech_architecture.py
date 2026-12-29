"""Inspect the legacy MSA encoder and current speech-reconstruction path."""

from pathlib import Path
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT_DIR / "UDeepSC_FSM"
sys.path.insert(0, str(BASELINE_DIR))

from model import UDeepSC
from model_util import SPTEncoder, SPTEncoder_FSM


def audit_speech_modality():
    print("=" * 68)
    print("SPEECH ENCODER AND RECONSTRUCTION ARCHITECTURE CHECK")
    print("=" * 68)

    legacy = SPTEncoder(embed_dim=128, depth=2, num_heads=4)
    print("Legacy MSA encoder input width:", legacy.linear_embed.in_features)
    assert legacy.linear_embed.in_features == 74

    encoder = SPTEncoder_FSM(
        num_mels=80, max_time_steps=128, embed_dim=128, depth=4, num_heads=4
    ).eval()
    mel = torch.randn(2, 50, 80)
    with torch.no_grad():
        features, masks, ratios = encoder(
            mel, ta_perform="sper", noise_std=torch.tensor([0.1])
        )
    print("Speech FSM feature shape:", tuple(features.shape))
    print("FSM stages:", len(masks), "rate entries:", len(ratios))
    assert features.ndim == 3 and features.shape[0] == 2
    assert len(masks) == encoder.num_FSM
    assert len(ratios) == encoder.num_FSM

    model = UDeepSC(mode="small")
    print("Speech reconstruction head:", model.head["sper"])
    print("Speech codebook:", model.codebook["spe"])
    print("Speech FSM tasks:", tuple(model.spe_encoder.FSM_Dict.keys()))
    assert "sper" in model.task_dict
    assert "sper" in model.head
    assert "spe" in model.codebook
    assert "sper" in model.spe_encoder.FSM_Dict

    speech_dir = BASELINE_DIR / "data" / "speech" / "LibriSpeech" / "dev-clean"
    flac_files = list(speech_dir.rglob("*.flac"))[:3] if speech_dir.exists() else []
    print("LibriSpeech sample files:", [str(path) for path in flac_files])
    if not flac_files:
        print("LibriSpeech is not present; architecture checks still passed.")

    print("Speech architecture checks passed.")


if __name__ == "__main__":
    audit_speech_modality()
