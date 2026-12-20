"""BER sweep for the active NumPy Gray 16-QAM channel path."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from common import BASELINE
import sys
sys.path.insert(0, str(BASELINE))
from modulator import qam_mod, qam_mapper, qam_demapper, channel_Awgn, channel_Rayleigh, channel_Rician


def theoretical_awgn_16qam(snr_db: float) -> float:
    """Standard Gray square 16-QAM approximate BER, with SNR interpreted as Es/N0."""
    esn0 = 10.0 ** (snr_db / 10.0)
    q_arg = math.sqrt(0.2 * esn0)
    q = 0.5 * math.erfc(q_arg / math.sqrt(2.0))
    return 0.75 * q


def sweep(snrs, symbols: int, seed: int, channel: str):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=symbols * 4, dtype=np.int8)
    mapping, demapping = qam_mod(16)
    tx = qam_mapper(bits, mapping)
    functions = {"AWGN": channel_Awgn, "RAYLEIGH": channel_Rayleigh, "RICIAN": channel_Rician}
    if channel not in functions:
        raise ValueError(f"Unsupported channel: {channel}")
    rows = []
    for snr in snrs:
        rx = functions[channel](tx, float(snr))
        got = qam_demapper(rx, demapping)[:len(bits)]
        errors = int(np.count_nonzero(bits != got))
        rows.append({"snr_db_es_n0": float(snr), "bits": int(len(bits)), "errors": errors,
                     "ber": errors / len(bits),
                     "awgn_16qam_approx_ber": theoretical_awgn_16qam(float(snr)) if channel == "AWGN" else None})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snrs", type=float, nargs="+", default=[-6, 0, 6, 10, 14])
    p.add_argument("--symbols", type=int, default=100000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--channel", choices=["AWGN", "RAYLEIGH", "RICIAN"], default="AWGN")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.symbols <= 0:
        p.error("--symbols must be positive")
    result = {"channel": a.channel, "modulation": "Gray 16-QAM", "bits_per_symbol": 4,
              "snr_convention": "Es/N0 dB referenced to pre-fading average symbol power",
              "fading": "independent flat per symbol; Rayleigh CN(0,1); Rician K=1, unit mean power",
              "receiver": "ideal CSI zero-forcing for fading", "rows": sweep(a.snrs, a.symbols, a.seed, a.channel)}
    payload = json.dumps(result, indent=2)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
