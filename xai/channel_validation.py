"""BER sweep for the active NumPy Gray 16-QAM channel path."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from common import BASELINE
import sys
sys.path.insert(0, str(BASELINE))
from modulator import qam_mod, qam_mapper, qam_demapper, channel_Awgn, channel_Rayleigh, channel_Rician


def theoretical_awgn_16qam(snr_db: float) -> float:
    """Exact Gray 16-QAM BER via the four 4-PAM decision regions per axis."""
    esn0 = 10.0 ** (snr_db / 10.0)
    # The active constellation has Es=10. Each real noise component has
    # variance N0/2 = Es/(2*EsN0), and thresholds are at -2, 0, 2.
    sigma = math.sqrt(10.0 / (2.0 * esn0))
    levels = (-3.0, -1.0, 1.0, 3.0)
    labels = ((0, 0), (0, 1), (1, 1), (1, 0))
    limits = (-math.inf, -2.0, 0.0, 2.0, math.inf)

    def cdf(value):
        return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))

    total_bit_errors = 0.0
    for tx_index, mean in enumerate(levels):
        for rx_index in range(4):
            probability = cdf((limits[rx_index + 1] - mean) / sigma) - cdf((limits[rx_index] - mean) / sigma)
            hamming = sum(left != right for left, right in zip(labels[tx_index], labels[rx_index]))
            total_bit_errors += probability * hamming
    # Four equiprobable levels, two bits per real axis. I and Q have the same BER.
    return total_bit_errors / 8.0


def wilson_interval(errors: int, bits: int, z: float = 1.959963984540054):
    """95% Wilson interval for an empirical BER; stable when errors are small."""
    p = errors / bits
    denom = 1.0 + z * z / bits
    center = (p + z * z / (2.0 * bits)) / denom
    half = z * math.sqrt(p * (1.0 - p) / bits + z * z / (4.0 * bits * bits)) / denom
    return max(0.0, center - half), min(1.0, center + half)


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
    start = time.perf_counter()
    for snr in snrs:
        rx = functions[channel](tx, float(snr))
        got = qam_demapper(rx, demapping)[:len(bits)]
        errors = int(np.count_nonzero(bits != got))
        low, high = wilson_interval(errors, len(bits))
        rows.append({"snr_db_es_n0": float(snr), "bits": int(len(bits)), "errors": errors,
                     "ber": errors / len(bits),
                     "ber_ci95_low": low, "ber_ci95_high": high,
                     "awgn_16qam_exact_ber": theoretical_awgn_16qam(float(snr)) if channel == "AWGN" else None})
    elapsed = time.perf_counter() - start
    return rows, elapsed


def plot_results(result, output_path: Path):
    import matplotlib.pyplot as plt

    rows = result["rows"]
    snrs = np.asarray([row["snr_db_es_n0"] for row in rows])
    ber = np.asarray([row["ber"] for row in rows])
    low = np.asarray([row["ber_ci95_low"] for row in rows])
    high = np.asarray([row["ber_ci95_high"] for row in rows])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(snrs, ber, yerr=np.stack([ber - low, high - ber]), fmt="o-", capsize=3,
                label=f"Empirical {result['channel']} BER (95% Wilson CI)")
    if result["channel"] == "AWGN":
        theory = np.asarray([row["awgn_16qam_exact_ber"] for row in rows])
        ax.plot(snrs, theory, "--", label="Exact Gray 16-QAM AWGN reference")
    ax.set_yscale("log")
    ax.set_xlabel("Es/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title("Active NumPy 16-QAM channel validation")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snrs", type=float, nargs="+", default=[-6, 0, 6, 10, 14])
    p.add_argument("--symbols", type=int, default=100000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--channel", choices=["AWGN", "RAYLEIGH", "RICIAN"], default="AWGN")
    p.add_argument("--output", type=Path)
    p.add_argument("--plot", type=Path)
    a = p.parse_args()
    if a.symbols <= 0:
        p.error("--symbols must be positive")
    rows, elapsed = sweep(a.snrs, a.symbols, a.seed, a.channel)
    result = {"channel": a.channel, "modulation": "Gray 16-QAM", "bits_per_symbol": 4,
              "snr_convention": "Es/N0 dB referenced to pre-fading average symbol power",
              "fading": "independent flat per symbol; Rayleigh CN(0,1); Rician K=1, unit mean power",
              "receiver": "ideal CSI zero-forcing for fading", "seed": a.seed,
              "symbols_per_snr": a.symbols, "elapsed_seconds": elapsed, "rows": rows}
    payload = json.dumps(result, indent=2)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(payload, encoding="utf-8")
    if a.plot:
        plot_results(result, a.plot)
    print(payload)


if __name__ == "__main__":
    main()
