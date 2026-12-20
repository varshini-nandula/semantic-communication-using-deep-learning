"""Exact Shapley values for three modality players; no approximator required."""
from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Callable, Mapping


PLAYERS = ("image", "text", "speech")
COALITIONS = tuple(frozenset(c) for size in range(4) for c in combinations(PLAYERS, size))


def exact_shapley(utility: Callable[[frozenset[str]], float] | Mapping[frozenset[str], float]):
    """Calculate exact three-player Shapley values from all eight utilities."""
    values = {coalition: float(utility(coalition) if callable(utility) else utility[coalition])
              for coalition in COALITIONS}
    if any(not __import__("math").isfinite(v) for v in values.values()):
        raise ValueError("Coalition utilities must all be finite")
    n = len(PLAYERS)
    result = {}
    for player in PLAYERS:
        others = [p for p in PLAYERS if p != player]
        contribution = 0.0
        for size in range(n):
            for subset in combinations(others, size):
                s = frozenset(subset)
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                contribution += weight * (values[s | {player}] - values[s])
        result[player] = contribution
    return {"players": result, "coalition_values": {"+".join(sorted(k)) or "empty": v for k, v in values.items()},
            "efficiency_residual": sum(result.values()) - (values[frozenset(PLAYERS)] - values[frozenset()]),
            "warning": "Modality-level importance cannot directly rank individual retransmission tokens."}
