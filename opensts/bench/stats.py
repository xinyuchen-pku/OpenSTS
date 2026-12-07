"""Paired win and floor statistics with no SciPy dependency."""

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Literal, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class McNemarResult:
    a_only: int
    b_only: int
    p_value: float
    method: str
    statistic: float | None = None


def mcnemar(a_only: int, b_only: int, method: Literal["exact", "continuity"] = "exact") -> McNemarResult:
    if min(a_only, b_only) < 0 or method not in ("exact", "continuity"):
        raise ValueError("Invalid McNemar counts or method")
    n = a_only + b_only
    if method == "exact":
        k = min(a_only, b_only)
        if not n or k == n // 2:
            p_value = 1.0
        else:
            log_probability = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
            scaled = term = 1.0
            for i in range(k, 0, -1):
                term *= i / (n - i + 1)
                scaled += term
            p_value = min(1.0, math.exp(log_probability + math.log(2 * scaled)))
        return McNemarResult(a_only, b_only, p_value, method)
    statistic = max(0, abs(a_only - b_only) - 1)**2 / n if n else 0.0
    return McNemarResult(a_only, b_only, math.erfc(math.sqrt(statistic / 2)), method, statistic)


def paired_bootstrap(differences: Sequence[float], *, strata: Sequence[int] | None = None,
                     samples: int = 4000, confidence: float = 0.95, seed: int = 29) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or samples < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap data or settings")
    codes = np.zeros(len(values), dtype=np.int64) if strata is None else np.asarray(strata)
    if codes.shape != values.shape:
        raise ValueError("Provide one stratum per paired difference")
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(samples)
    for code in np.unique(codes):
        group = values[codes == code]
        chunk = max(1, 1_000_000 // len(group))
        for start in range(0, samples, chunk):
            size = min(chunk, samples - start)
            indices = rng.integers(len(group), size=(size, len(group)))
            bootstrap[start:start + size] += group[indices].sum(axis=1) / len(values)
    alpha = (1 - confidence) / 2
    return tuple(float(bound) for bound in np.quantile(bootstrap, (alpha, 1 - alpha)))


@dataclass(frozen=True, slots=True)
class PairedStats:
    pairs: int
    win_rate_diff: float
    win_ci: tuple[float, float]
    floor_diff: float
    floor_ci: tuple[float, float]
    floor_ahead: int
    floor_behind: int
    floor_tied: int
    both_win: int
    both_lose: int
    mcnemar: McNemarResult


def paired_statistics(a_wins: Sequence[bool], b_wins: Sequence[bool], a_floors: Sequence[int],
                      b_floors: Sequence[int], *, strata: Sequence[int] | None = None,
                      samples: int = 4000, seed: int = 29) -> PairedStats:
    if not len(a_wins) or len({len(a_wins), len(b_wins), len(a_floors), len(b_floors)}) != 1:
        raise ValueError("Comparison requires equally sized nonempty paired samples")
    a, b = np.asarray(a_wins, dtype=bool), np.asarray(b_wins, dtype=bool)
    win = a.astype(int) - b.astype(int)
    floor = np.asarray(a_floors, dtype=float) - np.asarray(b_floors, dtype=float)
    return PairedStats(len(a), float(win.mean()), paired_bootstrap(win, strata=strata, samples=samples, seed=seed),
                       float(floor.mean()), paired_bootstrap(floor, strata=strata, samples=samples, seed=seed + 1),
                       int((floor > 0).sum()), int((floor < 0).sum()), int((floor == 0).sum()), int((a & b).sum()),
                       int((~a & ~b).sum()), mcnemar(int((win > 0).sum()), int((win < 0).sum())))


def _normal_factor(alpha: float, power: float) -> float:
    if not 0 < alpha < 1 or not 0.5 < power < 1:
        raise ValueError("Invalid significance level or power")
    normal = NormalDist()
    return normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)


def minimum_detectable_effect(n: int, discordance: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    if n < 1 or not 0 < discordance <= 1:
        raise ValueError("Positive sample size and discordance in (0, 1] are required")
    return _normal_factor(alpha, power) * math.sqrt(discordance / n)


def required_pairs(effect: float, discordance: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    if not 0 < effect <= discordance <= 1:
        raise ValueError("Require 0 < win-rate effect <= discordance <= 1")
    return math.ceil(discordance * (_normal_factor(alpha, power) / effect)**2)
