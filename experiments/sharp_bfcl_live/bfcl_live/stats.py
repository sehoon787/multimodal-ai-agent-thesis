"""Paired statistics of PREREG_SBL sec. 6: pure numpy/math, no I/O. The functions are copied from
pmc_sharp_e2e/e2e/score_stats.py (that experiment is not imported) with its conventions:

- A difference is "first minus second" on paired items.
- Index matrix: every bootstrap on n items uses the item positions
  numpy.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_DRAWS, n)), BOOT_SEED = 0 and
  BOOT_DRAWS = 2000. Row d holds the n positions drawn with replacement for draw d; the matrix is
  built once per n, so every comparison on the same n items uses the same resamples.
- CI: the 2.5 and 97.5 percentiles (numpy.percentile, linear interpolation) of the 2,000
  resampled means.
- McNemar: exact two-sided, min(1, 2 * BinomCDF(min(b, c); b + c, 1/2)) on the discordant counts
  b = #(first and not second), c = #(second and not first); 1 when there is no discordant pair.
- Holm: step-down adjusted p-values (running maximum of (m - rank) * p, capped at 1); a
  hypothesis is rejected when its adjusted p is below alpha.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from statistics import fmean, median
from typing import Any

import numpy as np

BOOT_SEED = 0
BOOT_DRAWS = 2000
CI_PERCENTILES = (2.5, 97.5)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p of the discordant counts b and c (integer arithmetic)."""
    discordant = b + c
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(b, c) + 1))
    return min(1.0, (2 * tail) / 2**discordant)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, in the input order."""
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for position, index in enumerate(sorted(range(m), key=lambda i: (p_values[i], i))):
        running = max(running, min(1.0, (m - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


@functools.cache
def resample_indices(n: int, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> np.ndarray:
    """The (draws, n) item positions of the paired bootstrap (do not modify: it is cached)."""
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    """Percentile 95% CI of the mean of `values` over resampled items."""
    means = values.astype(np.float64)[resample_indices(len(values))].mean(axis=1)
    low, high = np.percentile(means, CI_PERCENTILES)
    return float(low), float(high)


def mean_with_ci(values: np.ndarray) -> dict[str, Any]:
    low, high = bootstrap_ci(values)
    return {"n": len(values), "diff": float(values.mean()), "ci": [low, high],
            "ci_excludes_zero": bool(low > 0 or high < 0)}


def paired_difference(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """`first` - `second` on paired binary outcomes: the mean difference with its bootstrap CI and
    the McNemar p of b = #(first and not second), c = #(second and not first)."""
    delta = first.astype(np.int64) - second.astype(np.int64)
    b, c = int((delta == 1).sum()), int((delta == -1).sum())
    return {**mean_with_ci(delta), "b": b, "c": c, "p_mcnemar": mcnemar_exact(b, c)}


def cell_summary(hits: np.ndarray) -> dict[str, Any]:
    """Success count, rate and bootstrap CI of one condition."""
    low, high = bootstrap_ci(hits)
    return {"n": len(hits), "successes": int(hits.sum()), "rate": float(hits.mean()), "ci": [low, high]}


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """Count, mean and median of a list of measurements (None when empty)."""
    return {"n": len(values), "mean": fmean(values) if values else None,
            "median": median(values) if values else None}
