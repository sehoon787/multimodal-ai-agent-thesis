"""Paired statistics of the PMC x SHARP end-to-end 2x2 (PREREG sec. 6): pure numpy/math, no I/O.

A difference is "first minus second" on paired items. The bootstrap resamples items with
replacement: every draw takes the indices numpy.random.default_rng(BOOT_SEED).integers(0, n,
(BOOT_DRAWS, n)), so all comparisons on n items share one set of resamples, and the CI is the
2.5 / 97.5 percentile of the resampled means. The p-value is the exact two-sided McNemar test on the
discordant pairs, min(1, 2 * BinomCDF(min(b, c); b + c, 1/2)), and 1 when there is none.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from statistics import fmean, median
from typing import Any

import numpy as np

from e2e import config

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
def resample_indices(n: int, draws: int, seed: int) -> np.ndarray:
    """The (draws, n) item indices of the paired bootstrap."""
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def bootstrap_ci(values: np.ndarray) -> tuple[float, float]:
    """Percentile 95% CI of the mean of `values` over resampled items."""
    indices = resample_indices(len(values), config.BOOT_DRAWS, config.BOOT_SEED)
    means = values.astype(np.float64)[indices].mean(axis=1)
    low, high = np.percentile(means, CI_PERCENTILES)
    return float(low), float(high)


def mean_with_ci(values: np.ndarray) -> dict[str, Any]:
    low, high = bootstrap_ci(values)
    return {
        "n": int(len(values)),
        "diff": float(values.mean()),
        "ci": [low, high],
        "ci_excludes_zero": bool(low > 0 or high < 0),
    }


def paired_difference(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """`first` - `second` on paired binary outcomes: the mean difference with its bootstrap CI and
    the McNemar p of b = #(first and not second), c = #(second and not first)."""
    delta = first.astype(np.int64) - second.astype(np.int64)
    b, c = int((delta == 1).sum()), int((delta == -1).sum())
    return {**mean_with_ci(delta), "b": b, "c": c, "p_mcnemar": mcnemar_exact(b, c)}


def interaction(
    pmc_b: np.ndarray, pmc_a: np.ndarray, van_b: np.ndarray, van_a: np.ndarray
) -> dict[str, Any]:
    """H3: the mean per item of (PMC,B) - (PMC,A) - (Van,B) + (Van,A); a CI, no test."""
    sharp_effect_pmc = pmc_b.astype(np.int64) - pmc_a.astype(np.int64)
    sharp_effect_van = van_b.astype(np.int64) - van_a.astype(np.int64)
    delta = sharp_effect_pmc - sharp_effect_van
    return {**mean_with_ci(delta), "b": None, "c": None, "p_mcnemar": None}


def cell_summary(hits: np.ndarray) -> dict[str, Any]:
    """Success count, rate and bootstrap CI of one 2x2 cell."""
    low, high = bootstrap_ci(hits)
    return {
        "n": int(len(hits)),
        "successes": int(hits.sum()),
        "rate": float(hits.mean()),
        "ci": [low, high],
    }


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """Count, mean and median of a list of measurements (the median is robust to a cold start)."""
    return {"n": len(values), "mean": fmean(values), "median": median(values)}
