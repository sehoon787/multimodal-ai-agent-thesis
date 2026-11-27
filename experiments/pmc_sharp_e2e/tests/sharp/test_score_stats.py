"""Unit tests of e2e.score_stats: McNemar, Holm, the paired bootstrap and the paired comparisons.
Pure numpy; scipy and a re-derivation from the documented procedure serve as independent checks."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as scipy_stats

from e2e import config, score_stats


def bits(text: str) -> np.ndarray:
    return np.array([char == "1" for char in text])


# --------------------------------------------------------------------------- McNemar


def test_mcnemar_prereg_example_b10_c2() -> None:
    p = score_stats.mcnemar_exact(10, 2)
    assert p == pytest.approx(2 * (1 + 12 + 66) / 4096, rel=1e-15)  # 2 * P(X <= 2; n=12, 1/2)
    assert p == pytest.approx(0.03857421875, rel=1e-15)


def test_mcnemar_is_one_without_discordant_pairs() -> None:
    assert score_stats.mcnemar_exact(0, 0) == 1.0


def test_mcnemar_is_symmetric_and_one_when_balanced() -> None:
    assert score_stats.mcnemar_exact(3, 7) == score_stats.mcnemar_exact(7, 3)
    assert score_stats.mcnemar_exact(5, 5) == 1.0
    assert score_stats.mcnemar_exact(1, 0) == 1.0  # 2 * P(X <= 0; n=1) = 1


@pytest.mark.parametrize(
    "b, c", [(0, 2), (0, 10), (2, 9), (10, 10), (37, 12), (100, 64), (250, 300), (1, 400)]
)
def test_mcnemar_matches_scipy_binomial_cdf(b: int, c: int) -> None:
    expected = min(1.0, 2 * scipy_stats.binom.cdf(min(b, c), b + c, 0.5))
    assert score_stats.mcnemar_exact(b, c) == pytest.approx(expected, rel=1e-12)


def test_mcnemar_does_not_overflow_at_the_r_set_size() -> None:
    assert score_stats.mcnemar_exact(0, 1000) == 2.0**-999
    assert score_stats.mcnemar_exact(500, 500) == 1.0


# --------------------------------------------------------------------------- Holm


def holm_reference(p_values: list[float]) -> list[float]:
    """Textbook step-down: sort, scale by m - rank, cap at 1, make monotone, restore the order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    scaled = np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty(len(p))
    adjusted[order] = np.maximum.accumulate(scaled)
    return adjusted.tolist()


def test_holm_known_values() -> None:
    # sorted 0.01, 0.03, 0.04 -> 3 * 0.01, 2 * 0.03, 1 * 0.04 = 0.03, 0.06, 0.04 -> monotone 0.03, 0.06, 0.06
    assert score_stats.holm_adjust([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_holm_caps_at_one_and_keeps_the_input_order() -> None:
    assert score_stats.holm_adjust([0.5, 0.9, 0.2]) == pytest.approx([1.0, 1.0, 0.6])


def test_holm_single_and_empty() -> None:
    assert score_stats.holm_adjust([0.03]) == [0.03]
    assert score_stats.holm_adjust([]) == []


def test_holm_ties_get_equal_adjusted_values() -> None:
    adjusted = score_stats.holm_adjust([0.02, 0.02, 0.5])
    assert adjusted == pytest.approx([0.06, 0.06, 0.5])  # 3 * 0.02, then max(0.06, 2 * 0.02), 0.5


def test_holm_matches_the_textbook_on_random_p_values() -> None:
    rng = np.random.default_rng(7)
    for size in (2, 3, 5, 8):
        p_values = rng.uniform(0, 0.3, size).round(3).tolist()  # rounding creates ties
        assert score_stats.holm_adjust(p_values) == pytest.approx(holm_reference(p_values))


def test_holm_never_lowers_a_p_value() -> None:
    p_values = [0.001, 0.2, 0.03, 0.04]
    assert all(a >= p for a, p in zip(score_stats.holm_adjust(p_values), p_values, strict=True))


# --------------------------------------------------------------------------- bootstrap


def test_resample_indices_shape_range_and_sharing() -> None:
    indices = score_stats.resample_indices(7, 50, 3)
    assert indices.shape == (50, 7)
    assert indices.min() >= 0 and indices.max() <= 6
    assert score_stats.resample_indices(7, 50, 3) is indices  # one shared set per (n, draws, seed)
    assert (score_stats.resample_indices(7, 50, 4) != indices).any()


def test_bootstrap_ci_follows_the_documented_procedure() -> None:
    values = bits("1101001110")
    rng = np.random.default_rng(config.BOOT_SEED)
    indices = rng.integers(0, len(values), size=(config.BOOT_DRAWS, len(values)))
    low, high = np.percentile(values.astype(float)[indices].mean(axis=1), [2.5, 97.5])
    assert score_stats.bootstrap_ci(values) == (float(low), float(high))
    assert config.BOOT_DRAWS == 2000 and config.BOOT_SEED == 0


def test_bootstrap_ci_is_deterministic_and_input_independent() -> None:
    values = bits("0110101100")
    assert score_stats.bootstrap_ci(values) == score_stats.bootstrap_ci(values.copy())
    assert score_stats.bootstrap_ci(values) == score_stats.bootstrap_ci(values.astype(np.int64))


def test_bootstrap_ci_reads_the_draws_and_seed_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = bits("0110101100")
    default = score_stats.bootstrap_ci(values)
    monkeypatch.setattr(config, "BOOT_DRAWS", 50)
    rng = np.random.default_rng(config.BOOT_SEED)
    indices = rng.integers(0, len(values), size=(50, len(values)))
    low, high = np.percentile(values.astype(float)[indices].mean(axis=1), [2.5, 97.5])
    assert score_stats.bootstrap_ci(values) == (float(low), float(high))
    assert score_stats.bootstrap_ci(values) != default


@pytest.mark.parametrize("constant", [0, 1, -1])
def test_bootstrap_ci_of_a_constant_is_a_point(constant: int) -> None:
    assert score_stats.bootstrap_ci(np.full(25, constant)) == (constant, constant)


def test_bootstrap_ci_of_one_item_is_that_item() -> None:
    assert score_stats.bootstrap_ci(np.array([1])) == (1.0, 1.0)


def test_bootstrap_ci_brackets_the_mean_with_roughly_the_normal_width() -> None:
    values = np.random.default_rng(11).random(1000) < 0.3
    low, high = score_stats.bootstrap_ci(values)
    mean = values.mean()
    analytic = 2 * 1.96 * np.sqrt(mean * (1 - mean) / len(values))
    assert low < mean < high
    assert 0.8 * analytic < high - low < 1.2 * analytic


# --------------------------------------------------------------------------- paired comparisons


def test_paired_difference_counts_the_discordant_pairs() -> None:
    first, second = bits("11100101"), bits("10001001")
    # first only: items 1, 2, 5 (b = 3); second only: item 4 (c = 1)
    result = score_stats.paired_difference(first, second)
    assert (result["b"], result["c"], result["n"]) == (3, 1, 8)
    assert result["diff"] == pytest.approx(2 / 8)
    assert result["p_mcnemar"] == pytest.approx(2 * (1 + 4) / 16)
    assert result["ci"][0] <= result["diff"] <= result["ci"][1]
    assert result["ci"] == list(score_stats.bootstrap_ci(first.astype(int) - second.astype(int)))


def test_paired_difference_of_identical_outcomes() -> None:
    outcomes = bits("1011001")
    result = score_stats.paired_difference(outcomes, outcomes)
    assert (result["diff"], result["b"], result["c"], result["p_mcnemar"]) == (0.0, 0, 0, 1.0)
    assert result["ci"] == [0.0, 0.0] and result["ci_excludes_zero"] is False


def test_paired_difference_all_improved_is_significant() -> None:
    result = score_stats.paired_difference(np.ones(30, bool), np.zeros(30, bool))
    assert result["diff"] == 1.0 and result["ci"] == [1.0, 1.0]
    assert result["ci_excludes_zero"] is True
    assert result["p_mcnemar"] == pytest.approx(2 / 2**30)


def test_paired_difference_sign_follows_first_minus_second() -> None:
    first, second = bits("0001"), bits("1110")
    result = score_stats.paired_difference(first, second)
    assert result["diff"] == -0.5 and (result["b"], result["c"]) == (1, 3)


def test_interaction_is_the_difference_of_the_two_sharp_effects() -> None:
    pmc_b, pmc_a = bits("110101"), bits("100110")
    van_b, van_a = bits("101001"), bits("001101")
    # per item pmc_b - pmc_a - van_b + van_a: -1, 1, 0, 1, -1, 1
    expected = np.array([-1, 1, 0, 1, -1, 1])
    result = score_stats.interaction(pmc_b, pmc_a, van_b, van_a)
    assert result["diff"] == pytest.approx(1 / 6)
    assert result["diff"] == pytest.approx(
        (pmc_b.mean() - pmc_a.mean()) - (van_b.mean() - van_a.mean())
    )
    assert result["ci"] == list(score_stats.bootstrap_ci(expected))
    assert (result["b"], result["c"], result["p_mcnemar"]) == (None, None, None)  # CI only


def test_interaction_is_zero_when_the_effects_are_additive() -> None:
    a = bits("1010")
    result = score_stats.interaction(a, a, bits("0110"), bits("0110"))
    assert result["diff"] == 0.0 and result["ci"] == [0.0, 0.0]
    assert result["ci_excludes_zero"] is False


def test_cell_summary() -> None:
    hits = bits("1100000001")
    cell = score_stats.cell_summary(hits)
    assert (cell["n"], cell["successes"], cell["rate"]) == (10, 3, 0.3)
    assert cell["ci"] == list(score_stats.bootstrap_ci(hits))
