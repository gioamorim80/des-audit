"""Bins, weights, checks and the bootstrap."""

import numpy as np
import pytest

from des_audit.estimators import (
    balance_is_off,
    balance_se_by_bin,
    bin_edges,
    bin_index,
    bootstrap,
    counterfactual_warning,
    floor_warning,
    merge_bins,
    resample_rows,
    ridge,
    snipw_by_bin,
)


def test_two_decimal_scores_land_in_their_own_bin():
    """At 10 bins, 0.3, 0.6 and 0.7 open bins 3, 6 and 7; 0 and 1 go to the first and last."""
    edges = bin_edges(10)
    assert bin_index(np.array([0.0, 0.29, 0.3, 0.6, 0.7, 1.0]), edges).tolist() == [0, 2, 3, 6, 7, 9]


def test_the_row_floor_applies_to_each_arm():
    """A bin with 500 control rows and one treated row is merged; 40 and 40 is enough."""
    edges = bin_edges(2)
    assert merge_bins(np.array([[500, 500], [1, 500]]), edges, 30).tolist() == [0.0, 1.0]
    assert merge_bins(np.array([[40, 40], [40, 40]]), edges, 30).tolist() == [0.0, 0.5, 1.0]


def test_constant_propensity_gives_the_plain_mean():
    """Self-normalized IPW at a constant propensity is the mean of the arm's outcomes."""
    y = np.array([1.0, 0.0, 0.0, 1.0, 1.0])
    out = snipw_by_bin(np.zeros(5, dtype=int), np.ones(5, dtype=bool), y, np.full(5, 2.0), 1)
    assert out[0] == pytest.approx(0.6)


def test_cluster_resampling_takes_whole_clusters():
    """Every cluster drawn comes with all its rows."""
    clusters = np.array([0, 0, 0, 1, 2, 2])
    order = np.argsort(clusters, kind="stable")
    sizes = np.bincount(clusters)
    rows = resample_rows(np.random.default_rng(3), 6, clusters, order, np.cumsum(sizes) - sizes, sizes)
    counts = np.bincount(clusters[rows], minlength=3)
    assert all(c % s == 0 for c, s in zip(counts, sizes, strict=True))


def test_bootstrap_reports_resamples_that_could_not_compute():
    """A statistic that needs row 0 cannot be computed in about (1 − 1/n)^n of resamples."""
    boot = bootstrap(20, lambda s: np.array([1.0 if 0 in s else np.nan]), 4000, 0)
    assert boot.unestimable[0] == pytest.approx((1 - 1 / 20) ** 20, abs=0.03)


def test_ridge_recovers_a_line():
    """With no penalty ridge is least squares."""
    x = np.arange(10.0).reshape(-1, 1)
    model = ridge(x, 3 + 2 * x[:, 0], lam=0.0)
    assert model.predict(np.array([[20.0]]))[0] == pytest.approx(43.0)


def test_counterfactual_check_in_two_arm_logs():
    """A row logged with propensity 1 had no chance of the other arm; with three arms the other
    arms' chances are not in the log and the check says nothing."""
    action = np.array(["no_offer", "free_shipping", "no_offer"])
    assert "had none" in counterfactual_warning(action, np.array([1.0, 0.5, 0.5]), ("free_shipping", "no_offer"))
    assert counterfactual_warning(action, np.array([0.5, 0.5, 0.5]), ("free_shipping", "no_offer")) is None
    assert counterfactual_warning(action, np.array([1.0, 0.5, 0.5]), ("a", "b", "c")) is None


def test_bootstrap_bounds_are_the_alpha_over_two_percentiles():
    """At alpha 0.1 the bounds are the 5th and 95th percentiles of the resampled statistic."""
    boot = bootstrap(50, lambda s: np.array([s.mean()]), 400, 7, alpha=0.1)
    rng = np.random.default_rng(7)
    draws = [rng.integers(0, 50, size=50).mean() for _ in range(400)]
    assert boot.lo[0] == pytest.approx(np.percentile(draws, 5))
    assert boot.hi[0] == pytest.approx(np.percentile(draws, 95))


def test_a_bin_at_the_floor_is_kept():
    """Exactly 30 rows of each arm in each bin meets a floor of 30: nothing is merged."""
    assert merge_bins(np.array([[30, 30], [30, 30]]), bin_edges(2), 30).tolist() == [0.0, 0.5, 1.0]


def test_cluster_resampling_draws_as_many_clusters_as_there_are():
    """Five clusters of two rows: every draw takes five clusters, so ten rows."""
    clusters = np.repeat(np.arange(5), 2)
    order = np.argsort(clusters, kind="stable")
    sizes = np.bincount(clusters)
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert len(resample_rows(rng, 10, clusters, order, np.cumsum(sizes) - sizes, sizes)) == 10


def test_floor_warning_at_the_floor():
    """A smallest propensity of 0.005 is a weight of 200 and warns; 0.01 is at the floor and does not."""
    assert "weight 200" in floor_warning(np.array([0.005, 0.5]))
    assert floor_warning(np.array([0.01, 0.5])) is None


@pytest.mark.parametrize(
    "balance,se,off",
    [
        (1.05, 0.001, False),  # well measured but under the 0.1 floor
        (1.09, 0.001, False),  # just under the floor
        (1.11, 0.001, True),  # just over the floor
        (1.20, 0.100, False),  # over 0.1 but within three standard errors
        (1.20, 0.070, False),  # 0.2 is under 3 × 0.07 = 0.21
        (1.20, 0.065, True),  # 0.2 is over 3 × 0.065 = 0.195
        (1.20, 0.010, True),  # over both, above 1
        (0.80, 0.010, True),  # over both, below 1
        (float("nan"), 0.010, False),  # an empty bin has no count to judge
    ],
)
def test_balance_is_off_needs_both_the_size_and_the_evidence(balance, se, off):
    """A count is off only beyond 0.1 and beyond three standard errors; NaN is never off."""
    assert balance_is_off(balance, se) is off


def test_balance_standard_error_uses_w_times_w_minus_one():
    """Eight rows in a bin, two of them in the arm at propensity 0.25 (weight 4): the standard error
    is √(2 × 4 × 3) ÷ 8; a constant 0.5 would hide w(w − 1) versus w, so this log does not use it."""
    bins = np.zeros(8, dtype=int)
    in_arm = np.array([True, True, False, False, False, False, False, False])
    se = balance_se_by_bin(bins, in_arm, np.full(8, 4.0), 1)
    assert se[0] == pytest.approx(np.sqrt(24) / 8)
