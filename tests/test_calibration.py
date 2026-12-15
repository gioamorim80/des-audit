"""The offer's effect by bin of a judgment, on logs with a known truth."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from des_audit.calibration import calibration
from des_audit.log import validate

from logs import hand_log, two_arm_log

EXAMPLE_LOG = Path(__file__).resolve().parents[1] / "examples" / "example_log.csv"


@pytest.fixture(scope="module")
def result():
    """Calibration of the shipping judgment on a 40,000-decision log: effect 0.02 below 0.5, 0.06 above."""
    return calibration(validate(two_arm_log()), "j_shipping", resamples=500)


def test_per_bin_effects_cover_the_truth(result):
    """Both bins' intervals contain their true effect, and the difference's contains 0.04."""
    low, high = result.bins
    assert low.purchase_effect.lo < 0.02 < low.purchase_effect.hi
    assert high.purchase_effect.lo < 0.06 < high.purchase_effect.hi
    assert result.contrast.purchase.lo < 0.04 < result.contrast.purchase.hi


def test_the_difference_is_last_bin_minus_first(result):
    """The contrast's point is the high bin's effect minus the low bin's."""
    low, high = result.bins
    assert result.contrast.purchase.point == pytest.approx(high.purchase_effect.point - low.purchase_effect.point)


def test_constant_propensity_is_the_difference_in_means():
    """At a constant propensity each bin's effect is the plain difference in purchase rates."""
    frame = two_arm_log(5_000, seed=2)
    r = calibration(validate(frame), "j_shipping", resamples=50)
    high = frame[frame["j_shipping"] >= 0.5]
    plain = (
        high.loc[high["action"] == "free_shipping", "outcome"].mean()
        - high.loc[high["action"] == "no_offer", "outcome"].mean()
    )
    assert r.bins[1].purchase_effect.point == pytest.approx(plain)


def test_standard_error_is_the_textbook_one_at_a_constant_propensity(result):
    """With a constant propensity the difference's variance is Σ p(1 − p)/n over the four cells."""
    frame = two_arm_log()
    cells = frame.groupby([frame["j_shipping"] >= 0.5, "action"])["outcome"]
    variance = (cells.mean() * (1 - cells.mean()) / cells.count()).sum()
    assert result.contrast.se == pytest.approx(np.sqrt(variance))
    assert result.contrast.detectable == pytest.approx(2.8016 * np.sqrt(variance), rel=1e-4)


def test_a_bin_with_one_treated_row_is_merged_not_reported():
    """40 high-score chats with one treated: the high bin is merged into the low one."""
    frame = two_arm_log(2_000, seed=3)
    frame.loc[frame["j_shipping"] >= 0.5, "action"] = "no_offer"
    frame.loc[frame["j_shipping"] >= 0.5, "propensity"] = 0.5
    high = frame.index[frame["j_shipping"] >= 0.5][:40]
    frame = pd.concat([frame[frame["j_shipping"] < 0.5], frame.loc[high]])
    frame.loc[high[0], "action"] = "free_shipping"
    r = calibration(validate(frame), "j_shipping", resamples=50)
    assert len(r.bins) == 1
    assert any("merged" in w for w in r.warnings)


def test_a_positivity_violation_is_flagged():
    """A fifth of the shoppers forced to the control with propensity 1: the check says so."""
    frame = two_arm_log(10_000, seed=4)
    forced = np.random.default_rng(5).random(len(frame)) < 0.2
    frame.loc[forced, "action"] = "no_offer"
    frame.loc[forced, "propensity"] = 1.0
    r = calibration(validate(frame), "j_shipping", resamples=50)
    assert any("had none" in w for w in r.warnings)
    assert any("weighted count" in w and "below 1" in w and "could not get that arm" in w for w in r.warnings)


def test_no_warning_on_a_clean_randomized_log(result):
    """A 50/50 coin flip with nothing missing raises no warning."""
    assert result.warnings == []


def test_missing_judgments_are_dropped_and_a_gap_between_arms_is_flagged():
    """Rows missing the judgment are dropped; missing it in one arm far more is a warning."""
    frame = two_arm_log(4_000, seed=6)
    treated = frame.index[frame["action"] == "free_shipping"][:200]
    frame.loc[treated, "j_shipping"] = np.nan
    r = calibration(validate(frame), "j_shipping", resamples=50)
    assert r.n == 4_000 - 200
    assert r.missing_by_arm["no_offer"] == 0.0
    assert any("missing more often" in w for w in r.warnings)
    assert "dropped for a missing judgment: 9.9% of free_shipping" in r.table()


def test_clusters_widen_the_interval_when_rows_repeat():
    """Each row copied three times into one cluster: resampling clusters gives a wider interval."""
    frame = two_arm_log(3_000, seed=7)
    copies = pd.concat([frame.assign(shopper=frame["decision_id"])] * 3, ignore_index=True)
    copies["decision_id"] = np.arange(len(copies))
    log = validate(copies)
    plain = calibration(log, "j_shipping", resamples=300)
    clustered = calibration(log, "j_shipping", resamples=300, cluster="shopper")
    width = lambda r: r.contrast.purchase.hi - r.contrast.purchase.lo  # noqa: E731
    assert width(clustered) > 1.4 * width(plain)
    assert clustered.contrast.se > 1.6 * plain.contrast.se


def _f(fraction: Fraction) -> float:
    """Return a hand-computed fraction as a float for comparison."""
    return float(fraction)


def test_varying_propensities_match_the_hand_computed_bins():
    """On the 20-row hand log, with no merging, every per-bin number is the hand-computed
    self-normalized IPW value, Σ (y/π) ÷ Σ (1/π) per cell. The plain mean would give a low-bin
    control rate of 0.4, not 24/53."""
    r = calibration(validate(hand_log()), "j_read", min_rows=0, resamples=50)
    low, high = r.bins
    assert low.control_rate.point == pytest.approx(_f(Fraction(24, 53)), rel=1e-12)
    assert low.purchase_effect.point == pytest.approx(_f(Fraction(8, 1855)), rel=1e-9)
    assert low.profit_effect.point == pytest.approx(_f(Fraction(-22964, 1855)), rel=1e-12)
    assert high.control_rate.point == pytest.approx(_f(Fraction(5, 31)), rel=1e-12)
    assert high.purchase_effect.point == pytest.approx(_f(Fraction(37, 62)), rel=1e-12)
    assert high.profit_effect.point == pytest.approx(_f(Fraction(547, 31)), rel=1e-12)


def test_hand_log_difference_is_last_minus_first():
    """The high bin minus the low bin, in purchase and in profit, both positive on the hand log."""
    r = calibration(validate(hand_log()), "j_read", min_rows=0, resamples=50)
    assert r.contrast.purchase.point == pytest.approx(_f(Fraction(68139, 115010)), rel=1e-12)
    assert r.contrast.profit.point == pytest.approx(_f(Fraction(1726569, 57505)), rel=1e-12)


def test_hand_log_standard_error_and_decisions_needed():
    """The hand log repeated 8 times clears the 30-row floor in both bins; its delta-method SE,
    detectable difference and decisions needed are the hand-computed ones."""
    r = calibration(validate(hand_log(8)), "j_read", resamples=50)
    assert len(r.bins) == 2
    assert r.contrast.se == pytest.approx(0.152837, abs=1e-6)
    assert r.contrast.detectable == pytest.approx(0.428185, abs=1e-6)
    assert r.contrast.decisions_needed == 84


def _balance_warnings(result) -> int:
    """Return the number of bin-arm balance warnings in a result."""
    return sum(w.count("weighted count") for w in result.warnings)


def test_clean_coin_flips_rarely_raise_the_balance_warning():
    """On coin-flip logs every weighted count is 1 up to sampling noise, about 1/√n per bin, so the
    balance check stays quiet: at most 3 of 200 bin-arm checks at 400 rows and 2 bins, and at most
    10 of 1,000 at 4,000 rows and 10 bins."""
    small = sum(
        _balance_warnings(calibration(validate(two_arm_log(400, seed=s)), "j_shipping", resamples=2)) for s in range(50)
    )
    large = sum(
        _balance_warnings(calibration(validate(two_arm_log(4_000, seed=s)), "j_shipping", bins=10, resamples=2))
        for s in range(50)
    )
    assert small <= 3
    assert large <= 10


@pytest.mark.parametrize(
    "judgment,treatment", [("j_price_is_obstacle", "discount_10"), ("j_shipping_cost_objection", "free_shipping")]
)
def test_example_log_at_ten_bins_has_no_balance_warning(judgment, treatment):
    """The example store gives every arm a propensity of at least 0.1, so at 10 bins no count is off."""
    r = calibration(validate(pd.read_csv(EXAMPLE_LOG)), judgment, treatment, bins=10, resamples=2)
    assert _balance_warnings(r) == 0


def test_an_overcount_points_at_the_logged_propensity():
    """Free shipping given with probability 0.8 but logged as 0.2: its weighted count is far above 1,
    and the warning says so and points at the logged propensity, not at shoppers who could not get it."""
    frame = two_arm_log(4_000, seed=8, propensity=0.8)
    frame["propensity"] = 1 - frame["propensity"]
    r = calibration(validate(frame), "j_shipping", resamples=2)
    over = [w for w in r.warnings if "'free_shipping'" in w and "weighted count" in w]
    assert over and all("above 1" in w and "propensity logged" in w for w in over)
    assert not any("could not get" in w for w in over)
    for b in r.bins:  # each bin's warning prints its own range and the arm's own count, a share of the bin's rows
        prefix = (
            f"bin [{b.lo:.2f}, {b.hi:.2f}]: weighted count of 'free_shipping' is {b.balance['free_shipping']:.2f} "
            "of the bin's rows, above 1 by more than sampling noise;"
        )
        assert any(w.startswith(prefix) for w in over)


def test_a_small_well_measured_gap_is_not_flagged():
    """A coin flip logged as 0.52 and 0.48: counts of about 0.96 and 1.04 on 100,000 rows are far
    beyond sampling noise but under 0.1, too small to matter, so nothing is flagged."""
    frame = two_arm_log(100_000, seed=9)
    frame["propensity"] = np.where(frame["action"] == "free_shipping", 0.52, 0.48)
    r = calibration(validate(frame), "j_shipping", resamples=2)
    assert _balance_warnings(r) == 0


def test_the_control_arm_is_checked_too():
    """No offer given with probability 0.5 but logged as 0.4: the control's weighted count is about
    1.25, and the warning names the control arm and points at the logged propensity."""
    frame = two_arm_log(20_000, seed=10)
    frame.loc[frame["action"] == "no_offer", "propensity"] = 0.4
    r = calibration(validate(frame), "j_shipping", resamples=2)
    control = [w for w in r.warnings if "'no_offer'" in w and "weighted count" in w]
    assert control and all("above 1" in w and "propensity logged" in w for w in control)


def test_clean_logs_with_unequal_arms_rarely_raise_the_balance_warning():
    """Free shipping at 0.9 and no offer at 0.1, logged as given: each arm's count is judged against
    its own noise, about nine times larger for the rare arm, so across 50 logs of 4,000 rows at 10
    bins (about 950 bin-arm checks once sparse bins merge) at most 10 warnings fire."""
    total = sum(
        _balance_warnings(
            calibration(validate(two_arm_log(4_000, seed=s, propensity=0.9)), "j_shipping", bins=10, resamples=2)
        )
        for s in range(50)
    )
    assert total <= 10


def test_a_mislogged_control_count_below_one_names_the_propensity():
    """On the log where free shipping is given at 0.8 and logged at 0.2, no offer is given at 0.2 and
    logged at 0.8: its count is about 0.25, and the warning names the logged propensity as a cause."""
    frame = two_arm_log(4_000, seed=8, propensity=0.8)
    frame["propensity"] = 1 - frame["propensity"]
    r = calibration(validate(frame), "j_shipping", resamples=2)
    under = [w for w in r.warnings if "'no_offer'" in w and "weighted count" in w]
    assert under and all("below 1" in w and "logged propensities are higher" in w for w in under)
    for b in r.bins:  # each bin's warning prints its own range and the control's own count, about 0.25
        assert b.balance["no_offer"] == pytest.approx(0.25, abs=0.05)
        prefix = (
            f"bin [{b.lo:.2f}, {b.hi:.2f}]: weighted count of 'no_offer' is {b.balance['no_offer']:.2f} "
            "of the bin's rows, below 1 by more than sampling noise;"
        )
        assert any(w.startswith(prefix) for w in under)
