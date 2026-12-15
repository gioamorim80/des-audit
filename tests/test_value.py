"""Off-policy value of deciding with the judgments."""

import importlib

import numpy as np
import pytest

from des_audit.log import validate
from des_audit.value import split, value

from logs import confounded_log, routing_log


@pytest.fixture(scope="module")
def result():
    """Value of each judgment and of both together, on a log where j_signal routes the offer."""
    return value(validate(routing_log()), ["j_signal", "j_noise"], joint=True, resamples=300)


def test_the_judgment_that_routes_the_offer_is_worth_something(result):
    """Deciding with j_signal beats the context alone, by both estimators."""
    signal = next(r for r in result.rows if r.name == "ctx + j_signal")
    assert signal.dr_diff.lo > 0 and signal.ipw_diff.lo > 0


def test_a_noise_judgment_is_not(result):
    """Deciding with j_noise cannot be told from the context alone."""
    noise = next(r for r in result.rows if r.name == "ctx + j_noise")
    assert noise.dr_diff.lo < 0 < noise.dr_diff.hi


def test_the_joint_policy_is_last(result):
    """With joint the last row uses every judgment."""
    assert result.rows[-1].name == "ctx + all 2 judgments"
    assert result.rows[-1].dr_diff.lo > 0


def test_split_keeps_clusters_whole():
    """No cluster is on both sides of the split."""
    clusters = np.random.default_rng(0).integers(0, 50, 1000)
    fit, held = split(1000, 0.5, 0, clusters)
    assert not set(clusters[fit]) & set(clusters[held])
    assert len(fit) + len(held) == 1000


def test_rows_missing_a_judgment_in_use_are_dropped():
    """A missing j_noise drops the row only when j_noise is used."""
    frame = routing_log(4_000)
    frame.loc[:99, "j_noise"] = np.nan
    log = validate(frame)
    assert value(log, ["j_signal"], resamples=20).dropped == 0
    assert value(log, ["j_noise"], resamples=20).dropped == 100


def test_nothing_asked_is_refused():
    """value needs judgments or joint."""
    with pytest.raises(ValueError, match="needs judgments"):
        value(validate(routing_log(1_000)), [])


def test_value_weights_by_the_logged_propensity():
    """Propensities confounded with reward: the constant policy that always offers 10% off is
    valued by self-normalized IPW and by DR over the held-out rows, both near the true 9 (the plain
    mean of the offered rows is about 12)."""
    frame = confounded_log()
    result = value(validate(frame), ["j_flat"], resamples=20)
    assert result.base.arm_shares["discount_10"] == 1.0
    fit, held = split(len(frame), 0.5, 0, None)
    offered = frame["action"].to_numpy() == "discount_10"
    w, r = 1.0 / frame["propensity"].to_numpy(), frame["revenue"].to_numpy()
    h = held[offered[held]]
    assert result.base.ipw == pytest.approx((w[h] * r[h]).sum() / w[h].sum(), rel=1e-9)
    q = r[fit[offered[fit]]].mean()  # a ridge on constant inputs predicts the fit side's mean
    dr = q + (offered[held] * w[held] * (r[held] - q)).sum() / len(held)
    assert result.base.dr == pytest.approx(dr, rel=1e-9)
    assert abs(result.base.ipw - 9.0) < 0.3 and abs(result.base.dr - 9.0) < 0.3


def test_policies_are_fit_only_on_the_fit_side(monkeypatch):
    """Every row a policy is fit on comes from the fit side of the split, never the held-out side."""
    # The package exports the function `value`, which shadows the module of the same name.
    value_module = importlib.import_module("des_audit.value")

    seen: list[np.ndarray] = []
    real_ridge = value_module.ridge

    def recording(x, y, lam=1.0):
        seen.append(np.asarray(x)[:, position].copy())
        return real_ridge(x, y, lam)

    frame = routing_log(4_000).assign(ctx_row=np.arange(4_000, dtype=float))
    log = validate(frame)
    position = list(log.ctx_columns).index("ctx_row")
    monkeypatch.setattr(value_module, "ridge", recording)
    value(log, ["j_signal"], holdout=0.3, resamples=20)
    fit, held = split(log.n, 0.3, 0, None)
    rows = log.frame["ctx_row"].to_numpy()
    used = set(np.concatenate(seen).tolist())
    assert used <= set(rows[fit].tolist())
    assert not used & set(rows[held].tolist())
