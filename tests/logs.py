"""Small decision logs with a known truth, for the tests."""

import numpy as np
import pandas as pd


def two_arm_log(
    n: int = 40_000, seed: int = 0, low: float = 0.02, high: float = 0.06, base: float = 0.15, propensity: float = 0.5
) -> pd.DataFrame:
    """Return a randomized log: free shipping with a constant ``propensity``, a judgment uniform on
    [0, 1], and an offer effect of ``low`` below 0.5 and ``high`` at or above it."""
    rng = np.random.default_rng(seed)
    j = np.round(rng.random(n), 2)
    treated = rng.random(n) < propensity
    p = base + np.where(treated, np.where(j >= 0.5, high, low), 0.0)
    bought = rng.random(n) < p
    return pd.DataFrame(
        {
            "decision_id": np.arange(n),
            "action": np.where(treated, "free_shipping", "no_offer"),
            "propensity": np.where(treated, propensity, 1 - propensity),
            "outcome": bought.astype(int),
            "revenue": 50.0 * bought,
            "cost": 8.0 * (bought & treated),
            "ctx_pages": rng.integers(0, 10, n),
            "j_shipping": j,
            "j_noise": np.round(rng.random(n), 2),
        }
    )


def routing_log(n: int = 20_000, seed: int = 1) -> pd.DataFrame:
    """Return a three-arm log, each arm with probability 1/3, where ``j_signal`` decides which offer
    pays: above 0.5 10% off adds 30 points of purchase probability, below it free shipping does.
    ``j_noise`` means nothing and the context says nothing about which offer pays."""
    rng = np.random.default_rng(seed)
    j = rng.random(n)
    arm = rng.integers(0, 3, n)
    p = 0.1 + np.where(arm == 1, 0.3 * (j >= 0.5), 0.0) + np.where(arm == 2, 0.3 * (j < 0.5), 0.0)
    bought = rng.random(n) < p
    return pd.DataFrame(
        {
            "decision_id": np.arange(n),
            "shopper_id": rng.integers(0, n // 2, n),
            "action": np.array(["no_offer", "discount_10", "free_shipping"])[arm],
            "propensity": np.full(n, 1 / 3),
            "outcome": bought.astype(int),
            "revenue": 50.0 * bought,
            "cost": np.where(arm == 1, 5.0, np.where(arm == 2, 8.0, 0.0)) * bought,
            "ctx_pages": rng.integers(0, 10, n),
            "j_signal": j,
            "j_noise": rng.random(n),
        }
    )


# (arm, propensity, judgment, outcome, revenue, cost): five rows per bin and arm, propensities that
# vary within each cell, and 0.50 exactly so it must land in the high bin.
HAND_ROWS = [
    ("no_offer", 0.5, 0.00, 1, 40, 0),
    ("no_offer", 0.5, 0.10, 0, 0, 0),
    ("no_offer", 0.25, 0.20, 0, 0, 0),
    ("no_offer", 0.25, 0.30, 1, 60, 0),
    ("no_offer", 0.8, 0.49, 0, 0, 0),
    ("free_shipping", 0.5, 0.05, 1, 50, 8),
    ("free_shipping", 0.75, 0.15, 1, 30, 8),
    ("free_shipping", 0.75, 0.25, 0, 0, 0),
    ("free_shipping", 0.2, 0.35, 0, 0, 0),
    ("free_shipping", 0.5, 0.45, 1, 20, 8),
    ("no_offer", 0.4, 0.50, 0, 0, 0),
    ("no_offer", 0.4, 0.60, 0, 0, 0),
    ("no_offer", 0.6, 0.70, 1, 70, 0),
    ("no_offer", 0.6, 0.80, 0, 0, 0),
    ("no_offer", 0.5, 1.00, 0, 0, 0),
    ("free_shipping", 0.6, 0.50, 1, 30, 8),
    ("free_shipping", 0.6, 0.65, 1, 40, 8),
    ("free_shipping", 0.4, 0.75, 1, 50, 8),
    ("free_shipping", 0.4, 0.90, 0, 0, 0),
    ("free_shipping", 0.5, 1.00, 1, 60, 8),
]


def hand_log(reps: int = 1) -> pd.DataFrame:
    """Return the 20-row log whose per-bin numbers were computed by hand with exact fractions,
    repeated ``reps`` times. Self-normalized IPW means do not change under repetition."""
    rows = HAND_ROWS * reps
    return pd.DataFrame(
        {
            "decision_id": [f"d{k}" for k in range(len(rows))],
            "action": [r[0] for r in rows],
            "propensity": [r[1] for r in rows],
            "outcome": [r[3] for r in rows],
            "revenue": [float(r[4]) for r in rows],
            "cost": [float(r[5]) for r in rows],
            "ctx_x": [k % 3 for k in range(len(rows))],
            "j_read": [r[2] for r in rows],
        }
    )


def confounded_log(n: int = 8_000, seed: int = 11) -> pd.DataFrame:
    """Return a two-arm log where a hidden type sets both the reward and the chance of the offer.

    Half the shoppers are high-value (reward 10 more). They get 10% off with probability 0.8, the
    rest with 0.2, and the logged propensity is the probability of the arm taken. 10% off adds 4
    to everyone's reward, so always offering it is worth 0.5 × 10 + 4 = 9 per decision, while the
    plain mean of the offered rows is 0.8 × 10 + 4 = 12. The context and the judgment are
    constant, so every policy fit on them is the same constant policy.
    """
    rng = np.random.default_rng(seed)
    high = rng.random(n) < 0.5
    p_offer = np.where(high, 0.8, 0.2)
    offered = rng.random(n) < p_offer
    reward = 10.0 * high + 4.0 * offered
    return pd.DataFrame(
        {
            "decision_id": np.arange(n),
            "action": np.where(offered, "discount_10", "no_offer"),
            "propensity": np.where(offered, p_offer, 1 - p_offer),
            "outcome": (reward > 0).astype(int),
            "revenue": reward,
            "cost": np.zeros(n),
            "ctx_const": np.ones(n),
            "j_flat": np.full(n, 0.5),
        }
    )
