"""Synthetic e-commerce experiment data.

Simulates a 50/50 A/B test of a redesigned one-page checkout on an online shop.
The data is generated with known ground truth so the analysis can be validated:

* ``users``  - one row per user: assignment, segment attributes, pre-period spend
* ``orders`` - one row per order placed during the 14-day experiment window

Ground truth built into the simulation:
* The new checkout lifts conversion, more for mobile and new users.
* A novelty effect: the lift is larger in the first days and decays.
* Pre-period spend is strongly correlated with in-experiment revenue,
  which is what makes CUPED variance reduction work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT_START = pd.Timestamp("2026-10-01")
EXPERIMENT_DAYS = 14


@dataclass(frozen=True)
class SimConfig:
    n_users: int = 120_000
    seed: int = 42
    base_conversion: float = 0.085
    # Relative lift on conversion odds, by segment (ground truth)
    lift_desktop: float = 0.04
    lift_mobile: float = 0.14
    extra_lift_new_users: float = 0.06
    novelty_boost: float = 0.45  # extra lift on day 0, decays exponentially
    novelty_halflife_days: float = 2.0


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def simulate(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_users

    users = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "variant": rng.choice(["control", "treatment"], size=n),
            "device": rng.choice(["desktop", "mobile", "tablet"], size=n, p=[0.38, 0.55, 0.07]),
            "country": rng.choice(["UK", "DE", "FR", "NL", "IE"], size=n, p=[0.45, 0.2, 0.17, 0.1, 0.08]),
            "is_new_user": rng.random(n) < 0.35,
            "first_seen_day": rng.integers(0, EXPERIMENT_DAYS, size=n),
        }
    )

    # Latent purchasing propensity drives both pre-period and in-experiment behaviour.
    # Pre-period spend is simulated with the same process over the 28 days before the test,
    # which is how a real CUPED covariate behaves. New users have no history.
    propensity = rng.normal(0, 1.3, n) - 0.6 * users["is_new_user"].to_numpy()
    pre_conv = rng.random(n) < _sigmoid(_logit(cfg.base_conversion) + np.log(2.0) - 0.35 + propensity)
    pre_k = np.where(pre_conv, 1 + rng.poisson(0.3 + 0.35 * np.clip(propensity, 0, None)), 0)
    pre_spend = np.array([rng.lognormal(3.6 + 0.35 * p, 0.45, k).sum() if k else 0.0 for k, p in zip(pre_k, propensity)])
    users["pre_period_spend"] = np.where(users["is_new_user"], 0.0, np.round(pre_spend, 2))

    # Conversion probability
    device_effect = users["device"].map({"desktop": 0.15, "mobile": -0.2, "tablet": 0.0}).to_numpy()
    base_logit = _logit(cfg.base_conversion) - 0.35 + propensity + device_effect

    treated = (users["variant"] == "treatment").to_numpy()
    is_mobile = users["device"].isin(["mobile", "tablet"]).to_numpy()
    rel_lift = np.where(is_mobile, cfg.lift_mobile, cfg.lift_desktop)
    rel_lift = rel_lift + cfg.extra_lift_new_users * users["is_new_user"].to_numpy()
    day = users["first_seen_day"].to_numpy()
    novelty = cfg.novelty_boost * 0.5 ** (day / cfg.novelty_halflife_days)
    rel_lift = rel_lift + novelty
    logit = base_logit + treated * np.log1p(rel_lift)
    p_convert = _sigmoid(logit)

    converted = rng.random(n) < p_convert
    n_orders = np.where(converted, 1 + rng.poisson(0.3 + 0.35 * np.clip(propensity, 0, None)), 0)

    rows = []
    order_id = 1
    for uid, k, prop, d in zip(users["user_id"], n_orders, propensity, day):
        for _ in range(k):
            amount = round(float(rng.lognormal(3.6 + 0.35 * prop, 0.45)), 2)
            offset_days = int(rng.integers(d, EXPERIMENT_DAYS))
            ts = EXPERIMENT_START + pd.Timedelta(days=offset_days, seconds=int(rng.integers(0, 86_400)))
            rows.append((order_id, uid, ts, amount))
            order_id += 1

    orders = pd.DataFrame(rows, columns=["order_id", "user_id", "order_ts", "amount_gbp"])
    users["first_seen_date"] = EXPERIMENT_START + pd.to_timedelta(users["first_seen_day"], unit="D")
    users = users.drop(columns="first_seen_day")
    return users, orders


def write(out_dir: str | Path = "data", cfg: SimConfig | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    users, orders = simulate(cfg)
    users.to_csv(out / "users.csv", index=False)
    orders.to_csv(out / "orders.csv", index=False)
    print(f"Wrote {len(users):,} users and {len(orders):,} orders to {out}/")


if __name__ == "__main__":
    write()
