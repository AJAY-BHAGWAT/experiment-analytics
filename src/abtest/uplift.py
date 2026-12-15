"""Heterogeneous treatment effects: who benefits most from the new checkout?

Uses a T-learner (one model per variant) to estimate each user's conditional
average treatment effect (CATE) on conversion, then validates it with an uplift
curve on held-out users. Segment-level effects are also estimated directly and
corrected for multiple comparisons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .stats import benjamini_hochberg, two_proportion_ztest

FEATURES = ["device", "country", "is_new_user", "pre_period_spend"]


def _design(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.get_dummies(df[FEATURES], columns=["device", "country"], dtype=float)
    X["is_new_user"] = X["is_new_user"].astype(float)
    X["log_pre_spend"] = np.log1p(X.pop("pre_period_spend"))
    return X


def segment_effects(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Conversion lift per segment with Benjamini-Hochberg-adjusted significance."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        c = g[g.variant == "control"]
        t = g[g.variant == "treatment"]
        if len(c) < 200 or len(t) < 200:
            continue
        r = two_proportion_ztest(c.converted.sum(), len(c), t.converted.sum(), len(t))
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "users": len(g), **{k: v for k, v in r.to_dict().items() if k not in ("metric", "method", "significant")}})
    out = pd.DataFrame(rows)
    out["significant_fdr"] = benjamini_hochberg(out["p_value"].to_numpy())
    return out.sort_values("abs_diff", ascending=False).reset_index(drop=True)


def _model(kind: str, seed: int):
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=1500, l2_regularization=1.0, random_state=seed
        )
    return LogisticRegression(max_iter=2000)


def t_learner(df: pd.DataFrame, seed: int = 0, kind: str = "logistic") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a T-learner; return (held-out users with predicted uplift, uplift-by-decile table).

    ``kind`` is "logistic" (low variance, the default) or "gbm" (gradient boosting, more flexible).
    """
    X = _design(df)
    y = df["converted"].to_numpy()
    w = (df["variant"] == "treatment").to_numpy()
    X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(X, y, w, test_size=0.4, random_state=seed, stratify=w)

    m_c = _model(kind, seed).fit(X_tr[~w_tr], y_tr[~w_tr])
    m_t = _model(kind, seed).fit(X_tr[w_tr], y_tr[w_tr])

    uplift = m_t.predict_proba(X_te)[:, 1] - m_c.predict_proba(X_te)[:, 1]
    test = pd.DataFrame({"pred_uplift": uplift, "converted": y_te, "treated": w_te}, index=X_te.index)

    # Observed uplift by predicted-uplift decile: if the model works, top deciles show the biggest real lift
    test["decile"] = pd.qcut(test["pred_uplift"].rank(method="first"), 10, labels=False)
    test["decile"] = 10 - test["decile"]  # 1 = highest predicted uplift
    dec = (
        test.groupby("decile")
        .apply(
            lambda g: pd.Series(
                {
                    "predicted_uplift": g.pred_uplift.mean(),
                    "observed_uplift": g.loc[g.treated, "converted"].mean() - g.loc[~g.treated, "converted"].mean(),
                    "users": len(g),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return test, dec


def qini_curve(test: pd.DataFrame) -> pd.DataFrame:
    """Cumulative incremental conversions when targeting users in order of predicted uplift."""
    d = test.sort_values("pred_uplift", ascending=False).reset_index(drop=True)
    n_t = d.treated.cumsum()
    n_c = (~d.treated).cumsum()
    y_t = (d.converted * d.treated).cumsum()
    y_c = (d.converted * ~d.treated).cumsum()
    incr = y_t - y_c * (n_t / n_c.replace(0, np.nan))
    frac = (np.arange(len(d)) + 1) / len(d)
    curve = pd.DataFrame({"fraction_targeted": frac, "incremental_conversions": incr.fillna(0).to_numpy()})
    curve["random"] = curve["fraction_targeted"] * curve["incremental_conversions"].iloc[-1]
    return curve


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the model's Qini curve and random targeting, normalised by total incremental conversions."""
    gap = curve["incremental_conversions"] - curve["random"]
    return float(gap.mean() / abs(curve["incremental_conversions"].iloc[-1]))
