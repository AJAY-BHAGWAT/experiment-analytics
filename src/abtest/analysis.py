"""End-to-end experiment readout: python -m abtest.analysis

Generates data (if missing), runs the SQL models, performs every check and test,
and writes figures plus a machine-readable summary to ``reports/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data, stats, uplift, warehouse

ROOT = warehouse.ROOT
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

C_CONTROL, C_TREAT, C_GREY = "#5B6770", "#2A7DE1", "#B8C0C7"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def run(data_dir: Path = ROOT / "data") -> dict:
    if not (data_dir / "users.csv").exists():
        data.write(data_dir)
    FIGS.mkdir(parents=True, exist_ok=True)

    con = warehouse.connect(data_dir)
    df = con.execute("SELECT * FROM user_metrics").df()
    daily = warehouse.query(con, "daily_conversion.sql")
    c, t = df[df.variant == "control"], df[df.variant == "treatment"]

    out: dict = {"n_users": int(len(df)), "n_control": int(len(c)), "n_treatment": int(len(t))}

    # 1. Trust checks ---------------------------------------------------------
    out["srm_p_value"] = stats.srm_check(len(c), len(t))
    out["pre_period_balance"] = stats.welch_ttest(c.pre_period_spend, t.pre_period_spend, metric="pre_period_spend").to_dict()

    # Novelty: compare users who entered in week 1 vs week 2
    wk = df.assign(week=np.where(pd.to_datetime(df.first_seen_date) < data.EXPERIMENT_START + pd.Timedelta(days=7), 1, 2))
    out["lift_by_entry_week"] = {}
    for w, g in wk.groupby("week"):
        gc, gt = g[g.variant == "control"], g[g.variant == "treatment"]
        out["lift_by_entry_week"][f"week_{w}"] = stats.two_proportion_ztest(gc.converted.sum(), len(gc), gt.converted.sum(), len(gt)).to_dict()

    # 2. Primary metric: conversion -------------------------------------------
    conv = stats.two_proportion_ztest(c.converted.sum(), len(c), t.converted.sum(), len(t))
    out["conversion"] = conv.to_dict()

    # 3. Revenue per user: plain vs CUPED -------------------------------------
    rpu = stats.welch_ttest(c.revenue_gbp, t.revenue_gbp, metric="revenue_per_user")
    rpu_cuped, var_red = stats.cuped_ttest(c.revenue_gbp, c.pre_period_spend, t.revenue_gbp, t.pre_period_spend, metric="revenue_per_user")
    out["revenue_per_user"] = rpu.to_dict()
    out["revenue_per_user_cuped"] = rpu_cuped.to_dict()
    out["cuped_variance_reduction"] = var_red

    # 4. Guardrail / ratio metric: average order value ------------------------
    aov_lift, aov_lo, aov_hi = stats.bootstrap_ratio_ci(c.revenue_gbp, c.n_orders, t.revenue_gbp, t.n_orders)
    out["aov"] = {"rel_lift": aov_lift, "ci_low": aov_lo, "ci_high": aov_hi}

    # 5. Power: was the test big enough? --------------------------------------
    base = conv.control_mean
    out["sample_size_per_arm_for_5pct_mde"] = stats.sample_size_proportion(base, 0.05)
    out["sample_size_per_arm_for_10pct_mde"] = stats.sample_size_proportion(base, 0.10)

    # 6. Heterogeneous effects ------------------------------------------------
    seg = uplift.segment_effects(df, ["device"])
    seg_new = uplift.segment_effects(df, ["is_new_user"])
    seg_country = uplift.segment_effects(df, ["country"])
    out["segments_device"] = seg.to_dict("records")
    out["segments_new_user"] = seg_new.to_dict("records")
    out["segments_country"] = seg_country.to_dict("records")

    test, deciles = uplift.t_learner(df)
    qini = uplift.qini_curve(test)
    out["uplift_deciles"] = deciles.to_dict("records")
    top3 = deciles.loc[deciles.decile <= 3, "observed_uplift"].mean()
    bottom3 = deciles.loc[deciles.decile >= 8, "observed_uplift"].mean()
    out["uplift_top30_vs_bottom30"] = {"top30_observed": float(top3), "bottom30_observed": float(bottom3)}
    out["qini_coefficient"] = uplift.qini_coefficient(qini)
    out["deciles_with_positive_uplift"] = int((deciles.observed_uplift > 0).sum())

    # Figures -----------------------------------------------------------------
    _fig_conversion(conv)
    _fig_cuped(rpu, rpu_cuped, var_red)
    _fig_daily(daily)
    _fig_segments(
        pd.concat([seg.assign(group="device", label=seg.device), seg_new.assign(group="user type", label=np.where(seg_new.is_new_user, "new", "returning"))])
    )
    _fig_uplift(deciles, qini)

    (REPORTS / "results.json").write_text(json.dumps(out, indent=2, default=_json_default))
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(type(o))


# --------------------------------------------------------------------------- #
def _fig_conversion(r: stats.TestResult) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    vals = [r.control_mean * 100, r.treatment_mean * 100]
    ax.bar(["Control\n(current checkout)", "Treatment\n(one-page checkout)"], vals, color=[C_CONTROL, C_TREAT], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Conversion rate (%)")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title(f"Conversion lift {r.rel_lift:+.1%} (p = {r.p_value:.1e})", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGS / "conversion.png")
    plt.close(fig)


def _fig_cuped(plain: stats.TestResult, cuped: stats.TestResult, red: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (r, col, _label) in enumerate([(plain, C_GREY, "Standard t-test"), (cuped, C_TREAT, "CUPED-adjusted")]):
        ax.errorbar(r.abs_diff, i, xerr=[[r.abs_diff - r.ci_low], [r.ci_high - r.abs_diff]], fmt="o", color=col, capsize=6, lw=2.5, ms=8)
        ptxt = "p < 0.001" if r.p_value < 0.001 else f"p = {r.p_value:.3f}"
        ax.text(r.ci_high + 0.02, i, f"  {ptxt}, CI width £{r.ci_high - r.ci_low:.2f}", va="center")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks([0, 1], ["Standard t-test", "CUPED-adjusted"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Difference in revenue per user (£), 95% CI")
    ax.set_title(f"CUPED cuts variance by {red:.0%} and narrows the interval", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "cuped.png")
    plt.close(fig)


def _fig_daily(daily: pd.DataFrame) -> None:
    p = daily.pivot(index="cohort_date", columns="variant", values=["conversion_rate", "users"])
    pc, pt = p["conversion_rate"].control, p["conversion_rate"].treatment
    nc, nt = p["users"].control, p["users"].treatment
    diff = (pt - pc) * 100
    se = np.sqrt(pc * (1 - pc) / nc + pt * (1 - pt) / nt) * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.errorbar(diff.index, diff.values, yerr=1.96 * se.values, fmt="o", color=C_TREAT, ecolor=C_GREY, capsize=3)
    ax.plot(diff.index, diff.rolling(3, center=True, min_periods=1).mean(), color=C_TREAT, lw=1.5, alpha=0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Conversion difference (pp)")
    ax.set_title("Lift by entry day: early cohorts react more (novelty effect)", loc="left", fontsize=11)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGS / "novelty.png")
    plt.close(fig)


def _fig_segments(seg: pd.DataFrame) -> None:
    seg = seg.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(len(seg))[::-1]
    for yi, (_, r) in zip(y, seg.iterrows()):
        col = C_TREAT if r.significant_fdr else C_GREY
        ax.errorbar(r.abs_diff * 100, yi, xerr=[[(r.abs_diff - r.ci_low) * 100], [(r.ci_high - r.abs_diff) * 100]], fmt="o", color=col, capsize=4, lw=2)
    ax.set_yticks(y, [f"{g}: {lab}" for g, lab in zip(seg.group, seg.label)])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Conversion difference (percentage points), 95% CI")
    ax.set_title("Effect by segment (blue = significant after FDR correction)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "segments.png")
    plt.close(fig)


def _fig_uplift(dec: pd.DataFrame, qini: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    a1.bar(dec.decile, dec.observed_uplift * 100, color=C_TREAT, alpha=0.85, label="observed")
    a1.plot(dec.decile, dec.predicted_uplift * 100, "o-", color="black", label="predicted")
    a1.set_xlabel("Decile of predicted uplift (1 = highest)")
    a1.set_ylabel("Uplift (pp)")
    a1.set_xticks(dec.decile)
    a1.legend(frameon=False)
    a1.set_title("Observed lift is positive across predicted-uplift deciles", loc="left", fontsize=11)
    a2.plot(qini.fraction_targeted * 100, qini.incremental_conversions, color=C_TREAT, label="model targeting")
    a2.plot(qini.fraction_targeted * 100, qini.random, "--", color=C_GREY, label="random targeting")
    a2.set_xlabel("% of users targeted")
    a2.set_ylabel("Incremental conversions")
    a2.legend(frameon=False)
    a2.set_title("Qini curve: targeting adds little over shipping to all", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "uplift.png")
    plt.close(fig)


if __name__ == "__main__":
    res = run()
    c = res["conversion"]
    print(f"SRM p-value: {res['srm_p_value']:.3f}")
    print(f"Conversion: {c['control_mean']:.4f} -> {c['treatment_mean']:.4f} ({c['rel_lift']:+.2%}, p={c['p_value']:.2e})")
    print(f"CUPED variance reduction: {res['cuped_variance_reduction']:.1%}")
    print(f"Qini coefficient: {res['qini_coefficient']:.3f}; deciles with positive lift: {res['deciles_with_positive_uplift']}/10")
    print(f"Figures and results.json written to {REPORTS}/")
