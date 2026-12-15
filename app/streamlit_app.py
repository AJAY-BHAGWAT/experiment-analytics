"""Interactive experiment readout.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abtest import data, stats, warehouse  # noqa: E402

st.set_page_config(page_title="Checkout A/B test readout", page_icon="📊", layout="wide")
BLUE, GREY = "#2A7DE1", "#5B6770"


@st.cache_data
def load() -> pd.DataFrame:
    data_dir = warehouse.ROOT / "data"
    if not (data_dir / "users.csv").exists():
        data.write(data_dir)
    return warehouse.user_metrics(data_dir)


df = load()

st.title("One-page checkout: A/B test readout")
st.caption("120k users · 14 days · 50/50 split · synthetic data with known ground truth")

# ---------------------------------------------------------------- sidebar filters
with st.sidebar:
    st.header("Filters")
    devices = st.multiselect("Device", sorted(df.device.unique()), default=sorted(df.device.unique()))
    countries = st.multiselect("Country", sorted(df.country.unique()), default=sorted(df.country.unique()))
    user_type = st.radio("User type", ["All", "New", "Returning"], horizontal=True)
    use_cuped = st.toggle("Apply CUPED to revenue", value=True)
    alpha = st.select_slider("Significance level (α)", [0.01, 0.05, 0.10], value=0.05)

f = df[df.device.isin(devices) & df.country.isin(countries)]
if user_type != "All":
    f = f[f.is_new_user == (user_type == "New")]
c, t = f[f.variant == "control"], f[f.variant == "treatment"]

if len(c) < 100 or len(t) < 100:
    st.warning("Too few users in this slice for a reliable readout. Widen the filters.")
    st.stop()

# ---------------------------------------------------------------- trust checks
srm_p = stats.srm_check(len(c), len(t))
if srm_p < 0.001:
    st.error(f"Sample ratio mismatch (p = {srm_p:.1e}). Assignment looks broken, so don't trust the results below.")
else:
    st.success(f"Sample ratio check passed: {len(c):,} control vs {len(t):,} treatment (p = {srm_p:.2f})")

# ---------------------------------------------------------------- headline metrics
conv = stats.two_proportion_ztest(c.converted.sum(), len(c), t.converted.sum(), len(t), alpha=alpha)
if use_cuped:
    rpu, red = stats.cuped_ttest(c.revenue_gbp, c.pre_period_spend, t.revenue_gbp, t.pre_period_spend, alpha=alpha)
else:
    rpu, red = stats.welch_ttest(c.revenue_gbp, t.revenue_gbp, alpha=alpha), 0.0
aov, aov_lo, aov_hi = stats.bootstrap_ratio_ci(c.revenue_gbp, c.n_orders, t.revenue_gbp, t.n_orders, n_boot=500, alpha=alpha)


def verdict(p: float) -> str:
    return "✅ significant" if p < alpha else "➖ not significant"


k1, k2, k3 = st.columns(3)
k1.metric("Conversion rate", f"{conv.treatment_mean:.2%}", f"{conv.rel_lift:+.1%} vs control")
k1.caption(f"{1 - alpha:.0%} CI: {conv.ci_low * 100:+.2f} to {conv.ci_high * 100:+.2f} pp · p = {conv.p_value:.1e} · {verdict(conv.p_value)}")
k2.metric("Revenue per user", f"£{rpu.treatment_mean:.2f}", f"{rpu.rel_lift:+.1%} vs control")
k2.caption(f"CI: £{rpu.ci_low:+.2f} to £{rpu.ci_high:+.2f} · p = {rpu.p_value:.1e}" + (f" · CUPED −{red:.0%} variance" if use_cuped else ""))
k3.metric("Average order value (guardrail)", f"{aov:+.1%}", "lift", delta_color="off")
k3.caption(f"Bootstrap CI: {aov_lo:+.1%} to {aov_hi:+.1%} · " + ("no evidence of harm" if aov_lo < 0 < aov_hi or aov_lo > 0 else "⚠️ possible harm"))

# ---------------------------------------------------------------- charts
left, right = st.columns(2)

with left:
    st.subheader("Lift by entry day")
    g = f.groupby([pd.to_datetime(f.first_seen_date).dt.date, "variant"]).converted.agg(["mean", "count"]).unstack()
    diff = (g["mean"].treatment - g["mean"].control) * 100
    se = (
        np.sqrt(g["mean"].control * (1 - g["mean"].control) / g["count"].control + g["mean"].treatment * (1 - g["mean"].treatment) / g["count"].treatment) * 100
    )
    fig = go.Figure(go.Scatter(x=diff.index, y=diff, mode="markers+lines", marker_color=BLUE, error_y=dict(type="data", array=1.96 * se, color="#B8C0C7")))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(yaxis_title="Conversion difference (pp)", height=340, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("A declining trend points to a novelty effect: early lift overstates the long-run impact.")

with right:
    st.subheader("Effect by segment")
    seg_by = st.selectbox("Split by", ["device", "country", "is_new_user"], label_visibility="collapsed")
    rows = []
    for key, gg in f.groupby(seg_by):
        gc, gt = gg[gg.variant == "control"], gg[gg.variant == "treatment"]
        if min(len(gc), len(gt)) < 200:
            continue
        r = stats.two_proportion_ztest(gc.converted.sum(), len(gc), gt.converted.sum(), len(gt), alpha=alpha)
        rows.append({"segment": str(key), "diff": r.abs_diff * 100, "lo": r.ci_low * 100, "hi": r.ci_high * 100, "p": r.p_value})
    seg = pd.DataFrame(rows)
    if not seg.empty:
        seg["sig"] = stats.benjamini_hochberg(seg.p, q=alpha)
        fig = go.Figure(
            go.Scatter(
                x=seg["diff"],
                y=seg.segment,
                mode="markers",
                marker=dict(size=11, color=np.where(seg.sig, BLUE, "#B8C0C7")),
                error_x=dict(type="data", symmetric=False, array=seg.hi - seg["diff"], arrayminus=seg["diff"] - seg.lo),
            )
        )
        fig.add_vline(x=0, line_color="black", line_width=1)
        fig.update_layout(xaxis_title="Conversion difference (pp)", height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Blue = significant after Benjamini-Hochberg correction for multiple comparisons.")

# ---------------------------------------------------------------- planner
with st.expander("Plan the next test: sample size calculator"):
    a, b = st.columns(2)
    base = a.number_input("Baseline conversion", 0.005, 0.9, float(round(conv.control_mean, 4)), step=0.005, format="%.3f")
    mde = b.number_input("Minimum detectable relative lift", 0.01, 1.0, 0.05, step=0.01, format="%.2f")
    n = stats.sample_size_proportion(base, mde, alpha=alpha)
    st.write(f"**{n:,} users per variant** ({2 * n:,} total) for 80% power at α = {alpha}.")
