# Checkout Redesign A/B Test: From Raw Events to a Ship Decision

[![CI](https://github.com/AJAY-BHAGWAT/experiment-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/AJAY-BHAGWAT/experiment-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![SQL](https://img.shields.io/badge/SQL-DuckDB-yellow)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end product analytics case study. It analyses an A/B test of a new one-page checkout for an online shop with 120,000 users over 14 days, and ends in a clear business recommendation.

The project covers the whole workflow a product data scientist owns: **SQL metric modelling → trust checks → hypothesis testing → variance reduction (CUPED) → heterogeneous effects and uplift modelling → an interactive readout for stakeholders.**

> **Why synthetic data?** The data is simulated with *known ground truth* (planted segment effects, a novelty effect, a realistic pre-period covariate). So I can show that the methods **recover the true effects**, which a public dataset can't prove. See [What the analysis recovered](#what-the-analysis-recovered).

---

## TL;DR: the recommendation

| | |
|---|---|
| **Decision** | ✅ **Ship the one-page checkout to all users** |
| **Conversion** | 8.60% → 10.34% (**+20.2% relative**, +1.74 pp, 95% CI +1.41 to +2.07 pp, p < 10⁻²⁰) |
| **Revenue per user** | £10.75 → £12.50 (**+16.4%**), CUPED-adjusted CI +£1.05 to +£2.14 |
| **Expected long-run lift** | ~**+15%**, not +20%. Part of the headline is a novelty effect that fades. |
| **Guardrail: order value** | −2.1% (CI −4.4% to +0.2%). Not significant, but **monitor it after launch**. |
| **Targeting?** | Not needed. Every segment and every uplift decile benefits. |

---

## 1. Can we trust the experiment?

Before looking at any result, check that randomisation worked.

| Check | Result | Verdict |
|---|---|---|
| Sample ratio mismatch (χ²) | 59,874 vs 60,126, p = 0.47 | ✅ Split is as designed |
| Pre-period spend balance | £13.26 vs £13.81, p = 0.08 | ✅ No significant pre-existing difference (and CUPED adjusts for it anyway) |
| Power | 17,431 users/arm needed for a 10% MDE; we have ~60k | ✅ Well powered |

## 2. Primary metric: conversion

![Conversion](reports/figures/conversion.png)

Two-proportion z-test: **+1.74 pp** (95% CI 1.41 to 2.07 pp).

## 3. Revenue per user, with CUPED variance reduction

Revenue is noisy and skewed, so I used **CUPED** (Controlled-experiment Using Pre-Experiment Data, the method used at Microsoft, Netflix and Booking). It uses each user's 28-day pre-period spend to remove variance that has nothing to do with the treatment.

![CUPED](reports/figures/cuped.png)

CUPED cut variance by **10.4%**. That gives the same precision as running the test with about 11% more traffic, at no cost. The gain is modest because 35% of users are new and have no history. With logged-in, repeat-heavy products, reductions of 30–50% are common.

Average order value is a **ratio metric** (revenue / orders), so a plain t-test is wrong. I used a **bootstrap that resamples users** (the randomisation unit) to get a valid interval.

## 4. Is the effect real, or partly novelty?

![Novelty](reports/figures/novelty.png)

Users who entered in **week 1 converted +25.6%** better on the new checkout. Users who entered in **week 2 converted only +14.7%** better. The early lift is inflated by novelty. Forecasts should use **~+15%**, not the +20% headline. In a real setting I'd recommend extending the test or running a holdback group.

## 5. Who benefits? Segments and uplift modelling

![Segments](reports/figures/segments.png)

Segment effects use **Benjamini-Hochberg FDR correction**, because testing many segments inflates false positives. All segments are significant: tablet +38%, mobile +23%, desktop +15%; new users +28%, returning +18%. All 5 countries are also positive and significant.

To check for users who might be *harmed*, I trained a **T-learner** (separate conversion models for control and treatment). It estimates each user's individual treatment effect, evaluated on held-out users:

![Uplift](reports/figures/uplift.png)

**Observed lift is positive in all 10 deciles**, and the Qini curve sits only slightly above random targeting (Qini coefficient 0.05). **Conclusion:** there's no group worth excluding, so a personalised rollout would add complexity for almost no gain. Ship to everyone.

> 💡 Knowing when *not* to use a model is part of the job. The uplift model was worth building to rule out harm, not to drive targeting.

---

## What the analysis recovered

Because the data is simulated, the estimates can be checked against the truth that was planted:

| Planted in the simulation | Recovered by the analysis |
|---|---|
| Bigger lift on mobile/tablet than desktop | ✅ Mobile +23%, tablet +38% vs desktop +15% |
| Extra lift for new users | ✅ New +28% vs returning +18% |
| Novelty boost that decays over ~2 days | ✅ Week 1 +26% vs week 2 +15% |
| No real AOV effect designed in | ✅ AOV change not significant |
| Pre-period spend correlated with revenue | ✅ CUPED variance reduction 10% |

---

## Project structure

```
experiment-analytics/
├── sql/
│   ├── user_metrics.sql          # Raw users + orders -> one row per user (DuckDB)
│   └── daily_conversion.sql      # Cohort-level conversion for novelty analysis
├── src/abtest/
│   ├── data.py                   # Simulator with configurable ground truth
│   ├── warehouse.py              # Runs the SQL models over the raw CSVs
│   ├── stats.py                  # SRM, z-test, Welch, CUPED, bootstrap, power, BH-FDR
│   ├── uplift.py                 # Segment effects, T-learner, Qini curve
│   └── analysis.py               # End-to-end readout -> reports/
├── app/streamlit_app.py          # Interactive dashboard for stakeholders
├── tests/                        # Unit tests for statistics + pipeline integration tests
├── reports/                      # Generated figures and results.json
└── .github/workflows/ci.yml      # Lint + tests + pipeline run on every push
```

The statistical methods in `stats.py` are written **from first principles** with numpy/scipy, so the maths is visible. They are **validated by tests** against scipy and textbook reference values. One test also confirms that CUPED keeps the false-positive rate at ~5% under the null.

## Run it yourself

```bash
git clone https://github.com/AJAY-BHAGWAT/experiment-analytics.git
cd experiment-analytics
make install      # pip install -e ".[app,dev]"
make report       # simulate data, run SQL + analysis, write reports/
make test         # run the test suite
make app          # launch the dashboard at http://localhost:8501
```

### Interactive dashboard

The Streamlit app lets a product manager slice the results by device, country and user type. It can toggle CUPED, change α and plan the next test with a sample size calculator. SRM is re-checked on every slice, and segment comparisons are FDR-corrected automatically.

## Skills demonstrated

- **SQL**: CTEs, joins, aggregation and date logic in DuckDB, kept as version-controlled `.sql` models
- **Experimentation**: SRM, power analysis, z-tests, Welch's t-test, CUPED, bootstrap for ratio metrics, multiple-testing correction, novelty detection
- **Causal inference**: heterogeneous treatment effects, T-learner meta-learner, Qini evaluation
- **Engineering**: packaged Python, unit and integration tests, linting, GitHub Actions CI, reproducible `make` targets
- **Communication**: a decision-first readout, honest caveats, and a self-serve dashboard

## Possible extensions

- Sequential testing (mSPRT / always-valid p-values) so the test can be monitored safely
- Bayesian readout with probability-to-beat-control and expected loss
- Swap the CSVs for a dbt project on a cloud warehouse

---

*Author: Ajay Bhagwat · [LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE) · MIT licensed*
