"""Statistical toolkit for online experiments.

Everything here is implemented from first principles with numpy/scipy so the
maths is visible and testable, rather than hidden behind a library call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    metric: str
    control_mean: float
    treatment_mean: float
    abs_diff: float
    rel_lift: float
    ci_low: float
    ci_high: float
    p_value: float
    method: str

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def to_dict(self) -> dict:
        return {**asdict(self), "significant": self.significant}


# --------------------------------------------------------------------------- #
# Sanity checks
# --------------------------------------------------------------------------- #
def srm_check(n_control: int, n_treatment: int, expected_ratio: float = 0.5) -> float:
    """Sample Ratio Mismatch: chi-square p-value that the split matches the design.

    A p-value below ~0.001 means assignment is broken and results can't be trusted.
    """
    total = n_control + n_treatment
    expected = [total * (1 - expected_ratio), total * expected_ratio]
    return float(stats.chisquare([n_control, n_treatment], f_exp=expected).pvalue)


# --------------------------------------------------------------------------- #
# Core tests
# --------------------------------------------------------------------------- #
def two_proportion_ztest(conv_c: int, n_c: int, conv_t: int, n_t: int, alpha: float = 0.05, metric: str = "conversion") -> TestResult:
    """Two-sided z-test for a difference in proportions, with an unpooled Wald CI."""
    p_c, p_t = conv_c / n_c, conv_t / n_t
    p_pool = (conv_c + conv_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zcrit = stats.norm.ppf(1 - alpha / 2)
    diff = p_t - p_c
    return TestResult(metric, p_c, p_t, diff, diff / p_c, diff - zcrit * se, diff + zcrit * se, float(p_value), "z-test")


def welch_ttest(y_c: np.ndarray, y_t: np.ndarray, alpha: float = 0.05, metric: str = "mean", method: str = "Welch t-test") -> TestResult:
    """Welch's t-test for a difference in means (no equal-variance assumption)."""
    y_c, y_t = np.asarray(y_c, float), np.asarray(y_t, float)
    m_c, m_t = y_c.mean(), y_t.mean()
    v_c, v_t = y_c.var(ddof=1) / len(y_c), y_t.var(ddof=1) / len(y_t)
    se = np.sqrt(v_c + v_t)
    dof = (v_c + v_t) ** 2 / (v_c**2 / (len(y_c) - 1) + v_t**2 / (len(y_t) - 1))
    t = (m_t - m_c) / se
    p_value = 2 * stats.t.sf(abs(t), dof)
    tcrit = stats.t.ppf(1 - alpha / 2, dof)
    diff = m_t - m_c
    return TestResult(metric, m_c, m_t, diff, diff / m_c, diff - tcrit * se, diff + tcrit * se, float(p_value), method)


# --------------------------------------------------------------------------- #
# Variance reduction
# --------------------------------------------------------------------------- #
def cuped_theta(y: np.ndarray, x: np.ndarray) -> float:
    """Optimal CUPED coefficient: cov(y, x) / var(x), estimated on pooled data.

    Returns 0 (no adjustment) when the covariate is constant, e.g. a slice of only new
    users who have no pre-period history.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    var_x = np.var(x, ddof=1)
    if var_x == 0:
        return 0.0
    return float(np.cov(y, x, ddof=1)[0, 1] / var_x)


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: float | None = None) -> np.ndarray:
    """Return the CUPED-adjusted metric y - theta * (x - mean(x)).

    The mean is unchanged but variance shrinks by a factor of (1 - corr(y, x)^2),
    which tightens confidence intervals without needing more users.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if theta is None:
        theta = cuped_theta(y, x)
    return y - theta * (x - x.mean())


def cuped_ttest(y_c, x_c, y_t, x_t, alpha: float = 0.05, metric: str = "mean") -> tuple[TestResult, float]:
    """Welch t-test on CUPED-adjusted values. Returns (result, variance reduction %)."""
    y = np.concatenate([y_c, y_t])
    x = np.concatenate([x_c, x_t])
    theta = cuped_theta(y, x)
    adj = cuped_adjust(y, x, theta)
    adj_c, adj_t = adj[: len(y_c)], adj[len(y_c) :]
    reduction = 1 - adj.var(ddof=1) / y.var(ddof=1)
    return welch_ttest(adj_c, adj_t, alpha, metric, method="CUPED + Welch t-test"), float(reduction)


# --------------------------------------------------------------------------- #
# Ratio metrics & non-normal data
# --------------------------------------------------------------------------- #
def bootstrap_ratio_ci(num_c, den_c, num_t, den_t, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI for the relative lift of a ratio metric (e.g. AOV = revenue / orders).

    Resamples *users* (the randomisation unit), not orders, so within-user correlation is respected.
    Returns (relative lift, ci_low, ci_high).
    """
    rng = np.random.default_rng(seed)
    num_c, den_c, num_t, den_t = map(lambda a: np.asarray(a, float), (num_c, den_c, num_t, den_t))
    point = (num_t.sum() / den_t.sum()) / (num_c.sum() / den_c.sum()) - 1
    idx_c = rng.integers(0, len(num_c), (n_boot, len(num_c)))
    idx_t = rng.integers(0, len(num_t), (n_boot, len(num_t)))
    r_c = num_c[idx_c].sum(1) / den_c[idx_c].sum(1)
    r_t = num_t[idx_t].sum(1) / den_t[idx_t].sum(1)
    lifts = r_t / r_c - 1
    lo, hi = np.quantile(lifts, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Planning & multiple testing
# --------------------------------------------------------------------------- #
def sample_size_proportion(baseline: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed *per variant* to detect a relative lift ``mde_rel`` on a conversion rate."""
    p1 = baseline
    p2 = baseline * (1 + mde_rel)
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    n = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return int(np.ceil(n))


def benjamini_hochberg(p_values, q: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected under Benjamini-Hochberg FDR control."""
    p = np.asarray(p_values, float)
    m = len(p)
    order = np.argsort(p)
    thresholds = q * np.arange(1, m + 1) / m
    passed = p[order] <= thresholds
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    reject = np.zeros(m, bool)
    reject[order[:k]] = True
    return reject
