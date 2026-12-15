import numpy as np
import pytest
from scipy import stats as sps

from abtest import stats


def test_srm_detects_broken_split():
    assert stats.srm_check(10_000, 10_050) > 0.05
    assert stats.srm_check(10_000, 10_800) < 0.001


def test_ztest_matches_known_values():
    r = stats.two_proportion_ztest(100, 1000, 130, 1000)
    assert r.control_mean == pytest.approx(0.10)
    assert r.treatment_mean == pytest.approx(0.13)
    assert r.rel_lift == pytest.approx(0.30)
    # pooled SE = sqrt(0.115 * 0.885 * (2 / 1000)); z = 0.03 / SE ~= 2.103
    z = 0.03 / np.sqrt(0.115 * 0.885 * 2 / 1000)
    assert r.p_value == pytest.approx(2 * sps.norm.sf(z), rel=1e-9)
    assert r.ci_low < r.abs_diff < r.ci_high


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(10, 2, 500), rng.normal(10.4, 3, 700)
    r = stats.welch_ttest(a, b)
    assert r.p_value == pytest.approx(sps.ttest_ind(b, a, equal_var=False).pvalue, rel=1e-6)


def test_cuped_keeps_mean_and_reduces_variance():
    rng = np.random.default_rng(2)
    x = rng.normal(50, 10, 5000)
    y = 0.8 * x + rng.normal(0, 5, 5000)
    adj = stats.cuped_adjust(y, x)
    assert adj.mean() == pytest.approx(y.mean())
    expected = 1 - np.corrcoef(x, y)[0, 1] ** 2
    assert adj.var() / y.var() == pytest.approx(expected, rel=1e-6)


def test_cuped_falls_back_when_covariate_is_constant():
    y = np.array([0.0, 10.0, 0.0, 25.0, 3.0, 0.0])
    adj = stats.cuped_adjust(y, np.zeros_like(y))
    assert np.array_equal(adj, y)


def test_cuped_ttest_is_unbiased_under_null():
    """Under no true effect, CUPED should reject about 5% of the time, not more."""
    rng = np.random.default_rng(3)
    rejections = 0
    for _ in range(300):
        x = rng.gamma(2, 20, 2000)
        y = 0.5 * x + rng.normal(0, 10, 2000)
        r, _ = stats.cuped_ttest(y[:1000], x[:1000], y[1000:], x[1000:])
        rejections += r.p_value < 0.05
    assert 0.02 < rejections / 300 < 0.09


def test_bootstrap_ratio_ci_covers_truth():
    rng = np.random.default_rng(4)
    orders_c = rng.poisson(1.0, 3000)
    orders_t = rng.poisson(1.0, 3000)
    rev_c = orders_c * 40.0 + rng.normal(0, 1, 3000)
    rev_t = orders_t * 44.0 + rng.normal(0, 1, 3000)
    lift, lo, hi = stats.bootstrap_ratio_ci(rev_c, orders_c, rev_t, orders_t, n_boot=500)
    assert lo < 0.10 < hi
    assert lift == pytest.approx(0.10, abs=0.02)


def test_sample_size_reference():
    # Classic reference: 10% baseline, 10% relative MDE, alpha 0.05, power 0.8 -> ~14,750 per arm
    n = stats.sample_size_proportion(0.10, 0.10)
    assert 14_500 < n < 15_000


def test_benjamini_hochberg():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    reject = stats.benjamini_hochberg(p, q=0.05)
    assert reject.tolist() == [True, True] + [False] * 8
