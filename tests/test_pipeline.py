"""Integration test: the full pipeline should recover the effects baked into the simulation."""

import pytest

from abtest import data, uplift, warehouse


@pytest.fixture(scope="module")
def metrics(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    data.write(d, data.SimConfig(seed=7))
    return warehouse.user_metrics(d)


def test_sql_model_shape(metrics):
    assert len(metrics) == data.SimConfig().n_users
    assert metrics.user_id.is_unique
    assert set(metrics.converted.unique()) <= {0, 1}
    # Users with no orders have zero revenue
    assert (metrics.loc[metrics.converted == 0, "revenue_gbp"] == 0).all()


def test_mobile_effect_larger_than_desktop(metrics):
    seg = uplift.segment_effects(metrics, ["device"]).set_index("device")
    assert seg.loc["mobile", "rel_lift"] > seg.loc["desktop", "rel_lift"]
