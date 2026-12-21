import numpy as np
import pandas as pd
import pytest

from src.features.sequence_builder import build_sequences
from src.features.tabular_features import build_tabular
from src.features.temporal_splitter import apply_obs_cutoff, assert_no_leakage, build_target, time_split


def test_generator_has_post_cutoff_events(small_data):
    # sanity: there IS something to leak
    assert (small_data["events"]["hours_since_t0"] > 48).any()
    assert (small_data["customers"]["app_install_hour"] > 48).any()


def test_cutoff_removes_all_future(small_data):
    obs = apply_obs_cutoff(small_data, 48)
    assert_no_leakage(obs, 48)
    assert obs["events"]["hours_since_t0"].max() <= 48
    assert not (obs["customers"]["app_install_hour"] > 48).any()


def test_assert_no_leakage_catches_violation(small_data):
    obs = apply_obs_cutoff(small_data, 48)
    obs["events"] = small_data["events"]            # un-cut
    with pytest.raises(AssertionError):
        assert_no_leakage(obs, 48)


def test_target_uses_only_target_window(small_data):
    y = build_target(small_data["orders"], small_data["customers"], 48, 60)
    truth = small_data["customers"].set_index("customer_id")["latent_repeat_flag"]
    assert (y.loc[truth.index].values == truth.values).all()   # early (<48h) and late (>60d) orders excluded


def test_features_invariant_to_future_events(small_data):
    """Adding post-cutoff events/installs must not change features."""
    d = small_data
    base = apply_obs_cutoff(d, 48)
    extra = d["events"].copy()
    extra = pd.concat([extra, extra.assign(hours_since_t0=extra["hours_since_t0"] + 100)], ignore_index=True)
    d2 = {**d, "events": extra}
    obs2 = apply_obs_cutoff(d2, 48)
    f = lambda o: build_tabular(o["customers"], o["first_orders"], o["friction"], o["events"])
    pd.testing.assert_frame_equal(f(base), f(obs2))
    ids = base["customers"]["customer_id"].values
    assert (build_sequences(base["events"], ids) == build_sequences(obs2["events"], ids)).all()


def test_time_split_is_out_of_time(small_data):
    s = time_split(small_data["customers"])
    t0 = small_data["customers"].set_index("customer_id")["t0"]
    assert t0.loc[s["train"]].max() <= t0.loc[s["calib"]].min()
    assert t0.loc[s["calib"]].max() <= t0.loc[s["test"]].min()
    assert sum(len(v) for v in s.values()) == len(t0)


def test_sequences_shape_and_padding(small_data):
    obs = apply_obs_cutoff(small_data, 48)
    ids = obs["customers"]["customer_id"].values
    X = build_sequences(obs["events"], ids, 32)
    assert X.shape == (len(ids), 32) and X.min() >= 0
    # right-padded: once PAD appears it stays PAD
    nz = (X != 0).astype(int)
    assert (np.diff(nz, axis=1) <= 0).all()


def test_serving_drops_post_cutoff_events(artifacts):
    from src.data.schema import PredictRequest
    from src.inference import Predictor
    p = Predictor()
    base = PredictRequest(domain="ecommerce", events=[{"action": "search", "hours_since_t0": 2}])
    late = PredictRequest(domain="ecommerce", events=[{"action": "search", "hours_since_t0": 2},
                                                      {"action": "contact_support", "hours_since_t0": 90}], app_install_hour=70)
    a, b = p.score([base, late], explain=False)
    assert a["propensity_60d"] == pytest.approx(b["propensity_60d"])
