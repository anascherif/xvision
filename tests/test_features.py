import numpy as np

from app.features import FEAT_LEN, window_features, link_set_features
from app.breathing import breathing_bpm


def test_feature_length_and_static():
    A = np.full((75, 52), 20.0, np.float32)
    t = np.arange(75) / 50
    f = window_features(A, t)
    assert f.shape == (FEAT_LEN,)
    assert np.allclose(f[52:104], 0)


def test_motion_band_energy_tracks_frequency():
    t = np.arange(75) / 50
    A = (20 + np.outer(np.sin(2 * np.pi * 1.0 * t), np.ones(52))).astype(np.float32)
    bands = window_features(A, t)[-4:]
    assert bands.argmax() == 1


def test_fast_motion_lands_in_high_band():
    t = np.arange(75) / 50
    A = (20 + np.outer(np.sin(2 * np.pi * 4.0 * t), np.ones(52))).astype(np.float32)
    bands = window_features(A, t)[-4:]
    assert bands.argmax() == 3


def test_irregular_timestamps_are_handled():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 1.5, 60))
    A = (20 + np.outer(np.sin(2 * np.pi * 1.0 * t), np.ones(52))).astype(np.float32)
    f = window_features(A, t)
    assert np.isfinite(f).all()


def test_link_set_missing_link_returns_none():
    assert link_set_features({"R>1": (np.ones((2, 52)), np.arange(2))}, ["R>1"]) is None
    assert link_set_features({}, ["R>1"]) is None


def test_link_set_concatenates_in_id_order():
    t = np.arange(75) / 50
    a = np.full((75, 52), 10.0)
    b = np.full((75, 52), 30.0)
    f = link_set_features({"R>1": (a, t), "R>2": (b, t)}, ["R>2", "R>1"])
    assert f.shape == (2 * FEAT_LEN,)
    assert np.allclose(f[:52], 30) and np.allclose(f[FEAT_LEN:FEAT_LEN + 52], 10)


def test_breathing_15_bpm():
    t = np.arange(0, 30, 1 / 50)
    A = 20 + 0.5 * np.outer(np.sin(2 * np.pi * 0.25 * t), np.ones(52))
    assert abs(breathing_bpm(A, t) - 15) <= 1


def test_breathing_none_while_moving():
    t = np.arange(0, 30, 1 / 50)
    A = 20 + 3 * np.outer(np.sin(2 * np.pi * 1.2 * t), np.ones(52))
    assert breathing_bpm(A, t) is None


def test_breathing_none_when_too_short():
    t = np.arange(0, 10, 1 / 50)
    A = 20 + 0.5 * np.outer(np.sin(2 * np.pi * 0.25 * t), np.ones(52))
    assert breathing_bpm(A, t) is None


def test_feature_columns_drop_the_shape_block_only_where_asked():
    from app.features import N_SC, feature_columns
    cols = feature_columns(["1>2", "R>1"], keep_shape=lambda link: link.startswith("R"))
    assert len(cols) == (FEAT_LEN - N_SC) + FEAT_LEN
    assert cols[0] == N_SC and cols[-1] == 2 * FEAT_LEN - 1
    assert FEAT_LEN in cols and N_SC - 1 not in cols


def _still_person(rate_hz, amp, secs=10.0, fs=20.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, secs, 1 / fs)
    A = 20 + rng.normal(0, 0.5, (len(t), 52)) + amp * np.outer(np.sin(2 * np.pi * rate_hz * t), np.linspace(0.5, 1.5, 52))
    return A, t


def test_breathing_share_separates_breathing_from_noise_and_walking():
    from app.breathing import STILL_SHARE, breathing_share
    assert breathing_share(*_still_person(0.25, 1.0)) > 0.8
    assert breathing_share(*_still_person(0.25, 0.0)) < STILL_SHARE
    assert breathing_share(*_still_person(1.6, 3.0)) < STILL_SHARE
    assert breathing_share(*_still_person(0.25, 1.0, secs=2.0)) is None
