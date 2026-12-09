from collections import deque

import numpy as np
import pytest

from app.models import Steady, TrainError, train_eval


def make_blobs_sessions(n_train=60, n_test=30, dim=12, seed=0):
    rng = np.random.default_rng(seed)
    centers = {"sitting": 0.0, "walking": 3.0, "nobody": -3.0}
    X, y, s = [], [], []
    for label, c in centers.items():
        for sess, n in (("train", n_train), ("test", n_test)):
            X.append(rng.normal(c, 0.5, (n, dim)))
            y += [label] * n
            s += [sess] * n
    return np.vstack(X).astype(np.float32), np.array(y), np.array(s)


def test_separable_classes_score_high():
    X, y, s = make_blobs_sessions()
    r = train_eval(X, y, s)
    assert r["acc_test"] > 0.9
    assert r["acc_test_knn"] > 0.9
    assert r["n_test"] == 90 and r["n_train"] == 180
    assert set(r["per_class"]) == {"sitting", "walking", "nobody"}


def test_test_session_never_used_for_training():
    X, y, s = make_blobs_sessions()
    y2 = y.copy()
    y2[s == "test"] = "other"
    assert train_eval(X, y2, s)["acc_test"] == 0.0


def test_errors_are_clear():
    X, y, s = make_blobs_sessions()
    with pytest.raises(TrainError, match="test session"):
        train_eval(X[s == "train"], y[s == "train"], s[s == "train"])
    with pytest.raises(TrainError, match="2 classes"):
        train_eval(X, np.full(len(y), "a"), s)
    keep = (s == "test") | (y != "walking") | (np.arange(len(y)) % 20 == 0)
    with pytest.raises(TrainError, match="walking"):
        train_eval(X[keep], y[keep], s[keep])


def test_steady_label_waits_for_a_new_leader_to_hold():
    st = Steady(keep=3, hold=3)
    classes = ["still", "walking"]
    for _ in range(5):
        label, _, _ = st.update(classes, [0.9, 0.1])
    assert label == "still"
    seen = [st.update(classes, [0.0, 1.0])[0] for _ in range(4)]
    assert seen[0] == "still" and seen[-1] == "walking"
    st.update(classes, [1.0, 0.0])
    assert st.update(classes, [0.0, 1.0])[0] == "walking"


def test_latest_round_is_the_one_scored():
    X, y, s = make_blobs_sessions()
    s = np.where(s == "test", "round3", s)
    X2, y2, s2 = make_blobs_sessions(seed=1)
    X, y = np.vstack([X, X2[s2 == "test"]]), np.r_[y, y2[s2 == "test"]]
    s = np.r_[s, np.full((s2 == "test").sum(), "test")]
    r = train_eval(X, y, s)
    assert r["test_round"] == "round3" and r["n_test"] == (s == "round3").sum()
    assert r["n_train"] == ((s == "train") | (s == "test")).sum()


def test_score_is_from_round_1_but_the_kept_model_learns_both_rounds():
    X = np.array([[0.0], [0.1], [10.0], [10.1], [20.0], [20.1], [30.0], [30.1]] * 10)
    y = np.array(["a", "a", "b", "b", "a", "a", "b", "b"] * 10)
    s = np.array(["train"] * 4 + ["test"] * 4)[np.tile(np.arange(8), 10)]
    r = train_eval(X, y, s)
    assert r["acc_test"] == pytest.approx(0.5)
    assert (r["model"].predict(X[s == "test"]) == y[s == "test"]).all()
