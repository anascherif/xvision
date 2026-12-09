import numpy as np
import pytest

from app.hub import Hub, make_packet
from app.models import TrainError
from app.trainer import Trainer

ROUTER, B1 = "aa:bb:cc:dd:ee:ff", "02:00:00:00:00:01"
SENDERS = {ROUTER: "R", B1: "1"}


def feed(hub, t0, secs, wobble, rng):
    for i in range(int(secs * 50)):
        t = t0 + i / 50
        amp = 20 + wobble * np.sin(2 * np.pi * 1.0 * t + np.arange(52) / 5) + rng.normal(0, 0.2, 52)
        hub.parse(make_packet(1, ROUTER, amp), now=t)
        hub.parse(make_packet(2, B1, amp), now=t)


def record(trainer, hub, session, label, t0, wobble, rng, secs=12.0):
    feed(hub, t0 - 2, 2, wobble, rng)
    assert trainer.start(session, label, "activity", now=t0) is None
    for i in range(int(secs * 50)):
        t = t0 + i / 50
        amp = 20 + wobble * np.sin(2 * np.pi * 1.0 * t + np.arange(52) / 5) + rng.normal(0, 0.2, 52)
        hub.parse(make_packet(1, ROUTER, amp), now=t)
        hub.parse(make_packet(2, B1, amp), now=t)
        if i % 25 == 0:
            trainer.tick(t)
    trainer.stop()
    return t0 + secs


def test_record_train_and_estimate(tmp_path):
    rng = np.random.default_rng(1)
    hub = Hub({**SENDERS, "02:00:00:00:00:02": "2"})
    tr = Trainer(hub, str(tmp_path))
    t = 1000.0
    for sess in ("train", "test"):
        t = record(tr, hub, sess, "nobody", t + 5, 0.0, rng)
        t = record(tr, hub, sess, "walking", t + 5, 4.0, rng)
    c = tr.counts()["activity"]
    assert c["train"]["nobody"] >= 10 and c["test"]["walking"] >= 10
    r = tr.train("activity")
    assert r["acc_test"] > 0.9 and "model" not in r
    est = tr.estimate("activity", now=t)
    assert est["label"] == "walking" and est["nobody"] is not None

    tr2 = Trainer(hub, str(tmp_path))
    assert "activity" in tr2.models and len(tr2.X) == len(tr.X)

    tr2.clear("activity")
    assert Trainer(hub, str(tmp_path)).models == {}


def test_start_without_links_and_train_without_data(tmp_path):
    hub = Hub(SENDERS)
    tr = Trainer(hub, str(tmp_path))
    assert tr.start("train", "nobody", "activity", now=1.0) == "no links are streaming"
    with pytest.raises(TrainError, match="no spot recordings"):
        tr.train("spot")
    assert tr.estimate("spot", now=1.0) is None


def test_windows_never_reach_back_before_the_start_beep(tmp_path):
    from app.trainer import WIN_SECS
    rng = np.random.default_rng(2)
    hub = Hub(SENDERS)
    tr = Trainer(hub, str(tmp_path))
    feed(hub, 98.0, 2, 0.0, rng)
    assert tr.start("train", "nobody", "activity", now=100.0) is None
    feed(hub, 100.0, WIN_SECS + 1, 0.0, rng)
    tr.tick(100.0 + WIN_SECS - 0.1)
    assert len(tr.X) == 0
    tr.tick(100.0 + WIN_SECS)
    assert len(tr.X) == 1


def test_rebuild_recomputes_windows_from_raw_recordings(tmp_path):
    from app.recorder import RawRecorder
    from app.trainer import LEAD_SECS, WIN_SECS
    raw = RawRecorder(str(tmp_path / "raw"))
    rng = np.random.default_rng(3)
    raw.start("train", "walking", "activity", now=500.0)
    for i in range(6 * 20):
        t = 500.0 + i / 20
        for link in ("R>1", "1>2"):
            raw.on_frame(link, 20 + rng.normal(0, 1, 52).astype(np.float32), t)
    raw.stop(now=506.0)
    tr = Trainer(Hub(SENDERS), str(tmp_path / "data"))
    n = tr.rebuild(str(tmp_path / "raw"))
    expected = len(np.arange(500.0 + max(LEAD_SECS, WIN_SECS), 506.0 + 1e-9, 0.5))
    assert n == expected and len(tr.X) == expected
    assert tr.ids == ["1>2", "R>1"] and tr.X[0].shape == (2 * 160,)
    assert set(tr.y) == {"walking"} and set(tr.sess) == {"train"}
    assert Trainer(Hub(SENDERS), str(tmp_path / "data")).X[0].shape == (2 * 160,)


def test_activity_model_learns_groups_but_recordings_keep_their_labels(tmp_path):
    rng = np.random.default_rng(4)
    hub = Hub({**SENDERS, "02:00:00:00:00:02": "2"})
    tr = Trainer(hub, str(tmp_path))
    t = 2000.0
    for sess in ("train", "test"):
        t = record(tr, hub, sess, "nobody", t + 5, 0.0, rng)
        t = record(tr, hub, sess, "jumping", t + 5, 4.0, rng)
        t = record(tr, hub, sess, "squatting", t + 5, 4.0, rng)
    r = tr.train("activity")
    assert r["labels"] == ["exercising", "nobody"]
    assert set(tr.counts()["activity"]["train"]) == {"nobody", "jumping", "squatting"}
    assert tr.estimate("activity", now=t)["label"] == "exercising"
