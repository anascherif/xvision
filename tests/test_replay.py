import numpy as np
import pytest

from app.hub import Hub
from app.recorder import RawRecorder
from app.replay import load_frames, to_packet

ROUTER = "aa:bb:cc:dd:ee:ff"
MACS = {"R": ROUTER, "1": "02:00:00:00:00:01", "2": "02:00:00:00:00:02"}
SENDERS = {m: k for k, m in MACS.items()}


def record(folder, label, t0, secs, links=("R>1", "1>2")):
    rec = RawRecorder(str(folder))
    rec.start("round9", label, "activity", t0)
    rng = np.random.default_rng(len(label))
    for i in range(int(secs * 10)):
        for link in links:
            rec.on_frame(link, 20 + rng.normal(0, 1, 52), t0 + 0.05 + i / 10)
    return rec.stop(t0 + secs)


def test_recordings_play_one_after_another_in_time_order(tmp_path):
    a = record(tmp_path, "nobody", t0=1000.0, secs=3)
    b = record(tmp_path, "walking", t0=5000.0, secs=2)
    frames, spans = load_frames([a, b], gap=1.0)
    offsets = [f[0] for f in frames]
    assert offsets == sorted(offsets)
    assert spans == [(0.0, 3.0, "nobody"), (4.0, 6.0, "walking")]
    assert min(o for o in offsets if o >= 3.0) == pytest.approx(4.05)
    assert {f[1] for f in frames} == {"R>1", "1>2"}


def test_a_replayed_frame_reaches_the_hub_as_recorded():
    amp = 20 + 6 * np.sin(np.arange(52) / 5)
    hub = Hub(SENDERS)
    hub.parse(to_packet("R>1", amp, MACS, seq=0), now=10.0)
    hub.parse(to_packet("2>1", amp, MACS, seq=0), now=10.0)
    for link in ("R>1", "2>1"):
        A, _ = hub.window(link, now=10.0, secs=1.0)
        assert np.allclose(A[0], amp / amp.mean() * 20, atol=0.2)
