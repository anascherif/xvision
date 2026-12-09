import struct

import numpy as np
import pytest

from app.hub import CSI_MAGIC, TX_FLAG, Hub, make_packet
from app.recorder import RawRecorder

ROUTER = "aa:bb:cc:dd:ee:ff"
B1, B2 = "02:00:00:00:00:01", "02:00:00:00:00:02"
SENDERS = {ROUTER: "R", B1: "1", B2: "2"}


def mac_bytes(m):
    return bytes(int(x, 16) for x in m.split(":"))


def test_make_packet_layout():
    d = make_packet(node=1, tx_mac=ROUTER, amp=np.full(52, 20.0), seq=7, rssi=-50)
    assert struct.unpack_from("<I", d)[0] == CSI_MAGIC
    assert d[4] == 1 and d[19] & TX_FLAG and d[-6:] == mac_bytes(ROUTER)


def test_parse_tagged_frame_creates_router_link():
    hub = Hub(SENDERS)
    hub.parse(make_packet(1, ROUTER, np.full(52, 20.0)), now=100.0)
    assert list(hub.links) == ["R>1"]
    A, t = hub.window("R>1", now=100.0, secs=1.0)
    assert A.shape == (1, 52) and t[0] == 100.0


def test_board_to_board_link_and_unknown_sender():
    hub = Hub(SENDERS)
    hub.parse(make_packet(2, B1, np.full(52, 20.0)), now=1.0)
    hub.parse(make_packet(2, "11:11:11:11:11:11", np.full(52, 20.0)), now=1.0)
    hub.parse(make_packet(1, B1, np.full(52, 20.0)), now=1.0)
    assert list(hub.links) == ["1>2"]


def test_mixed_frame_sizes_keep_majority():
    hub = Hub(SENDERS)
    for i in range(25):
        hub.parse(make_packet(1, ROUTER, np.full(52, 20.0), n_raw=64), now=i * 0.02)
    hub.parse(make_packet(1, ROUTER, np.full(52, 20.0), n_raw=128), now=0.6)
    A, _ = hub.window("R>1", now=0.6, secs=10)
    assert len(A) == 25


def test_amplitudes_are_agc_normalised():
    hub = Hub(SENDERS)
    hub.parse(make_packet(1, ROUTER, np.full(52, 7.0)), now=1.0)
    A, _ = hub.window("R>1", now=1.0, secs=1)
    assert np.allclose(A.mean(), 20.0, atol=0.5)


def test_malformed_packets_are_ignored():
    hub = Hub(SENDERS)
    hub.parse(b"\x01\x00", now=1.0)
    hub.parse(struct.pack("<I", CSI_MAGIC) + b"\x00" * 10, now=1.0)
    assert hub.links == {}


def test_state_marks_silent_link():
    hub = Hub(SENDERS)
    hub.parse(make_packet(1, ROUTER, np.full(52, 20.0)), now=95.0)
    for i in range(50):
        hub.parse(make_packet(2, ROUTER, np.full(52, 20.0)), now=99.0 + i * 0.02)
    st = hub.link_stats(now=100.0)
    assert st["R>1"]["alive"] is False and st["R>2"]["alive"] is True
    assert hub.banner(now=100.0) is None


def test_banner_when_no_packets():
    hub = Hub(SENDERS)
    assert "no data from boards" in hub.banner(now=10.0)
    hub.parse(make_packet(1, ROUTER, np.full(52, 20.0)), now=10.0)
    assert hub.banner(now=11.0) is None
    assert "no data from boards for 4 s" in hub.banner(now=14.0)


def test_recorder_roundtrip(tmp_path):
    rec = RawRecorder(str(tmp_path))
    rec.start(session="train", label="walking", kind="activity", now=0.0)
    for i in range(50):
        rec.on_frame("R>1", np.full(52, 20.0, np.float32), i * 0.02)
    rec.on_frame("1>2", np.full(52, 10.0, np.float32), 0.5)
    path = rec.stop(now=1.0)
    d = np.load(path)
    assert d["amp_R>1"].shape == (50, 52) and d["t_1>2"].shape == (1,)
    assert str(d["label"]) == "walking" and str(d["kind"]) == "activity" and str(d["session"]) == "train"
    rec.on_frame("R>1", np.full(52, 20.0, np.float32), 2.0)
    assert rec.stop(now=3.0) is None


# empty slots measured on the real boards (RuView v0.8.8, router on channel 11 at 20/40 MHz)
REAL_NULLS = {
    64: [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63],
    190: [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63] + [64 + i for i in (1, 2, 3, 32, 61, 62, 64, 65, 66, 95, 124, 125)],
    192: [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63] + [64 + i for i in (0, 1, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 127)],
}


def _raw_frame(node, tx_mac, amp_full):
    iq = np.zeros(2 * len(amp_full), np.int8)
    iq[1::2] = np.clip(np.round(amp_full), -127, 127).astype(np.int8)
    head = struct.pack("<IBBHIIbbBB", 0xC5110001, node, 1, len(amp_full), 2462, 0, -40, -95, 0, 0x80)
    return head + iq.tobytes() + bytes.fromhex(tx_mac.replace(":", ""))


@pytest.mark.parametrize("n_pairs", [64, 190, 192])
def test_parse_never_reads_an_empty_subcarrier(n_pairs):
    full = np.full(n_pairs, 30.0)
    full[REAL_NULLS[n_pairs]] = 0.0
    seen = []
    hub = Hub({ROUTER: "R"}, on_frame=lambda k, a, t: seen.append(a))
    hub.parse(_raw_frame(1, ROUTER, full), now=0.0)
    assert len(seen) == 1 and seen[0].shape == (52,)
    assert seen[0].min() > 0


def test_parse_prefers_the_ht_part_of_long_frames():
    full = np.full(192, 10.0)
    full[REAL_NULLS[192]] = 0.0
    full[64:] = np.where(full[64:] > 0, np.linspace(20, 60, 128), 0)
    seen = []
    hub = Hub({ROUTER: "R"}, on_frame=lambda k, a, t: seen.append(a))
    hub.parse(_raw_frame(1, ROUTER, full), now=0.0)
    assert seen[0].min() > 0 and seen[0].std() > 1.0


def test_spot_guess_only_while_still_and_only_from_a_model_that_scored_well():
    from app.live_rule import decide_state
    from app.server import SPOT_MIN_SCORE, shown_spot
    spot = {"status": "ok", "label": "the desk", "conf": 0.6, "probs": {"the desk": 0.6}}
    still = decide_state({"R>1": 1.0}, rhythm=0.6)
    moving = decide_state({"R>1": 5.0}, rhythm=0.6)
    assert shown_spot(spot, still, score=0.9) is spot
    assert shown_spot(spot, moving, score=0.9) is None
    assert shown_spot(spot, still, score=0.34) is None
    assert shown_spot(spot, still, score=None) is None
    assert shown_spot(spot, still, score=SPOT_MIN_SCORE) is spot


def _status_packet(node, uptime_s):
    head = struct.pack("<IBBHQ", 0xC5110006, node, 0, 1, int(uptime_s * 1e6))
    return head + bytes(60 - len(head))


def test_board_restart_is_counted_and_shown_in_the_banner():
    hub = Hub(SENDERS)
    for i, up in enumerate([100.0, 101.0, 102.0, 0.5, 1.5]):
        hub.parse(_status_packet(2, up), now=1000.0 + i)
    hub.parse(make_packet(1, ROUTER, np.full(52, 20.0)), now=1004.0)
    assert hub.boards[2]["restarts"] == 1 and hub.boards[2]["uptime"] == 1.5
    assert "board 2 restarted" in hub.banner(1004.5)
    assert hub.banner(1004.0 + 400) is None or "restarted" not in hub.banner(1004.0 + 400)
