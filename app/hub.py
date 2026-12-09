"""Parses the boards' UDP CSI frames into links ("R>1" = router to board 1, "1>2" = board 1 to board 2).

Frame layout (RuView esp32-csi-node v0.8.8 + wifi-sensing-kit patch, MIT):
  [u32 magic 0xC5110001][u8 node][u8 n_ant][u16 n_sc][u32 freq][u32 seq][i8 rssi][i8 noise][u8][u8 flags]
  [int8 imag, int8 real pairs ...][6-byte transmitter MAC if flags bit 7]
"""
import struct
import threading
from collections import deque

import numpy as np

CSI_MAGIC = 0xC5110001
# RuView feature-state packet, sent about once a second: [u32 magic][u8 node][u8 mode][u16 seq][u64 us since boot]...
STATUS_MAGIC = 0xC5110006
RESTART_WARN_SECS = 300.0
TX_FLAG = 0x80
HEADER = 20
N_RAW = 64
# the firmware writes each training field centred (-32..31); outer guards and DC carry no signal
LLTF = np.r_[6:32, 33:59]
N_SC = len(LLTF)
# HT-LTF after the 64 LLTF pairs: int8 scaling leaves it ~2-4x stronger than LLTF, so finer steps.
# 40 MHz uses the uncentred order (0..63, -64..-1) with 114 usable slots: take 26 from each half.
_HT40 = np.r_[np.round(np.linspace(70, 126, 26)), np.round(np.linspace(2, 58, 26))].astype(int)
SUBCARRIERS = {190: 64 + LLTF, 192: 64 + _HT40}


def subcarriers(n_pairs: int) -> np.ndarray:
    return SUBCARRIERS.get(n_pairs, LLTF)

BUFFER = 2000
ALIVE_SECS = 3.0
MIN_PPS = 2.0


class Link:
    def __init__(self, key):
        self.key = key
        self.amp = deque(maxlen=BUFFER)
        self.t = deque(maxlen=BUFFER)
        self.sizes = {}
        self.rssi = None
        self.lock = threading.Lock()

    def add(self, size, amp, now, rssi):
        with self.lock:
            self.sizes[size] = self.sizes.get(size, 0) + 1
            if sum(self.sizes.values()) > 20 and size != max(self.sizes, key=self.sizes.get):
                return False
            self.amp.append(amp)
            self.t.append(now)
            self.rssi = rssi
            return True


class Hub:
    def __init__(self, senders: dict, on_frame=None):
        self.senders = {k.lower(): v for k, v in senders.items()}
        self.links: dict[str, Link] = {}
        self.on_frame = on_frame
        self.last_any = None
        self.boards: dict[int, dict] = {}

    def parse(self, d: bytes, now: float):
        if len(d) >= 16 and struct.unpack_from("<I", d)[0] == STATUS_MAGIC:
            self._status(d[4], struct.unpack_from("<Q", d, 8)[0] / 1e6, now)
            return
        if len(d) < HEADER + 2 * N_RAW or struct.unpack_from("<I", d)[0] != CSI_MAGIC:
            return
        node = d[4]
        rssi = struct.unpack_from("<b", d, 16)[0]
        if not (d[19] & TX_FLAG) or len(d) < HEADER + 2 * N_RAW + 6:
            return
        raw = d[HEADER:-6]
        src = self.senders.get(":".join(f"{b:02x}" for b in d[-6:]))
        if src is None or src == str(node):
            return
        iq = np.frombuffer(raw, np.int8).astype(np.float32)
        im, re = iq[0::2], iq[1::2]
        amp = np.sqrt(im * im + re * re)[subcarriers(len(raw) // 2)]
        # automatic gain control rescales every packet; keep only the shape across subcarriers
        amp = amp / (amp.mean() + 1e-6) * 20.0
        key = f"{src}>{node}"
        link = self.links.get(key) or self.links.setdefault(key, Link(key))
        if link.add(len(raw), amp, now, rssi):
            self.last_any = now
            if self.on_frame:
                self.on_frame(key, amp, now)

    def window(self, key: str, now: float, secs: float):
        link = self.links.get(key)
        if link is None:
            return np.zeros((0, N_SC), np.float32), np.zeros(0)
        with link.lock:
            t = np.array(link.t)
            A = np.array(link.amp) if link.amp else np.zeros((0, N_SC), np.float32)
        sel = t > now - secs
        return A[sel], t[sel]

    def windows(self, ids, now: float, secs: float) -> dict:
        return {k: self.window(k, now, secs) for k in ids}

    def link_stats(self, now: float) -> dict:
        out = {}
        for k in sorted(self.links):
            A, t = self.window(k, now, ALIVE_SECS)
            pps = len(t) / ALIVE_SECS
            rec = A[t > now - 1.0]
            motion = float((rec.std(0) / (rec.mean(0) + 1e-3)).mean()) if len(rec) > 4 else 0.0
            out[k] = {"pps": pps, "motion": motion, "alive": pps >= MIN_PPS, "rssi": self.links[k].rssi}
        return out

    def active_ids(self, now: float) -> list:
        return [k for k, s in self.link_stats(now).items() if s["alive"]]

    def _status(self, node: int, uptime: float, now: float):
        b = self.boards.setdefault(node, {"uptime": uptime, "seen": now, "restarts": 0, "restart_times": []})
        if uptime + 1.0 < b["uptime"]:
            b["restarts"] += 1
            b["restart_times"].append(now)
        b["uptime"], b["seen"] = uptime, now

    def recent_restarts(self, now: float) -> dict[int, int]:
        out = {}
        for node, b in self.boards.items():
            n = sum(1 for t in b["restart_times"] if now - t <= RESTART_WARN_SECS)
            if n:
                out[node] = n
        return out

    def banner(self, now: float) -> str | None:
        if self.last_any is None:
            return "no data from boards yet: check they are powered and the firewall allows Python on UDP 5005"
        gap = now - self.last_any
        if gap > ALIVE_SECS:
            return (f"no data from boards for {gap:.0f} s: check power, the firewall (UDP 5005) "
                    "and that the laptop IP has not changed")
        rs = self.recent_restarts(now)
        if rs:
            return "; ".join(f"board {n} restarted {k} time{'s' if k > 1 else ''} in the last 5 minutes" for n, k in sorted(rs.items())) \
                + ": its power is unstable, try another charger or a shorter, thicker cable"
        return None


def make_packet(node: int, tx_mac: str, amp: np.ndarray, seq: int = 0, rssi: int = -50, n_raw: int = N_RAW) -> bytes:
    """Builds a frame in the boards' format; used by tests and the --demo mode."""
    full = np.zeros(n_raw, np.float32)
    full[subcarriers(n_raw)] = amp
    re = np.clip(np.round(full), -128, 127).astype(np.int8)
    iq = np.zeros(2 * n_raw, np.int8)
    iq[1::2] = re
    head = struct.pack("<IBBHIIbbBB", CSI_MAGIC, node, 1, n_raw, 2447, seq, rssi, -95, 0, TX_FLAG)
    return head + iq.tobytes() + bytes(int(x, 16) for x in tx_mac.split(":"))
