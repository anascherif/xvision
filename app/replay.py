"""Plays saved recordings (data/raw/*.npz) back through the hub, so the dashboard and the live rule can be
checked without the boards."""
import numpy as np

from app.hub import make_packet

ROUTER_PAIRS, BOARD_PAIRS = 190, 192


def load_frames(paths, gap: float = 1.0):
    """Frames of all recordings as (seconds from the start, link, amplitudes), the recordings placed one after
    another with `gap` seconds between them, plus each recording's (start, end, label)."""
    frames, spans, offset = [], [], 0.0
    for path in paths:
        z = np.load(path)
        t0, t1 = float(z["t0"]), float(z["t1"])
        rows = []
        for key in z.files:
            if key.startswith("amp_"):
                link = key[4:]
                rows += [(offset + float(t) - t0, link, a) for t, a in zip(z[f"t_{link}"], z[key].astype(float))]
        rows.sort(key=lambda r: r[0])
        frames += rows
        spans.append((offset, offset + t1 - t0, str(z["label"])))
        offset += t1 - t0 + gap
    return frames, spans


def to_packet(link: str, amp: np.ndarray, macs: dict, seq: int) -> bytes:
    tx, rx = link.split(">")
    # the hub divides every frame by its own mean, so scaling to the int8 range only cuts rounding error
    scaled = amp * (120.0 / max(float(amp.max()), 1e-6))
    return make_packet(int(rx), macs[tx], scaled, seq, n_raw=ROUTER_PAIRS if tx == "R" else BOARD_PAIRS)
