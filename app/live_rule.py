"""Training-free room state: empty, someone keeping still, or someone moving.

Each path's movement is compared with that path's own quiet level, learned from the last minutes, because
the absolute noise of a path changed up to 3x between sessions (board restarts, interference). On rounds 3-4
of 2026-12-09, simulated with the live estimate: empty room 100% right, a moving person found 98%, a still
person 80% (the still ones through the breathing rhythm).
"""
from collections import deque

import numpy as np

from app.breathing import STILL_SHARE

QUIET_SECS = 600.0
QUIET_PCT = 20
MIN_QUIET_SAMPLES = 60
MOVE_RATIO = 2.5
SMOOTH = 3
# a still person's breathing hovers around the threshold: in the simulation a 6 s hold cut "still shown as
# empty" from 20% to 4% with no false alarm in the empty room; leaving shows "empty" 6 s later
EMPTY_HOLD_SECS = 6.0


class RoomState:
    def __init__(self):
        self.history: dict[str, deque] = {}
        self.recent: dict[str, deque] = {}

    def reset_board(self, node: int):
        for key in [k for k in self.history if str(node) in k.split(">")]:
            self.history.pop(key, None)
            self.recent.pop(key, None)

    def update(self, stats: dict, now: float) -> dict[str, float]:
        ratios = {}
        for key, s in stats.items():
            if not s["alive"]:
                continue
            h = self.history.setdefault(key, deque())
            h.append((now, s["motion"]))
            while h and h[0][0] < now - QUIET_SECS:
                h.popleft()
            r = self.recent.setdefault(key, deque(maxlen=SMOOTH))
            r.append(s["motion"])
            if len(h) >= MIN_QUIET_SAMPLES:
                quiet = np.percentile([m for _, m in h], QUIET_PCT)
                ratios[key] = float(np.median(r) / max(quiet, 1e-6))
        return ratios


def decide_state(ratios: dict[str, float], rhythm: float | None) -> dict:
    moving = bool(ratios) and max(ratios.values()) >= MOVE_RATIO
    breathing = rhythm is not None and rhythm >= STILL_SHARE
    if moving:
        state = "moving"
    elif breathing:
        state = "still"
    else:
        state = "empty" if ratios else "learning"
    return {"present": state in ("moving", "still"), "state": state, "moving": moving, "still": state == "still",
            "source": "movement" if moving else "breathing rhythm" if breathing else "quiet room",
            "ratios": ratios, "threshold": MOVE_RATIO}


class Hold:
    def __init__(self):
        self.last_seen = None

    def apply(self, result: dict, now: float) -> dict:
        if result["present"]:
            self.last_seen = now
            return result
        if result["state"] == "empty" and self.last_seen is not None and now - self.last_seen < EMPTY_HOLD_SECS:
            return {**result, "present": True, "state": "still", "still": True, "source": "held"}
        return result
