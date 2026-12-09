"""Saves raw per-link amplitudes of each labelled recording, so models can be retrained offline."""
import os
import threading

import numpy as np


class RawRecorder:
    def __init__(self, folder: str):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.meta = None
        self.frames = {}
        self.lock = threading.Lock()

    def start(self, session: str, label: str, kind: str, now: float):
        with self.lock:
            self.meta = {"session": session, "label": label, "kind": kind, "t0": now}
            self.frames = {}

    def on_frame(self, link: str, amp: np.ndarray, t: float):
        with self.lock:
            if self.meta is None:
                return
            self.frames.setdefault(link, ([], []))
            self.frames[link][0].append(amp)
            self.frames[link][1].append(t)

    def stop(self, now: float) -> str | None:
        with self.lock:
            if self.meta is None:
                return None
            m, frames = self.meta, self.frames
            self.meta, self.frames = None, {}
        n = len([f for f in os.listdir(self.folder) if f.endswith(".npz")])
        path = os.path.join(self.folder, f"{n:04d}-{m['session']}-{m['kind']}-{m['label']}.npz")
        arrays = {}
        for k, (amps, ts) in frames.items():
            arrays[f"amp_{k}"] = np.array(amps, np.float32)
            arrays[f"t_{k}"] = np.array(ts)
        np.savez(path, session=m["session"], label=m["label"], kind=m["kind"], t0=m["t0"], t1=now, **arrays)
        return path
