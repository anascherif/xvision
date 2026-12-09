"""Labelled feature windows for the two models: "activity" (incl. nobody) and "spot" (incl. empty)."""
import glob
import os
import pickle
import threading
import time

import numpy as np

from app.features import feature_columns, link_set_features
from app.models import Steady, TrainError, train_eval

WIN_SECS = 3.0
LEAD_SECS = 2.0
STEP_SECS = 0.5
KINDS = ("activity", "spot")
NOBODY = {"activity": "nobody", "spot": "empty"}
# Measured on two rounds 10 min apart (2026-12-09): the static subcarrier shape moved more between rounds than
# between spots, worst on the board-to-board 40 MHz paths (empty-room half-band gain ratio 0.63 -> 0.82).
# Spot accuracy went 0.12 -> 0.53 without it there; activities scored best on movement features alone.
KEEP_SHAPE = {"activity": lambda link: False, "spot": lambda link: link.startswith("R")}
# Same recordings, two rounds: 7 activities scored 0.65 (jumping 0.12, read as walking), these 4 groups 0.84.
# Recordings keep their own labels, so finer models can be trained again once there is more data.
GROUPS = {"activity": {"standing": "still", "sitting": "still", "lying": "still",
                       "jumping": "exercising", "squatting": "exercising", "waving": "exercising"}}


class Trainer:
    def __init__(self, hub, folder: str):
        self.hub = hub
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, "windows.npz")
        self.ids = None
        self.X, self.y, self.sess, self.kind = [], [], [], []
        self.rec = None
        self.models = {}
        self.history = {k: Steady() for k in KINDS}
        self.lock = threading.Lock()
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            d = np.load(self.path, allow_pickle=False)
            self.X, self.y = list(d["X"]), [str(v) for v in d["y"]]
            self.sess, self.kind = [str(v) for v in d["sess"]], [str(v) for v in d["kind"]]
            self.ids = [str(v) for v in d["ids"]] or None
        for k in KINDS:
            p = os.path.join(self.folder, f"model-{k}.pkl")
            if os.path.exists(p):
                with open(p, "rb") as f:
                    m = pickle.load(f)
                if m.get("win") == WIN_SECS and "cols" in m:
                    self.models[k] = m

    def _save(self):
        np.savez(self.path, X=np.array(self.X, np.float32), y=np.array(self.y), sess=np.array(self.sess),
                 kind=np.array(self.kind), ids=np.array(self.ids or [], dtype=str))

    def start(self, session: str, label: str, kind: str, now: float) -> str | None:
        if kind not in KINDS:
            return f"kind must be one of {KINDS}"
        active = self.hub.active_ids(now)
        with self.lock:
            if not active:
                return "no links are streaming"
            if self.ids and not set(self.ids) <= set(active):
                return f"links changed: recorded with {self.ids}, alive now {active}. Check the boards' power."
            self.ids = self.ids or active
            self.rec = {"session": session, "label": label, "kind": kind, "t0": now, "n": 0}
        return None

    def stop(self):
        with self.lock:
            rec, self.rec = self.rec, None
            self._save()
        return rec

    def tick(self, now: float):
        with self.lock:
            rec = self.rec
            if not rec or now - rec["t0"] < max(LEAD_SECS, WIN_SECS):
                return
            f = link_set_features(self.hub.windows(self.ids, now, WIN_SECS), self.ids)
            if f is None:
                return
            self.X.append(f); self.y.append(rec["label"]); self.sess.append(rec["session"]); self.kind.append(rec["kind"])
            rec["n"] += 1

    def counts(self) -> dict:
        out = {}
        with self.lock:
            for k, s, l in zip(self.kind, self.sess, self.y):
                out.setdefault(k, {}).setdefault(s, {}).setdefault(l, 0)
                out[k][s][l] += 1
        return out

    def clear(self, kind: str | None = None, label: str | None = None):
        with self.lock:
            keep = [i for i in range(len(self.y)) if not ((kind is None or self.kind[i] == kind) and (label is None or self.y[i] == label))]
            self.X = [self.X[i] for i in keep]; self.y = [self.y[i] for i in keep]
            self.sess = [self.sess[i] for i in keep]; self.kind = [self.kind[i] for i in keep]
            if not self.X:
                self.ids = None
            for k in ([kind] if kind else KINDS):
                if label is None:
                    self.models.pop(k, None)
                    p = os.path.join(self.folder, f"model-{k}.pkl")
                    if os.path.exists(p):
                        os.remove(p)
            self._save()

    def train(self, kind: str) -> dict:
        with self.lock:
            sel = [i for i, k in enumerate(self.kind) if k == kind]
            X = np.array([self.X[i] for i in sel]); y = np.array([self.y[i] for i in sel]); s = np.array([self.sess[i] for i in sel])
            ids = list(self.ids or [])
        if not len(sel):
            raise TrainError(f"no {kind} recordings yet")
        cols = feature_columns(ids, KEEP_SHAPE[kind])
        groups = GROUPS.get(kind, {})
        y = np.array([groups.get(v, v) for v in y])
        r = train_eval(X[:, cols], y, s)
        model = r.pop("model")
        r["trained_at"] = time.time()
        with self.lock:
            self.models[kind] = {"model": model, "scores": r, "cols": cols, "win": WIN_SECS}
            self.history[kind].clear()
        with open(os.path.join(self.folder, f"model-{kind}.pkl"), "wb") as f:
            pickle.dump(self.models[kind], f)
        return r

    def scores(self) -> dict:
        return {k: m["scores"] for k, m in self.models.items()}

    def estimate(self, kind: str, now: float) -> dict | None:
        m = self.models.get(kind)
        if not m or not self.ids:
            return None
        f = link_set_features(self.hub.windows(self.ids, now, WIN_SECS), self.ids)
        if f is None:
            return {"status": "waiting for links"}
        model = m["model"]
        proba = model.predict_proba(f[m["cols"]].reshape(1, -1))[0]
        label, conf, probs = self.history[kind].update(model.classes_, proba)
        return {"status": "ok", "label": label, "conf": conf, "probs": probs, "nobody": probs.get(NOBODY[kind])}

    def rebuild(self, raw_folder: str) -> int:
        """Recompute every window from the raw recordings (after a change to the windows or features)."""
        X, y, sess, kind = [], [], [], []
        ids = list(self.ids or [])
        for path in sorted(glob.glob(os.path.join(raw_folder, "*.npz"))):
            z = np.load(path, allow_pickle=False)
            data = {f[4:]: (z[f], z["t_" + f[4:]]) for f in z.files if f.startswith("amp_")}
            ids = ids or sorted(data)
            t0, t1 = float(z["t0"]), float(z["t1"])
            for now in np.arange(t0 + max(LEAD_SECS, WIN_SECS), t1 + 1e-9, STEP_SECS):
                w = {}
                for link, (A, t) in data.items():
                    m = (t > now - WIN_SECS) & (t <= now)
                    w[link] = (A[m], t[m])
                f = link_set_features(w, ids)
                if f is not None:
                    X.append(f); y.append(str(z["label"])); sess.append(str(z["session"])); kind.append(str(z["kind"]))
        with self.lock:
            self.X, self.y, self.sess, self.kind = X, y, sess, kind
            self.ids = ids or None
            self._save()
        self.clear_models()
        return len(X)

    def clear_models(self):
        with self.lock:
            self.models.clear()
            for k in KINDS:
                self.history[k].clear()
                p = os.path.join(self.folder, f"model-{k}.pkl")
                if os.path.exists(p):
                    os.remove(p)
