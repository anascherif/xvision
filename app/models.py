"""Train on the earlier recording rounds, score only on the latest one."""
from collections import deque

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_PER_CLASS = 10
ROUNDS = ("train", "test", "round3", "round4", "round5")


class TrainError(ValueError):
    pass


def _main_model():
    # Gradient boosting (HistGradientBoosting, min_samples_leaf=20) scored 0.90 on a toy set that kNN
    # gets 1.00 on: with ~20 windows per class and 300+ features it splits on features that only
    # separate the training session by chance. Randomised trees average that out.
    return make_pipeline(StandardScaler(), ExtraTreesClassifier(
        n_estimators=300, max_features="sqrt", min_samples_leaf=2, random_state=0, n_jobs=-1))


def _knn():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))


def train_eval(X: np.ndarray, y: np.ndarray, sess: np.ndarray) -> dict:
    X, y, sess = np.asarray(X), np.asarray(y).astype(str), np.asarray(sess).astype(str)
    rounds = [r for r in ROUNDS if (sess == r).any()]
    last = rounds[-1] if len(rounds) > 1 else None
    te = sess == last
    tr = ~te
    labels = sorted(set(y[tr]))
    if len(labels) < 2:
        raise TrainError("need at least 2 classes in the training session")
    small = [f"{l} ({int((y[tr] == l).sum())})" for l in labels if (y[tr] == l).sum() < MIN_PER_CLASS]
    if small:
        raise TrainError(f"need at least {MIN_PER_CLASS} windows per class, too few: {', '.join(small)}")
    if not te.any():
        raise TrainError("record a test session (round 2) before training")
    gbm = _main_model().fit(X[tr], y[tr])
    knn = _knn().fit(X[tr], y[tr])
    p, pk = gbm.predict(X[te]), knn.predict(X[te])
    yt = y[te]
    all_labels = sorted(set(y))
    # the score above only saw round 1; the kept model also learns round 2, so it has seen the channel drift
    final = _main_model().fit(X, y)
    return {
        "model": final,
        "labels": labels,
        "acc_test": float((p == yt).mean()),
        "acc_test_knn": float((pk == yt).mean()),
        "per_class": {l: float((p[yt == l] == l).mean()) for l in sorted(set(yt))},
        "confusion": {l: {q: int(((yt == l) & (p == q)).sum()) for q in all_labels} for l in sorted(set(yt))},
        "test_round": last,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
    }


class Steady:
    """Averages the last `keep` probability vectors; the shown label only changes once a new
    label has led `hold` updates in a row, so one noisy window does not flip the display."""

    def __init__(self, keep: int = 10, hold: int = 4):
        self.history = deque(maxlen=keep)
        self.hold = hold
        self.shown = None
        self.streak = 0

    def clear(self):
        self.history.clear()
        self.shown, self.streak = None, 0

    def update(self, classes, proba) -> tuple[str, float, dict]:
        self.history.append(np.asarray(proba, float))
        avg = np.mean(self.history, axis=0)
        probs = {str(c): float(v) for c, v in zip(classes, avg)}
        lead = max(probs, key=probs.get)
        if self.shown not in probs:
            self.shown, self.streak = lead, 0
        elif lead == self.shown:
            self.streak = 0
        else:
            self.streak += 1
            if self.streak >= self.hold:
                self.shown, self.streak = lead, 0
        return self.shown, probs[self.shown], probs
