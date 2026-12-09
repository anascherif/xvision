"""Window features for one link: frames x 52 AGC-normalised subcarrier amplitudes."""
import numpy as np

N_SC = 52
MIN_FRAMES = 4
FS_RESAMPLE = 25.0
BANDS_HZ = ((0.0, 0.5), (0.5, 1.5), (1.5, 3.0), (3.0, 6.0))
FEAT_LEN = N_SC * 3 + len(BANDS_HZ)


def top_component(A: np.ndarray) -> np.ndarray:
    """Time series of the strongest principal component: most body-motion shows up there
    because a moving person changes all subcarriers together."""
    Ac = A - A.mean(0)
    if not np.any(Ac):
        return np.zeros(len(A))
    _, _, vt = np.linalg.svd(Ac, full_matrices=False)
    return Ac @ vt[0]


def resample(x: np.ndarray, t: np.ndarray, fs: float) -> np.ndarray:
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    if t[-1] - t[0] <= 0:
        return x[:1]
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    return np.interp(grid, t, x)


def band_energies(x: np.ndarray, fs: float, bands=BANDS_HZ, n_fft: int | None = None) -> np.ndarray:
    if len(x) < 4:
        return np.zeros(len(bands))
    x = (x - x.mean()) * np.hanning(len(x))
    n = n_fft or len(x)
    spec = np.abs(np.fft.rfft(x, n)) ** 2
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    return np.array([spec[(freq >= lo) & (freq < hi)].sum() for lo, hi in bands])


def window_features(A: np.ndarray, t: np.ndarray) -> np.ndarray:
    A = np.asarray(A, np.float64)
    t = np.asarray(t, np.float64)
    shape, spread = A.mean(0), A.std(0)
    change = np.abs(np.diff(A, axis=0)).mean(0) if len(A) > 1 else np.zeros(A.shape[1])
    pc = resample(top_component(A), t, FS_RESAMPLE)
    bands = np.log1p(band_energies(pc, FS_RESAMPLE, n_fft=64))
    return np.concatenate([shape, spread, change, bands]).astype(np.float32)


def feature_columns(ids: list, keep_shape) -> np.ndarray:
    cols = []
    for i, link in enumerate(ids):
        cols.extend(range(i * FEAT_LEN + (0 if keep_shape(link) else N_SC), (i + 1) * FEAT_LEN))
    return np.array(cols, dtype=int)


def link_set_features(windows: dict, ids: list) -> np.ndarray | None:
    parts = []
    for i in ids:
        w = windows.get(i)
        if w is None or len(w[0]) < MIN_FRAMES:
            return None
        parts.append(window_features(*w))
    return np.concatenate(parts) if parts else None
