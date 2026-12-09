"""Breathing rate from a still person's CSI. Experimental: chest motion is millimetres."""
import numpy as np

from app.features import band_energies, resample, top_component

MIN_SECONDS = 20.0
FS = 10.0
BREATH_HZ = (0.1, 0.5)
MOTION_HZ = (0.5, 3.0)
SHARE_SECS = 10.0
SHARE_FS = 12.5
# On the 2026-12-09 recordings (10 s windows, strongest path) the empty room never went above 0.28 and a
# still person was above 0.35 in 94% of windows, while the movement level of a still person equals the empty room.
STILL_SHARE = 0.35


def breathing_share(A: np.ndarray, t: np.ndarray) -> float | None:
    """Share of the strongest component's energy at breathing pace (0.15-0.6 Hz) out of 0.15-6 Hz."""
    A = np.asarray(A, np.float64)
    t = np.asarray(t, np.float64)
    if len(t) < 2 or t.max() - t.min() < 0.8 * SHARE_SECS:
        return None
    x = resample(top_component(A), t, SHARE_FS)
    n = np.arange(len(x))
    x = x - np.polyval(np.polyfit(n, x, 1), n)
    slow, fast = band_energies(x, SHARE_FS, [(0.15, 0.6), (0.6, 6.0)])
    return float(slow / (slow + fast + 1e-12))


def breathing_bpm(A: np.ndarray, t: np.ndarray) -> float | None:
    A = np.asarray(A, np.float64)
    t = np.asarray(t, np.float64)
    if len(t) < 2 or t.max() - t.min() < MIN_SECONDS:
        return None
    x = resample(top_component(A), t, FS)
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    breath, motion = band_energies(x, FS, (BREATH_HZ, MOTION_HZ))
    if breath <= 0 or motion > breath:
        return None
    n_fft = 8192
    xw = (x - x.mean()) * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(xw, n_fft))
    freq = np.fft.rfftfreq(n_fft, 1.0 / FS)
    sel = (freq >= BREATH_HZ[0]) & (freq <= BREATH_HZ[1])
    return float(freq[sel][spec[sel].argmax()] * 60.0)
