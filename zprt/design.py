"""EQ design for zero-phase (forward-backward) operation.

A zero-phase EQ applies H(z) forward and H(1/z) backward, so its magnitude
response is |H|^2. Every section is therefore designed with HALF the dB gain
the user asks for. With the RBJ definition of Q (bandwidth measured at the
midpoint dB gain) the squared response keeps the requested centre frequency,
gain and bandwidth exactly.

Section kinds: 'peak', 'lowshelf', 'highshelf', 'lowpass', 'highpass'.
(|H|^2 of a 2nd-order Butterworth low/high-pass is a 4th-order
Linkwitz-Riley magnitude with zero phase.)
"""
from dataclasses import dataclass
from typing import Iterable, List
import numpy as np


@dataclass(frozen=True)
class Band:
    kind: str            # 'peak' | 'lowshelf' | 'highshelf' | 'lowpass' | 'highpass'
    f0: float            # Hz
    gain_db: float = 0.0  # gain of the zero-phase (squared) response
    q: float = 0.7071


def biquad(kind: str, f0: float, gain_db: float, q: float, fs: float) -> np.ndarray:
    """RBJ cookbook biquad, returned as [b0, b1, b2, 1, a1, a2] (plain, full-gain)."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowshelf":
        k = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * cw + k), 2 * A * ((A - 1) - (A + 1) * cw),
             A * ((A + 1) - (A - 1) * cw - k)]
        a = [(A + 1) + (A - 1) * cw + k, -2 * ((A - 1) + (A + 1) * cw),
             (A + 1) + (A - 1) * cw - k]
    elif kind == "highshelf":
        k = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + k), -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - k)]
        a = [(A + 1) - (A - 1) * cw + k, 2 * ((A - 1) - (A + 1) * cw),
             (A + 1) - (A - 1) * cw - k]
    elif kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    else:
        raise ValueError(f"unknown section kind: {kind}")
    b = np.asarray(b, float) / a[0]
    a = np.asarray(a, float) / a[0]
    return np.concatenate([b, a])


def design_sos(bands: Iterable[Band], fs: float) -> np.ndarray:
    """SOS matrix (K x 6) of the HALF-GAIN cascade H(z); the zero-phase EQ is |H|^2."""
    rows: List[np.ndarray] = []
    for bd in bands:
        rows.append(biquad(bd.kind, bd.f0, bd.gain_db / 2.0, bd.q, fs))
    if not rows:
        rows.append(np.array([1.0, 0, 0, 1, 0, 0]))
    return np.vstack(rows)


def zero_phase_response_db(sos: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Magnitude (dB) of the zero-phase EQ, i.e. of |H|^2, at `freqs` (Hz)."""
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs) / fs)
    h = np.ones_like(z)
    for b0, b1, b2, _, a1, a2 in sos:
        h *= (b0 + b1 * z + b2 * z * z) / (1 + a1 * z + a2 * z * z)
    return 40.0 * np.log10(np.abs(h) + 1e-300)


def time_constants(sos: np.ndarray) -> np.ndarray:
    """Decay time constant (samples) of each section's slowest pole: tau = -1/ln|p|."""
    taus = []
    for row in sos:
        p = np.roots([1.0, row[4], row[5]])
        r = max(np.max(np.abs(p)), 1e-12)
        taus.append(-1.0 / np.log(r) if r < 1 else np.inf)
    return np.asarray(taus)


def demo_bands() -> List[Band]:
    """A typical 5-band mastering-style setting used by the demos and tests."""
    return [
        Band("lowshelf", 90.0, +4.0, 0.707),
        Band("peak", 250.0, -3.0, 1.4),
        Band("peak", 1000.0, +3.0, 1.0),
        Band("peak", 3500.0, -2.5, 2.0),
        Band("highshelf", 9000.0, +4.0, 0.707),
    ]


def random_bands(rng: np.random.Generator, n_bands: int = None,
                 f_lo: float = 40.0, f_hi: float = 12000.0,
                 max_gain_db: float = 12.0, q_lo: float = 0.5, q_hi: float = 6.0) -> List[Band]:
    """Random EQ setting (used for training and for EQ-ensemble statistics)."""
    if n_bands is None:
        n_bands = int(rng.integers(2, 7))
    bands = []
    for i in range(n_bands):
        f0 = float(np.exp(rng.uniform(np.log(f_lo), np.log(f_hi))))
        g = float(rng.uniform(-max_gain_db, max_gain_db))
        u = rng.uniform()
        if u < 0.15 and f0 < 400:
            bands.append(Band("lowshelf", f0, g, 0.707))
        elif u < 0.3 and f0 > 2000:
            bands.append(Band("highshelf", f0, g, 0.707))
        else:
            q = float(np.exp(rng.uniform(np.log(q_lo), np.log(q_hi))))
            bands.append(Band("peak", f0, g, q))
    return bands
