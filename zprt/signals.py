"""
Synthetic music-like test/training signals (deterministic from a seed).
"""
import numpy as np


def _adsr(n, fs, a, d, s, r_tau, rng):
    t = np.arange(n) / fs
    env = np.minimum(t / max(a, 1e-4), 1.0) * (s + (1 - s) * np.exp(-np.maximum(t - a, 0) / max(d, 1e-3)))
    rel = int(n * rng.uniform(0.6, 0.95))
    env[rel:] *= np.exp(-(np.arange(n - rel) / fs) / r_tau)
    return env


def _note(f0, dur, fs, rng, bright=1.0):
    n = int(dur * fs)
    t = np.arange(n) / fs
    vib = 1.0 + rng.uniform(0, 0.006) * np.sin(2 * np.pi * rng.uniform(4, 7) * t + rng.uniform(0, 6.28))
    ph = 2 * np.pi * np.cumsum(f0 * vib) / fs
    y = np.zeros(n)
    nh = int(min(24, (0.45 * fs) // f0))
    roll = rng.uniform(1.0, 2.2) / bright
    for h in range(1, nh + 1):
        inh = np.sqrt(1 + 2e-4 * h * h)
        y += (h ** -roll) * np.exp(-t * rng.uniform(0.0, 1.5) * h) * np.sin(h * inh * ph + rng.uniform(0, 6.28))
    env = _adsr(n, fs, rng.uniform(0.002, 0.05), rng.uniform(0.05, 0.6), rng.uniform(0.2, 0.9),
                rng.uniform(0.02, 0.2), rng)
    return y * env


def _kick(fs, rng):
    n = int(0.35 * fs); t = np.arange(n) / fs
    f = 45 + 110 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(f) / fs) * np.exp(-t / rng.uniform(0.06, 0.15))


def _noise_hit(fs, rng, tau, hp):
    n = int(6 * tau * fs)
    x = rng.standard_normal(n)
    if hp:
        x = np.diff(x, prepend=0.0)
    return x * np.exp(-np.arange(n) / (tau * fs))


def pink_noise(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X)); f[0] = 1
    y = np.fft.irfft(X / np.sqrt(f), n)
    return y / (np.std(y) + 1e-12)


def synth_music(dur=8.0, fs=48000, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    y = np.zeros(n + fs)
    bpm = rng.uniform(70, 150); beat = 60.0 / bpm
    scale = np.array([0, 2, 3, 5, 7, 8, 10])
    root = rng.uniform(36, 48)                     # MIDI
    def midi(m): return 440.0 * 2 ** ((m - 69) / 12)
    def add(sig, t0, g):
        i = int(t0 * fs)
        if i < n:
            m = min(len(sig), len(y) - i); y[i:i + m] += g * sig[:m]
    t = 0.0
    while t < dur:
        if rng.uniform() < 0.9:                    # bass
            add(_note(midi(root + rng.choice(scale) - 12 * rng.integers(0, 2)), beat * rng.choice([1, 2]), fs, rng, 0.7), t, 0.5)
        if rng.uniform() < 0.7:                    # chord
            for dm in rng.choice(scale, 3, replace=False):
                add(_note(midi(root + 12 + dm), beat * rng.choice([2, 4]), fs, rng), t, 0.18)
        for sub in range(4):                       # melody / plucks
            if rng.uniform() < 0.45:
                add(_note(midi(root + 24 + rng.choice(scale) + 12 * rng.integers(0, 2)), beat * rng.uniform(0.2, 1.0), fs, rng, 1.5),
                    t + sub * beat / 4, 0.15)
        if rng.uniform() < 0.8:
            add(_kick(fs, rng), t, 0.6)
        if rng.uniform() < 0.6:
            add(_noise_hit(fs, rng, rng.uniform(0.02, 0.08), False), t + beat / 2, 0.15)   # snare-ish
        for sub in range(2):
            if rng.uniform() < 0.7:
                add(_noise_hit(fs, rng, rng.uniform(0.004, 0.02), True), t + sub * beat / 2, 0.06)  # hat
        t += beat
    y = y[:n] + 0.003 * pink_noise(n, rng)
    return y / (np.max(np.abs(y)) + 1e-12) * 0.7


def test_signals(fs=48000, dur=6.0):
    """Named evaluation signals."""
    rng = np.random.default_rng(1234)
    n = int(dur * fs); t = np.arange(n) / fs
    sweep = 0.5 * np.sin(2 * np.pi * 20 * (dur / np.log(1000)) * (np.exp(t / dur * np.log(1000)) - 1))
    return {
        "music_a": synth_music(dur, fs, 101),
        "music_b": synth_music(dur, fs, 202),
        "bass_tones": sum(0.2 * np.sin(2 * np.pi * f * t + p) for f, p in [(55, 0.3), (82.4, 1.1), (110, 2.0), (220, 0.5)]),
        "pink_noise": 0.2 * pink_noise(n, rng),
        "log_sweep": sweep,
    }


def synth_misc(dur=6.0, fs=48000, seed=0):
    """Non-musical material (stationary tones, sweeps, coloured noise, mixtures) so that a
    trained estimator does not unlearn the cases where linear prediction is already right."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs); t = np.arange(n) / fs
    kind = seed % 5
    if kind == 0:                                   # stationary multi-sine, slow AM
        y = np.zeros(n)
        for _ in range(int(rng.integers(1, 9))):
            f = np.exp(rng.uniform(np.log(30), np.log(8000)))
            am = 1 + rng.uniform(0, 0.5) * np.sin(2 * np.pi * rng.uniform(0.2, 6) * t + rng.uniform(0, 6.28))
            y += rng.uniform(0.2, 1.0) * am * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    elif kind == 1:                                 # sweep (log or linear, up or down)
        f1, f2 = np.exp(rng.uniform(np.log(20), np.log(16000), 2))
        if rng.uniform() < 0.5:
            f = f1 * (f2 / f1) ** (t / dur)
        else:
            f = f1 + (f2 - f1) * t / dur
        y = np.sin(2 * np.pi * np.cumsum(f) / fs)
    elif kind == 2:                                 # colored noise
        X = np.fft.rfft(rng.standard_normal(n))
        f = np.arange(len(X), dtype=float); f[0] = 1
        y = np.fft.irfft(X * f ** (-rng.uniform(0.0, 1.2)), n)
    elif kind == 3:                                 # tones + noise, from barely audible to dominant
        col = pink_noise(n, rng) if rng.uniform() < 0.5 else rng.standard_normal(n)
        y = col * 10.0 ** rng.uniform(-3.5, -0.3)
        for _ in range(int(rng.integers(1, 5))):
            f = np.exp(rng.uniform(np.log(40), np.log(2000)))
            y += rng.uniform(0.2, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    else:                                           # gated bursts of tones / noise (onsets, decays)
        y = np.zeros(n)
        pos = 0
        while pos < n:
            ln = int(rng.uniform(0.05, 0.8) * fs)
            tt = np.arange(ln) / fs
            f = np.exp(rng.uniform(np.log(40), np.log(4000)))
            seg = np.sin(2 * np.pi * f * tt + rng.uniform(0, 6.28)) if rng.uniform() < 0.7 else rng.standard_normal(ln)
            seg = seg * np.exp(-tt / rng.uniform(0.02, 1.0)) * rng.uniform(0.1, 1.0)
            m = min(ln, n - pos); y[pos:pos + m] += seg[:m]
            pos += int(ln * rng.uniform(0.5, 1.5))
    return y / (np.max(np.abs(y)) + 1e-12) * rng.uniform(0.1, 0.7)
