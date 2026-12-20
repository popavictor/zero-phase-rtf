"""Shared definitions for the experiments.

Everything here reuses the code in zprt/ and scripts/; nothing in those folders
is modified. Results are written to experiments/results/*.json, figures to figures/.
"""
import glob, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from zprt import (Band, design_sos, demo_bands, ZeroPhaseEQ, zero_phase_offline,  # noqa: E402
                  ZeroEstimator, ZIREstimator, LPCEstimator, EQModel, time_constants)
from zprt.estimators import future_to_state                                         # noqa: E402
from zprt.signals import test_signals                                               # noqa: E402
from zprt.metrics import snr_db, seg_snr_median_db, error_band_db                  # noqa: E402

FS = 48000
HOP = 64
SKIP = int(0.25 * FS)                     # first/last 0.25 s excluded
RESULTS = os.path.join(HERE, "results")
FIGURES = (os.path.join(ROOT, "Article", "Figures") if os.path.isdir(os.path.join(ROOT, "Article"))
           else os.path.join(ROOT, "figures"))             # public repository: figures/
MODEL_SYN = os.path.join(ROOT, "models", "zp_nn.npz")
MODEL_MUS = os.path.join(ROOT, "models", "zp_nn_music.npz")

LPC = {"lpctiny": dict(order=8, window=512, horizon=256, update_every=8, method="autocorr"),
       "lpclite": dict(order=16, window=1024, horizon=512, update_every=4, method="autocorr"),
       "lpc": dict(order=32, window=2048, horizon=1024, update_every=1, method="burg")}


def settings():
    """Equalizer settings A, B, C and the extreme setting."""
    return {
        "A": design_sos(demo_bands(), FS),
        "B": design_sos([Band("peak", 100, 6.0, 4.0), Band("peak", 800, -4.0, 2.0),
                         Band("highshelf", 8000, 3.0, 0.707)], FS),
        "C": design_sos([Band("peak", 1000, 4.0, 1.5), Band("peak", 3000, -4.0, 2.5),
                         Band("highshelf", 8000, 5.0, 0.707)], FS),
        "X": design_sos([Band("peak", 50, 12.0, 2.0), Band("peak", 2000, -12.0, 3.0)], FS),
        "LR": design_sos([Band("lowpass", 120, 0.0, 0.7071)], FS),
    }


def synthetic_music(dur=4.0):
    s = test_signals(FS, dur)
    return {"music1": s["music_a"], "music2": s["music_b"]}


def all_synthetic(dur=4.0):
    s = test_signals(FS, dur)
    return {"music1": s["music_a"], "music2": s["music_b"], "bass_tones": s["bass_tones"],
            "pink_noise": s["pink_noise"], "sweep": s["log_sweep"]}


def load_neural(path=MODEL_SYN):
    from zprt.neural import NeuralModel
    return NeuralModel.load(path)


def make_estimator(kind, lpc=None, model=None):
    if kind == "zero":
        return ZeroEstimator()
    if kind == "zir":
        return ZIREstimator()
    if kind == "lpc":
        p = dict(LPC["lpc"], **(lpc or {}))
        return LPCEstimator(p["order"], p["window"], p["horizon"], p["method"], p["update_every"])
    if kind == "neural":
        from zprt.neural import NeuralEstimator
        return NeuralEstimator(model if model is not None else load_neural())
    raise ValueError(kind)


def run_py(sos, x, est, L=64, hop=HOP, crossfade=None):
    """Python engine. crossfade=None -> default F = min(L, D/2)."""
    xf = min(L, hop // 2) if crossfade is None else crossfade
    return ZeroPhaseEQ(sos, est, hop=hop, lookahead=L, crossfade=xf).run(x)


def metrics(ref, y):
    r, e = ref[SKIP:-SKIP], y[SKIP:-SKIP]
    return dict(ser=float(snr_db(r, e)), seg=float(seg_snr_median_db(r, e, FS)),
                hf=float(error_band_db(r, e, FS, 2000.0, FS / 2)))


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print(f"wrote {path}")
    return path


def load(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg):
        print(f"[{time.time() - self.t0:7.0f} s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Recordings (MUSDB18-HQ)
# ---------------------------------------------------------------------------
def load_excerpts(wav_dir, max_sec=30.0, offset_sec=30.0, names=None):
    """wav_dir: MUSDB18-HQ split folder, or an .npz written by experiments/rev_extract.py
    (the same 30-s excerpts, already resampled to 48 kHz and scaled to a peak of 0.5)."""
    if str(wav_dir).endswith(".npz"):
        d = np.load(wav_dir)
        return {k: d[k].astype(np.float64) / 65534.0 for k in sorted(d.files)
                if names is None or k in names}
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    out = {}
    paths = sorted(glob.glob(os.path.join(wav_dir, "**", "mixture.wav"), recursive=True))
    for p in paths:
        name = os.path.basename(os.path.dirname(p))
        if names is not None and name not in names:
            continue
        sr, x = wavfile.read(p)
        x = x.astype(np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        a = int(offset_sec * sr) if len(x) > (offset_sec + max_sec) * sr else 0
        x = x[a:a + int(max_sec * sr)]
        if len(x) < sr or not np.any(x):
            continue
        if sr != FS:
            x = resample_poly(x, FS, sr)
        out[name] = 0.5 * x / (np.max(np.abs(x)) + 1e-12)
    return out


def c_runner():
    """C core (double precision) through the ctypes binding."""
    from zprt.cbind import CZeroPhase
    hdr = {"syn": os.path.join(ROOT, "models", "zp_nn.h"),
           "mus": os.path.join(ROOT, "models", "zp_nn_music.h")}

    def run(sos, x, est, lpc=None, L=64, hop=HOP, crossfade=None, model="mus"):
        xf = min(L, hop // 2) if crossfade is None else crossfade
        return CZeroPhase(sos, est, hop, L, crossfade=xf, double=True, lpc=lpc,
                          model_header=hdr[model] if est == "neural" else None).run(x)
    return run


class SpreadLPCEstimator(LPCEstimator):
    """Autocorrelation LPC whose refit is spread over the R = update_every hops of a refit
    interval (C core: zp_set_lpc_spread): the window is taken at the first hop of the interval
    and the predictor computed from it is used from the last hop of the interval on."""

    def reset(self):
        super().reset()
        self.pending = None

    def predict(self, xhist):
        from zprt.estimators import lpc_autocorr, lpc_extrapolate, GUARD
        R = self.update_every
        ph = self.count % R
        if ph == 0:
            self.pending = xhist[-self.window:].copy()
        if ph == R - 1 and self.pending is not None:
            self.a = lpc_autocorr(self.pending, self.order)
        self.count += 1
        xf = lpc_extrapolate(self.a, xhist, self.horizon)
        peak = np.max(np.abs(xhist[-self.window:]))
        if not np.all(np.abs(xf) <= GUARD * peak):
            xf = np.zeros(self.horizon)
        return xf
