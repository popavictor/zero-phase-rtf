#!/usr/bin/env python3
"""Experiments on synthetic signals (Python reference engine, double precision).

    python experiments/rev_synth.py horizon     # horizon P and truncation of the future
    python experiments/rev_synth.py limits      # SER versus look-ahead / time constant
    python experiments/rev_synth.py ablation    # one-at-a-time LPC parameter ablation
    python experiments/rev_synth.py bands       # error per frequency band, L = 64 and 256
    python experiments/rev_synth.py crossfade   # crossfade shapes and adaptive length
    python experiments/rev_synth.py fir         # optimized FIR and hybrid IIR-FIR baselines
    python experiments/rev_synth.py extreme     # effective response for the extreme setting
    python experiments/rev_synth.py proxy       # Gramian proxy vs. emitted error per hop

Each command writes experiments/results/<command>.json.
"""
import argparse, os, sys
import numpy as np
from scipy.signal import sosfilt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import (FS, HOP, LPC, settings, synthetic_music, all_synthetic, make_estimator, run_py,
                        metrics, save, Timer, zero_phase_offline, EQModel, design_sos, Band,
                        time_constants, future_to_state, ZeroPhaseEQ, snr_db, SKIP, load_neural)
from zprt.statespace import obs_gramian, _doubling
from zprt.core import fade_in


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class OracleTruncated:
    """True future input up to the horizon P, zero after it (forward ringing kept): the LPC
    estimator with a perfect predictor. Isolates the error of truncating the future at P."""
    name = "oracle_trunc"

    def __init__(self, x, P):
        self.x = np.concatenate([np.asarray(x, float), np.zeros(P + 8192)])
        self.P = int(P)
        self.hist_len = 1

    def prepare(self, eq, hop, lookahead):
        self.eq, self.K = eq, eq.K

    def reset(self):
        pass

    def estimate(self, xhist, zf, e):
        return future_to_state(self.eq, self.x[e:e + self.P], zf)


def mean_over(sigs, fn):
    vals = [fn(x) for x in sigs.values()]
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def eval_est(sos, sigs, make, L=64, hop=HOP, crossfade=None, refs=None):
    out = {}
    for n, x in sigs.items():
        ref = refs[n] if refs else zero_phase_offline(sos, x)
        out[n] = metrics(ref, run_py(sos, x, make(x), L, hop, crossfade))
    return out


def ctrl_gramian(eq):
    """G = sum_m A^m psi0 psi0' A^m'  (white-input covariance of the future-input state term)."""
    return _doubling(np.outer(eq.psi0, eq.psi0), eq.A, eq.A.T)


# ---------------------------------------------------------------------------
def cmd_horizon(a):
    log = Timer()
    eqs = settings()
    sigs = dict(synthetic_music(), bass_tones=all_synthetic()["bass_tones"])
    Ps_or = [64, 128, 256, 512, 1024, 2048, 4096]
    Ps_lpc = [256, 512, 1024, 2048, 4096]
    out = {"analytic": {}, "oracle": {}, "lpc": {}, "tau": {}}
    for st in ("A", "B", "X"):
        sos = eqs[st]
        eq = EQModel(sos)
        out["tau"][st] = [float(t) for t in time_constants(sos)]
        G = ctrl_gramian(eq)
        for L in (64, 128):
            W = obs_gramian(eq.A, eq.C, L)
            tot = np.trace(W @ G)
            fr = {}
            for P in Ps_or + [8192]:
                AP = np.linalg.matrix_power(eq.A, P)
                fr[str(P)] = float(np.trace(W @ AP @ G @ AP.T) / tot)
            out["analytic"][f"{st}-L{L}"] = fr              # share of white-future error energy beyond P
            refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
            o = {}
            for P in Ps_or:
                o[str(P)] = eval_est(sos, sigs, lambda x, P=P: OracleTruncated(x, P), L, refs=refs)
            out["oracle"][f"{st}-L{L}"] = o
            log(f"oracle {st} L={L}: " + " ".join(f"{P}:{np.mean([v['ser'] for v in o[str(P)].values()]):.1f}" for P in Ps_or))
            l = {}
            for P in Ps_lpc:
                l[str(P)] = eval_est(sos, sigs, lambda x, P=P: make_estimator("lpc", dict(horizon=P)), L, refs=refs)
            out["lpc"][f"{st}-L{L}"] = l
            log(f"lpc    {st} L={L}: " + " ".join(f"{P}:{np.mean([v['ser'] for v in l[str(P)].values()]):.1f}" for P in Ps_lpc))
            save("horizon", out)


# ---------------------------------------------------------------------------
def cmd_limits(a):
    log = Timer()
    sigs = synthetic_music()
    model = load_neural()
    Ls = [16, 32, 64, 128, 256, 512]
    bands = [(f, q) for f in (50, 100, 200, 400, 1000) for q in (1.0, 4.0)]
    out = {"bands": [], "Ls": Ls}
    for f, q in bands:
        sos = design_sos([Band("peak", f, 6.0, q)], FS)
        tau = float(time_constants(sos)[0])
        refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
        row = {"f": f, "q": q, "tau": tau, "ser": {}}
        for est in ("zero", "zir", "lpc", "neural"):
            row["ser"][est] = []
            for L in Ls:
                r = eval_est(sos, sigs, lambda x, est=est: make_estimator(est, model=model), L, refs=refs)
                row["ser"][est].append(float(np.mean([v["ser"] for v in r.values()])))
        out["bands"].append(row)
        log(f"peak {f} Hz Q={q} tau={tau:.0f}: " + "; ".join(f"{e} " + ",".join(f"{v:.1f}" for v in s) for e, s in row["ser"].items()))
        save("limits", out)


# ---------------------------------------------------------------------------
def lpc_ops(p, N, P, R, method, K=5):
    """Multiply-adds per hop: fitting amortized over R hops, extrapolation,
    and the map to the state with the Psi table."""
    fit = 5 * N * p if method == "burg" else N * (p + 2) + p * p
    return dict(fit=fit / R, extrap=P * p, map=2 * K * P, total=fit / R + P * p + 2 * K * P)


def cmd_ablation(a):
    log = Timer()
    sos = settings()["A"]
    s = all_synthetic()
    sigs = {k: s[k] for k in ("music1", "music2", "bass_tones", "pink_noise")}
    refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
    out = {}
    for base_name in ("lpc", "lpctiny"):
        base = dict(LPC[base_name])
        grid = [("base", None)]
        for k, vals in (("order", [8, 16, 32, 64]), ("window", [512, 1024, 2048, 4096]),
                        ("horizon", [256, 512, 1024, 2048]), ("update_every", [1, 2, 4, 8, 16]),
                        ("method", ["burg", "autocorr"])):
            for v in vals:
                if v != base[k]:
                    grid.append((k, v))
        res = []
        for k, v in grid:
            cfg = dict(base) if k == "base" else dict(base, **{k: v})
            if cfg["window"] < 2 * cfg["order"]:
                continue
            r = eval_est(sos, sigs, lambda x, cfg=cfg: make_estimator("lpc", cfg), 64, refs=refs)
            ops = lpc_ops(cfg["order"], cfg["window"], cfg["horizon"], cfg["update_every"], cfg["method"])
            res.append(dict(param=k, value=v, cfg=cfg, ser={n: r[n]["ser"] for n in r},
                            music=float(np.mean([r["music1"]["ser"], r["music2"]["ser"]])), ops=ops))
            log(f"{base_name} {k}={v}: music {res[-1]['music']:.2f}  tones {r['bass_tones']['ser']:.1f}  "
                f"pink {r['pink_noise']['ser']:.1f}  ops {ops['total']:.0f}")
        out[base_name] = res
        save("ablation", out)


# ---------------------------------------------------------------------------
def third_octave_err(ref, y, fs=FS):
    """Error energy per 1/3-octave band (20 Hz - 20 kHz), relative to the total reference energy, dB."""
    r, e = ref[SKIP:-SKIP], (y - ref)[SKIP:-SKIP]
    R = np.abs(np.fft.rfft(r)) ** 2
    E = np.abs(np.fft.rfft(e)) ** 2
    f = np.fft.rfftfreq(len(r), 1 / fs)
    centers = 1000 * 2.0 ** (np.arange(-17, 14) / 3)
    out = []
    for c in centers:
        m = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(E[m].sum() / R.sum() + 1e-30))
    return centers, np.array(out)


def cmd_bands(a):
    """Where in frequency does each estimator leave its error?"""
    log = Timer()
    sos = settings()["A"]
    sigs = synthetic_music()
    refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
    model = load_neural()
    eq = EQModel(sos)
    out = {"tau": [float(t) for t in time_constants(sos)], "curves": {}, "lowband": {}, "state": {}}
    cfgs = {"zero": ("zero", None), "lpc": ("lpc", None), "lpc_P256": ("lpc", dict(horizon=256)),
            "neural": ("neural", None), "oracle": ("oracle", None)}
    for L in (64, 256):
        W = obs_gramian(eq.A, eq.C, L)
        for name, (est, extra) in cfgs.items():
            spec, low, sec = [], [], []
            for n, x in sigs.items():
                if est == "oracle":
                    e = OracleTruncated(x, 8192)
                else:
                    e = make_estimator(est, extra, model)
                rec = StateRecorder(e, x)
                y = run_py(sos, x, rec, L)
                c, s = third_octave_err(refs[n], y)
                spec.append(s)
                # share of the output-error energy (Gramian-weighted state error) per section block
                ds = np.array(rec.ds)
                tot = np.einsum("ij,jk,ik->", ds, W, ds)
                blk = []
                for k in range(eq.K):
                    Wk = np.zeros_like(W); Wk[2 * k:2 * k + 2, :] = W[2 * k:2 * k + 2, :]
                    blk.append(float(np.einsum("ij,jk,ik->", ds, Wk, ds) / tot))
                sec.append(blk)
                r, ee = refs[n][SKIP:-SKIP], (y - refs[n])[SKIP:-SKIP]
                low.append(float(snr_db(r, r + ee)))
            out["curves"][f"{name}-L{L}"] = np.mean(spec, 0).tolist()
            out["state"][f"{name}-L{L}"] = np.mean(sec, 0).tolist()
            out["lowband"][f"{name}-L{L}"] = float(np.mean(low))
            out["centers"] = c.tolist()
            log(f"L={L} {name}: SER {np.mean(low):.1f}  section shares " + " ".join(f"{v:.2f}" for v in np.mean(sec, 0)))
    save("bands", out)


class StateRecorder:
    """Wraps an estimator and records the state error s_hat - s_true at every edge."""

    def __init__(self, est, x):
        self.est = est
        self.x = np.concatenate([np.asarray(x, float), np.zeros(16384)])
        self.hist_len = getattr(est, "hist_len", 0)
        self.ds = []

    def prepare(self, eq, hop, lookahead):
        self.eq = eq
        self.est.prepare(eq, hop, lookahead)

    def reset(self):
        self.est.reset(); self.ds = []

    def estimate(self, xhist, zf, e):
        s = self.est.estimate(xhist, zf, e)
        s_true = future_to_state(self.eq, self.x[e:e + 16384], zf)
        if SKIP <= e <= len(self.x) - 16384 - SKIP:
            self.ds.append((np.asarray(s) - s_true).ravel())
        return s


# ---------------------------------------------------------------------------
SHAPES = {
    "linear": lambda u: u,
    "sin2": lambda u: np.sin(0.5 * np.pi * u) ** 2,                       # default (C1)
    "smoothstep5": lambda u: u ** 3 * (10 - 15 * u + 6 * u * u),          # C2
}


class FadeEQ(ZeroPhaseEQ):
    """Engine with a selectable crossfade shape and, optionally, an adaptive fade length:
    the fade is lengthened to F_max only when the two estimates disagree strongly."""

    def __init__(self, sos, est, L, F, shape="sin2", adaptive=None):
        self.shape, self.adaptive, self.Fmax = shape, adaptive, F
        super().__init__(sos, est, hop=HOP, lookahead=L, crossfade=F)
        self.nlong = 0; self.nhops = 0

    def weights(self, F):
        u = np.arange(F) / F
        return SHAPES[self.shape](u)

    def _hop(self, x):
        D, L = self.D, self.L
        v, self.zf = sosfilt(self.sos, x, zi=self.zf)
        self.e += D
        H = len(self.xhist)
        self.xhist = x[-H:].copy() if D >= H else np.concatenate([self.xhist[D:], x])
        s_hat = self.est.estimate(self.xhist, self.zf, self.e)
        seg = np.concatenate([self.v_tail, v])
        r, _ = sosfilt(self.sos, seg[::-1], zi=np.asarray(s_hat, float).reshape(self.K, 2))
        yseg = r[::-1]
        out = yseg[:D].copy()
        Fm = self.Fmax
        if Fm and self.old is not None:
            F = Fm
            if self.adaptive is not None:
                fmin, thr = self.adaptive
                d = np.sqrt(np.mean((out[:Fm] - self.old) ** 2))
                lev = np.sqrt(np.mean(out[:Fm] ** 2)) + 1e-12
                F = Fm if d / lev > thr else fmin
                self.nlong += F == Fm; self.nhops += 1
            w = self.weights(F)
            out[:F] = (1 - w) * self.old[:F] + w * out[:F]
        if Fm:
            self.old = yseg[D:D + Fm].copy()
        self.v_tail = seg[D:]
        return out


def cmd_crossfade(a):
    log = Timer()
    sos = settings()["A"]
    sigs = synthetic_music()
    refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
    out = {"shapes": {}, "adaptive": {}}

    def ev(est, F, shape="sin2", adaptive=None):
        ms, frac = [], []
        for n, x in sigs.items():
            eng = FadeEQ(sos, make_estimator(est), 64, F, shape, adaptive)
            y = eng.run(x)
            ms.append(metrics(refs[n], y))
            frac.append(eng.nlong / max(eng.nhops, 1))
        return dict(ser=float(np.mean([m["ser"] for m in ms])), hf=float(np.mean([m["hf"] for m in ms])),
                    long_share=float(np.mean(frac)))
    for est in ("zero", "lpc"):
        for shape in SHAPES:
            for F in (8, 16, 32, 64):
                out["shapes"][f"{est}-{shape}-{F}"] = r = ev(est, F, shape)
                log(f"{est} {shape} F={F}: SER {r['ser']:.2f} HF {r['hf']:.1f}")
        for fmin in (8, 16):
            for thr in (0.003, 0.01, 0.03, 0.1):
                out["adaptive"][f"{est}-{fmin}-32-{thr}"] = r = ev(est, 32, "sin2", (fmin, thr))
                log(f"{est} adaptive {fmin}/32 thr={thr}: SER {r['ser']:.2f} HF {r['hf']:.1f} long {r['long_share']:.2f}")
        save("crossfade", out)


# ---------------------------------------------------------------------------
def zp_impulse(sos, L):
    """Impulse response of the zero-phase equalizer, taps -L..L."""
    n = 1 << 16
    d = np.zeros(n); d[n // 2] = 1.0
    h = zero_phase_offline(sos, d)
    return h[n // 2 - L:n // 2 + L + 1]


def fir_freq_design(sos, L, minimax=False, iters=60):
    """Linear-phase (zero-phase) FIR with 2L+1 taps approximating |H|^2. The design grid is
    logarithmic from 10 Hz to Nyquist (so low frequencies get the same resolution per octave as
    high ones, i.e. 1/f weighting), plus a coarse linear grid that pins the whole band.
    Weighted least squares, or minimax by Lawson's iteratively reweighted least squares."""
    from zprt.design import zero_phase_response_db
    f = np.unique(np.concatenate([np.geomspace(10, FS / 2, 1500), np.linspace(0, FS / 2, 200)]))
    D = 10 ** (zero_phase_response_db(sos, f, FS) / 20)
    w0 = 2 * np.pi * f / FS
    C = np.cos(np.outer(w0, np.arange(L + 1)))          # A(w) = c0 + 2 sum c_k cos(k w)
    C[:, 1:] *= 2
    lw = np.ones_like(f)
    for _ in range(iters if minimax else 1):
        sw = np.sqrt(lw)
        c, *_ = np.linalg.lstsq(C * sw[:, None], D * sw, rcond=None)
        if minimax:
            err = np.abs(C @ c - D)
            lw = lw * (err + 1e-12)
            lw = lw / lw.mean()
    return np.concatenate([c[:0:-1], [c[0]], c[1:]])


_PSD = None


def music_psd():
    """Long-term PSD of synthetic training music (seeds of the training set, not the test signals)."""
    global _PSD
    if _PSD is None:
        from scipy.signal import welch
        from zprt.signals import synth_music
        ps = []
        for sd in range(1000, 1012, 2):
            f, p = welch(synth_music(6.0, FS, sd), FS, nperseg=8192)
            ps.append(p)
        _PSD = (f, np.mean(ps, 0))
    return _PSD


def fir_psd_design(sos, L):
    """SER-optimal linear-phase FIR with 2L+1 taps for signals with the training PSD:
    least squares on a dense linear grid weighted by the PSD (Wiener-type design)."""
    from zprt.design import zero_phase_response_db
    f, p = music_psd()
    D = 10 ** (zero_phase_response_db(sos, np.maximum(f, 1e-3), FS) / 20)
    C = np.cos(np.outer(2 * np.pi * f / FS, np.arange(L + 1)))
    C[:, 1:] *= 2
    sw = np.sqrt(p / p.max() + 1e-9)
    c, *_ = np.linalg.lstsq(C * sw[:, None], D * sw, rcond=None)
    return np.concatenate([c[:0:-1], [c[0]], c[1:]])


def apply_zp_fir(h, x):
    L = (len(h) - 1) // 2
    y = np.convolve(x, h)
    return y[L:L + len(x)]


def hybrid(sos, x, L):
    """Hybrid IIR-FIR: sections with time constant above L/2 are applied as causal
    minimum-phase IIR sections with the full (squared-response) gain; the remaining sections as
    a linear-phase FIR with 2L+1 taps (truncated zero-phase impulse response)."""
    from zprt.design import biquad
    taus = time_constants(sos)
    slow = taus > L / 2
    y = x.copy()
    if np.any(~slow):
        y = apply_zp_fir(zp_impulse(sos[~slow], L), y)
    if np.any(slow):
        # |H_k|^2 as one causal section: H_k(z)^2 has the right magnitude and minimum phase
        s2 = np.vstack([sos[slow], sos[slow]])
        y = sosfilt(s2, y)
    return y


def cmd_fir(a):
    log = Timer()
    eqs = settings()
    sigs = synthetic_music()
    model = load_neural()
    out = {}
    for st in ("A", "B", "C"):
        sos = eqs[st]
        refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
        for L in (64, 128):
            h_tr = zp_impulse(sos, L)
            designs = {"truncated": h_tr, "hann": h_tr * np.hanning(2 * L + 3)[1:-1],
                       "wls_log": fir_freq_design(sos, L), "minimax_log": fir_freq_design(sos, L, minimax=True),
                       "wls_psd": fir_psd_design(sos, L)}
            r = {}
            for k, h in designs.items():
                r[k] = float(np.mean([metrics(refs[n], apply_zp_fir(h, x))["ser"] for n, x in sigs.items()]))
            r["hybrid"] = float(np.mean([metrics(refs[n], hybrid(sos, x, L))["ser"] for n, x in sigs.items()]))
            for est in ("zero", "lpc", "neural"):
                rr = eval_est(sos, sigs, lambda x, est=est: make_estimator(est, model=model), L, refs=refs)
                r[est] = float(np.mean([v["ser"] for v in rr.values()]))
            out[f"{st}-L{L}"] = r
            log(f"{st} L={L}: " + " ".join(f"{k} {v:.1f}" for k, v in r.items()))
    save("fir", out)


# ---------------------------------------------------------------------------
def cmd_extreme(a):
    """Effective magnitude/phase of the real-time system for the extreme setting."""
    from scipy.signal import csd, welch
    from zprt.design import zero_phase_response_db
    log = Timer()
    sos = settings()["X"]
    model = load_neural()
    rng = np.random.default_rng(7)
    from zprt.signals import pink_noise
    noise = 0.2 * pink_noise(int(20 * FS), rng)
    mus = synthetic_music(8.0)
    t = np.arange(int(1.0 * FS)) / FS
    burst = np.zeros(int(1.5 * FS))
    env = np.sin(np.pi * np.clip(t / 0.4, 0, 1)) ** 2 * (t < 0.4)
    burst[int(0.3 * FS):int(0.3 * FS) + len(t)] = 0.5 * env * np.sin(2 * np.pi * 50 * t)
    out = {"f": None, "ref_db": None, "sys": {}, "burst": {}, "eer": {}}
    nper = 1 << 15
    for L in (64, 128):
        for est in ("zero", "lpc", "neural"):
            key = f"{est}-L{L}"
            y = run_py(sos, noise, make_estimator(est, model=model), L)
            f, Sxy = csd(noise, y, FS, nperseg=nper)
            _, Sxx = welch(noise, FS, nperseg=nper)
            Hs = Sxy / Sxx
            m = (f >= 20) & (f <= 2000)
            out["f"] = f[m].tolist()
            out["ref_db"] = zero_phase_response_db(sos, f[m], FS).tolist()
            ph = np.angle(Hs[m])
            out["sys"][key] = dict(mag_db=(20 * np.log10(np.abs(Hs[m]))).tolist(), phase_deg=np.degrees(ph).tolist())
            yb = run_py(sos, burst, make_estimator(est, model=model), L)
            out["burst"][key] = yb[::8].tolist()
            # effect-to-error ratio: energy of the equalizer's change vs. energy of the deviation
            ee = []
            for n, x in mus.items():
                ref = zero_phase_offline(sos, x)
                yy = run_py(sos, x, make_estimator(est, model=model), L)
                r_, e_ = ref[SKIP:-SKIP], (yy - ref)[SKIP:-SKIP]
                ee.append(dict(ser=float(snr_db(r_, r_ + e_)),
                               eer=float(10 * np.log10(np.sum((r_ - x[SKIP:-SKIP]) ** 2) / np.sum(e_ ** 2)))))
            out["eer"][key] = {k: float(np.mean([v[k] for v in ee])) for k in ee[0]}
            log(f"{key}: SER {out['eer'][key]['ser']:.1f}  effect/error {out['eer'][key]['eer']:.1f} dB  "
                f"max |mag dev| {np.max(np.abs(np.array(out['sys'][key]['mag_db']) - np.array(out['ref_db']))):.2f} dB")
    out["burst"]["ref"] = zero_phase_offline(sos, burst)[::8].tolist()
    out["burst"]["input"] = burst[::8].tolist()
    save("extreme", out)


# ---------------------------------------------------------------------------
def cmd_proxy(a):
    """Gramian proxy (sum over all j >= L) versus the error actually emitted by each hop,
    including the crossfade with the previous edge."""
    log = Timer()
    out = {}
    for st in ("A", "B"):
        sos = settings()[st]
        eq = EQModel(sos)
        W = obs_gramian(eq.A, eq.C, 64)
        x = synthetic_music()["music1"]
        ref = zero_phase_offline(sos, x)
        rec = StateRecorder(make_estimator("lpc"), x)
        y = run_py(sos, x, rec, 64)
        ds = np.array(rec.ds)
        proxy = np.einsum("ij,jk,ik->i", ds, W, ds)
        e = (y - ref)
        # emitted error of the hop whose edge is e: samples [e-D-L, e-L)
        edges = np.arange(len(x) // HOP + 1) * HOP
        edges = edges[(edges >= SKIP) & (edges <= len(x) - 16384 - SKIP)][:len(proxy)]
        emitted = np.array([np.sum(e[k - HOP - 64:k - 64] ** 2) for k in edges])
        n = min(len(emitted), len(proxy))
        c = np.corrcoef(np.log(proxy[:n] + 1e-30), np.log(emitted[:n] + 1e-30))[0, 1]
        out[st] = dict(corr_log=float(c), ratio_total=float(emitted[:n].sum() / proxy[:n].sum()))
        log(f"{st}: corr(log proxy, log emitted) = {c:.3f}; emitted/proxy energy = {out[st]['ratio_total']:.2f}")
    save("proxy", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["horizon", "limits", "ablation", "bands", "crossfade", "fir", "extreme", "proxy", "codeerr", "spread"])
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)



def cmd_codeerr(a):
    """How well do LPC and the network predict the combination of future
    input samples that the output error depends on, for L = 64 and L = 256 (setting A)?
    For each L, u_L = leading eigenvector of Q_A(L) = Psi' W_L Psi. Reported: the fraction of
    the energy of u_L' x_f that remains after prediction, and the time centroid of u_L^2."""
    from zprt.neural import NeuralEstimator, make_features, mlp_odd
    log = Timer()
    sos = settings()["A"]
    eq = EQModel(sos)
    P = 1024
    Psi = eq.psi(P)
    model = load_neural()
    nn = NeuralEstimator(model); nn.prepare(eq, HOP, 64)
    U = model.U
    out = {}
    vecs = {}
    for L in (64, 128, 256):
        Q = Psi.T @ obs_gramian(eq.A, eq.C, L) @ Psi
        lam, V = np.linalg.eigh(Q)
        u = V[:, -1] * (np.sign(V[0, -1]) or 1.0)
        vecs[L] = (u, lam[-1] / lam.sum())
    sigs = synthetic_music()
    acc = {L: {"zero": 0.0, "lpc": 0.0, "nn": 0.0} for L in vecs}
    for n, x in sigs.items():
        nn.reset()
        for e in range(SKIP, len(x) - P - SKIP, HOP):
            xh = x[max(0, e - 2048):e]
            if len(xh) < 2048:
                continue
            x_lpc = nn.lpc.predict(xh)
            f, s, _ = make_features(U, xh, x_lpc, nn.lpc.ratio, model.in_scale)
            dz = s * np.sqrt(max(nn.lpc.ratio, 0)) * model.out_scale * mlp_odd(model.layers, f, 2 * U.shape[1])
            x_nn = x_lpc + U @ dz
            xf = x[e:e + P]
            for L, (u, _) in vecs.items():
                acc[L]["zero"] += (u @ xf) ** 2
                acc[L]["lpc"] += (u @ (xf - x_lpc)) ** 2
                acc[L]["nn"] += (u @ (xf - x_nn)) ** 2
    for L, (u, share) in vecs.items():
        m = np.arange(P)
        out[f"L{L}"] = dict(share_of_leading=float(share),
                            centroid_ms=float(np.sum(m * u ** 2) / np.sum(u ** 2) / FS * 1000),
                            lpc_residual_db=float(10 * np.log10(acc[L]["lpc"] / acc[L]["zero"])),
                            nn_residual_db=float(10 * np.log10(acc[L]["nn"] / acc[L]["zero"])),
                            u=u[:400:2].tolist())
        log(f"L={L}: leading direction holds {share:.3f} of tr(Q); centroid {out[f'L{L}']['centroid_ms']:.2f} ms; "
            f"residual after LPC {out[f'L{L}']['lpc_residual_db']:.1f} dB, after network {out[f'L{L}']['nn_residual_db']:.1f} dB")
    save("codeerr", out)



def cmd_spread(a):
    """Accuracy cost of spreading the refit of LPC tiny / lite over the refit interval.
    The C core gives the same output to 4e-13."""
    from rev_common import SpreadLPCEstimator
    log = Timer()
    sos = settings()["A"]
    sigs = all_synthetic()
    refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}
    out = {}
    for name in ("lpctiny", "lpclite"):
        c = LPC[name]
        for tag, cls in (("single", None), ("spread", SpreadLPCEstimator)):
            r = {}
            for n, x in sigs.items():
                e = (cls(c["order"], c["window"], c["horizon"], c["method"], c["update_every"]) if cls
                     else make_estimator("lpc", c))
                r[n] = metrics(refs[n], run_py(sos, x, e, 64))["ser"]
            r["music"] = float(np.mean([r["music1"], r["music2"]]))
            out[f"{name}-{tag}"] = r
            log(f"{name} {tag}: " + " ".join(f"{k} {v:.2f}" for k, v in r.items()))
    save("spread", out)


if __name__ == "__main__":
    main()
