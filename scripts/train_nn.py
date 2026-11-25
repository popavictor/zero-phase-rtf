#!/usr/bin/env python3
"""Train the neural state estimator (pure NumPy: no ML framework needed).

    python scripts/train_nn.py --out models/my_model              # synthetic corpus
    python scripts/train_nn.py --wav-dir /path/to/music --out models/my_model --stride 384

Writes <out>.npz (Python) and <out>.h (C header for c/zprt.c). The default --out does not
overwrite the shipped model models/zp_nn (trained on the synthetic corpus).
The loss is the EQ-ensemble-averaged output error energy (see zprt/futurecode.py).
"""
import argparse, glob, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from zprt.futurecode import future_basis
from zprt.neural import NeuralModel, SHORT
from zprt.estimators import GUARD
from zprt.signals import synth_music, synth_misc


def burg_batch(X, order, floor=1e-20):
    """Batched version of zprt.estimators.lpc_burg (same early stop on the noise floor)."""
    B, N = X.shape
    f = X.copy(); b = X.copy()
    A = np.zeros((B, order + 1)); A[:, 0] = 1.0
    e0 = np.sum(X * X, axis=1)
    ratio = np.ones(B)
    live = e0 > 0
    for m in range(1, order + 1):
        ff = f[:, m:]; bb = b[:, m - 1:-1]
        den = np.sum(ff * ff, 1) + np.sum(bb * bb, 1)
        live = live & (den > 2.0 * floor * e0)
        k = np.where(live, -2.0 * np.sum(ff * bb, 1) / (den + 1e-300), 0.0)
        A[:, 1:m] = A[:, 1:m] + k[:, None] * A[:, m - 1:0:-1]
        A[:, m] = k
        ratio = np.maximum(ratio * (1.0 - k * k), 0.0)
        fn = ff + k[:, None] * bb
        bn = bb + k[:, None] * ff
        f[:, m:] = fn; b[:, m:] = bn
    return A, ratio


def extrapolate_batch(A, X, P):
    B, p1 = A.shape; p = p1 - 1
    buf = np.zeros((B, p + P))
    buf[:, :p] = X[:, -p:]
    a_rev = A[:, :0:-1]                       # a_p .. a_1
    for m in range(P):
        buf[:, p + m] = -np.sum(a_rev * buf[:, m:m + p], axis=1)
    return buf[:, p:]


def load_wavs(wav_dir, fs, max_sec=30.0, offset_sec=0.0):
    """Mono excerpts from a folder of .wav files (recursive). For MUSDB18-HQ-style folders
    (one folder per track with mixture.wav and stems) only the mixtures are used."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    paths = sorted(glob.glob(os.path.join(wav_dir, "**", "*.wav"), recursive=True))
    mixes = [p for p in paths if os.path.basename(p).lower() == "mixture.wav"]
    out = []
    for path in (mixes or paths):
        sr, x = wavfile.read(path)
        x = x.astype(np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
        a0 = int(offset_sec * sr) if len(x) > (offset_sec + max_sec) * sr else 0
        x = x[a0:a0 + int(max_sec * sr)]
        if len(x) < sr or not np.any(x):
            continue
        x /= (np.max(np.abs(x)) + 1e-12)
        if sr != fs:
            x = resample_poly(x, fs, sr)
        out.append(x)
    return out


def make_dataset(clips, U, order, window, stride, batch=512):
    P, r = U.shape
    H = max(window, P)
    feats, targ, lvl = [], [], []
    for x in clips:
        edges = np.arange(H, len(x) - P, stride)
        for i in range(0, len(edges), batch):
            ee = edges[i:i + batch]
            Xh = np.stack([x[e - H:e] for e in ee])
            Xf = np.stack([x[e:e + P] for e in ee])
            A, ratio = burg_batch(Xh[:, -window:], order)
            Xl = extrapolate_batch(A, Xh, P)
            peak = np.max(np.abs(Xh[:, -window:]), axis=1)
            bad = ~np.all(np.abs(Xl) <= GUARD * peak[:, None], axis=1)
            Xl[bad] = 0.0                                # same safety net as LPCEstimator.predict
            past = Xh[:, :-P - 1:-1] if H > P else Xh[:, ::-1]
            s = np.sqrt(np.mean(past * past, axis=1)) + 1e-9
            short = np.sqrt(np.mean(Xh[:, -SHORT:] ** 2, axis=1)) + 1e-9
            keep = s > 1e-5
            F = np.concatenate([(past @ U) / s[:, None], (Xl @ U) / s[:, None],
                                np.log10(ratio + 1e-9)[:, None], np.log10(short / s)[:, None]], axis=1)
            T = ((Xf - Xl) @ U) / s[:, None]            # code-space error of LPC = target
            feats.append(F[keep]); targ.append(T[keep]); lvl.append(s[keep])
    return np.concatenate(feats), np.concatenate(targ), np.concatenate(lvl)


def train_mlp(F, T, w, sw, hidden=(64, 64), epochs=30, lr=2e-3, batch=512, seed=0,
              Fv=None, Tv=None, swv=None, log=print):
    """Weighted least squares: w = per-output weights (EQ-averaged energy), sw = per-example
    weights (signal power, so that the loss is ABSOLUTE output error energy, like the SNR)."""
    rng = np.random.default_rng(seed)
    sizes = [F.shape[1], *hidden, T.shape[1]]
    Ws = [rng.standard_normal((sizes[i + 1], sizes[i])) * np.sqrt(1.0 / sizes[i]) for i in range(len(sizes) - 1)]
    bs = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
    Ws[-1] *= 0.01                                       # start at "pure LPC" (dz = 0)
    params = Ws + bs
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    t = 0; n = len(F)
    n_signed = F.shape[1] - 2             # the two codes change sign with the audio

    def forward(X):
        hs = [X]
        for i in range(len(Ws)):
            z = hs[-1] @ Ws[i].T + bs[i]
            hs.append(np.tanh(z) if i < len(Ws) - 1 else z)
        return hs

    def loss(X, Y, S):                    # evaluated with the odd part, as at inference
        Xn = X.copy(); Xn[:, :n_signed] *= -1.0
        out = 0.5 * (forward(X)[-1] - forward(Xn)[-1])
        return float(np.mean(S * np.sum(w * (out - Y) ** 2, axis=1)))

    best = (np.inf, None)
    for ep in range(epochs):
        perm = rng.permutation(n)
        cur_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            sgn = rng.choice([-1.0, 1.0], size=(len(idx), 1))      # sign-flip augmentation
            Fb = F[idx].copy(); Fb[:, :n_signed] *= sgn
            Tb = T[idx] * sgn
            hs = forward(Fb)
            g = 2.0 * sw[idx, None] * w * (hs[-1] - Tb) / len(idx)
            gW = [None] * len(Ws); gb = [None] * len(Ws)
            for l in range(len(Ws) - 1, -1, -1):
                gW[l] = g.T @ hs[l]; gb[l] = g.sum(0)
                if l > 0:
                    g = (g @ Ws[l]) * (1.0 - hs[l] ** 2)
            t += 1
            for j, gr in enumerate(gW + gb):
                m[j] = 0.9 * m[j] + 0.1 * gr
                v[j] = 0.999 * v[j] + 0.001 * gr * gr
                params[j] -= cur_lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        lv = loss(Fv, Tv, swv) if Fv is not None else loss(F, T, sw)
        if lv < best[0]:
            best = (lv, [(W.copy(), b.copy()) for W, b in zip(Ws, bs)])
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d}  train {loss(F[:20000], T[:20000], sw[:20000]):.4f}  val {lv:.4f}")
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "my_model")))
    ap.add_argument("--fs", type=int, default=48000)
    ap.add_argument("--horizon", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lookahead", type=int, default=64)
    ap.add_argument("--lpc-order", type=int, default=32)
    ap.add_argument("--lpc-window", type=int, default=2048)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--n-clips", type=int, default=72)
    ap.add_argument("--clip-sec", type=float, default=6.0)
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--cache", default=None, help="npz file to cache the dataset in")
    ap.add_argument("--max-sec", type=float, default=30.0, help="seconds used per .wav file")
    ap.add_argument("--offset-sec", type=float, default=30.0, help="start of the excerpt in each file")
    a = ap.parse_args()

    t0 = time.time()
    U, lam, _ = future_basis(a.fs, a.horizon, a.lookahead, a.rank)
    if a.wav_dir:
        clips = load_wavs(a.wav_dir, a.fs, a.max_sec, a.offset_sec)
        print(f"{len(clips)} excerpts of up to {a.max_sec:.0f} s")
        if len(clips) < 6:
            sys.exit("need at least 6 recordings")
    else:
        # half music-like, half tones / sweeps / noise / bursts, interleaved
        clips = []
        for i in range(a.n_clips):
            clips.append(synth_misc(a.clip_sec, a.fs, 5000 + i) if i % 2 == 1
                         else synth_music(a.clip_sec, a.fs, 1000 + i))
    # equal RMS per clip, so that no single clip dominates the energy-weighted loss
    clips = [0.1 * c / (np.sqrt(np.mean(c * c)) + 1e-12) for c in clips]
    n_val = max(2, len(clips) // 6)
    if a.cache and os.path.exists(a.cache):
        d = np.load(a.cache); F, T, S, Fv, Tv, Sv = (d[k] for k in ("F", "T", "S", "Fv", "Tv", "Sv"))
    else:
        F, T, S = make_dataset(clips[n_val:], U, a.lpc_order, a.lpc_window, a.stride)
        Fv, Tv, Sv = make_dataset(clips[:n_val], U, a.lpc_order, a.lpc_window, a.stride)
        if a.cache:
            np.savez(a.cache, F=F, T=T, S=S, Fv=Fv, Tv=Tv, Sv=Sv)
    print(f"dataset: {len(F)} train / {len(Fv)} val examples  ({time.time() - t0:.0f} s)")

    # Corrections are expressed in units of the LPC innovation level s*sqrt(ratio) (ratio =
    # Burg residual / signal energy, feature column 2r): where linear prediction is already
    # near-perfect the network's correction vanishes by construction.
    r = a.rank
    def innov(Fm, Sm):
        return np.sqrt(np.clip(10.0 ** Fm[:, 2 * r] - 1e-9, 0.0, None)) + 1e-12
    q, qv = innov(F, S), innov(Fv, Sv)
    T = T / q[:, None]; Tv = Tv / qv[:, None]
    S = S * q; Sv = Sv * qv
    in_scale = F.std(axis=0) + 1e-6
    out_scale = np.sqrt(np.average(T ** 2, axis=0, weights=S ** 2)) + 1e-9
    w = lam * out_scale ** 2
    w = w / w.sum()
    Fn, Fvn = F / in_scale, Fv / in_scale
    Tn, Tvn = T / out_scale, Tv / out_scale
    sw = S ** 2 / np.mean(S ** 2); swv = Sv ** 2 / np.mean(S ** 2)
    # reference losses in the same units: LPC alone (dz = 0) and "no prediction" (z^ = 0)
    lpc_loss = float(np.mean(swv * np.sum(w * Tvn ** 2, axis=1)))
    zero_t = Tvn + (Fv[:, r:2 * r] / qv[:, None]) / out_scale   # z_true = (z_true - z_lpc) + z_lpc
    zero_loss = float(np.mean(swv * np.sum(w * zero_t ** 2, axis=1)))
    layers, val = train_mlp(Fn, Tn, w, sw, tuple(a.hidden), a.epochs, Fv=Fvn, Tv=Tvn, swv=swv)
    print(f"validation, EQ-averaged error energy (dB re 'no prediction'):")
    print(f"  LPC     {10 * np.log10(lpc_loss / zero_loss):6.2f} dB")
    print(f"  neural  {10 * np.log10(val / zero_loss):6.2f} dB   (gain over LPC {10 * np.log10(lpc_loss / val):.2f} dB)")

    model = NeuralModel(U, lam, layers, in_scale, out_scale,
                        dict(fs=a.fs, P=a.horizon, lookahead=a.lookahead,
                             lpc_order=a.lpc_order, lpc_window=a.lpc_window))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model.save(a.out + ".npz")
    model.export_c_header(a.out + ".h")
    print(f"saved {a.out}.npz and {a.out}.h  ({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
