#!/usr/bin/env python3
"""Neural-estimator studies (same training code and hyper-parameters as
scripts/train_nn.py; only the studied factor changes).

    python experiments/rev_train.py dataset            # synthetic training set, rank-32 basis (cached)
    python experiments/rev_train.py arch               # hidden-layer architecture sweep
    python experiments/rev_train.py rank               # dimension r of the future code
    python experiments/rev_train.py norm               # trace-normalized ensemble Gramian
    python experiments/rev_train.py music-div --wav-dir MUSDB/train   # recordings + diverse material

Models go to experiments/models/, results to experiments/results/<study>.json.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import (FS, HERE, ROOT, settings, synthetic_music, all_synthetic, make_estimator, run_py,
                        metrics, save, Timer, zero_phase_offline, EQModel, design_sos, load_excerpts)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train_nn import make_dataset, train_mlp                               # noqa: E402
from zprt.futurecode import future_basis                                    # noqa: E402
from zprt.neural import NeuralModel                                         # noqa: E402
from zprt.signals import synth_music, synth_misc                            # noqa: E402
from zprt.design import random_bands                                        # noqa: E402
from zprt.statespace import obs_gramian                                     # noqa: E402

P, R, LA, ORDER, WINDOW = 1024, 32, 64, 32, 2048
MODELS = os.path.join(HERE, "models")
DATA = os.path.join(HERE, "_data")


def synthetic_clips(n=72, dur=6.0):
    clips = [synth_misc(dur, FS, 5000 + i) if i % 2 == 1 else synth_music(dur, FS, 1000 + i) for i in range(n)]
    return [0.1 * c / (np.sqrt(np.mean(c * c)) + 1e-12) for c in clips]


def build(clips, U, stride, cache):
    if os.path.exists(cache):
        d = np.load(cache)
        return tuple(d[k] for k in ("F", "T", "S", "Fv", "Tv", "Sv"))
    n_val = max(2, len(clips) // 6)
    F, T, S = make_dataset(clips[n_val:], U, ORDER, WINDOW, stride)
    Fv, Tv, Sv = make_dataset(clips[:n_val], U, ORDER, WINDOW, stride)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, F=F, T=T, S=S, Fv=Fv, Tv=Tv, Sv=Sv)
    return F, T, S, Fv, Tv, Sv


def slice_rank(data, r, R0=R):
    """Features for rank r from the rank-R0 data set (the basis vectors are nested)."""
    F, T, S, Fv, Tv, Sv = data
    cols = list(range(r)) + list(range(R0, R0 + r)) + [2 * R0, 2 * R0 + 1]
    return F[:, cols], T[:, :r], S, Fv[:, cols], Tv[:, :r], Sv


def fit(data, U, lam, hidden, epochs=120, seed=0, log=print):
    """scripts/train_nn.py main(), unchanged except that the architecture/rank/basis are inputs."""
    F, T, S, Fv, Tv, Sv = data
    r = U.shape[1]

    def innov(Fm):
        return np.sqrt(np.clip(10.0 ** Fm[:, 2 * r] - 1e-9, 0.0, None)) + 1e-12
    q, qv = innov(F), innov(Fv)
    T = T / q[:, None]; Tv = Tv / qv[:, None]
    S = S * q; Sv = Sv * qv
    in_scale = F.std(axis=0) + 1e-6
    out_scale = np.sqrt(np.average(T ** 2, axis=0, weights=S ** 2)) + 1e-9
    w = lam * out_scale ** 2
    w = w / w.sum()
    Fn, Fvn = F / in_scale, Fv / in_scale
    Tn, Tvn = T / out_scale, Tv / out_scale
    sw = S ** 2 / np.mean(S ** 2); swv = Sv ** 2 / np.mean(S ** 2)
    lpc_loss = float(np.mean(swv * np.sum(w * Tvn ** 2, axis=1)))
    zero_t = Tvn + (Fv[:, r:2 * r] / qv[:, None]) / out_scale
    zero_loss = float(np.mean(swv * np.sum(w * zero_t ** 2, axis=1)))
    layers, val = train_mlp(Fn, Tn, w, sw, tuple(hidden), epochs, seed=seed, Fv=Fvn, Tv=Tvn, swv=swv,
                            log=lambda m: None)
    model = NeuralModel(U, lam, layers, in_scale, out_scale,
                        dict(fs=FS, P=U.shape[0], lookahead=LA, lpc_order=ORDER, lpc_window=WINDOW))
    stats = dict(lpc_vs_none_db=10 * np.log10(zero_loss / lpc_loss), gain_vs_lpc_db=10 * np.log10(lpc_loss / val))
    return model, stats


def n_params(model):
    return int(sum(W.size + b.size for W, b in model.layers))


def macs(model):
    """Multiply-adds per hop: two network passes (odd part) + two projections of length P."""
    net = sum(W.size for W, _ in model.layers)
    Pp, r = model.U.shape
    return dict(net=2 * net, proj=2 * Pp * r, total=2 * net + 2 * Pp * r)


def evaluate(model, sts=("A", "B", "C"), with_noise=True):
    from zprt.neural import NeuralEstimator
    out = {}
    s = all_synthetic()
    for st in sts:
        sos = settings()[st]
        sigs = dict(synthetic_music())
        if with_noise and st == "A":
            sigs.update(pink_noise=s["pink_noise"], bass_tones=s["bass_tones"])
        for n, x in sigs.items():
            ref = zero_phase_offline(sos, x)
            out[f"{st}-{n}"] = metrics(ref, run_py(sos, x, NeuralEstimator(model), 64))["ser"]
        out[f"{st}-music"] = float(np.mean([out[f"{st}-music1"], out[f"{st}-music2"]]))
    return out


def basis(normalized=False, n_eq=200, seed=0):
    if not normalized:
        U, lam, alll = future_basis(FS, P, LA, R)
        return U, lam, alll
    rng = np.random.default_rng(seed)
    Q = np.zeros((P, P))
    for _ in range(n_eq):
        eq = EQModel(design_sos(random_bands(rng), FS))
        Psi = eq.psi(P)
        Qt = Psi.T @ obs_gramian(eq.A, eq.C, LA) @ Psi
        Q += Qt / np.trace(Qt)
    Q /= n_eq
    lam, U = np.linalg.eigh(Q)
    lam = lam[::-1]; U = U[:, ::-1]
    return U[:, :R].copy(), lam[:R].copy(), lam


def captured(U, sos_list):
    out = []
    for sos in sos_list:
        eq = EQModel(sos)
        Psi = eq.psi(P)
        Qt = Psi.T @ obs_gramian(eq.A, eq.C, LA) @ Psi
        tr = np.trace(Qt)
        out.append([float(np.trace(U[:, :r].T @ Qt @ U[:, :r]) / tr) for r in (8, 16, 32)])
    return np.array(out)


# ---------------------------------------------------------------------------
def cmd_dataset(a):
    log = Timer()
    U, lam, _ = basis()
    build(synthetic_clips(), U, 96, os.path.join(DATA, "syn_r32.npz"))
    log("synthetic data set ready")


def cmd_arch(a):
    log = Timer()
    U, lam, _ = basis()
    data = build(synthetic_clips(), U, 96, os.path.join(DATA, "syn_r32.npz"))
    out = []
    for hidden in ([16], [32], [64], [128], [32, 32], [64, 64], [128, 128], [64, 64, 64]):
        for seed in ((0, 1) if hidden in ([64, 64], [32, 32], [128, 128]) else (0,)):
            model, st = fit(data, U, lam, hidden, seed=seed)
            name = "arch_" + "-".join(map(str, hidden)) + f"_s{seed}"
            os.makedirs(MODELS, exist_ok=True)
            model.save(os.path.join(MODELS, name + ".npz"))
            ev = evaluate(model, sts=("A",))
            out.append(dict(hidden=hidden, seed=seed, params=n_params(model), macs=macs(model), **st, ser=ev))
            log(f"{hidden} seed {seed}: params {n_params(model)}, val gain {st['gain_vs_lpc_db']:.2f} dB, "
                f"A music {ev['A-music']:.2f}, pink {ev['A-pink_noise']:.2f}")
            save("arch", out)


def cmd_rank(a):
    log = Timer()
    U, lam, _ = basis()
    data = build(synthetic_clips(), U, 96, os.path.join(DATA, "syn_r32.npz"))
    out = []
    for r in (4, 8, 12, 16, 24, 32):
        d = slice_rank(data, r)
        model, st = fit(d, U[:, :r].copy(), lam[:r].copy(), [64, 64])
        model.save(os.path.join(MODELS, f"rank_{r}.npz"))
        ev = evaluate(model)
        mem = dict(U_kB=P * r * 4 / 1024, net_kB=n_params(model) * 4 / 1024)
        out.append(dict(r=r, params=n_params(model), macs=macs(model), mem=mem, **st, ser=ev))
        log(f"r={r}: val gain {st['gain_vs_lpc_db']:.2f} dB, A {ev['A-music']:.2f}, B {ev['B-music']:.2f}, "
            f"C {ev['C-music']:.2f}, U {mem['U_kB']:.0f} kB")
        save("rank", out)


def cmd_norm(a):
    log = Timer()
    U0, lam0, all0 = basis(False)
    U1, lam1, all1 = basis(True)
    eqs = settings()
    named = {k: eqs[k] for k in ("A", "B", "C", "X", "LR")}
    rng = np.random.default_rng(123)                   # an independent set of random settings
    rand = [design_sos(random_bands(rng), FS) for _ in range(300)]
    out = {"named": {}, "random": {}}
    for tag, U in (("plain", U0), ("normalized", U1)):
        c = captured(U, named.values())
        out["named"][tag] = {k: c[i].tolist() for i, k in enumerate(named)}
        cr = captured(U, rand)
        out["random"][tag] = {f"r{r}": {f"p{q}": float(np.percentile(cr[:, j], q)) for q in (1, 5, 10, 50)}
                              for j, r in enumerate((8, 16, 32))}
        log(f"{tag}: captured (r=8/16/32) " + "; ".join(f"{k} " + "/".join(f"{v:.3f}" for v in c[i]) for i, k in enumerate(named)))
    data1 = build(synthetic_clips(), U1, 96, os.path.join(DATA, "syn_r32_norm.npz"))
    m1, st1 = fit(data1, U1, lam1, [64, 64])
    m1.save(os.path.join(MODELS, "norm_r32.npz"))
    ev0 = evaluate(load_model(os.path.join(ROOT, "models", "zp_nn.npz")), sts=("A", "B", "C", "X"))
    ev1 = evaluate(m1, sts=("A", "B", "C", "X"))
    out["train"] = dict(normalized=st1, ser_plain=ev0, ser_normalized=ev1)
    log("plain:      " + " ".join(f"{k} {v:.2f}" for k, v in ev0.items() if k.endswith('music')))
    log("normalized: " + " ".join(f"{k} {v:.2f}" for k, v in ev1.items() if k.endswith('music')))
    save("norm", out)


def load_model(path):
    return NeuralModel.load(path)


def cmd_music_div(a):
    """Music model retrained with tones, sweeps, colored noise and bursts added to the
    recordings. Same settings as models/zp_nn_music."""
    log = Timer()
    U, lam, _ = basis()
    rec = load_excerpts(a.wav_dir, 30.0, 30.0)
    clips = [x / (np.max(np.abs(x)) + 1e-12) for x in rec.values()]       # as train_nn.load_wavs
    clips = [0.1 * c / (np.sqrt(np.mean(c * c)) + 1e-12) for c in clips]
    n_val = max(2, len(clips) // 6)
    misc = [synth_misc(6.0, FS, 9000 + i) for i in range(36)]
    misc = [0.1 * c / (np.sqrt(np.mean(c * c)) + 1e-12) for c in misc]
    # validation = the same 16 recordings as models/zp_nn_music; misc clips only in training
    tr, va = clips[n_val:] + misc, clips[:n_val]
    cache = os.path.join(DATA, "music_div.npz")
    if os.path.exists(cache):
        d = np.load(cache); data = tuple(d[k] for k in ("F", "T", "S", "Fv", "Tv", "Sv"))
    else:
        F, T, S = make_dataset(tr, U, ORDER, WINDOW, 384)
        Fv, Tv, Sv = make_dataset(va, U, ORDER, WINDOW, 384)
        np.savez(cache, F=F, T=T, S=S, Fv=Fv, Tv=Tv, Sv=Sv)
        data = (F, T, S, Fv, Tv, Sv)
    log(f"data set: {len(data[0])} training examples")
    model, st = fit(data, U, lam, [64, 64])
    os.makedirs(MODELS, exist_ok=True)
    model.save(os.path.join(MODELS, "music_div.npz"))
    model.export_c_header(os.path.join(MODELS, "music_div.h"))
    ev_old = evaluate(load_model(os.path.join(ROOT, "models", "zp_nn_music.npz")), sts=("A",))
    ev_new = evaluate(model, sts=("A",))
    save("music_div", dict(stats=st, ser_old=ev_old, ser_new=ev_new, n_train=int(len(data[0]))))
    log(f"old: {ev_old}\nnew: {ev_new}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dataset", "arch", "rank", "norm", "music-div"])
    ap.add_argument("--wav-dir")
    a = ap.parse_args()
    {"dataset": cmd_dataset, "arch": cmd_arch, "rank": cmd_rank, "norm": cmd_norm,
     "music-div": cmd_music_div}[a.cmd](a)


if __name__ == "__main__":
    main()
