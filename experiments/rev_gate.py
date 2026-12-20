#!/usr/bin/env python3
"""Reliability gate for the neural correction.

The neural estimator adds the code-domain correction dz to the LPC prediction. Every hop, the
correction made P samples earlier can be checked against the input that has arrived since: the
realized LPC code error e = U'(x_f - x_lpc) is known exactly after P samples. The gate keeps
exponentially weighted sums over past hops and scales the current correction by

    g = clip( sum <e_k, dz_k>_lam / sum <dz_k, dz_k>_lam , 0, 1 )

i.e. the least-squares optimal scalar shrinkage of recent corrections (<a,b>_lam = sum_j lam_j a_j b_j,
the output-error weighting of the future code). g -> 1 where the network helps, g -> 0 where its
corrections have recently made the estimate worse. It is causal, needs no retraining, and costs one
extra projection of length P per hop.

    python experiments/rev_gate.py synthetic                    # both models, synthetic signals
    python experiments/rev_gate.py music --wav-dir MUSDB/test   # model trained on recordings, 50 excerpts
"""
import argparse, os, sys
from collections import deque
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import (FS, HOP, settings, all_synthetic, run_py, metrics, save, Timer, zero_phase_offline,
                        load_neural, MODEL_SYN, MODEL_MUS, load_excerpts, make_estimator)
from zprt.neural import NeuralEstimator, make_features, mlp_odd
from zprt.estimators import future_to_state


class GatedNeuralEstimator(NeuralEstimator):
    name = "neural_gated"

    def __init__(self, model, tau_s=0.5, prior=4.0):
        super().__init__(model)
        self.beta = np.exp(-HOP / (tau_s * FS))
        self.prior = prior                          # pseudo-hops of "g = 1" at start-up
        P = model.U.shape[0]
        self.lag = int(np.ceil(P / HOP))
        self.hist_len = max(self.hist_len, P + self.lag * HOP)
        self.lam = model.lam / model.lam.sum()

    def reset(self):
        super().reset()
        self.q = deque()
        self.num = self.den = 0.0
        self.g_log = []

    def estimate(self, xhist, zf, e):
        U = self.m.U
        P = U.shape[0]
        x_lpc = self.lpc.predict(xhist)
        s_lpc = future_to_state(self.eq, x_lpc, zf)
        # update the gate with the hop whose future has now fully arrived
        if len(self.q) == self.lag:
            z_lpc_old, dz_old = self.q.popleft()
            back = self.lag * HOP
            x_f = xhist[len(xhist) - back:len(xhist) - back + P]
            err = U.T @ x_f - z_lpc_old
            self.num = self.beta * self.num + np.sum(self.lam * err * dz_old)
            self.den = self.beta * self.den + np.sum(self.lam * dz_old * dz_old)
        if not np.any(xhist[-P:]):
            self.q.append((U.T @ x_lpc, np.zeros(U.shape[1])))
            return s_lpc
        f, s, z_lpc = make_features(U, xhist, x_lpc, self.lpc.ratio, self.m.in_scale)
        scale = s * np.sqrt(max(self.lpc.ratio, 0.0))
        dz = scale * self.m.out_scale * mlp_odd(self.m.layers, f, 2 * U.shape[1])
        # prior: behave like the ungated network until evidence accumulates
        pr = self.prior * (np.sum(self.lam * dz * dz) + 1e-30)
        g = float(np.clip((self.num + pr) / (self.den + pr), 0.0, 1.0))
        self.g_log.append(g)
        self.q.append((z_lpc, dz))
        return s_lpc + (self.G @ (g * dz)).reshape(self.K, 2)


def tone_noise(dur=4.0, snr_db=36.0, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * FS)) / FS
    x = 0.3 * np.sin(2 * np.pi * 110 * t)
    return x + rng.standard_normal(len(t)) * 0.3 / np.sqrt(2) * 10 ** (-snr_db / 20)


def cmd_synthetic(a):
    log = Timer()
    sigs = dict(all_synthetic(), tone_noise=tone_noise())
    out = {}
    for mname, path in (("synthetic", MODEL_SYN), ("music", MODEL_MUS)):
        model = load_neural(path)
        for st in ("A", "B", "C"):
            sos = settings()[st]
            for n, x in sigs.items():
                if st != "A" and not n.startswith("music"):
                    continue
                ref = zero_phase_offline(sos, x)
                r = {"lpc": metrics(ref, run_py(sos, x, make_estimator("lpc"), 64))["ser"],
                     "neural": metrics(ref, run_py(sos, x, NeuralEstimator(model), 64))["ser"]}
                ge = GatedNeuralEstimator(model)
                r["gated"] = metrics(ref, run_py(sos, x, ge, 64))["ser"]
                r["mean_g"] = float(np.mean(ge.g_log)) if ge.g_log else 1.0
                out[f"{mname}-{st}-{n}"] = r
                log(f"{mname} {st} {n}: LPC {r['lpc']:.1f}  neural {r['neural']:.1f}  gated {r['gated']:.1f}  mean g {r['mean_g']:.2f}")
        save("gate_synthetic", out)


def cmd_music(a):
    log = Timer()
    sigs = load_excerpts(a.wav_dir)
    model = load_neural(MODEL_MUS)
    sos = settings()[a.setting]
    out = {"names": [], "neural": [], "gated": [], "mean_g": []}
    names = sorted(sigs)[a.start:a.stop]
    for i, n in enumerate(names):
        x = sigs[n]
        ref = zero_phase_offline(sos, x)
        ge = GatedNeuralEstimator(model)
        out["names"].append(n)
        out["gated"].append(metrics(ref, run_py(sos, x, ge, 64))["ser"])
        out["mean_g"].append(float(np.mean(ge.g_log)))
        log(f"{i + 1}/{len(names)} {n}: gated {out['gated'][-1]:.2f}  mean g {out['mean_g'][-1]:.2f}")
        save(f"gate_music_{a.setting}_{a.start}", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synthetic", "music"])
    ap.add_argument("--wav-dir")
    ap.add_argument("--setting", default="A")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=50)
    a = ap.parse_args()
    {"synthetic": cmd_synthetic, "music": cmd_music}[a.cmd](a)


if __name__ == "__main__":
    main()
