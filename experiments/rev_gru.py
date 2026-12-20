#!/usr/bin/env python3
"""Recurrent-network baseline of Sinjanakhom and Chivapreecha.

Reimplemented from the paper: one GRU layer with 24 hidden units (their best model) and a linear
output, trained sample by sample to map the input to the output of the forward-backward
(zero-phase) filter; training signals: linear sweep (30 s), Gaussian noise (30 s), pure tones from
100 Hz upwards in 10 Hz steps (20 ms each), random impulses with values in [-1, 1], and a
logarithmic sweep with noise (10 s); mean absolute error, Adam with learning rate 1e-3, blocks of
1000 samples. The network is trained for one equalizer setting, as in their work. Their system has no
look-ahead (latency 0); we also train it with a look-ahead of L samples (target delayed by L) so
that it can be compared with the proposed estimators at the same latency. Sampling rate 48 kHz.

    python experiments/rev_gru.py train --setting A --lookahead 64 --seconds 160   # resumable
    python experiments/rev_gru.py eval  --setting A --lookahead 64

Needs PyTorch (CPU). Checkpoints in experiments/models/gru_<setting>_L<L>.pt.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import FS, HERE, settings, synthetic_music, zero_phase_offline, metrics, RESULTS

BLOCK, BATCH, HIDDEN, LR = 1000, 64, 24, 1e-3


def training_signals(seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    t = np.arange(int(30 * FS)) / FS
    parts.append(0.5 * np.sin(2 * np.pi * (0.5 * (FS / 2) / 30) * t * t))            # 0 -> Nyquist, linear
    parts.append(np.clip(0.25 * rng.standard_normal(int(30 * FS)), -1, 1))           # Gaussian noise
    tt = np.arange(int(0.02 * FS)) / FS
    parts.append(np.concatenate([0.5 * np.sin(2 * np.pi * f * tt + rng.uniform(0, 6.28))
                                 for f in np.arange(100, FS / 2, 10)]))                # pure tones
    imp = np.zeros(int(30 * FS))
    pos = np.cumsum(rng.integers(20, 400, size=int(30 * FS) // 100))
    pos = pos[pos < len(imp)]
    imp[pos] = rng.uniform(-1, 1, len(pos))
    parts.append(imp)                                                                 # random impulses
    t = np.arange(int(10 * FS)) / FS
    f0, f1 = 20.0, FS / 2 * 0.95
    ph = 2 * np.pi * f0 * 10 / np.log(f1 / f0) * (np.exp(t / 10 * np.log(f1 / f0)) - 1)
    parts.append(0.4 * np.sin(ph) + 0.05 * rng.standard_normal(len(t)))              # log sweep + noise
    return parts


def build_model():
    import torch

    class GRUNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(1, HIDDEN, batch_first=True)
            self.out = torch.nn.Linear(HIDDEN, 1)

        def forward(self, x, h=None):
            y, h = self.gru(x, h)
            return self.out(y), h
    return GRUNet()


def ckpt_path(st, L):
    return os.path.join(HERE, "models", f"gru_{st}_L{L}.pt")


def cmd_train(a):
    import torch
    torch.manual_seed(0)
    sos = settings()[a.setting]
    parts = training_signals()
    x = np.concatenate(parts)
    y = zero_phase_offline(sos, x)
    L = a.lookahead
    xin = x[L:].astype(np.float32)                   # input x(n), target y(n - L)
    yt = y[:len(y) - L].astype(np.float32) if L else y.astype(np.float32)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    path = ckpt_path(a.setting, L)
    state = {"step": 0, "loss": []}
    if os.path.exists(path):
        ck = torch.load(path)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
    rng = np.random.default_rng(state["step"])
    t0 = time.time()
    X = torch.from_numpy(xin); Y = torch.from_numpy(yt)
    while time.time() - t0 < a.seconds and state["step"] < a.max_steps:
        idx = rng.integers(0, len(xin) - BLOCK, BATCH)
        xb = torch.stack([X[i:i + BLOCK] for i in idx])[..., None]
        yb = torch.stack([Y[i:i + BLOCK] for i in idx])[..., None]
        pred, _ = model(xb)
        loss = torch.mean(torch.abs(pred - yb))
        opt.zero_grad(); loss.backward(); opt.step()
        state["step"] += 1
        if state["step"] % 100 == 0:
            state["loss"].append(float(loss))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, path)
    print(f"setting {a.setting} L={L}: {state['step']} steps, last MAE {state['loss'][-1] if state['loss'] else float('nan'):.5f}")


def cmd_eval(a):
    import torch
    sos = settings()[a.setting]
    L = a.lookahead
    model = build_model()
    ck = torch.load(ckpt_path(a.setting, L))
    model.load_state_dict(ck["model"]); model.eval()
    out = {}
    with torch.no_grad():
        for n, x in synthetic_music().items():
            ref = zero_phase_offline(sos, x)
            xin = np.concatenate([x, np.zeros(L)]).astype(np.float32)
            y, _ = model(torch.from_numpy(xin)[None, :, None])     # continuous (stateful) processing
            y = y[0, :, 0].numpy().astype(np.float64)[L:L + len(x)]
            out[n] = metrics(ref, y)["ser"]
    out["mean"] = float(np.mean([out["music1"], out["music2"]]))
    out["steps"] = ck["state"]["step"]
    path = os.path.join(RESULTS, "gru.json")
    allr = json.load(open(path)) if os.path.exists(path) else {}
    allr[f"{a.setting}-L{L}"] = out
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(allr, open(path, "w"), indent=1)
    print(f"GRU setting {a.setting} L={L}: SER {out['mean']:.2f} dB ({out['steps']} steps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--setting", default="A")
    ap.add_argument("--lookahead", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=160)
    ap.add_argument("--max-steps", type=int, default=8000)
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
