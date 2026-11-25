#!/usr/bin/env python3
"""Demo: apply the real-time zero-phase EQ to the sample audio files.

    python scripts/demo.py                        # all WAVs in demo/audio, LPC estimator
    python scripts/demo.py --estimator neural     # zero | zir | lpc | neural
    python scripts/demo.py --inputs my_song.wav --lookahead 128

For every input file it writes to demo/output/:
    <name>_<estimator>.wav    real-time zero-phase EQ
    <name>_offline.wav        exact offline zero-phase EQ, for comparison
The EQ is zprt.demo_bands() (5 bands).
"""
import argparse, glob, os, sys
import numpy as np
from scipy.io import wavfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from zprt import (design_sos, demo_bands, ZeroPhaseEQ, zero_phase_offline,
                  ZeroEstimator, ZIREstimator, LPCEstimator)
from zprt.metrics import snr_db


def make_estimator(name, model):
    if name == "neural":
        from zprt.neural import NeuralModel, NeuralEstimator
        return NeuralEstimator(NeuralModel.load(model))
    return {"zero": ZeroEstimator, "zir": ZIREstimator, "lpc": LPCEstimator}[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=sorted(glob.glob(os.path.join(ROOT, "demo", "audio", "*.wav"))))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "demo", "output"))
    ap.add_argument("--estimator", choices=["zero", "zir", "lpc", "neural"], default="lpc")
    ap.add_argument("--hop", type=int, default=64)
    ap.add_argument("--lookahead", type=int, default=64, help="latency in samples")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "zp_nn.npz"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    for path in a.inputs:
        fs, x = wavfile.read(path)
        x = x.astype(float)
        x = x[:, None] if x.ndim == 1 else x                 # [samples, channels]
        x = 0.5 * x / (np.max(np.abs(x)) + 1e-12)
        sos = design_sos(demo_bands(), fs)
        y = np.zeros_like(x)
        ref = np.zeros_like(x)
        for c in range(x.shape[1]):                          # one EQ instance per channel
            eq = ZeroPhaseEQ(sos, make_estimator(a.estimator, a.model), hop=a.hop, lookahead=a.lookahead)
            y[:, c] = eq.run(x[:, c])
            ref[:, c] = zero_phase_offline(sos, x[:, c])
        name = os.path.splitext(os.path.basename(path))[0]
        wavfile.write(os.path.join(a.out_dir, f"{name}_{a.estimator}.wav"), fs, y.astype(np.float32))
        wavfile.write(os.path.join(a.out_dir, f"{name}_offline.wav"), fs, ref.astype(np.float32))
        k = int(0.25 * fs)
        print(f"{name}: {a.estimator}, latency {1000 * a.lookahead / fs:.2f} ms, "
              f"SNR vs offline {snr_db(ref.ravel(), y.ravel(), k):.1f} dB")
    print(f"output written to {a.out_dir}")


if __name__ == "__main__":
    main()
