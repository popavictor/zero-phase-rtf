#!/usr/bin/env python3
"""Quantitative comparison with earlier real-time zero-phase IIR schemes at the same total
input-output latency.

The block schemes are special cases of the proposed engine:
  * Powell-Chau (delay 3M+1): every time-reversed section of M samples is filtered
    from a zero state over itself and the next section -> anticausal response truncated at the edge
    of the following section = engine with zero state, hop D = M, look-ahead L = M, no crossfade.
  * Mouffak-Belbachir (delay 3M): backward state of section k = T S1(0,k+1) + sum_{n<M} H(n)
    x_{k+1}(n) (their eqs. 16-23); T is our X, H(n) = A^n psi0, i.e. the exact state for the true
    input of the next section and zero input afterwards = engine with the ZIR estimate,
    D = L = M, no crossfade.
  * Exact (time-invariant) truncation of the anticausal impulse response at N samples, the property
    targeted by Kurosu et al.; idealized here with latency N (no block buffering), i.e. an
    optimistic bound for that family.
  * Forward/backward block recursion with a zero initial backward state and a warm-up interval
    (Rader-Jackson) = engine with zero state and no crossfade at the same (D, L).
Total latency for sample-by-sample input/output: proposed L + D - 1; Powell-Chau 3M + 1; Mouffak-Belbachir 3M.

    python experiments/rev_prior.py
"""
import os, sys
import numpy as np
from scipy.signal import sosfilt, lfilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import (FS, settings, synthetic_music, make_estimator, run_py, metrics, save, Timer,
                        zero_phase_offline, load_neural)


def exact_truncation(sos, x, N):
    """y(n) = sum_{m<N} h(m) v(n+m): anticausal impulse response truncated at exactly N samples."""
    v = sosfilt(sos, x)
    d = np.zeros(N); d[0] = 1.0
    h = sosfilt(sos, d)
    vv = np.concatenate([v, np.zeros(N)])
    return lfilter(h, [1.0], vv[::-1])[::-1][:len(x)]


def main():
    log = Timer()
    sigs = synthetic_music()
    model = load_neural()
    out = {}
    for st in ("A", "B", "C"):
        sos = settings()[st]
        refs = {n: zero_phase_offline(sos, x) for n, x in sigs.items()}

        def ser(fn):
            return float(np.mean([metrics(refs[n], fn(x))["ser"] for n, x in sigs.items()]))
        for T in (127, 191):
            r = {}
            M = (T - 1) // 3
            r[f"Powell-Chau, M={M}"] = ser(lambda x: run_py(sos, x, make_estimator("zero"), M, hop=M, crossfade=0))
            M2 = T // 3
            r[f"Mouffak-Belbachir, M={M2}"] = ser(lambda x: run_py(sos, x, make_estimator("zir"), M2, hop=M2, crossfade=0))
            r[f"Exact truncation, N={T}"] = ser(lambda x: exact_truncation(sos, x, T))
            for D in (64, 16):
                L = T - D + 1
                r[f"Block recursion, zero state, D={D}, L={L}"] = ser(lambda x: run_py(sos, x, make_estimator("zero"), L, hop=D, crossfade=0))
                for est in ("zero", "zir", "lpc", "neural"):
                    r[f"Proposed {est}, D={D}, L={L}"] = ser(lambda x, est=est: run_py(sos, x, make_estimator(est, model=model), L, hop=D))
            out[f"{st}-T{T}"] = r
            log(f"setting {st}, total latency {T}: " + "; ".join(f"{k} {v:.1f}" for k, v in r.items()))
            save("prior", out)


if __name__ == "__main__":
    main()
