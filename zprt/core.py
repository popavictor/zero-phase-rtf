"""Real-time zero-phase IIR equalizer: block engine + offline reference.

Signal model
------------
Zero-phase EQ:  y = H(1/z) H(z) x.  Let v = H(z) x (causal, exact).  Then

    y(n) = sum_{m>=0} h(m) v(n+m)
         = [terms with n+m < e]  +  C A^(e-1-n) s(e)          for any edge e > n

where s(e) = sum_{m>=0} A^m B v(e+m) is the state of the backward (time-reversed)
cascade at the edge.  The first bracket is computable as soon as v is known up to
e-1.  The only unknown is the 2K-vector s(e): it summarises the whole future.
Real-time zero-phase filtering is therefore a state-estimation problem.

Engine (per hop of D samples, edge e = end of the newest hop)
-------------------------------------------------------------
1. forward cascade over the D new samples (exact, state carried forever);
2. s_hat(e) = estimator(history up to e, forward state)   <- the variants differ here
3. backward cascade over v[e-D-L, e) started from s_hat(e);
4. output the D samples n in [e-D-L, e-L)  (each has >= L samples of true look-ahead);
5. overlapped-estimate crossfade: the first min(L, D/2) samples are blended with the
   values that the previous edge's backward pass already produced for them.  The
   error signal is then continuous across hop boundaries (no block-rate clicks), at
   no extra filtering cost.

Latency: L samples when the host block is a multiple of D ("aligned"), otherwise
L + D - 1 (internal FIFO).  The result does not depend on the host block size.
"""
from typing import Optional
import numpy as np
from scipy.signal import sosfilt

from .statespace import EQModel


def fade_in(n: int) -> np.ndarray:
    """Raised-cosine weights of the new edge over the crossfade (starts at exactly 0)."""
    if n <= 0:
        return np.zeros(0)
    return np.sin(0.5 * np.pi * np.arange(n) / n) ** 2


class ZeroPhaseEQ:
    def __init__(self, sos, estimator, hop: int = 64, lookahead: int = 64,
                 crossfade=True, aligned: bool = True):
        self.eq = EQModel(sos)
        self.sos = self.eq.sos
        self.K = self.eq.K
        self.D = int(hop)
        self.L = int(lookahead)
        self.aligned = bool(aligned)
        # crossfade: True -> min(L, D/2) samples, False/0 -> off, int -> that many samples.
        # A longer fade pushes the error further down at high frequencies but uses less
        # look-ahead for the faded samples; half a hop is a good compromise.
        if crossfade is True:
            self.xf = min(self.L, self.D // 2)
        else:
            self.xf = min(int(crossfade), self.L, self.D)
        self.w_new = fade_in(self.xf)
        self.est = estimator
        self.est.prepare(self.eq, self.D, self.L)
        self.latency = self.L + (0 if aligned else self.D - 1)
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self):
        self.zf = np.zeros((self.K, 2))
        self.v_tail = np.zeros(self.L)
        self.old = None                       # previous edge's version of the next xf outputs
        self.e = 0                            # absolute index of the current edge
        H = max(int(getattr(self.est, "hist_len", 0)), 1)
        self.xhist = np.zeros(H)
        self.in_fifo = np.zeros(0)
        self.out_fifo = np.zeros(0 if self.aligned else self.D - 1)
        self.est.reset()

    def set_sos(self, sos):
        """Change the EQ (e.g. on parameter automation). Filter states are kept."""
        self.eq = EQModel(sos)
        assert self.eq.K == self.K, "number of sections must not change"
        self.sos = self.eq.sos
        self.est.prepare(self.eq, self.D, self.L)

    # -- one hop -------------------------------------------------------------
    def _hop(self, x: np.ndarray) -> np.ndarray:
        D, L, xf = self.D, self.L, self.xf
        v, self.zf = sosfilt(self.sos, x, zi=self.zf)             # 1. exact causal pass
        self.e += D
        H = len(self.xhist)
        if D >= H:
            self.xhist = x[-H:].copy()
        else:
            self.xhist = np.concatenate([self.xhist[D:], x])
        s_hat = self.est.estimate(self.xhist, self.zf, self.e)     # 2. state at the edge
        seg = np.concatenate([self.v_tail, v])                     # v[e-D-L, e)
        r, _ = sosfilt(self.sos, seg[::-1], zi=np.asarray(s_hat, float).reshape(self.K, 2))
        yseg = r[::-1]                                             # 3. anticausal pass
        out = yseg[:D].copy()                                      # 4. n in [e-D-L, e-L)
        if xf and self.old is not None:                            # 5. crossfade
            out[:xf] = (1.0 - self.w_new) * self.old + self.w_new * out[:xf]
        if xf:
            self.old = yseg[D:D + xf].copy()
        self.v_tail = seg[D:]
        return out

    # -- host interface --------------------------------------------------------
    def process(self, x) -> np.ndarray:
        """Process a host buffer of any length; returns the same number of samples.
        Output sample i of the stream equals y(i - latency)."""
        x = np.asarray(x, float)
        if self.aligned:
            assert len(x) % self.D == 0, "aligned=True needs buffers that are multiples of hop"
            return np.concatenate([self._hop(x[i:i + self.D]) for i in range(0, len(x), self.D)]) \
                if len(x) else np.zeros(0)
        self.in_fifo = np.concatenate([self.in_fifo, x])
        outs = [self.out_fifo]
        while len(self.in_fifo) >= self.D:
            outs.append(self._hop(self.in_fifo[:self.D]))
            self.in_fifo = self.in_fifo[self.D:]
        buf = np.concatenate(outs)
        self.out_fifo = buf[len(x):]
        return buf[:len(x)]

    def run(self, x, block: Optional[int] = None) -> np.ndarray:
        """Offline convenience: process a whole signal and remove the latency, so that
        the result lines up sample-for-sample with `zero_phase_offline`."""
        x = np.asarray(x, float)
        N = len(x)
        block = self.D if block is None else int(block)
        pad = self.latency + (-(N + self.latency)) % block
        xin = np.concatenate([x, np.zeros(pad)])
        self.reset()
        y = np.concatenate([self.process(xin[i:i + block]) for i in range(0, len(xin), block)])
        return y[self.latency:self.latency + N]


# ---------------------------------------------------------------------------
# Offline reference ("oracle")
# ---------------------------------------------------------------------------
def zero_phase_offline(sos, x, return_states_every: Optional[int] = None):
    """Exact zero-phase EQ of a finite signal x (assumed zero outside [0, N)).

    The forward filter's ringing after the end of the signal is accounted for exactly
    through X_z.  If `return_states_every = D`, also returns the true backward states
    s(e) at e = D, 2D, ... (array [n_edges, K, 2]) for training and for the oracle test.
    """
    eq = EQModel(sos)
    x = np.asarray(x, float)
    N = len(x)
    v, zf = sosfilt(eq.sos, x, zi=np.zeros((eq.K, 2)))
    s = (eq.Xz @ zf.ravel()).reshape(eq.K, 2)
    if return_states_every is None:
        r, _ = sosfilt(eq.sos, v[::-1], zi=s)
        return r[::-1]
    D = int(return_states_every)
    n_edges = N // D
    states = np.zeros((n_edges + 1, eq.K, 2))          # states[i] = s(i*D), i = 0..n_edges
    y = np.zeros(N)
    hi = N
    edges = list(range(n_edges * D, -1, -D))
    for e in edges:
        if hi > e:
            r, s = sosfilt(eq.sos, v[e:hi][::-1], zi=s)
            y[e:hi] = r[::-1]
        states[e // D] = s
        hi = e
    return y, states
