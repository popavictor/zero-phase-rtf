"""Estimators of the backward-cascade state s(e) at a hop edge.

Common interface:
    prepare(eq, hop, lookahead)   called when the EQ (EQModel) or the framing changes
    reset()
    estimate(xhist, zf, e) -> (K, 2) state;  xhist = last `hist_len` input samples up to
                                             the edge, zf = forward state at the edge

Non-neural variants
    ZeroEstimator   s = 0.                 Truncation of the anticausal response; this is
                                           what Powell-Chau-type schemes do (baseline).
    ZIREstimator    s = X_z z_f.           Exact MMSE estimate for a white input: the
                                           forward filter's own ringing is known, the
                                           future input is unknown (zero mean).
    LPCEstimator    adaptive linear prediction of the future input (Burg or
                    autocorrelation), then the exact map to the state:
                        v^ = forward cascade from z_f over x^
                        s^ = backward cascade over v^, terminated with X_z z_f(e+P)
                    MMSE under a locally stationary AR model (signal-adaptive causal
                    Wiener solution). No training data needed.
    OracleEstimator true states (testing only: the engine must then be exact).
"""
import numpy as np
from scipy.signal import sosfilt, lfilter


class ZeroEstimator:
    hist_len = 0
    name = "zero"

    def prepare(self, eq, hop, lookahead):
        self.K = eq.K

    def reset(self):
        pass

    def estimate(self, xhist, zf, e):
        return np.zeros((self.K, 2))


class ZIREstimator(ZeroEstimator):
    name = "zir"

    def prepare(self, eq, hop, lookahead):
        self.K = eq.K
        self.Xz = eq.Xz

    def estimate(self, xhist, zf, e):
        return (self.Xz @ zf.ravel()).reshape(self.K, 2)


class OracleEstimator(ZeroEstimator):
    name = "oracle"

    def __init__(self, states, hop):
        self.states = states
        self.hop_states = hop

    def prepare(self, eq, hop, lookahead):
        self.K = eq.K
        self.Xz = eq.Xz

    def estimate(self, xhist, zf, e):
        i = e // self.hop_states
        if e % self.hop_states == 0 and i < len(self.states):
            return self.states[i]
        # past the end of the recorded signal the input is zero, so X_z z_f is exact
        return (self.Xz @ zf.ravel()).reshape(self.K, 2)


# ---------------------------------------------------------------------------
# Linear prediction
# ---------------------------------------------------------------------------
def lpc_autocorr(x, order, ridge=1e-5):
    """Autocorrelation-method LPC (Hann window, Levinson). Returns a = [1, a1..ap]."""
    n = len(x)
    xw = x * np.hanning(n)
    r = np.array([np.dot(xw[:n - k], xw[k:]) for k in range(order + 1)])
    if r[0] <= 0.0:
        return np.concatenate([[1.0], np.zeros(order)])
    r[0] *= 1.0 + ridge
    a = np.zeros(order + 1); a[0] = 1.0
    err = r[0]
    for i in range(1, order + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        k = -acc / err
        if not (-1.0 < k < 1.0):          # rounding: keep the lower-order model
            break
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]
        a[i] = k
        err *= (1.0 - k * k)
        if err <= 0.0:
            break
    return a


def lpc_burg(x, order, floor=1e-20, return_ratio=False):
    """Burg's method (no window, stable by construction). Returns a = [1, a1..ap]
    (and, optionally, the residual-to-signal energy ratio prod(1 - k_m^2)).

    No ridge term: shrinking the reflection coefficients ruins the extrapolation of
    clean tones. Instead the recursion stops as soon as the residual energy falls below
    `floor` times the signal energy, i.e. when only rounding noise is left to model
    (1e-20 for float64; the C float32 build uses 1e-10)."""
    x = np.asarray(x, float)
    f = x.copy(); b = x.copy()
    a = np.zeros(order + 1); a[0] = 1.0
    e0 = np.dot(x, x)
    ratio = 1.0
    if e0 <= 0.0:
        return (a, ratio) if return_ratio else a
    for m in range(1, order + 1):
        ff = f[m:]; bb = b[m - 1:-1]
        den = np.dot(ff, ff) + np.dot(bb, bb)
        if den <= 2.0 * floor * e0:
            break
        k = -2.0 * np.dot(ff, bb) / den
        a[1:m] = a[1:m] + k * a[m - 1:0:-1]
        a[m] = k
        ratio = max(ratio * (1.0 - k * k), 0.0)
        fn = ff + k * bb
        bn = bb + k * ff
        f[m:] = fn; b[m:] = bn
    return (a, ratio) if return_ratio else a


def lpc_extrapolate(a, past, P):
    """Free response of 1/A(z) continuing `past` for P samples (the AR conditional mean)."""
    p = len(a) - 1
    if p == 0 or P == 0:
        return np.zeros(P)
    # lfilter state for a pure all-pole filter with given past outputs y(-1), y(-2), ...
    ypast = past[-1:-p - 1:-1]
    if len(ypast) < p:
        ypast = np.concatenate([ypast, np.zeros(p - len(ypast))])
    zi = np.array([-np.dot(a[k + 1:], ypast[:p - k]) for k in range(p)])
    y, _ = lfilter([1.0], a, np.zeros(P), zi=zi)
    return y


def future_to_state(eq, x_future, zf):
    """Exact backward state at the edge given the next P input samples (zero after)."""
    K = eq.K
    v, zP = sosfilt(eq.sos, x_future, zi=zf)
    s_term = (eq.Xz @ zP.ravel()).reshape(K, 2)
    _, s = sosfilt(eq.sos, v[::-1], zi=s_term)
    return s


GUARD = 4.0      # a predicted sample may not exceed GUARD x the peak of the analysis window


class LPCEstimator:
    name = "lpc"

    def __init__(self, order=32, window=2048, horizon=1024, method="burg", update_every=1):
        self.order = int(order)
        self.window = int(window)
        self.horizon = int(horizon)
        self.method = method
        self.update_every = int(update_every)
        self.hist_len = self.window

    def prepare(self, eq, hop, lookahead):
        self.eq = eq
        self.K = eq.K

    def reset(self):
        self.a = np.concatenate([[1.0], np.zeros(self.order)])
        self.ratio = 1.0
        self.count = 0

    def predict(self, xhist):
        if self.count % self.update_every == 0:
            if self.method == "burg":
                self.a, self.ratio = lpc_burg(xhist[-self.window:], self.order, return_ratio=True)
            else:
                self.a = lpc_autocorr(xhist[-self.window:], self.order)
        self.count += 1
        xf = lpc_extrapolate(self.a, xhist, self.horizon)
        # safety net: a prediction that runs away (numerically unstable model) is discarded,
        # which makes the estimate fall back to the free-response (ZIR) estimate
        peak = np.max(np.abs(xhist[-self.window:]))
        if not np.all(np.abs(xf) <= GUARD * peak):
            xf = np.zeros(self.horizon)
        return xf

    def estimate(self, xhist, zf, e):
        if not np.any(xhist):
            return (self.eq.Xz @ zf.ravel()).reshape(self.K, 2)
        return future_to_state(self.eq, self.predict(xhist), zf)
