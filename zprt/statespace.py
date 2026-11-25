"""State-space tools for a biquad cascade (same state layout as scipy.signal.sosfilt).

Per section (transposed direct form II, as in scipy):
    y  = b0*x + z0
    z0 = b1*x - a1*y + z1
    z1 = b2*x - a2*y
so   A = [[-a1, 1], [-a2, 0]],  B = [b1 - a1*b0, b2 - a2*b0],  C = [1, 0],  D = b0.

The cascade state vector is zi.ravel() of scipy's (K, 2) array.

Quantities used by the real-time zero-phase algorithm (edge = time index e):
    backward state      s(e) = sum_{m>=0} A^m B v(e+m)        (v = forward-filtered signal)
    X_z                 s(e) = X_z z_f(e) when the future INPUT is zero
                        X_z  = sum_m A^m B C A^m              (Stein equation X = BC + A X A)
    psi0                s(e) contribution of a unit input impulse at time e
                        psi0 = B*D + A X_z B ;  an impulse at e+m contributes A^m psi0
    W_j                 output error energy caused by a state error ds at the edge,
                        summed over outputs at distance >= j:  ds' W_j ds
"""
import numpy as np


def sos_to_ss(sos: np.ndarray):
    sos = np.atleast_2d(np.asarray(sos, float))
    K = sos.shape[0]
    n = 2 * K
    A = np.zeros((n, n)); B = np.zeros(n); C = np.zeros(n)
    secs = []
    for b0, b1, b2, a0, a1, a2 in sos:
        Ai = np.array([[-a1, 1.0], [-a2, 0.0]])
        Bi = np.array([b1 - a1 * b0, b2 - a2 * b0])
        Ci = np.array([1.0, 0.0])
        secs.append((Ai, Bi, Ci, b0))
    for i, (Ai, Bi, Ci, Di) in enumerate(secs):
        A[2*i:2*i+2, 2*i:2*i+2] = Ai
        g = 1.0
        for j in range(i - 1, -1, -1):          # section j feeds section i through D's
            A[2*i:2*i+2, 2*j:2*j+2] = np.outer(Bi, secs[j][2]) * g
            g *= secs[j][3]
        B[2*i:2*i+2] = Bi * g                    # g = prod_{l<i} D_l
    g = 1.0
    for j in range(K - 1, -1, -1):
        C[2*j:2*j+2] = secs[j][2] * g
        g *= secs[j][3]
    return A, B, C, g                            # g = prod of all D_l


def _doubling(X0, Al, Ar, iters=64, tol=1e-15):
    """X = sum_m Al^m X0 Ar^m  (Smith doubling; converges when rho(Al)*rho(Ar) < 1)."""
    X = X0.copy(); L = Al.copy(); R = Ar.copy()
    for _ in range(iters):
        T = L @ X @ R
        X = X + T
        if np.max(np.abs(T)) <= tol * max(1.0, np.max(np.abs(X))):
            break
        L = L @ L; R = R @ R
    return X


def stein_xz(A, B, C):
    return _doubling(np.outer(B, C), A, A)


def psi0(A, B, C, D, Xz):
    return B * D + A @ Xz @ B


def obs_gramian(A, C, start: int = 0):
    """W = sum_{j>=start} (A^j)' C'C A^j."""
    W0 = _doubling(np.outer(C, C), A.T, A)
    if start <= 0:
        return W0
    Aj = np.linalg.matrix_power(A, start)
    return Aj.T @ W0 @ Aj


class EQModel:
    """Everything the estimators need to know about the current EQ."""

    def __init__(self, sos: np.ndarray):
        self.sos = np.atleast_2d(np.asarray(sos, float)).copy()
        self.K = self.sos.shape[0]
        self.A, self.B, self.C, self.D = sos_to_ss(self.sos)
        self.Xz = stein_xz(self.A, self.B, self.C)
        self.psi0 = psi0(self.A, self.B, self.C, self.D, self.Xz)

    def psi(self, P: int) -> np.ndarray:
        """(2K x P) map from the next P input samples to the backward state at the edge."""
        out = np.empty((2 * self.K, P))
        v = self.psi0.copy()
        for m in range(P):
            out[:, m] = v
            v = self.A @ v
        return out
