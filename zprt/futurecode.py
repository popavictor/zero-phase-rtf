"""'Future code': the low-dimensional part of the future that a zero-phase EQ can see.

For one EQ the backward state is  s = Psi x_future + X_z z_f  and a state error ds costs
ds' W_L ds of output error energy (outputs at distance >= L from the edge).  Hence a
prediction error d on the future input costs  d' Q d  with  Q = Psi' W_L Psi  (P x P).

Averaging Q over an ensemble of EQ settings gives Q_bar.  Its leading eigenvectors U
(P x r) span the only directions of the future that matter to any EQ of the ensemble;
the eigenvalues lam say how much each matters.  A predictor only has to output the r
coefficients  z = U' x_future  (EQ-agnostic), and the engine maps them to the state of
the EQ in use with  G = Psi U  (2K x r, recomputed only when the EQ changes).
"""
import numpy as np
from .design import design_sos, random_bands
from .statespace import EQModel, obs_gramian


def ensemble_Q(fs, P, lookahead, n_eq=200, seed=0, **band_kw):
    rng = np.random.default_rng(seed)
    Q = np.zeros((P, P))
    for _ in range(n_eq):
        eq = EQModel(design_sos(random_bands(rng, **band_kw), fs))
        Psi = eq.psi(P)
        W = obs_gramian(eq.A, eq.C, lookahead)
        Q += Psi.T @ W @ Psi
    return Q / n_eq


def future_basis(fs=48000, P=1024, lookahead=64, rank=32, n_eq=200, seed=0, **band_kw):
    Q = ensemble_Q(fs, P, lookahead, n_eq, seed, **band_kw)
    lam, U = np.linalg.eigh(Q)
    lam = lam[::-1]; U = U[:, ::-1]
    return U[:, :rank].copy(), lam[:rank].copy(), lam
