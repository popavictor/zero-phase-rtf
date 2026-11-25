import os, shutil, sys
import numpy as np
import pytest
from scipy.signal import sosfilt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from zprt import (Band, design_sos, demo_bands, zero_phase_response_db, EQModel, ZeroPhaseEQ,
                  zero_phase_offline, ZeroEstimator, ZIREstimator, LPCEstimator, OracleEstimator)
from zprt.statespace import obs_gramian
from zprt.estimators import lpc_burg, lpc_autocorr, lpc_extrapolate, future_to_state
from zprt.signals import synth_music
from zprt.metrics import snr_db, boundary_jump_ratio

FS = 48000
ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL_NPZ = os.path.join(ROOT, "models", "zp_nn.npz")
MODEL_H = os.path.join(ROOT, "models", "zp_nn.h")
HAVE_CC = shutil.which(os.environ.get("CC", "cc")) is not None


@pytest.fixture(scope="module")
def sos():
    return design_sos(demo_bands(), FS)


@pytest.fixture(scope="module")
def x():
    return synth_music(2.0, FS, 3)


# ---- design ---------------------------------------------------------------
def test_zero_phase_gain_is_the_requested_gain():
    s = design_sos([Band("peak", 1000, 6.0, 2.0)], FS)
    assert abs(zero_phase_response_db(s, np.array([1000.0]), FS)[0] - 6.0) < 1e-9
    s = design_sos([Band("lowshelf", 200, -8.0, 0.707)], FS)
    assert abs(zero_phase_response_db(s, np.array([200.0]), FS)[0] + 4.0) < 1e-9   # shelf midpoint
    assert abs(zero_phase_response_db(s, np.array([1.0]), FS)[0] + 8.0) < 1e-3
    s = design_sos([Band("lowpass", 1000, 0.0, 0.7071)], FS)                       # LR4 magnitude
    assert abs(zero_phase_response_db(s, np.array([1000.0]), FS)[0] + 6.0206) < 1e-3


# ---- state-space identities -------------------------------------------------
def test_xz_matches_brute_force(sos):
    eq = EQModel(sos)
    zf = np.random.default_rng(0).standard_normal((eq.K, 2))
    v, _ = sosfilt(sos, np.zeros(60000), zi=zf)
    _, s = sosfilt(sos, v[::-1], zi=np.zeros((eq.K, 2)))
    assert np.allclose(s.ravel(), eq.Xz @ zf.ravel(), atol=1e-9)


def test_psi_matches_simulation(sos):
    eq = EQModel(sos)
    xf = np.random.default_rng(1).standard_normal(400)
    s = future_to_state(eq, xf, np.zeros((eq.K, 2)))
    assert np.allclose(s.ravel(), eq.psi(400) @ xf, atol=1e-10)


def test_gramian_predicts_output_error_energy(sos):
    eq = EQModel(sos)
    ds = np.random.default_rng(2).standard_normal(2 * eq.K)
    r, _ = sosfilt(sos, np.zeros(40000), zi=ds.reshape(eq.K, 2))     # error caused by a state error
    for start in (0, 64):
        W = obs_gramian(eq.A, eq.C, start)
        assert np.isclose(np.sum(r[start:] ** 2), ds @ W @ ds, rtol=1e-9)


# ---- engine -------------------------------------------------------------------
@pytest.mark.parametrize("D,L,xf", [(64, 64, True), (64, 0, True), (48, 96, True), (64, 32, True),
                                    (32, 100, True), (64, 64, False)])
def test_engine_is_exact_with_true_states(sos, x, D, L, xf):
    y, states = zero_phase_offline(sos, x, D)
    yr = ZeroPhaseEQ(sos, OracleEstimator(states, D), hop=D, lookahead=L, crossfade=xf).run(x)
    assert np.max(np.abs(yr - y)) < 1e-11
    yr = ZeroPhaseEQ(sos, OracleEstimator(states, D), hop=D, lookahead=L, crossfade=xf,
                     aligned=False).run(x, block=37)
    assert np.max(np.abs(yr - y)) < 1e-11


def test_offline_reference_equals_long_filtfilt(sos, x):
    pad = 40000                                         # brute force: zero-pad, forward, backward
    xp = np.concatenate([x, np.zeros(pad)])
    v = sosfilt(sos, xp)
    ref = sosfilt(sos, v[::-1])[::-1][:len(x)]
    assert np.max(np.abs(zero_phase_offline(sos, x) - ref)) < 1e-9


@pytest.mark.parametrize("make", [ZIREstimator, lambda: LPCEstimator(16, 512, 256)])
def test_result_does_not_depend_on_host_block_size(sos, x, make):
    outs = [ZeroPhaseEQ(sos, make(), hop=64, lookahead=64, aligned=False).run(x[:24000], block=b)
            for b in (64, 37, 480, 1)]
    for o in outs[1:]:
        assert np.max(np.abs(o - outs[0])) < 1e-12


def test_zir_is_exact_after_the_input_stops(sos):
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.standard_normal(9600), np.zeros(9600)])
    y = zero_phase_offline(sos, x)
    yr = ZeroPhaseEQ(sos, ZIREstimator(), hop=64, lookahead=64).run(x)
    assert np.max(np.abs((yr - y)[9600:])) < 1e-10      # edges after the stop see a zero future
    yz = ZeroPhaseEQ(sos, ZeroEstimator(), hop=64, lookahead=64).run(x)
    assert np.max(np.abs((yz - y)[9600:])) > 1e-6       # plain truncation is not exact there


def test_crossfade_removes_block_boundary_jumps(sos, x):
    y = zero_phase_offline(sos, x)
    raw = ZeroPhaseEQ(sos, ZeroEstimator(), hop=64, lookahead=64, crossfade=False).run(x)
    xf = ZeroPhaseEQ(sos, ZeroEstimator(), hop=64, lookahead=64, crossfade=True).run(x)
    assert boundary_jump_ratio(y, raw, 64) > 10.0
    assert boundary_jump_ratio(y, xf, 64) < 2.0
    from zprt.metrics import error_band_db               # and the splatter above 2 kHz is gone
    assert error_band_db(y, xf, FS, 2000, FS / 2) < error_band_db(y, raw, FS, 2000, FS / 2) - 15.0


def test_set_sos_keeps_running(sos, x):
    zp = ZeroPhaseEQ(sos, ZIREstimator(), hop=64, lookahead=64)
    a = zp.process(x[:6400])
    zp.set_sos(design_sos([Band(b.kind, b.f0, b.gain_db * 0.5, b.q) for b in demo_bands()], FS))
    b = zp.process(x[6400:12800])
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))


# ---- linear prediction ----------------------------------------------------------
@pytest.mark.parametrize("fit", [lpc_burg, lpc_autocorr])
def test_lpc_models_are_stable(fit):
    xs = synth_music(1.0, FS, 9)
    for start in range(4096, len(xs) - 2048, 4096):
        a = fit(xs[start:start + 2048], 32)
        assert np.max(np.abs(np.roots(a))) < 1.0 + 1e-9


@pytest.mark.parametrize("f1,f2", [(110, 523), (440, 1500), (55, 82.4)])
def test_burg_extrapolates_sinusoids(f1, f2):
    t = np.arange(4096 + 64)
    s = np.sin(2 * np.pi * f1 / FS * t + 0.3) + 0.5 * np.sin(2 * np.pi * f2 / FS * t + 1.0)
    a = lpc_burg(s[:4096][-2048:], 32)
    assert np.max(np.abs(np.roots(a))) < 1.0 + 1e-6      # stops before modelling rounding noise
    pred = lpc_extrapolate(a, s[:4096], 64)
    assert snr_db(s[4096:], pred) > 55.0


def test_runaway_prediction_is_discarded():
    est = LPCEstimator(4, 64, 32)
    est.prepare(EQModel(design_sos(demo_bands(), FS)), 64, 64); est.reset()
    est.update_every = 10 ** 9; est.count = 1             # keep the model set below
    est.a = np.array([1.0, -2.5, 0.0, 0.0, 0.0])          # unstable: x(n) = 2.5 x(n-1)
    assert not np.any(est.predict(np.ones(64)))


def test_lpc_beats_truncation_on_tonal_material(sos):
    t = np.arange(FS)
    xs = 0.3 * np.sin(2 * np.pi * 82.4 / FS * t) + 0.2 * np.sin(2 * np.pi * 220 / FS * t + 1)
    y = zero_phase_offline(sos, xs)
    z = ZeroPhaseEQ(sos, ZeroEstimator(), hop=64, lookahead=64).run(xs)
    l = ZeroPhaseEQ(sos, LPCEstimator(32, 2048, 1024), hop=64, lookahead=64).run(xs)
    assert snr_db(y, l, 4800) > snr_db(y, z, 4800) + 10.0


# ---- neural ---------------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(MODEL_NPZ), reason="no trained model")
def test_neural_with_zero_output_layer_equals_lpc(sos, x):
    from zprt.neural import NeuralModel, NeuralEstimator
    m = NeuralModel.load(MODEL_NPZ)
    W, b = m.layers[-1]
    m.layers[-1] = (np.zeros_like(W), np.zeros_like(b))
    n = ZeroPhaseEQ(sos, NeuralEstimator(m), hop=64, lookahead=64).run(x[:24000])
    l = ZeroPhaseEQ(sos, LPCEstimator(int(m.meta["lpc_order"]), int(m.meta["lpc_window"]),
                                      m.U.shape[0]), hop=64, lookahead=64).run(x[:24000])
    assert np.max(np.abs(n - l)) < 1e-12


@pytest.mark.skipif(not os.path.exists(MODEL_NPZ), reason="no trained model")
def test_neural_is_scale_equivariant(sos, x):
    from zprt.neural import NeuralModel, NeuralEstimator
    m = NeuralModel.load(MODEL_NPZ)
    a = ZeroPhaseEQ(sos, NeuralEstimator(m), hop=64, lookahead=64).run(x[:24000])
    b = ZeroPhaseEQ(sos, NeuralEstimator(m), hop=64, lookahead=64).run(0.01 * x[:24000])
    assert np.max(np.abs(a * 0.01 - b)) < 1e-6 * np.max(np.abs(a))


# ---- C core -----------------------------------------------------------------------
@pytest.mark.skipif(not HAVE_CC, reason="no C compiler")
@pytest.mark.parametrize("name,kw", [
    ("zero", {}), ("zir", {}),
    ("lpc", dict(order=32, window=2048, horizon=1024, update_every=1, method="burg")),
    ("lpc", dict(order=16, window=1024, horizon=512, update_every=4, method="autocorr")),
])
@pytest.mark.parametrize("D,L", [(64, 64), (48, 96), (64, 0)])
def test_c_core_matches_python(sos, x, name, kw, D, L):
    from zprt.cbind import CZeroPhase
    est = {"zero": ZeroEstimator, "zir": ZIREstimator}.get(name)
    est = est() if est else LPCEstimator(kw["order"], kw["window"], kw["horizon"], kw["method"],
                                         kw["update_every"])
    xs = x[:48000]
    yp = ZeroPhaseEQ(sos, est, hop=D, lookahead=L).run(xs)
    yd = CZeroPhase(sos, name, D, L, double=True, lpc=kw or None).run(xs)
    assert np.max(np.abs(yd - yp)) < 1e-8                  # same algorithm (double build)
    yf = CZeroPhase(sos, name, D, L, double=False, lpc=kw or None).run(xs)
    y = zero_phase_offline(sos, xs)
    assert abs(snr_db(y, yf, 2000) - snr_db(y, yp, 2000)) < 0.5   # float32 build: same quality


@pytest.mark.skipif(not (HAVE_CC and os.path.exists(MODEL_H) and os.path.exists(MODEL_NPZ)),
                    reason="no C compiler or no trained model")
def test_c_neural_matches_python(sos, x):
    from zprt.cbind import CZeroPhase
    from zprt.neural import NeuralModel, NeuralEstimator
    xs = x[:48000]
    yp = ZeroPhaseEQ(sos, NeuralEstimator(NeuralModel.load(MODEL_NPZ)), hop=64, lookahead=64).run(xs)
    yd = CZeroPhase(sos, "neural", 64, 64, double=True, model_header=MODEL_H).run(xs)
    assert np.max(np.abs(yd - yp)) < 1e-6                  # model constants are float32
    yf = CZeroPhase(sos, "neural", 64, 64, double=False, model_header=MODEL_H).run(xs)
    y = zero_phase_offline(sos, xs)
    assert abs(snr_db(y, yf, 2000) - snr_db(y, yp, 2000)) < 0.5


# ---- optimised C path and stereo engine (2026-11-20) ---------------------------------
@pytest.mark.skipif(not HAVE_CC, reason="no C compiler")
@pytest.mark.parametrize("name,kw", [
    ("lpc", dict(order=8, window=512, horizon=256, update_every=8, method="autocorr")),
    ("lpc", dict(order=16, window=1024, horizon=512, update_every=4, method="autocorr")),
    ("lpc", dict(order=32, window=2048, horizon=1024, update_every=1, method="burg")),
])
def test_c_optimised_path_equals_reference_path(sos, x, name, kw):
    """Psi table, fused Burg, reordered prediction: same estimate as the first implementation."""
    from zprt.cbind import CZeroPhase
    xs = x[:48000]
    yr = CZeroPhase(sos, name, 64, 64, double=True, lpc=kw, reference=True).run(xs)
    yo = CZeroPhase(sos, name, 64, 64, double=True, lpc=kw, reference=False).run(xs)
    assert np.max(np.abs(yo - yr)) < 1e-9 * np.max(np.abs(yr))
    y = zero_phase_offline(sos, xs)                         # float32 build: same quality
    yrf = CZeroPhase(sos, name, 64, 64, lpc=kw, reference=True).run(xs)
    yof = CZeroPhase(sos, name, 64, 64, lpc=kw, reference=False).run(xs)
    assert abs(snr_db(y, yof, 2000) - snr_db(y, yrf, 2000)) < 0.1


@pytest.mark.skipif(not HAVE_CC, reason="no C compiler")
@pytest.mark.parametrize("name,kw", [
    ("zir", None), ("lpc", dict(order=8, window=512, horizon=256, update_every=8, method="autocorr"))])
@pytest.mark.parametrize("D,L", [(64, 64), (128, 64), (48, 96)])
def test_c_stereo_equals_two_mono_channels(sos, x, name, kw, D, L):
    from zprt.cbind import CZeroPhase
    xl = x[:24000]
    xr = 0.7 * np.roll(x[:24000], 777) + 0.01 * np.sin(np.arange(24000) * 0.05)
    a = CZeroPhase(sos, name, D, L, lpc=kw)
    b = CZeroPhase(sos, name, D, L, lpc=kw)
    yl, yr = a.run_stereo(b, xl, xr)
    ml = CZeroPhase(sos, name, D, L, lpc=kw).run(xl)
    mr = CZeroPhase(sos, name, D, L, lpc=kw).run(xr)
    # bit-identical with gcc -std=c99 (no multiply-add fusion); a compiler that fuses may
    # round single products differently
    assert np.max(np.abs(yl - ml)) <= 1e-6 * np.max(np.abs(ml))
    assert np.max(np.abs(yr - mr)) <= 1e-6 * np.max(np.abs(mr))
