import numpy as np


def snr_db(ref, est, skip=0):
    r = ref[skip:len(ref) - skip] if skip else ref
    e = (est - ref)[skip:len(ref) - skip] if skip else (est - ref)
    return 10 * np.log10((np.sum(r * r) + 1e-300) / (np.sum(e * e) + 1e-300))


def boundary_jump_ratio(ref, est, hop, offset=0):
    """Block-rate artifact indicator: RMS of the error's first difference at hop
    boundaries divided by its RMS everywhere else. 1.0 means no boundary artifact."""
    d = np.diff(est - ref)
    idx = np.arange(len(d))
    at = ((idx + 1 - offset) % hop) == 0
    a = np.sqrt(np.mean(d[at] ** 2) + 1e-300)
    b = np.sqrt(np.mean(d[~at] ** 2) + 1e-300)
    return a / b


def error_band_db(ref, est, fs, f_lo, f_hi):
    """Error energy in [f_lo, f_hi] relative to the total reference energy (dB)."""
    E = np.fft.rfft((est - ref) * np.hanning(len(ref)))
    R = np.fft.rfft(ref * np.hanning(len(ref)))
    f = np.fft.rfftfreq(len(ref), 1 / fs)
    m = (f >= f_lo) & (f <= f_hi)
    return 10 * np.log10((np.sum(np.abs(E[m]) ** 2) + 1e-300) / (np.sum(np.abs(R) ** 2) + 1e-300))


def seg_snr_median_db(ref, est, fs, frame_ms=20.0, floor_db=-50.0):
    """Median over short frames of the per-frame SNR (frames quieter than floor_db
    relative to the loudest frame are ignored). Complements snr_db, whose energy
    average is dominated by a few onsets."""
    n = int(fs * frame_ms / 1000.0)
    m = len(ref) // n
    r = ref[:m * n].reshape(m, n); e = (est - ref)[:m * n].reshape(m, n)
    pr = np.sum(r * r, axis=1); pe = np.sum(e * e, axis=1)
    keep = pr > np.max(pr) * 10 ** (floor_db / 10.0)
    return float(np.median(10 * np.log10((pr[keep] + 1e-300) / (pe[keep] + 1e-300))))
