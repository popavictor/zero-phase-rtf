#!/usr/bin/env python3
"""Recordings (MUSDB18-HQ test set): evaluation of every estimator, with every per-excerpt
and per-frame value stored.

    python experiments/rev_music.py eval  --wav-dir MUSDB/test   [--part A|BC|D128]
    python experiments/rev_music.py stats

eval  writes experiments/results/music_eval_<part>.json (per-excerpt SER, seg. SER, HF error) and
      experiments/results/music_frames_<part>.npz (20-ms frame SER and frame level, L = 64).
stats writes experiments/results/music_stats.json: paired tests, confidence intervals, effect sizes,
      frame-wise percentiles.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import (FS, LPC, SKIP, settings, load_excerpts, c_runner, zero_phase_offline,
                        metrics, save, load, Timer, RESULTS)

VARIANTS = {"raw": ("zero", None, 0), "zero": ("zero", None, None), "zir": ("zir", None, None),
            "lpctiny": ("lpc", LPC["lpctiny"], None), "lpclite": ("lpc", LPC["lpclite"], None),
            "lpc": ("lpc", LPC["lpc"], None), "nn": ("neural", None, None)}
FRAME = int(0.020 * FS)


def frame_stats(ref, y):
    r, e = ref[SKIP:-SKIP], (y - ref)[SKIP:-SKIP]
    m = len(r) // FRAME
    pr = np.sum(r[:m * FRAME].reshape(m, FRAME) ** 2, 1)
    pe = np.sum(e[:m * FRAME].reshape(m, FRAME) ** 2, 1)
    return pr, pe


def cmd_eval(a):
    log = Timer()
    sigs = load_excerpts(a.wav_dir)
    names = sorted(sigs)
    log(f"{len(names)} excerpts")
    run = c_runner()
    eqs = settings()
    jobs = {"A": [("A", L, 64) for L in (0, 32, 64, 128, 256)],
            "BC": [("B", 64, 64), ("C", 64, 64)],
            "D128": [("A", 64, 128)]}[a.part]
    out = {"names": names, "runs": {}}
    frames = {}
    for st, L, hop in jobs:
        sos = eqs[st]
        variants = VARIANTS if hop == 64 else {k: VARIANTS[k] for k in ("zir", "lpctiny")}
        res = {k: {"ser": [], "seg": [], "hf": []} for k in variants if not (L == 0 and k == "raw")}
        for i, n in enumerate(names):
            x = sigs[n]
            ref = zero_phase_offline(sos, x)
            for k in res:
                est, lpc, xf = variants[k]
                if lpc is not None and hop == 128:
                    lpc = dict(lpc, update_every=max(1, lpc["update_every"] // 2))   # same refit interval in samples
                y = run(sos, x, est, lpc, L, hop=hop, crossfade=xf)
                m = metrics(ref, y)
                for q in m:
                    res[k][q].append(m[q])
                if L == 64 and hop == 64:
                    pr, pe = frame_stats(ref, y)
                    frames.setdefault(f"{st}_lev", {})[n] = pr
                    frames.setdefault(f"{st}_{k}", {})[n] = pe
            if i % 10 == 9:
                log(f"  {st} L={L} hop={hop}: {i + 1}/{len(names)}")
        out["runs"][f"{st}-L{L}-D{hop}"] = res
        log(f"{st} L={L} hop={hop} done: " + ", ".join(f"{k} {np.mean(v['ser']):.1f}" for k, v in res.items()))
        save(f"music_eval_{a.part}", out)
    if frames:
        flat = {}
        for key, d in frames.items():
            for n, v in d.items():
                flat[f"{key}|{n}"] = v
        np.savez_compressed(os.path.join(RESULTS, f"music_frames_{a.part}.npz"), **flat)


# ---------------------------------------------------------------------------
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def paired(a, b, rng, n_boot=20000):
    from scipy.stats import wilcoxon, ttest_rel
    d = np.asarray(a) - np.asarray(b)
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    return dict(mean_diff=float(d.mean()), sd_diff=float(d.std(ddof=1)),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                dz=float(d.mean() / d.std(ddof=1)), n_better=int(np.sum(d > 0)), n=len(d),
                p_wilcoxon=float(wilcoxon(d).pvalue), p_t=float(ttest_rel(a, b).pvalue))


def cmd_stats(a):
    rng = np.random.default_rng(0)
    ev = load("music_eval_A")["runs"]
    evbc = load("music_eval_BC")["runs"]
    out = {"comparisons": [], "frames": {}}
    pairs = [("lpc", "zero"), ("lpctiny", "zero"), ("lpc", "lpctiny"), ("nn", "lpc"), ("nn", "zero"),
             ("zir", "zero")]
    rows = []
    for run_key, runs in [(k, ev) for k in ev] + [(k, evbc) for k in evbc]:
        r = runs[run_key]
        for x, y in pairs:
            if x in r and y in r:
                s = paired(r[x]["ser"], r[y]["ser"], rng)
                s.update(run=run_key, a=x, b=y, mean_a=float(np.mean(r[x]["ser"])), mean_b=float(np.mean(r[y]["ser"])))
                rows.append(s)
    adj = holm([r["p_wilcoxon"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_wilcoxon_holm"] = float(p)
    out["comparisons"] = rows
    # frame-wise distributions at L = 64
    for part in ("A", "BC"):
        path = os.path.join(RESULTS, f"music_frames_{part}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        keys = {}
        for k in d.files:
            g, n = k.split("|")
            keys.setdefault(g, {})[n] = d[k]
        for st in ("A", "B", "C"):
            if f"{st}_lev" not in keys:
                continue
            lev = keys[f"{st}_lev"]
            for v in VARIANTS:
                if f"{st}_{v}" not in keys:
                    continue
                vals = []
                for n, pe in keys[f"{st}_{v}"].items():
                    pr = lev[n]
                    keep = pr > np.max(pr) * 1e-5                     # -50 dB floor, as seg_snr_median_db
                    vals.append(10 * np.log10((pr[keep] + 1e-300) / (pe[keep] + 1e-300)))
                vals = np.concatenate(vals)
                out["frames"][f"{st}-{v}"] = {f"p{q}": float(np.percentile(vals, q)) for q in (1, 5, 10, 25, 50, 75, 90)}
                out["frames"][f"{st}-{v}"]["n_frames"] = int(len(vals))
    save("music_stats", out)


def cmd_frames(a):
    """Are the high-error frames of setting B low-frequency onsets?
    For every 20-ms frame: SER of the neural estimator (L = 64), and the rise of the reference's
    energy below 150 Hz relative to the preceding 100 ms (onset strength)."""
    from scipy.signal import butter, sosfilt
    from scipy.stats import spearmanr
    d = np.load(os.path.join(RESULTS, "music_frames_BC.npz"))
    sigs = load_excerpts(a.wav_dir)
    lp = butter(4, 150, fs=FS, output="sos")
    sos = settings()["B"]
    out = {}
    for est in ("zero", "lpc", "nn"):
        ser_all, rise_all, lev_all, where, ahead_all = [], [], [], [], []
        for n, x in sigs.items():
            pr = d[f"B_lev|{n}"]; pe = d[f"B_{est}|{n}"]
            ref = zero_phase_offline(sos, x)[SKIP:-SKIP]
            lf = sosfilt(lp, ref)
            m = len(pr)
            e_lf = np.sum(lf[:m * FRAME].reshape(m, FRAME) ** 2, 1) + 1e-12
            keep = pr > pr.max() * 1e-5
            ser = 10 * np.log10(pr / (pe + 1e-300))
            prev = np.array([np.mean(e_lf[max(0, k - 5):k]) if k > 0 else e_lf[0] for k in range(m)])
            rise = 10 * np.log10(e_lf / (prev + 1e-12))
            nxt = np.array([np.mean(e_lf[k + 1:k + 6]) if k + 1 < m else e_lf[k] for k in range(m)])
            ahead = 10 * np.log10(nxt / e_lf)                     # LF energy of the next 100 ms re this frame
            lev = 10 * np.log10(pr / pr.max())
            for k in np.where(keep)[0]:
                ser_all.append(ser[k]); rise_all.append(rise[k]); lev_all.append(lev[k]); where.append((n, k))
                ahead_all.append(ahead[k])
        ser_all, rise_all, lev_all, ahead_all = map(np.array, (ser_all, rise_all, lev_all, ahead_all))
        worst = np.argsort(ser_all)[:max(1, len(ser_all) // 100)]          # worst 1 %
        on = rise_all > 6.0
        r_rise = spearmanr(rise_all, ser_all).correlation
        r_lev = spearmanr(lev_all, ser_all).correlation
        ex = [dict(excerpt=where[i][0], t=round(30.0 + 0.25 + where[i][1] * FRAME / FS, 2), ser=float(ser_all[i]),
                   rise=float(rise_all[i]), ahead=float(ahead_all[i])) for i in np.argsort(ser_all)[:5]]
        pre = ahead_all > 6.0                                              # a LF onset follows within 100 ms
        out[est] = dict(pre_onset_share_all=float(pre.mean()), pre_onset_share_worst=float(pre[worst].mean()),
                        median_ahead_worst=float(np.median(ahead_all[worst])), median_ahead_all=float(np.median(ahead_all)),
                        spearman_ahead=float(spearmanr(ahead_all, ser_all).correlation), spearman_rise=float(r_rise), spearman_level=float(r_lev), onset_share_all=float(on.mean()),
                        onset_share_worst=float(on[worst].mean()), median_rise_worst=float(np.median(rise_all[worst])),
                        median_rise_all=float(np.median(rise_all)), median_level_worst=float(np.median(lev_all[worst])),
                        median_level_all=float(np.median(lev_all)), examples=ex)
        print(est, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[est].items() if k != "examples"})
    save("music_frames_analysis", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "stats", "frames"])
    ap.add_argument("--wav-dir")
    ap.add_argument("--part", default="A", choices=["A", "BC", "D128"])
    a = ap.parse_args()
    {"eval": cmd_eval, "stats": cmd_stats, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
    main()
