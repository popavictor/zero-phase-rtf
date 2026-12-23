#!/usr/bin/env python3
"""Analysis of the MUSHRA results (ITU-R BS.1534-3).

    python experiments/rev_mushra_analysis.py experiments/listening_results

* Post-screening (BS.1534-3, Sec. 4.1.2): a listener is excluded if he/she rates the hidden
  reference below 90 in more than 15 % of the test trials, or the 3.5 kHz anchor above 90 in
  more than 15 % of the trials. Runs made before the 7 kHz anchor was added (config version
  2026-12-19) are counted as pilot runs and not analysed.
* Per condition and setting: mean, 95 % confidence interval (t distribution over listener means),
  median.
* Paired tests on the per-listener means: Wilcoxon signed-rank against the hidden reference and
  between selected systems, Holm-corrected; Friedman test across all systems.
Writes experiments/results/mushra.json and figures/ZP_R_mushra.png.
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import save, FIGURES

ORDER = ["ref", "zir128", "nn64", "lpc64", "lpctiny64", "zero64", "trunc64", "anchor70", "anchor35"]
LABEL = {"ref": "Hidden ref.", "zir128": "ZIR, L=128", "nn64": "Neural, L=64", "lpc64": "LPC, L=64",
         "lpctiny64": "LPC tiny, L=64", "zero64": "Zero, L=64", "trunc64": "Trunc., no fade, L=64",
         "anchor70": "Anchor 7 kHz", "anchor35": "Anchor 3.5 kHz"}
SYSTEMS = ["zir128", "nn64", "lpc64", "lpctiny64", "zero64", "trunc64"]   # tested against the hidden reference
PAIRS = [("trunc64", "zero64"), ("zero64", "lpctiny64"), ("lpctiny64", "lpc64"), ("lpc64", "nn64"),
         ("zero64", "zir128")]



def listener_counts(kept):
    """
    Listener background as counts per answer (age group, experience, earlier tests, hearing).
    Individual answers and headphone models are not written, so that no listener can be singled out.
    """
    out = {}
    for key in ("age", "experience", "testsBefore", "hearingImpairment"):
        c = {}
        for s in kept:
            v = s["info"].get(key, "n/a")
            c[v] = c.get(v, 0) + 1
        out[key] = dict(sorted(c.items()))
    return out

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def main(folder):
    from scipy.stats import wilcoxon, friedmanchisquare, t as tdist
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    subs = [json.load(open(f)) for f in files]
    kept, excluded, pilot = [], [], []
    for s in subs:
        tr = [t for t in s["trials"] if not t["training"]]
        if not tr:
            continue
        if any(c not in t["ratings"] for t in tr for c in ORDER):    # pilot runs before the 7 kHz anchor was added
            pilot.append(s)
            continue
        bad_ref = np.mean([t["ratings"]["ref"] < 90 for t in tr])
        bad_anc = np.mean([t["ratings"]["anchor35"] > 90 for t in tr])
        (excluded if (bad_ref > 0.15 or bad_anc > 0.15) else kept).append(s)
    out = {"n_total": len(subs), "n_kept": len(kept), "n_excluded": len(excluded), "n_pilot_without_anchor70": len(pilot),
           "listeners": listener_counts(kept), "by_setting": {}, "tests": {}}
    for scope in ("all", "A", "B", "C"):
        per = {c: [] for c in ORDER}                 # per-listener mean score
        for s in kept:
            tr = [t for t in s["trials"] if not t["training"] and (scope == "all" or t["setting"] == scope)]
            if not tr:
                continue
            for c in ORDER:
                per[c].append(np.mean([t["ratings"][c] for t in tr]))
        if not per["ref"]:
            continue
        n = len(per["ref"])
        stats = {}
        for c in ORDER:
            v = np.array(per[c]); m = v.mean()
            h = tdist.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            stats[c] = dict(mean=float(m), ci95=float(h), median=float(np.median(v)))
        out["by_setting"][scope] = dict(n=n, stats=stats)
        tests = []
        for c in SYSTEMS:
            d = np.array(per["ref"]) - np.array(per[c])
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            tests.append(dict(a="ref", b=c, mean_diff=float(d.mean()), p=p))
        for a_, b_ in PAIRS:
            d = np.array(per[b_]) - np.array(per[a_])
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            tests.append(dict(a=a_, b=b_, mean_diff=float(d.mean()), p=p))
        for t_, p in zip(tests, holm([t_["p"] for t_ in tests])):
            t_["p_holm"] = float(p)
        try:
            fr = friedmanchisquare(*[per[c] for c in ["ref"] + SYSTEMS])
            out["tests"][scope] = dict(pairs=tests, friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue))
        except ValueError:
            out["tests"][scope] = dict(pairs=tests)
    save("mushra", out)
    figure(out)


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scopes = [s for s in ("A", "B", "C", "all") if s in out["by_setting"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.8 / len(scopes)
    cols = {"A": "#2a6fbb", "B": "#c8553d", "C": "#3a9a5b", "all": "#555555"}
    x = np.arange(len(ORDER))
    for i, s in enumerate(scopes):
        st = out["by_setting"][s]["stats"]
        m = [st[c]["mean"] for c in ORDER]; e = [st[c]["ci95"] for c in ORDER]
        name = {"all": "All trials"}.get(s, f"Setting {s}")
        ax.errorbar(x + (i - (len(scopes) - 1) / 2) * w, m, yerr=e, fmt="o", ms=4, capsize=2.5,
                    color=cols[s], label=f"{name} (n={out['by_setting'][s]['n']})")
    ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in ORDER], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 102); ax.set_ylabel("MUSHRA score")
    for yy in (20, 40, 60, 80):
        ax.axhline(yy, color="#dddddd", lw=0.6, zorder=0)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, "ZP_R_mushra.png"), dpi=200)
    print("wrote", os.path.join(FIGURES, "ZP_R_mushra.png"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "listening_results"))
