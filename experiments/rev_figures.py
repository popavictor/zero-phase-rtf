#!/usr/bin/env python3
"""Figures (figures/ZP_R_*.png), drawn from experiments/results/*.json.

    python experiments/rev_figures.py            # every figure whose results exist
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import RESULTS, FIGURES, FS

# colors / markers of the estimators
ST = {"raw": ("#8a8a85", "x", "--", "truncation, no crossfade"), "zero": ("#2a78d6", "o", "-", "zero"),
      "zir": ("#eb6834", "s", "-", "ZIR"), "lpctiny": ("#1baf7a", "^", "-", "LPC tiny"),
      "lpc": ("#eda100", "D", "-", "LPC"), "neural": ("#e87ba4", "v", "-", "neural"),
      "lpclite": ("#7a5cc7", "P", "-", "LPC lite"), "oracle": ("#555555", "o", ":", "true future up to P")}
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#dddddd",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.3, "lines.markersize": 4,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 600, "font.family": "serif"})


def have(name):
    return os.path.exists(os.path.join(RESULTS, name + ".json"))


def load(name):
    return json.load(open(os.path.join(RESULTS, name + ".json")))


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    p = os.path.join(FIGURES, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


def fig_horizon():
    d = load("horizon")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=False)
    titles = {"A": "Setting A (slowest $\\tau$ = 127)", "B": "Setting B ($\\tau$ = 726)", "X": "Extreme ($\\tau$ = 863)"}
    for ax, st in zip(axs, ("A", "B", "X")):
        o = d["oracle"][f"{st}-L64"]; l = d["lpc"][f"{st}-L64"]
        Po = sorted(int(k) for k in o); Pl = sorted(int(k) for k in l)
        so = [np.mean([v["ser"] for v in o[str(P)].values()]) for P in Po]
        sl = [np.mean([v["ser"] for v in l[str(P)].values()]) for P in Pl]
        c, m, ls, lab = ST["oracle"]
        ax.semilogx(Po, so, color=c, marker=m, ls=ls, label=lab, base=2)
        c, m, ls, lab = ST["lpc"]
        ax.semilogx(Pl, sl, color=c, marker=m, ls=ls, label="LPC, horizon P", base=2)
        ax.axvline(1024, color="#999999", lw=0.6, ls="--")
        ax.set_title(titles[st], fontsize=8)
        ax.set_xlabel("Horizon P (samples)")
        if st == "A":
            ax.set_ylim(15, 100)
        else:
            ax.set_ylim(10, 70)
    axs[0].set_ylabel("SER (dB)")
    axs[1].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "ZP_R_horizon.png")


def fig_limits():
    d = load("limits")
    Ls = np.array(d["Ls"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    cmap = matplotlib.colors.ListedColormap(plt.get_cmap("viridis")(np.linspace(0, 0.82, 256)))
    taus = [b["tau"] for b in d["bands"]]
    norm = matplotlib.colors.LogNorm(min(taus), max(taus))
    for ax, est in zip(axs, ("zero", "neural")):
        for b in d["bands"]:
            x = Ls / b["tau"]
            col = cmap(norm(b["tau"]))
            ax.plot(x, b["ser"][est], marker="o", ms=2.5, lw=0.9, color=col)
        xx = np.linspace(0, 8, 50)
        ax.plot(xx, 15 + 20 * np.log10(np.e) * xx, color="#000000", ls="--", lw=0.8,
                label="15 dB + 8.69 L/$\\tau$")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(0, 30); ax.set_ylim(10, 90)
        ax.set_xlabel("Look-ahead / time constant, L/$\\tau$")
        ax.set_title({"zero": "Zero estimator (truncation)", "neural": "Neural estimator"}[est], fontsize=8)
        ax.legend(loc="upper left", fontsize=7)
    axs[0].set_ylabel("SER (dB)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=axs, shrink=0.9, pad=0.01)
    cb.set_label("$\\tau$ (samples)")
    save(fig, "ZP_R_limits.png")


def fig_bands():
    d = load("bands")
    c = np.array(d["centers"])
    m = (c >= 25) & (c <= 16000)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, L in zip(axs, (64, 256)):
        for k in ("zero", "lpc", "neural"):
            col, mk, ls, lab = ST[k]
            ax.semilogx(c[m], np.array(d["curves"][f"{k}-L{L}"])[m], color=col, marker=mk, ls=ls, label=lab)
        ax.set_title(f"L = {L} ({1000 * L / FS:.2f} ms)", fontsize=8)
        ax.set_xlabel("Third-octave band centre (Hz)")
        ax.set_ylim(-110, -20)
    axs[0].set_ylabel("Error re signal (dB)")
    axs[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    save(fig, "ZP_R_bands.png")


def fig_extreme():
    d = load("extreme")
    f = np.array(d["f"]); ref = np.array(d["ref_db"])
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for k in ("zero", "lpc", "neural"):
        col, mk, ls, lab = ST[k]
        s = d["sys"][f"{k}-L64"]
        axs[0].semilogx(f, np.array(s["mag_db"]) - ref, color=col, ls=ls, label=lab, lw=1.0)
        axs[1].semilogx(f, s["phase_deg"], color=col, ls=ls, lw=1.0)
    for ax in axs[:2]:
        ax.set_xlim(20, 2000); ax.set_xlabel("Frequency (Hz)")
    axs[0].set_ylabel("Magnitude error (dB)"); axs[0].set_title("Magnitude re $|H|^2$, L = 64", fontsize=8)
    axs[1].set_ylabel("Phase (degrees)"); axs[1].set_title("Phase (ideal: 0), L = 64", fontsize=8)
    axs[0].legend(fontsize=7, loc="lower right")
    b = d["burst"]
    t = np.arange(len(b["ref"])) * 8 / FS * 1000
    axs[2].plot(t, b["ref"], color="#000000", lw=1.0, label="offline zero-phase")
    for k in ("zero", "neural"):
        col, mk, ls, lab = ST[k]
        axs[2].plot(t, b[f"{k}-L64"], color=col, lw=0.9, ls=ls, label=lab)
    axs[2].set_xlim(300, 760); axs[2].set_ylim(-2.2, 3.2); axs[2].set_xlabel("Time (ms)")
    axs[2].set_title("50 Hz tone burst, L = 64", fontsize=8)
    axs[2].legend(fontsize=6.5, loc="upper left", ncol=3, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "ZP_R_extreme.png")


def fig_frames():
    import glob
    d = np.load(os.path.join(RESULTS, "music_frames_BC.npz"))
    groups = {}
    for k in d.files:
        g, n = k.split("|"); groups.setdefault(g, {})[n] = d[k]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, st in zip(axs, ("B", "C")):
        lev = groups[f"{st}_lev"]
        for k in ("zero", "lpc", "nn"):
            vals = []
            for n, pe in groups[f"{st}_{k}"].items():
                pr = lev[n]; keep = pr > pr.max() * 1e-5
                vals.append(10 * np.log10(pr[keep] / pe[keep]))
            v = np.sort(np.concatenate(vals))
            col, mk, ls, lab = ST["neural" if k == "nn" else k]
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, ls=ls, label=lab)
        ax.set_xlabel("Frame-wise SER, 20 ms (dB)"); ax.set_title(f"Setting {st}, recordings, L = 64", fontsize=8)
        ax.set_xlim(0, 70)
    axs[0].set_ylabel("Cumulative fraction of frames"); axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "ZP_R_frames.png")


def fig_tradeoff():
    """SER on recordings vs. time per hop for two channels."""
    ser = {"zir": (19.4, 30.2), "lpctiny": (22.4, 33.3), "lpclite": (22.7, 33.5), "lpc": (23.4, 33.9), "neural": (25.6, 35.7)}
    t = {"PC": {"zir": 2.1, "zir128": 2.4, "lpctiny": 4.5, "lpclite": 9.1, "lpc": 74.0, "neural": 101},
         "Raspberry Pi": {"zir": 5.0, "zir128": 6.6, "lpctiny": 13.5, "lpclite": 26.8, "lpc": 413, "neural": 480}}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (plat, tt) in zip(axs, t.items()):
        for k, (s64, s128) in ser.items():
            col, mk, ls, lab = ST[k]
            ax.scatter([tt[k]], [s64], color=col, marker=mk, s=28, label=f"{lab}, L = 64", zorder=3)
            if k == "zir":
                ax.scatter([tt["zir128"]], [s128], facecolors="white", edgecolors=col, marker=mk, s=28, lw=1.2,
                           label="ZIR, L = 128", zorder=3)
        ax.set_xscale("log"); ax.set_xlabel("Time per hop, two channels ($\\mu$s)")
        ax.set_title(plat, fontsize=8); ax.set_ylim(17, 33)
    axs[0].set_ylabel("SER on recordings (dB)")
    axs[0].legend(fontsize=6.5, loc="lower right", ncol=2, columnspacing=0.6, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "ZP_R_tradeoff.png")


if __name__ == "__main__":
    fig_tradeoff()
    for name, fn in (("horizon", fig_horizon), ("limits", fig_limits), ("bands", fig_bands),
                     ("extreme", fig_extreme)):
        if have(name):
            fn()
    if os.path.exists(os.path.join(RESULTS, "music_frames_BC.npz")):
        fig_frames()
