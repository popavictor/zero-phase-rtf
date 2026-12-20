#!/usr/bin/env python3
"""PEAQ for settings A, B and C. Needs GstPEAQ, built by scripts/build_gstpeaq.sh into tools/gstpeaq:

    python experiments/rev_peaq.py --wav-dir /path/to/musdb18hq/test --setting B
    python experiments/rev_peaq.py --wav-dir /path/to/musdb18hq/test --setting C
    python experiments/rev_peaq.py --wav-dir /path/to/musdb18hq/test --setting A --n 50

For each of the first n test excerpts (alphabetical; default 8) it renders the
first 12 s (offline reference and
raw/zero/zir/lpctiny/lpc/nn at L = 64 and 128, one common gain, reference peak -1 dBFS, 16-bit),
scores every pair with PEAQ (basic version), deletes the WAV files, and writes
experiments/results/peaq_<setting>[_n<n>].json.
"""
import argparse, json, os, re, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import FS, LPC, ROOT, RESULTS, settings, load_excerpts, c_runner, zero_phase_offline

VARIANTS = {"raw": ("zero", None, 0), "zero": ("zero", None, None), "zir": ("zir", None, None),
            "lpctiny": ("lpc", LPC["lpctiny"], None), "lpc": ("lpc", LPC["lpc"], None),
            "nn": ("neural", None, None)}
TIMEOUT_S = 120          # a 12-s comparison normally takes a few seconds
ODG_RE = re.compile(r"Objective Difference Grade:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def odg(exe, ref, test):
    # the GstPEAQ program finds its GStreamer plugin only through GST_PLUGIN_PATH (as tools/peaq does)
    env = dict(os.environ)
    plug = os.path.join(os.path.dirname(os.path.abspath(exe)), "plugins")
    if os.path.isdir(plug):
        env["GST_PLUGIN_PATH"] = plug + (os.pathsep + env["GST_PLUGIN_PATH"] if env.get("GST_PLUGIN_PATH") else "")
    # GstPEAQ occasionally hangs (a GStreamer pipeline that never ends): limit each run and try again
    for attempt in range(3):
        try:
            p = subprocess.run([exe, ref, test], capture_output=True, text=True, env=env, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(f" [PEAQ hung, restarting]", end="", flush=True)
            continue
        m = ODG_RE.findall(p.stdout + p.stderr)
        if not m:
            sys.exit(f"no ODG in the output of {exe}:\n{p.stdout}\n{p.stderr}")
        return float(m[-1])
    print(f" [PEAQ failed 3 times, value left out]", end="", flush=True)
    return None


def main():
    from scipy.io import wavfile
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--setting", required=True, choices=["A", "B", "C"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--exe", default=os.path.join(ROOT, "tools", "gstpeaq", "peaq"))
    a = ap.parse_args()
    if not os.path.exists(a.exe):
        sys.exit(f"PEAQ program not found: {a.exe} (give it with --exe)")
    wd = os.path.expanduser(a.wav_dir)
    # load only the first n excerpts (by name), as before; fall back to all if one of them is unusable
    if wd.endswith(".npz"):
        first = sorted(np.load(wd).files)[:a.n]
    else:
        import glob
        first = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(wd, "**", "mixture.wav"), recursive=True))[:a.n]
    print(f"loading {len(first)} excerpts ...", flush=True)
    sigs = load_excerpts(wd, names=set(first))
    if len(sigs) < a.n:
        sigs = load_excerpts(wd)
    names = sorted(sigs)[:a.n]
    sos = settings()[a.setting]
    run = c_runner()
    tag = f"peaq_{a.setting}" + ("" if a.n == 8 else f"_n{a.n}")
    out_path = os.path.join(RESULTS, tag + ".json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"setting": a.setting, "excerpts": {}}

    def pcm16(v, g):
        return np.clip(np.round(v * g * 32767.0), -32768, 32767).astype(np.int16)
    tmp = tempfile.mkdtemp(prefix="zp_peaq_")
    for i, name in enumerate(names):
        if name in res["excerpts"]:
            continue                                     # resume after an interruption
        x = sigs[name][:int(12 * FS)]
        ref = zero_phase_offline(sos, x)
        g = 10 ** (-1 / 20) / (np.max(np.abs(ref)) + 1e-12)
        rp = os.path.join(tmp, "ref.wav")
        wavfile.write(rp, FS, pcm16(ref, g))
        row = {}
        print(f"{i + 1}/{len(names)} {name}:", end="", flush=True)
        for vk, (est, lpc, xf) in VARIANTS.items():
            for L in (64, 128):
                print(f" {vk}_L{L}", end="", flush=True)
                y = run(sos, x, est, lpc, L, crossfade=xf)
                tp = os.path.join(tmp, "test.wav")
                wavfile.write(tp, FS, pcm16(y, g))
                row[f"{vk}_L{L}"] = odg(a.exe, rp, tp)
        res["excerpts"][name] = row
        os.makedirs(RESULTS, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1)
        print(f"\n    " + " ".join(f"{k}={v:+.2f}" if v is not None else f"{k}=n/a" for k, v in row.items()), flush=True)
    keys = list(next(iter(res["excerpts"].values())).keys())
    vals = {k: [r[k] for r in res["excerpts"].values() if r.get(k) is not None] for k in keys}
    res["mean"] = {k: float(np.mean(v)) for k, v in vals.items()}
    res["worst"] = {k: float(np.min(v)) for k, v in vals.items()}
    res["n_values"] = {k: len(v) for k, v in vals.items()}
    json.dump(res, open(out_path, "w"), indent=1)
    print("\nmean ODG (worst excerpt):")
    for k in keys:
        print(f"  {k:12s} {res['mean'][k]:+.2f} ({res['worst'][k]:+.2f})")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
