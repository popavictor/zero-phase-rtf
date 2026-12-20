#!/usr/bin/env python3
"""MUSHRA listening test (ITU-R BS.1534-3).

    python experiments/rev_listening.py select --wav-dir MUSDB/test     # choose excerpts (worst case)
    python experiments/rev_listening.py export --wav-dir MUSDB/test     # render stimuli into the site

Selection rule (fixed before any listening, not tuned on ratings): for every test excerpt and
setting, the full-band LPC estimator (L = 64) is run over the 30-s excerpt, the SER is computed
in sliding 8-s windows (hop 1 s, windows quieter than -30 dB re the loudest are skipped), and the
window with the lowest SER is the excerpt's critical window. For each setting the excerpts with
the lowest critical-window SER are taken (no excerpt is used twice). This makes the test a
worst-case test: the stimuli are the passages in which the real-time output deviates most from
the offline zero-phase reference.

Conditions per trial (BS.1534-3): hidden reference, 3.5 kHz and 7 kHz low-pass anchors, and six systems.
"""
import argparse, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import (FS, LPC, settings, load_excerpts, c_runner, zero_phase_offline, save, load,
                        Timer, HERE, snr_db)

SITE = os.path.join(HERE, "mushra_site")
WIN = 8.0                       # seconds per stimulus
N_TRIALS = {"A": 4, "B": 3, "C": 1}
# condition id -> (label used in the analysis, estimator, lpc preset, look-ahead, crossfade)
CONDITIONS = {
    "trunc64":   ("Truncation, no crossfade, L=64", "zero", None, 64, 0),
    "zero64":    ("Zero, L=64", "zero", None, 64, None),
    "lpctiny64": ("LPC tiny, L=64", "lpc", LPC["lpctiny"], 64, None),
    "lpc64":     ("LPC, L=64", "lpc", LPC["lpc"], 64, None),
    "nn64":      ("Neural, L=64", "neural", None, 64, None),
    "zir128":    ("ZIR, L=128", "zir", None, 128, None),
}


def window_sers(ref, y, win=WIN, step=1.0, floor_db=-30.0):
    n, h = int(win * FS), int(step * FS)
    starts = list(range(int(0.5 * FS), len(ref) - n - int(0.5 * FS), h))
    lev = np.array([np.mean(ref[s:s + n] ** 2) for s in starts])
    out = []
    for s, l in zip(starts, lev):
        if l < lev.max() * 10 ** (floor_db / 10):
            continue
        out.append((s, float(snr_db(ref[s:s + n], y[s:s + n]))))
    return out


def cmd_select(a):
    log = Timer()
    sigs = load_excerpts(a.wav_dir)
    log(f"{len(sigs)} excerpts loaded")
    run = c_runner()
    eqs = settings()
    table = {}
    for st in N_TRIALS:
        sos = eqs[st]
        rows = []
        for name, x in sigs.items():
            ref = zero_phase_offline(sos, x)
            y = run(sos, x, "lpc", LPC["lpc"], 64)
            ws = window_sers(ref, y)
            s, v = min(ws, key=lambda t: t[1])
            rows.append(dict(name=name, start=s / FS, ser=v, ser_all=float(snr_db(ref[12000:-12000], y[12000:-12000]))))
        rows.sort(key=lambda r: r["ser"])
        table[st] = rows
        log(f"setting {st}: worst window {rows[0]['ser']:.1f} dB ({rows[0]['name']}), median {rows[len(rows)//2]['ser']:.1f} dB")
    used, trials = set(), []
    for st, n in N_TRIALS.items():
        k = 0
        for r in table[st]:
            if k == n:
                break
            if r["name"] in used:
                continue
            used.add(r["name"]); k += 1
            trials.append(dict(setting=st, **r))
    # training trial: setting A, the excerpt closest to the median critical-window SER, unused
    rest = [r for r in table["A"] if r["name"] not in used]
    train = rest[len(rest) // 2]
    save("listening_selection", dict(trials=trials, training=dict(setting="A", **train), table=table))


def cmd_export(a):
    from scipy.io import wavfile
    from scipy.signal import butter, sosfiltfilt
    log = Timer()
    sel = load("listening_selection")
    items = [dict(t, id=f"T{i + 1}") for i, t in enumerate(sel["trials"])] + [dict(sel["training"], id="train")]
    sigs = load_excerpts(a.wav_dir, names={t["name"] for t in items})
    run = c_runner()
    eqs = settings()
    lp = butter(8, 3500, fs=FS, output="sos")
    lp70 = butter(8, 7000, fs=FS, output="sos")
    n = int(WIN * FS)
    fade = np.ones(n)
    nf = int(0.03 * FS)
    fade[:nf] = np.sin(0.5 * np.pi * np.arange(nf) / nf) ** 2
    fade[-nf:] = fade[:nf][::-1]
    audio_dir = os.path.join(SITE, "audio")
    shutil.rmtree(audio_dir, ignore_errors=True)
    import datetime
    config = {"version": datetime.date.today().isoformat(), "trials": [], "training": None, "conditions": {"ref": "Hidden reference",
              "anchor35": "Anchor, 3.5 kHz low-pass", "anchor70": "Anchor, 7 kHz low-pass", **{k: v[0] for k, v in CONDITIONS.items()}}}
    key = []
    for t in items:
        sos = eqs[t["setting"]]
        x = sigs[t["name"]]
        s0 = int(round(t["start"] * FS))
        ref_full = zero_phase_offline(sos, x)
        outs = {"ref": ref_full, "anchor35": sosfiltfilt(lp, ref_full), "anchor70": sosfiltfilt(lp70, ref_full)}
        for cid, (_, est, lpc, L, xf) in CONDITIONS.items():
            outs[cid] = run(sos, x, est, lpc, L, crossfade=xf)
        cut = {k: v[s0:s0 + n] * fade for k, v in outs.items()}
        rms = np.sqrt(np.mean(cut["ref"] ** 2))
        peak = max(np.max(np.abs(v)) for v in cut.values())
        g = min(10 ** (-20 / 20) / rms, 10 ** (-1 / 20) / peak)      # -20 dBFS RMS, peaks <= -1 dBFS
        d = os.path.join(audio_dir, t["id"])
        os.makedirs(d, exist_ok=True)
        files = {}
        for k, v in cut.items():
            fn = f"{k}.wav"
            wavfile.write(os.path.join(d, fn), FS, np.clip(np.round(v * g * 32767), -32768, 32767).astype(np.int16))
            files[k] = f"audio/{t['id']}/{fn}"
            if k != "ref":
                key.append(dict(trial=t["id"], setting=t["setting"], cond=k,
                                ser=float(snr_db(cut["ref"], cut[k]))))
        entry = dict(id=t["id"], setting=t["setting"], excerpt=t["name"], start=t["start"],
                     reference=files["ref"], stimuli=files)
        if t["id"] == "train":
            config["training"] = entry
        else:
            config["trials"].append(entry)
        log(f"{t['id']} setting {t['setting']}: {t['name']} at {t['start']:.0f} s")
    with open(os.path.join(SITE, "config.js"), "w") as f:
        f.write("// generated by experiments/rev_listening.py export - do not edit\n")
        f.write("window.MUSHRA_CONFIG = " + json.dumps(config, indent=1) + ";\n")
    save("listening_stimuli", dict(config=config, ser_of_stimuli=key))


def cmd_add_anchor70(a):
    """Adds the 7 kHz low-pass anchor (BS.1534-3 mid-range anchor) to an exported site without
    rendering the other stimuli again: the anchor is computed from each trial's ref.wav with the
    same filter as in export (8th-order Butterworth, forward-backward). Rebuilding the 3.5 kHz
    anchor this way reproduces the exported one to within -99 dBFS."""
    from scipy.io import wavfile
    from scipy.signal import butter, sosfiltfilt
    lp70 = butter(8, 7000, fs=FS, output="sos")
    cfgp = os.path.join(SITE, "config.js")
    txt = open(cfgp).read()
    head = "window.MUSHRA_CONFIG = "
    cfg = json.loads(txt[txt.index(head) + len(head):].rstrip().rstrip(";"))
    for e in cfg["trials"] + [cfg["training"]]:
        fs, r = wavfile.read(os.path.join(SITE, e["stimuli"]["ref"]))
        y = sosfiltfilt(lp70, r.astype(np.float64) / 32767)
        fn = f"audio/{e['id']}/anchor70.wav"
        wavfile.write(os.path.join(SITE, fn), FS, np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16))
        e["stimuli"] = {**{k: v for k, v in e["stimuli"].items()}, "anchor70": fn}
    cfg["conditions"]["anchor70"] = "Anchor, 7 kHz low-pass"
    cfg["version"] = a.version
    with open(cfgp, "w") as f:
        f.write("// generated by experiments/rev_listening.py export; anchor70 added by rev_listening.py add-anchor70 - do not edit\n")
        f.write(head + json.dumps(cfg, indent=1) + ";\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "export", "add-anchor70"])
    ap.add_argument("--wav-dir")
    ap.add_argument("--version", default="2026-12-19b", help="config version written by add-anchor70")
    a = ap.parse_args()
    if a.cmd != "add-anchor70" and not a.wav_dir:
        ap.error("--wav-dir is required for select and export")
    {"select": cmd_select, "export": cmd_export, "add-anchor70": cmd_add_anchor70}[a.cmd](a)


if __name__ == "__main__":
    main()
