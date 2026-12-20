"""Extract the 30-s MUSDB18-HQ excerpts used by the experiments into one .npz file.

The excerpts are the same as those read directly from the dataset by rev_common.load_excerpts
(mono mix of mixture.wav, 30 s starting at 30 s, resampled to 48 kHz, peak 0.5). They are
stored as int16 (value * 65534), which load_excerpts reads back; this makes repeated runs much
faster and lets the experiments run on a machine without the dataset.

    python experiments/rev_extract.py /path/to/musdb18hq/test  experiments/_data/musdb_test_30s_48k.npz
    python experiments/rev_extract.py /path/to/musdb18hq/train experiments/_data/musdb_train_30s_48k.npz

MUSDB18-HQ is licensed for non-commercial research only; do not redistribute the .npz files.
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_common import load_excerpts  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_dir", help="MUSDB18-HQ split folder (test or train)")
    ap.add_argument("out", help="output .npz")
    a = ap.parse_args()
    ex = load_excerpts(a.split_dir)
    if not ex:
        sys.exit(f"no mixture.wav found under {a.split_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.round(v * 65534.0).astype(np.int16) for k, v in ex.items()})
    print(f"wrote {a.out}: {len(ex)} excerpts")


if __name__ == "__main__":
    main()
