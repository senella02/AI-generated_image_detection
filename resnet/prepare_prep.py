"""Build the data/prep/ cache (FFT and residual images) by calling Member D's CLI.

Runs `preprocess/run.py --method {fft,residual}` on cifake_split.npz and the 8 test files
(18 runs, CPU only), skips outputs that already exist, then checks every output against
its source (same keys, shapes, labels, subset20k_idx).

Usage (from repo root):  python resnet/prepare_prep.py [--data-dir data] [--force]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_DATA, PREP_METHOD, ROOT, TESTSETS  # noqa: E402


def verify(src: Path, dst: Path):
    with np.load(src, allow_pickle=False) as a, np.load(dst, allow_pickle=False) as b:
        if sorted(a.files) != sorted(b.files):
            raise RuntimeError(f"{dst.name}: keys {b.files} != {a.files}")
        for k in a.files:
            if a[k].shape != b[k].shape:
                raise RuntimeError(f"{dst.name}:{k} shape {b[k].shape} != {a[k].shape}")
            if k.startswith("X"):
                if b[k].dtype != np.uint8:
                    raise RuntimeError(f"{dst.name}:{k} dtype {b[k].dtype}")
            elif not np.array_equal(a[k], b[k]):
                raise RuntimeError(f"{dst.name}:{k} differs from source")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--force", action="store_true", help="rebuild files that already exist")
    args = p.parse_args()

    stems = list(dict.fromkeys(TESTSETS.values()))  # cifake_split + 8 test files
    for method in sorted(set(PREP_METHOD.values())):
        for stem in stems:
            src = args.data_dir / f"{stem}.npz"
            dst = args.data_dir / "prep" / f"{method}__{stem}.npz"
            if dst.exists() and not args.force:
                print(f"skip   {dst} (exists)")
            else:
                t = time.time()
                subprocess.run([sys.executable, str(ROOT / "preprocess" / "run.py"), "--method", method,
                                "--in", str(src), "--out", str(dst)], check=True)
                print(f"built  {dst}  ({time.time() - t:.0f}s, {dst.stat().st_size / 1e6:.0f} MB)", flush=True)
            verify(src, dst)
    print("All prep files verified (keys, shapes, labels, subset20k_idx match the sources).")


if __name__ == "__main__":
    main()
