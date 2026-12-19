#!/usr/bin/env python3
"""Swap the initial board of a codec-life stream, keeping every B-frame byte untouched.

    python3 reseed.py demo/life.h264 my_pattern.rle -o out/mine.h264
    python3 reseed.py demo/life.h264 soup --rng 7 -o out/soup7.h264

Only the IDR picture (the I_PCM image holding the board) is replaced. The B-frames,
which are the whole "program", are copied byte for byte; their SHA-256 is printed
before and after to prove it. Then run verify.py on the result.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "codec_life"))
import seeds  # noqa: E402
from annexb import nal_type, split_nals, sps_geometry  # noqa: E402
from h264_codec import encode_idr_ipcm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stream", type=Path, help="a raw .h264 made by make_demo.py")
    ap.add_argument("seed", help="soup | gun | gun+soup | path/to/pattern.rle")
    ap.add_argument("--k", type=int, default=4, help="cell size in pixels (default 4)")
    ap.add_argument("--rng", type=int, default=1, help="random seed for soups")
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args()

    nals = split_nals(a.stream.read_bytes())
    types = [nal_type(n) for n in nals]
    W, H, pw, ph = sps_geometry(nals[types.index(7)])
    k, ring = a.k, 16 // a.k
    cells = seeds.make(a.seed, ph // k, pw // k, ring, a.rng)
    canvas = np.zeros((H, W), np.uint8)
    canvas[:ph, :pw] = np.kron(cells, np.ones((k, k), np.uint8))

    program = b"".join(n for n, t in zip(nals, types) if t == 1)
    new = b"".join(encode_idr_ipcm(canvas) if t == 5 else n for n, t in zip(nals, types))
    new_program = b"".join(n for n, t in zip(split_nals(new), [nal_type(n) for n in split_nals(new)]) if t == 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(new)
    print(f"board {pw // k}x{ph // k} cells, seed {a.seed!r}, {int((cells > 0).sum())} cells alive")
    print(f"B-frames (the program), SHA-256 before: {hashlib.sha256(program).hexdigest()[:16]}…")
    print(f"B-frames (the program), SHA-256 after:  {hashlib.sha256(new_program).hexdigest()[:16]}…")
    print(f"wrote {a.out}; check it with: python3 verify.py {a.out}")
    return 0 if program == new_program else 1


if __name__ == "__main__":
    sys.exit(main())
