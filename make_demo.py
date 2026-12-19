#!/usr/bin/env python3
"""Compile Conway's Game of Life into an H.264 stream (+ the same stream in an .mp4).

    python3 make_demo.py                         # demo/life.h264 + demo/life.mp4
    python3 make_demo.py --seed soup --gens 600 --cells 120x68 --out out/big

The B-frames are the program and do not depend on the board: the seed only goes into
the first (I_PCM) frame. The stream repeats every 128 generations, so make_demo compiles one
period and repeats it. The result is checked against a numpy Game of Life.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "codec_life"))
import seeds  # noqa: E402
from golcodec import FRAMES_PER_GEN, Layout, build_stream, life_reference, write_h264  # noqa: E402

PERIOD = 128  # generations after which the B-frame bytes repeat (frame_num / POC wrap)


def to_mp4(h264: Path, mp4: Path, fps: int) -> None:
    # Same bitstream, new container (-c copy). -framerate + setts keep the IDR at t = 0;
    # without them the muxer shifts it to a negative time and players drop it.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(h264), "-c", "copy",
                    "-bsf:v", "setts=pts=DTS-STARTDTS:dts=DTS-STARTDTS", "-movflags", "+faststart",
                    str(mp4)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default="80x48", help="board size in cells, WxH (default 80x48)")
    ap.add_argument("--k", type=int, default=4, help="cell size in pixels: 1, 2, 4, 8 or 16 (default 4)")
    ap.add_argument("--gens", type=int, default=400, help="generations (default 400)")
    ap.add_argument("--fps", type=int, default=60, help="frame rate written in the SPS (default 60 = 10 gen/s)")
    ap.add_argument("--seed", default="gun+soup", help="soup | gun | gun+soup | path/to/pattern.rle")
    ap.add_argument("--rng", type=int, default=2, help="random seed for soups (default 2)")
    ap.add_argument("--out", default=str(ROOT / "demo" / "life"), help="output path without extension")
    a = ap.parse_args()

    cw, ch = map(int, a.cells.lower().split("x"))
    lay, ring = Layout(ch, cw, a.k), 16 // a.k
    s0 = seeds.make(a.seed, ch, cw, ring, a.rng)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t = time.time()
    n = min(a.gens, PERIOD)
    _, one = build_stream(lay, n)
    reps, rest = divmod(a.gens, PERIOD)
    stream = one * reps + (build_stream(lay, rest)[1] if rest and reps else b"") if reps else one
    h264, mp4 = out.with_suffix(".h264"), out.with_suffix(".mp4")
    write_h264(h264, lay, lay.canvas(s0), stream, fps=a.fps)
    to_mp4(h264, mp4, a.fps)
    print(f"compiled in {time.time() - t:.1f} s: {h264} ({h264.stat().st_size / 1e6:.2f} MB), "
          f"{mp4} ({mp4.stat().st_size / 1e6:.2f} MB)")
    print(f"board {cw}x{ch} cells of {a.k} px = {lay.pw}x{lay.H} shown, canvas {lay.W}x{lay.H} decoded; "
          f"{a.gens} generations x {FRAMES_PER_GEN} frames = {a.gens * FRAMES_PER_GEN / a.fps:.1f} s at {a.fps} fps")

    ok = True
    for f in (h264, mp4):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-fps_mode", "passthrough", "-f", "rawvideo",
                              "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        d = np.frombuffer(raw, np.uint8).reshape(-1, lay.H, lay.pw)
        ref, bad = s0, 0
        for g in range(1, a.gens + 1):
            ref = life_reference(ref, ring)
            bad += not np.array_equal(d[g * FRAMES_PER_GEN], lay.canvas(ref)[:, :lay.pw])
        ok &= bad == 0 and len(d) == a.gens * FRAMES_PER_GEN + 1
        print(f"check {f.suffix}: {len(d)} frames, {bad} wrong generations, {(ref > 0).sum()} cells alive at the end")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
