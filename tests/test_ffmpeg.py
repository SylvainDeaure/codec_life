#!/usr/bin/env python3
"""Compile N generations of a random soup, decode with ffmpeg, and compare every frame with
the bit-exact simulator and every generation with a numpy Game of Life.

    python3 tests/test_ffmpeg.py CELLS_H CELLS_W GENS [K] [ffmpeg options before -i ...]
    python3 tests/test_ffmpeg.py 64 64 300 1 -hwaccel cuda
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "codec_life"))
from golcodec import FRAMES_PER_GEN, Layout, build_stream, life_reference, simulate, write_h264  # noqa: E402
from seeds import soup  # noqa: E402

CH, CW, GENS = map(int, sys.argv[1:4])
K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
extra = sys.argv[5:]
lay, ring = Layout(CH, CW, K), 16 // K
(ROOT / "out").mkdir(exist_ok=True)
path = ROOT / "out" / f"test_{CW}x{CH}_k{K}_{GENS}g.h264"
s0 = soup(CH, CW, ring)
c0 = lay.canvas(s0)
plan, stream = build_stream(lay, GENS)
write_h264(path, lay, c0, stream)
t = time.time()
r = subprocess.run(["ffmpeg", "-v", "error", *extra, "-i", str(path), "-fps_mode", "passthrough",
                    "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
assert b"Failed setup" not in r.stderr, "hardware decoder failed, ffmpeg fell back to software"
dec = np.frombuffer(r.stdout, np.uint8).reshape(-1, lay.H, lay.pw)
t_dec = time.time() - t
sim = simulate(c0, plan, lay)
diff = [i for i in range(min(len(dec), len(sim))) if not np.array_equal(dec[i], lay.board(sim[i]))]
ref, bad = s0, 0
for g in range(1, GENS + 1):
    ref = life_reference(ref, ring)
    bad += not np.array_equal(dec[g * FRAMES_PER_GEN], lay.canvas(ref)[:, :lay.pw])
print(f"{path.name}: {len(dec)}/{len(sim)} frames decoded in {t_dec:.2f} s ({' '.join(extra) or 'CPU'})")
print(f"frames != simulator: {len(diff)}   generations != Game of Life: {bad}/{GENS}")
sys.exit(0 if not diff and not bad and len(dec) == len(sim) else 1)
