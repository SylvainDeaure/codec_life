#!/usr/bin/env python3
"""1) All 512 possible 3x3 neighbourhoods in one picture, one generation, decoded by ffmpeg
   on CPU, NVDEC (-hwaccel cuda) and h264_cuvid (which ignores cropping, so the hidden
   work bands are checked too).
2) The B-frame bytes repeat every 768 frames (128 generations: frame_num/POC wrap at 256)."""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "codec_life"))
from golcodec import FRAMES_PER_GEN, Layout, build_stream, life_reference, simulate, write_h264  # noqa: E402

lay = Layout(16 * 4 + 32, 32 * 4 + 32, 1)      # 512 patterns in 4x4 tiles, 16-px dead margin
s0 = np.zeros((lay.ph, lay.pw), np.uint8)
centres = []
for k in range(512):
    ty, tx = divmod(k, 32)
    y, x = 16 + ty * 4 + 1, 16 + tx * 4 + 1
    bits = [(k >> b) & 1 for b in range(9)]
    s0[y - 1:y + 2, x - 1:x + 2] = np.array(bits, np.uint8).reshape(3, 3) * 255
    centres.append((y, x, bits))
nxt = life_reference(s0, 16)
rule_ok = all(((sum(b) - b[4]) == 3 or ((sum(b) - b[4]) == 2 and b[4])) * 255 == nxt[y, x]
              for y, x, b in centres)
plan, stream = build_stream(lay, 1)
(ROOT / "out").mkdir(exist_ok=True)
path = ROOT / "out" / "exhaustive.h264"
c0 = lay.canvas(s0)
write_h264(path, lay, c0, stream)
sim = simulate(c0, plan, lay)
ok = rule_ok
for opts in ([], ["-threads", "1", "-hwaccel", "cuda"], ["-c:v", "h264_cuvid"]):
    r = subprocess.run(["ffmpeg", "-v", "error", *opts, "-i", str(path), "-fps_mode", "passthrough",
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
    assert b"Failed setup" not in r.stderr, f"software fallback with {opts}"
    if "h264_cuvid" in opts:
        d = np.frombuffer(r.stdout, np.uint8).reshape(-1, lay.H, lay.W)
        nd = sum(not np.array_equal(a, b) for a, b in zip(d, sim))
        d = d[:, :, :lay.pw]
    else:
        d = np.frombuffer(r.stdout, np.uint8).reshape(-1, lay.H, lay.pw)
        nd = sum(not np.array_equal(a, lay.board(b)) for a, b in zip(d, sim))
    good = np.array_equal(d[FRAMES_PER_GEN], nxt)
    ok &= good and nd == 0
    print(f"512 neighbourhoods, {' '.join(opts) or 'CPU'}: {len(d)} frames, {nd} != simulator, "
          f"next generation correct: {good}")
_, a = build_stream(Layout(16, 16, 1), 128)
_, b = build_stream(Layout(16, 16, 1), 256)
print("stream periodic over 128 generations:", b == a + a)
sys.exit(0 if ok and b == a + a else 1)
