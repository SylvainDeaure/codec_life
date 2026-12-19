#!/usr/bin/env python3
"""Decode a codec-life stream with ffmpeg and check every frame against a numpy Game of Life.

    python3 verify.py demo/life.h264            # CPU decoder (libavcodec h264)
    python3 verify.py demo/life.mp4 --cuda      # NVIDIA NVDEC (fails if ffmpeg falls back to software)

The initial board is read from the first decoded frame, so this works on any seed
(including streams made with reseed.py). Needs Python 3, numpy and ffmpeg.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "codec_life"))
from golcodec import FRAMES_PER_GEN, life_reference  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stream", type=Path)
    ap.add_argument("--k", type=int, default=4, help="cell size in pixels (default 4)")
    ap.add_argument("--cuda", action="store_true", help="decode with NVDEC (-hwaccel cuda)")
    a = ap.parse_args()

    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(a.stream)],
                           capture_output=True, text=True, check=True).stdout.split(",")
    w, h = int(probe[0]), int(probe[1])
    opts = ["-hwaccel", "cuda"] if a.cuda else []
    t = time.time()
    r = subprocess.run(["ffmpeg", "-v", "error", *opts, "-i", str(a.stream), "-fps_mode", "passthrough",
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
    if b"Failed setup" in r.stderr:
        print("NVDEC could not be initialised; ffmpeg fell back to software decoding.")
        return 2
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w)
    dt = time.time() - t

    k, ring = a.k, 16 // a.k
    state = frames[0][::k, ::k].copy()
    expect = lambda s: np.kron(s, np.ones((k, k), np.uint8))  # noqa: E731
    bad = 0
    for i, f in enumerate(frames):
        if i and i % FRAMES_PER_GEN == 0:
            state = life_reference(state, ring)
        bad += not np.array_equal(f, expect(state))
    gens = (len(frames) - 1) // FRAMES_PER_GEN
    who = "NVDEC" if a.cuda else "CPU"
    print(f"{a.stream}: {len(frames)} frames ({w}x{h}) decoded by ffmpeg/{who} in {dt:.2f} s, "
          f"{gens} generations of a {w // k}x{h // k} board")
    print(f"frames that differ from the reference Game of Life: {bad} / {len(frames)}"
          + ("  ->  OK, the decoder computed Life" if bad == 0 else "  ->  MISMATCH"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
