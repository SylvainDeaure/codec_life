#!/usr/bin/env python3
"""Throughput: Game of Life decoded by H.264 (ffmpeg CPU, NVDEC) vs numpy (CPU) and torch (GPU).

Cell-generations per second, 1 px per cell. The decoder computes the whole canvas
(board + 2 work bands = 3x the board area); only board cells are counted. Codec times
are net of process start-up: (10 streams back to back - 1 stream) / 9. The last decoded
frame is checked against numpy. Results go to out/bench/bench.json."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent / "codec_life"))
from golcodec import FRAMES_PER_GEN, Layout, build_stream, life_reference, write_h264  # noqa: E402
from seeds import soup as random_soup  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "bench"
OUT.mkdir(parents=True, exist_ok=True)
# (h, w, generations). Max width 1008: with 3 bands side by side the longest motion vector
# spans 2 board widths, and H.264 caps horizontal vectors at [-2048, 2047.75] px.
SIZES = [(256, 256, 128), (512, 512, 128), (1008, 1008, 64)]


def ffmpeg_run(path, opts, sink=("-f", "null", "-")):
    t = time.perf_counter()
    r = subprocess.run(["ffmpeg", "-v", "error", *opts, "-i", str(path), "-fps_mode", "passthrough", *sink],
                       check=True, capture_output=True)
    assert b"Failed setup" not in r.stderr, f"software fallback with {opts}"
    return time.perf_counter() - t, r.stdout


def ffmpeg_net(path, path10, opts, reps=2):
    """Net time of one pass: (x10 file - x1 file) / 9, removes start-up (~1 s for NVDEC)."""
    t1 = min(ffmpeg_run(path, opts)[0] for _ in range(reps))
    t10 = min(ffmpeg_run(path10, opts)[0] for _ in range(reps))
    return (t10 - t1) / 9


def check(path, lay, s0, gens, opts):
    """Is the last decoded frame (board) equal to Life after `gens` generations?"""
    _, raw = ffmpeg_run(path, opts, ("-f", "rawvideo", "-pix_fmt", "gray", "-"))
    last = np.frombuffer(raw, np.uint8).reshape(-1, lay.H, lay.W)[-1][:, :lay.pw]
    ref = s0
    for _ in range(gens):
        ref = life_reference(ref, 16)
    return bool(np.array_equal(last, ref))


def numpy_life(a, gens):
    a = (a > 0).astype(np.uint8)
    t = time.perf_counter()
    for _ in range(gens):
        p = np.pad(a, 1)
        n = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 2:]
             + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])
        a = ((n == 3) | ((n == 2) & (a == 1))).astype(np.uint8)
    return time.perf_counter() - t


def torch_life(a, gens):
    import torch
    dev = "cuda:0"
    x = torch.tensor((a > 0).astype(np.float16), device=dev)[None, None]
    k = torch.ones(1, 1, 3, 3, dtype=torch.float16, device=dev); k[0, 0, 1, 1] = 0
    for warm in (True, False):
        y = x.clone(); torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(10 if warm else gens * 20):
            n = torch.nn.functional.conv2d(y, k, padding=1)
            y = ((n == 3) | ((n == 2) & (y == 1))).half()
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / 20


rows = []
for h, w, gens in SIZES:
    lay = Layout(h, w, 1)
    s0 = random_soup(h, w, 16)
    path = OUT / f"bench_{w}x{h}_{gens}g.h264"
    t = time.perf_counter()
    if not path.exists():
        _, stream = build_stream(lay, gens)
        write_h264(path, lay, lay.canvas(s0), stream, crop=False)
    t_enc = time.perf_counter() - t
    path10 = OUT / "x10.h264"
    path10.write_bytes(path.read_bytes() * 10)   # 10 full streams back to back (each starts with its IDR)
    NV = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    t_cpu = ffmpeg_net(path, path10, [])
    t_cpu1 = ffmpeg_net(path, path10, ["-threads", "1"])
    t_nv = ffmpeg_net(path, path10, NV)
    t_cuvid = ffmpeg_net(path, path10, ["-c:v", "h264_cuvid"])
    ok_cpu = check(path, lay, s0, gens, [])
    ok_nv = check(path, lay, s0, gens, ["-hwaccel", "cuda"])
    path10.unlink()
    t_np = numpy_life(s0, gens)
    t_th = torch_life(s0, gens)
    cg = h * w * gens
    r = {"board": f"{w}x{h}", "canvas": f"{lay.W}x{lay.H}", "gens": gens, "bytes": path.stat().st_size,
         "compile_s": round(t_enc, 1),
         **{k: round(cg / v / 1e6, 2) for k, v in [("ffmpeg_cpu_Mcg_s", t_cpu), ("ffmpeg_cpu_1thread_Mcg_s", t_cpu1),
                                                  ("nvdec_Mcg_s", t_nv), ("cuvid_Mcg_s", t_cuvid), ("numpy_Mcg_s", t_np), ("torch_gpu_Mcg_s", t_th)]},
         "nvdec_gen_s": round(gens / t_nv, 1), "cpu_gen_s": round(gens / t_cpu, 1),
         "check_cpu": ok_cpu, "check_nvdec": ok_nv}
    rows.append(r)
    print(json.dumps(r, ensure_ascii=False), flush=True)
(OUT / "bench.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
