<div align="center">

# codec-life

### Conway's Game of Life, computed by a stock H.264 decoder.

`demo/life.h264` is a plain H.264 file: one picture (the starting board), then 2,400 B-frames that repeat the same instructions. **The decoder's motion compensation computes every generation.**

[![weird-silicon](https://img.shields.io/badge/riff%20on-alesha--pro%2Fweird--silicon-38bdf8?style=flat-square)](https://github.com/alesha-pro/weird-silicon)
[![bit-exact](https://img.shields.io/badge/bit--exact-ffmpeg%20CPU%20%7C%20NVDEC-a78bfa?style=flat-square)](#what-is-verified)
[![license](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](LICENSE)

<img src="demo/preview.gif" alt="Gosper glider gun firing into a random soup, decoded from demo/life.h264" width="640">

<sub>A Gosper glider gun firing into a random soup. 80×48 cells, 400 generations, 10 generations per second.<br>
The GIF is made from frames decoded out of <code>demo/life.h264</code>.</sub>

</div>

---

## Why

I have always been fascinated by **Conway's Game of Life**: a handful of rules on a grid of cells, and out of them come gliders, guns and patterns that never settle.

Then [@alesha-pro](https://github.com/alesha-pro) published [weird-silicon](https://github.com/alesha-pro/weird-silicon), which **compiles a 32-layer CNN into a standard `.h264` file**. His experiment [01-silicon-bframe](https://github.com/alesha-pro/weird-silicon/tree/main/01-silicon-bframe) turns H.264 weighted bi-prediction into multiply-adds and the decoder's clipping into a ReLU, then lets any decoder run the network. Running Life on the same trick was a natural experiment.

Life needs **a hand-written rule instead of a trained network**, and it fits in 6 B-frames per generation, in integer arithmetic only. It is bit-exact on the decoders I tried. A fun experiment in the spirit of Alesha's work, with **no claim beyond that**: the [limits](#limits) section says how slow it is.

**After building it, I found [fMindstormer/h264cpu](https://github.com/fMindstormer/h264cpu)**, which uses the same tool (explicit weighted prediction, also 6 frames per Life generation) and goes much further: Life on a torus, spiral waves, Turing patterns and a stored-program CPU that finds primes, checked on more decoders, Apple VideoToolbox and browsers included. Go and look at it. Next to it, this repo is a smaller take with a few extras of its own: an NVDEC check, a `reseed.py` that proves the program bytes never change, and a benchmark against numpy and torch.

## Try it

You need **Python 3, numpy and ffmpeg** (tested with ffmpeg 6.1.1; `-fps_mode` needs 5.1 or later). A GPU is optional.

```bash
# Watch it (any player that opens .mp4 works too)
ffplay demo/life.h264

# Decode with ffmpeg and compare all 2,401 frames with a numpy Game of Life
python3 verify.py demo/life.h264

# Same check on an NVIDIA hardware decoder (exits with an error if ffmpeg falls back to software)
python3 verify.py demo/life.mp4 --cuda

# Swap the starting board and keep every B-frame byte (the SHA-256 of the "program" is printed)
python3 reseed.py demo/life.h264 patterns/acorn.rle -o out/acorn.h264
python3 verify.py out/acorn.h264

# Compile your own board: soup | gun | gun+soup | any Life RLE file
python3 make_demo.py --seed patterns/r-pentomino.rle --cells 120x68 --gens 600 --out out/rpento
```

`demo/life.mp4` holds **the same bitstream as `demo/life.h264`**, only remuxed (`-c copy`). Use it in players that refuse raw `.h264`. `bench.py` also needs PyTorch.

## How it works

Here, every macroblock of a B-frame is **predicted from one or two earlier decoded pictures**, each shifted by an integer motion vector. Deblocking is off and there is no residual. With explicit weighted prediction (H.264 §8.4.2.3), the decoder computes exactly:

```text
bi : P = Clip1( ((w0·A[x+mv0] + w1·B[x+mv1] + 2^L) >> (L+1)) + ((o0 + o1 + 1) >> 1) )
uni: P = Clip1( ((w·A[x+mv] + 2^(L-1)) >> L) + o )        (L = 0: Clip1(w·A + o))
```

Weights and offsets are 8-bit signed values in the slice header. Each macroblock picks its own reference entry and its own motion vector. `Clip1` clamps to `[0, 255]`, and **that clamp is the only non-linearity the rule needs**.

**The rule in arithmetic.** Let `S` be the 3×3 sum around a cell (centre included) and `c` its current state (0 or 1). Then `T = 2S − c = 2·neighbours + c`, and the cell is alive next turn if and only if `T ∈ {5, 6, 7}`. To test that window, two clamped ramps rise at the edges of the window, and one subtraction with a large gain combines them. Counts are stored ×2 so that every frame can use a single `L`:

| frame | computes | how |
|---|---|---|
| F1 | `h = left + right`, `c = alive` | two shifted copies of the board; the shift's rounding turns 0/255 into 0/2 |
| F2 | `r = h + c` | row sums of 3 |
| F3 | `v = r(up) + r(down)` | vertical shifts |
| F4 | `S = v + r` | 3×3 sums (0–18 at scale ×2) |
| F5 | `up = clip(31·(T−4))`, `dn = clip(18·(T−7))` | two ramps |
| F6 | `board = clip(9·up − 63.5·dn)` | 255 if T ∈ {5,6,7}, else 0 |

After F1, every value is an exact integer and every clamp is either intended or never reached.

**The arithmetic happens out of frame.** The decoded canvas is three bands wide: `[board | work 1 | work 2]`. The SPS crops the displayed picture to the board. Players therefore show only the board, while the references, and so the arithmetic, use the full canvas. The board is copied unchanged during F1–F5 and replaced at F6, so the video ticks once per generation.

<div align="center">
<img src="demo/how_it_works.png" alt="The 6 frames of one generation: board on the left, hidden work bands on the right" width="900">
<br><sub>One generation as the decoder sees it, before cropping. The work bands are contrast-stretched for display (counts are 0–18 in F1–F4).</sub>
</div>

Other details:

- **Cells** are k×k pixels (4 in the demo). Every shift is k pixels, and each cell's pixels follow the same computation. Chroma stays at 128.
- **Border:** the outermost ring of board macroblocks (16 px) is forced to 0 at F6, by a reference entry with weight 0 and offset −128. The demo's 80×48 board therefore has 72×40 live cells inside a dead wall.
- **Periodic program:** the B-frame bytes repeat every 128 generations (frame_num and POC wrap at 256). The compiler builds one period and repeats it.
- **Input:** the first picture is an IDR made of I_PCM macroblocks (raw samples, lossless). No residual coefficient appears anywhere in the stream.

## What is verified

These checks ran on one machine, with **two decoders** (libavcodec on x86-64, NVIDIA NVDEC on an RTX 3090) reached through three ffmpeg paths: software, `-hwaccel cuda` and `h264_cuvid`.

- **`verify.py`:** every decoded frame is compared with the numpy Game of Life: the demo (400 generations, software and NVDEC) and reseeded streams.
- **`make_demo.py`** checks every generation of what it writes (up to 600 generations so far). **`tests/test_ffmpeg.py`** compares every frame with the bit-exact simulator and every generation with numpy, at cell sizes of 1 and 4 px.
- **`tests/test_exhaustive.py`:** all 512 possible 3×3 neighbourhoods in a single picture, over one generation, through all three paths. With `h264_cuvid`, the whole canvas is compared, hidden bands included.
- **`bench.py`:** the last frame of each benchmark run is compared with numpy, in software and on NVDEC.
- **`reseed.py`:** the B-frames are byte-identical before and after the board swap (same SHA-256), and the new stream passes `verify.py`.

## Limits

- **It is slow.** Net decode throughput, in cell-generations per second with 1 px per cell, from a single run of `bench.py` on 12 CPU cores and an RTX 3090. Read it as an order of magnitude:

  | board | ffmpeg, 12 threads | ffmpeg, 1 thread | NVDEC | numpy, 1 core | torch conv2d, same GPU |
  |---|---:|---:|---:|---:|---:|
  | 256×256 | 148 M | 63 M | 51 M | 670 M | 815 M |
  | 512×512 | 123 M | 61 M | 80 M | 715 M | 3,000 M |
  | 1008×1008 | 52 M | 38 M | 77 M (76 gen/s) | 681 M | 10,100 M |

  - **Against numpy on one core**, ffmpeg on one thread is 11 to 18× slower.
  - **Against PyTorch on the same card**, the best codec path is 5 to 130× slower, and the gap grows with the board.
  - **Why:** each cell-generation costs 18 decoded pixels (6 frames × 3 bands), plus per-macroblock syntax.
  - **The one upside:** during an NVDEC run, `nvidia-smi dmon` shows `dec` at 100 % and `sm` at 1–2 %, so the CUDA cores stay free.
- **Hiding the arithmetic costs extra.** A first version kept the arithmetic in view, on a single band in 8 frames per generation, and decoded 1.3× (NVDEC) to 1.7× (CPU) faster with 2.6× smaller files. Measured at 512×512, but the video was mostly black frames.
- **Size caps.**
  - H.264 limits horizontal motion vectors to ±2048 px, and the longest vector here spans two board widths, so the board is at most 1008 px wide.
  - At level 5.1, the 60 fps declared in the stream caps the canvas at 16,384 macroblocks per frame. A 1008×1008 board uses 11,907.
- **Not a torus.** The board is closed by a dead wall. A glider that hits it leaves a 2×2 block.
- **Finite.** A file is a finite program: 6 frames and about 5.9 kB of B-frames per generation for the demo board. On this seed the gun is never destroyed. A numpy run, beyond the demo's 400 generations, shows the board turning periodic at generation 609, with the gun firing forever.
- **Decoders I did not test:** Apple VideoToolbox, ffmpeg on ARM, browsers, phones, Intel or AMD hardware decoders.
  - weird-silicon found a 16-bit overflow in ffmpeg's ARM NEON path. By its worst-case formula, my F6 is over the limit (36,976 > 32,767).
  - In practice `up` and `dn` are never both high, so the largest reachable sum of magnitudes is 27,450. That is still untested on ARM: if something breaks there, look at F6 first.
- **Two decoder quirks I hit**, with ffmpeg 6.1.1 on this stream:
  - `h264_cuvid` ignores the SPS cropping and outputs the work bands too.
  - With 16 reference frames and ffmpeg's frame threading, NVDEC refuses the stream, and ffmpeg carries on in software with a single log line. I use 8 references, and the scripts check for that line.
- **Re-encoding kills it.** A video uploaded to a social network is re-encoded, so what you watch there is a recording. The computing artifact is the file in this repo.
- **The compiler is pure Python.** It takes about 6 s for the demo, and about 50 s for a 1008×1008 board over 64 generations.

## Repository

```text
demo/life.h264, life.mp4    the demo (same bitstream twice), 2.6 MB each
demo/preview.gif            README animation, decoded from life.h264
demo/how_it_works.png       one generation before cropping
patterns/                   R-pentomino and Acorn, as Life RLE files
make_demo.py                compile a board into .h264 + .mp4, then check it
verify.py                   decode with ffmpeg (CPU or NVDEC) and check every frame
reseed.py                   swap the starting board, keep the program bytes
bench.py                    throughput vs numpy and torch
codec_life/golcodec.py      the 6-frame Life program and the stream builder
codec_life/h264_codec.py    Annex B writer + bit-exact simulator, from weird-silicon
codec_life/seeds.py         soups, Gosper gun, RLE loader
tests/                      bit-exactness, exhaustive 3×3 test, periodicity
tools/render_figures.py     builds the GIF and the figure from decoded frames
```

## Credits

- [alesha-pro/weird-silicon](https://github.com/alesha-pro/weird-silicon), for the idea of computing with B-frames. `h264_codec.py`, its bitstream writer and bit-exact simulator, is used here unchanged apart from a provenance header (MIT, see `codec_life/LICENSE.weird-silicon`).
- [fMindstormer/h264cpu](https://github.com/fMindstormer/h264cpu), the same idea pushed much further (found after this was built).
- John Conway's Game of Life (1970), and Bill Gosper's glider gun (1970).

MIT license, see [LICENSE](LICENSE).
