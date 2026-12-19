"""
codec-life: Conway's Game of Life computed by an H.264 decoder.

One generation = 6 B-frames with zero residual (CBP = 0, deblocking off). Every
macroblock is an explicit weighted prediction (H.264 §8.4.2.3) from one or two
already-decoded frames, shifted by an integer motion vector, then clipped to [0, 255]:

  bi  : Clip(((w0*A + w1*B + 2^L) >> (L+1)) + ((o0 + o1 + 1) >> 1))
  uni : Clip(((w*A + 2^(L-1)) >> L) + o)          (L = 0: Clip(w*A + o))

Canvas = three bands side by side: [board | work 1 | work 2]. The SPS crops the
displayed picture to the board, so players only show the board while the arithmetic
happens next to it, out of frame. The board is copied unchanged (uni, w = 2^L) during
the 5 compute frames and replaced on the 6th.

Cell = k x k pixels (shifts of k px). Alive = 255, dead = 0. With S9 the 3x3 sum
(centre included) and c = alive, T = 2*S9 - c = 2n + c, and the cell lives at t+1
iff T in {5, 6, 7}. Sums are kept at scale x2 so one L per frame also allows exact copies.

  F1  L=6  W1 h  = 2*(s(x-k)+s(x+k))/255     bi  w=1,1        (510+64)>>7 = 4
           W2 c  = 2*s/255                    uni w=1 o=-2
  F2  L=4  W1 r  = h + c                      bi  w=32,32
  F3  L=4  W1 v  = r(y-k) + r(y+k)            bi  w=32,32
  F4  L=4  W1 S  = v + r          (= 2*S9)    bi  w=32,32
  F5  L=0  W1 up = Clip(31*(T-4))             bi  S*62, c*-31, o=-124
           W2 dn = Clip(18*(T-7))             bi  S*36, c*-18, o=-126
  F6  L=0  B  s' = Clip(9*up - 63.5*dn)       bi  up*18, dn*-127
           ring of border macroblocks of the board forced to 0 (dead wall)

The B-frames do not depend on the board: the "program" is in the file, the initial
I_PCM picture is the data.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h264_codec import (  # noqa: E402
    BitWriter, BSliceSpec, RefEntry, encode_b_frame, encode_idr_ipcm,
    encode_pps, make_nal, sim_b_frame,
)

FRAMES_PER_GEN = 6
FN_BITS = 8
MAX_FN = 1 << FN_BITS
MAX_REFS = 8   # 16 refs + ffmpeg frame threads exceed NVDEC's surface count (silent SW fallback)
NREG = 3       # board, work band 1, work band 2
MAX_BOARD_W = 1008  # longest MV = 2 board widths; H.264 caps horizontal MVs at [-2048, 2047.75] px

# One frame: (L, {band: op}). op = (mode, l0 [(src, src_band, dx, dy, w, o)], l1 [...]),
# mode 3 = bi-prediction, 1 = l0 only. dx, dy in cells. "s" = state (board of previous frame).
# Bands without an op copy their own content from the previous frame.
GEN = [
    (6, {1: (3, [("s", 0, -1, 0, 1, 0)], [("s", 0, +1, 0, 1, 0)]),
         2: (1, [("s", 0, 0, 0, 1, -2)], [])}),
    (4, {1: (3, [("h", 1, 0, 0, 32, 0)], [("c", 2, 0, 0, 32, 0)])}),
    (4, {1: (3, [("r", 1, 0, -1, 32, 0)], [("r", 1, 0, +1, 32, 0)])}),
    (4, {1: (3, [("v", 1, 0, 0, 32, 0)], [("r", 1, 0, 0, 32, 0)])}),
    (0, {1: (3, [("S", 1, 0, 0, 62, -124)], [("c", 2, 0, 0, -31, -124)]),
         2: (3, [("S", 1, 0, 0, 36, -126)], [("c", 2, 0, 0, -18, -126)])}),
    (0, {0: (3, [("up", 1, 0, 0, 18, 0)], [("dn", 2, 0, 0, -127, 0)])}),
]
# Name produced by each (frame, band), used to locate sources.
PRODUCES = [{1: "h", 2: "c"}, {1: "r"}, {1: "v"}, {1: "S"}, {1: "up", 2: "dn"}, {0: "s"}]


def encode_sps_vui(width: int, height: int, crop_w: int, crop_h: int, fps: int,
                   max_num_ref_frames: int = MAX_REFS) -> bytes:
    """Main-profile SPS as in h264_codec.encode_sps, plus cropping and frame rate (VUI timing)."""
    assert width % 16 == 0 and height % 16 == 0 and crop_w % 2 == 0 and crop_h % 2 == 0
    bw = BitWriter()
    bw.write_bits(77, 8); bw.write_bits(0x40, 8); bw.write_bits(51, 8)
    bw.write_ue(0)                      # sps id
    bw.write_ue(FN_BITS - 4)            # log2_max_frame_num_minus4
    bw.write_ue(0)                      # poc type 0
    bw.write_ue(4)                      # log2_max_poc_lsb_minus4 (8 bits)
    bw.write_ue(max_num_ref_frames)
    bw.write_bit(0)                     # gaps_in_frame_num_allowed
    bw.write_ue(width // 16 - 1); bw.write_ue(height // 16 - 1)
    bw.write_bit(1); bw.write_bit(1)    # frame_mbs_only, direct_8x8_inference
    crop = (crop_w, crop_h) != (width, height)
    bw.write_bit(1 if crop else 0)      # frame_cropping_flag
    if crop:                            # units of 2 px (4:2:0, frame_mbs_only)
        bw.write_ue(0); bw.write_ue((width - crop_w) // 2)
        bw.write_ue(0); bw.write_ue((height - crop_h) // 2)
    bw.write_bit(1)                     # vui_parameters_present_flag
    bw.write_bit(0); bw.write_bit(0)    # aspect_ratio, overscan
    bw.write_bit(1); bw.write_bits(5, 3); bw.write_bit(1); bw.write_bit(0)  # full range
    bw.write_bit(0)                     # chroma_loc_info
    bw.write_bit(1)                     # timing_info_present_flag
    bw.write_bits(1, 32)                # num_units_in_tick
    bw.write_bits(2 * fps, 32)          # time_scale -> fps = time_scale / (2 * tick)
    bw.write_bit(1)                     # fixed_frame_rate_flag
    bw.write_bit(0); bw.write_bit(0); bw.write_bit(0)  # hrd nal, hrd vcl, pic_struct
    bw.write_bit(1); bw.write_bit(1)    # bitstream_restriction, mv over boundaries
    bw.write_ue(0); bw.write_ue(0); bw.write_ue(13); bw.write_ue(11)
    bw.write_ue(0)                      # max_num_reorder_frames
    bw.write_ue(max_num_ref_frames)     # max_dec_frame_buffering
    bw.rbsp_trailing_bits()
    return make_nal(3, 7, bw.get_bytes())


class Layout:
    def __init__(self, cells_h: int, cells_w: int, k: int = 4):
        assert 16 % k == 0, "k must divide 16 (the dead ring is one macroblock wide)"
        self.k = k
        self.ph, self.pw = cells_h * k, cells_w * k      # board in pixels
        assert self.ph % 16 == 0 and self.pw % 16 == 0, "board must be a multiple of 16 px"
        assert self.pw <= MAX_BOARD_W, f"board wider than {MAX_BOARD_W} px would need out-of-spec MVs"
        self.H, self.W = self.ph, self.pw * NREG
        self.mb_w, self.mb_h = self.W // 16, self.H // 16
        self.n_mbs = self.mb_w * self.mb_h
        mx = np.arange(self.n_mbs) % self.mb_w
        my = np.arange(self.n_mbs) // self.mb_w
        pmb_w = self.pw // 16
        self.region = mx // pmb_w
        lx = mx % pmb_w
        self.ring = (self.region == 0) & ((lx == 0) | (lx == pmb_w - 1) | (my == 0) | (my == self.mb_h - 1))

    def board(self, frame: np.ndarray) -> np.ndarray:
        return frame[:, :self.pw]

    def cells(self, frame: np.ndarray) -> np.ndarray:
        """Board state in cells (0/255) read from a decoded frame."""
        return self.board(frame)[::self.k, ::self.k]

    def canvas(self, cells: np.ndarray) -> np.ndarray:
        """Initial picture: board = cells scaled k x k, work bands at 0."""
        out = np.zeros((self.H, self.W), np.uint8)
        out[:, :self.pw] = np.kron(cells, np.ones((self.k, self.k), np.uint8))
        return out


def build_stream(lay: Layout, gens: int) -> Tuple[List[dict], bytes]:
    """Plan (for the simulator) and B-frame bytes for `gens` generations."""
    plan: List[dict] = []
    out = bytearray()
    loc: Dict[str, int] = {"s": 0}   # name -> absolute frame_num
    fn = 1
    k = lay.k
    for _ in range(gens):
        for fi, (L, ops) in enumerate(GEN):
            prev = fn - 1
            lists: Tuple[List[RefEntry], List[RefEntry]] = ([], [])

            def entry(lst: int, frame: int, w: int, o: int) -> int:
                e = RefEntry(False, frame % MAX_FN, w, o)
                for i, x in enumerate(lists[lst]):
                    if (x.ref_id, x.weight, x.offset) == (e.ref_id, e.weight, e.offset):
                        return i
                lists[lst].append(e)
                return len(lists[lst]) - 1

            n = lay.n_mbs
            modes = np.ones(n, np.int32)
            ref0 = np.zeros(n, np.int32); ref1 = np.zeros(n, np.int32)
            mv0 = np.zeros((n, 2), np.int32); mv1 = np.zeros((n, 2), np.int32)
            copy_idx = entry(0, prev, 1 << L, 0)     # exact copy of the previous frame
            for reg in range(NREG):
                m = lay.region == reg
                if reg not in ops:
                    modes[m] = 1; ref0[m] = copy_idx
                    continue
                mode, l0, l1 = ops[reg]
                modes[m] = mode
                for lst, spec, refa, mva in ((0, l0, ref0, mv0), (1, l1, ref1, mv1)):
                    if not spec:
                        continue
                    src, sreg, dx, dy, w, o = spec[0]
                    refa[m] = entry(lst, loc[src], w, o)
                    mva[m] = [((sreg - reg) * lay.pw + dx * k) * 4, dy * k * 4]
            if 0 in ops:
                kill = entry(0, prev, 0, -128)
                modes[lay.ring] = 1; ref0[lay.ring] = kill; mv0[lay.ring] = 0
            if not lists[1]:
                entry(1, prev, 1 << L, 0)
            sl = BSliceSpec(0, n, L, lists[0], lists[1], modes, ref0, ref1, mv0, mv1)
            out += encode_b_frame(lay.W, lay.H, fn % MAX_FN, (2 * fn) % 256, [sl], is_ref=True)
            plan.append({"fn": fn, "slice": sl})
            for reg, name in PRODUCES[fi].items():
                loc[name] = fn
            fn += 1
    return plan, bytes(out)


def simulate(s0: np.ndarray, plan: List[dict], lay: Layout) -> List[np.ndarray]:
    """Replay the plan with the bit-exact simulator of h264_codec; returns every frame."""
    dpb: Dict[int, np.ndarray] = {0: s0}
    order = [0]
    frames = [s0]
    for p in plan:
        f = sim_b_frame(lay.W, lay.H, [p["slice"]], dpb, {})
        key = p["fn"] % MAX_FN
        dpb[key] = f
        order.append(key)
        while len(order) > MAX_REFS:
            dpb.pop(order.pop(0), None)
        frames.append(f)
    return frames


def header(lay: Layout, fps: int = 60, crop: bool = True) -> bytes:
    cw = lay.pw if crop else lay.W
    return encode_sps_vui(lay.W, lay.H, cw, lay.H, fps) + encode_pps()


def write_h264(path: Path, lay: Layout, canvas0: np.ndarray, stream: bytes,
               fps: int = 60, crop: bool = True) -> None:
    path.write_bytes(header(lay, fps, crop) + encode_idr_ipcm(canvas0) + stream)


def life_reference(a: np.ndarray, ring_cells: int) -> np.ndarray:
    """One generation (cells 0/255), dead outside, a ring of `ring_cells` forced to 0."""
    a = (a > 0).astype(np.int32)
    p = np.pad(a, 1)
    n = sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    nxt = ((n == 3) | ((n == 2) & (a == 1))).astype(np.uint8) * 255
    r = ring_cells
    nxt[:r, :] = nxt[-r:, :] = 0
    nxt[:, :r] = nxt[:, -r:] = 0
    return nxt
