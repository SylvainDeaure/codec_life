"""Minimal Annex B reader: split NAL units, read picture size and crop from the SPS."""
from __future__ import annotations

import re
from typing import List, Tuple


def split_nals(data: bytes) -> List[bytes]:
    """NAL units (with their 00 00 00 01 / 00 00 01 start code), in order."""
    starts = [m.start() for m in re.finditer(b"\x00\x00\x01", data)]
    starts = [s - 1 if s > 0 and data[s - 1] == 0 else s for s in starts]
    return [data[a:b] for a, b in zip(starts, starts[1:] + [len(data)])]


def nal_type(nal: bytes) -> int:
    i = nal.index(b"\x00\x00\x01") + 3
    return nal[i] & 0x1F


class _Bits:
    def __init__(self, rbsp: bytes):
        self.b, self.i = rbsp, 0

    def bit(self) -> int:
        v = (self.b[self.i >> 3] >> (7 - (self.i & 7))) & 1
        self.i += 1
        return v

    def bits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.bit()
        return v

    def ue(self) -> int:
        z = 0
        while self.bit() == 0:
            z += 1
        return (1 << z) - 1 + self.bits(z)


def sps_geometry(nal: bytes) -> Tuple[int, int, int, int]:
    """(coded width, coded height, displayed width, displayed height) for the Main-profile SPS written by golcodec."""
    body = nal[nal.index(b"\x00\x00\x01") + 4:]
    rbsp = body.replace(b"\x00\x00\x03", b"\x00\x00")
    r = _Bits(rbsp)
    r.bits(24)                       # profile, constraints, level
    r.ue(); r.ue()                   # sps id, log2_max_frame_num_minus4
    assert r.ue() == 0, "only pic_order_cnt_type 0 is handled"
    r.ue(); r.ue(); r.bit()          # log2_max_poc_lsb, max refs, gaps flag
    w, h = (r.ue() + 1) * 16, (r.ue() + 1) * 16
    assert r.bit() == 1, "frame_mbs_only expected"
    r.bit()
    cw, ch = w, h
    if r.bit():                      # frame_cropping_flag (units of 2 px in 4:2:0)
        left, right, top, bottom = r.ue(), r.ue(), r.ue(), r.ue()
        cw, ch = w - 2 * (left + right), h - 2 * (top + bottom)
    return w, h, cw, ch
