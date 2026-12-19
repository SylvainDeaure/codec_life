#!/usr/bin/env python3
"""Render the README figures from decoded frames: demo/preview.gif and demo/how_it_works.png.

Both are made from what ffmpeg decodes, not from the simulator. The work bands in
how_it_works.png are contrast-stretched for display (their values are 0..18 and would
look black otherwise); the board is shown as decoded.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "codec_life"))
import seeds  # noqa: E402
from golcodec import FRAMES_PER_GEN, Layout, build_stream, write_h264  # noqa: E402

BG = np.array([13, 17, 23])        # GitHub dark
CELL = np.array([120, 240, 160])   # board cells
WORK = np.array([255, 176, 60])    # work bands
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
GAP = 14                           # px between bands in the figure


def decode(path: Path, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def tint(gray: np.ndarray, color: np.ndarray) -> np.ndarray:
    a = gray.astype(np.float32)[..., None] / 255
    return (BG * (1 - a) + color * a).astype(np.uint8)


def preview_gif(gens: int = 240, scale: int = 2) -> None:
    lay = Layout(48, 80, 4)
    d = decode(ROOT / "demo" / "life.h264", lay.pw, lay.H)
    frames = [Image.fromarray(tint(d[g * FRAMES_PER_GEN], CELL)).resize((lay.pw * scale, lay.H * scale), Image.NEAREST)
              for g in range(gens)]
    frames = [f.quantize(colors=16) for f in frames]
    frames[0].save(ROOT / "demo" / "preview.gif", save_all=True, append_images=frames[1:], duration=100, loop=0,
                   optimize=True)


def how_it_works(gen: int = 40) -> None:
    lay = Layout(48, 80, 4)
    s0 = seeds.make("gun+soup", 48, 80, 4, 2)
    _, stream = build_stream(lay, gen)
    tmp = ROOT / "out" / "uncropped.h264"
    tmp.parent.mkdir(exist_ok=True)
    write_h264(tmp, lay, lay.canvas(s0), stream, crop=False)
    d = decode(tmp, lay.W, lay.H)
    rows = [
        ("input", "board = generation n", d[(gen - 1) * FRAMES_PER_GEN]),
        ("F1", "band 1: h = left + right   band 2: c = alive", None),
        ("F2", "band 1: r = h + c            (row of 3)", None),
        ("F3", "band 1: v = r(up) + r(down)", None),
        ("F4", "band 1: S = v + r            (3x3 sums)", None),
        ("F5", "band 1: up = clip(31(T-4))   band 2: dn = clip(18(T-7))", None),
        ("F6", "board = clip(9 up - 63.5 dn) = generation n+1", None),
    ]
    rows = [(a, b, f if f is not None else d[(gen - 1) * FRAMES_PER_GEN + i]) for i, (a, b, f) in enumerate(rows)]
    pad, label_h, head = 16, 30, 46
    W = lay.W + 2 * GAP + 2 * pad
    H = head + len(rows) * (lay.H + label_h + pad) + pad
    img = Image.new("RGB", (W, H), tuple(BG))
    dr = ImageDraw.Draw(img)
    f_head, f_txt = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 16)
    for i, name in enumerate(["board (what players show)", "work band 1 (cropped away)", "work band 2 (cropped away)"]):
        tw = dr.textlength(name, font=f_head)
        dr.text((pad + i * (lay.pw + GAP) + (lay.pw - tw) / 2, 14), name, font=f_head,
                fill=tuple(CELL if i == 0 else WORK))
    y = head
    for tag, text, frame in rows:
        main, sep, note = text.partition("   (")   # annotation = "(…)" after 3+ spaces
        main += sep[:-1] if sep else ""
        dr.text((pad, y + 4), f"{tag:5s} {main}", font=f_txt, fill=(201, 209, 217))
        if note:
            dr.text((pad + dr.textlength(f"{tag:5s} {main}", font=f_txt), y + 4), "(" + note,
                    font=f_txt, fill=(110, 118, 129))
        y += label_h
        img.paste(Image.fromarray(tint(frame[:, :lay.pw], CELL)), (pad, y))
        dr.rectangle([pad - 2, y - 2, pad + lay.pw + 1, y + lay.H + 1], outline=tuple(CELL), width=2)
        for b in (1, 2):
            band = frame[:, b * lay.pw:(b + 1) * lay.pw].astype(np.float32)
            m = band.max()
            band = (band / m) ** 0.5 * 255 if m else band       # display stretch + gamma
            x = pad + b * (lay.pw + GAP)
            img.paste(Image.fromarray(tint(band.astype(np.uint8), WORK)), (x, y))
            dr.rectangle([x - 1, y - 1, x + lay.pw, y + lay.H], outline=(48, 54, 61), width=1)
        y += lay.H + pad
    img.save(ROOT / "demo" / "how_it_works.png", optimize=True)
    tmp.unlink()


if __name__ == "__main__":
    preview_gif()
    how_it_works()
    for f in ("preview.gif", "how_it_works.png"):
        print(ROOT / "demo" / f, f"{(ROOT / 'demo' / f).stat().st_size / 1e3:.0f} kB")
