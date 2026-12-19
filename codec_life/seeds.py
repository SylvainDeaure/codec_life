"""Initial boards (cells, 0/255): random soup, Gosper glider gun, RLE patterns."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

GOSPER_GUN = """\
........................O...........
......................O.O...........
............OO......OO............OO
...........O...O....OO............OO
OO........O.....O...OO..............
OO........O...O.OO....O.O...........
..........O.....O.......O...........
...........O...O....................
............OO......................"""


def _pattern(txt: str) -> np.ndarray:
    return np.array([[c == "O" for c in line] for line in txt.splitlines()], np.uint8) * 255


def clear_ring(s: np.ndarray, ring: int) -> np.ndarray:
    s[:ring, :] = s[-ring:, :] = 0
    s[:, :ring] = s[:, -ring:] = 0
    return s


def soup(h: int, w: int, ring: int, density: float = 0.3, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return clear_ring((rng.random((h, w)) < density).astype(np.uint8) * 255, ring)


def gun(h: int, w: int, ring: int, y: int = 6, x: int = 6) -> np.ndarray:
    s = np.zeros((h, w), np.uint8)
    g = _pattern(GOSPER_GUN)
    s[y:y + g.shape[0], x:x + g.shape[1]] = g
    return clear_ring(s, ring)


def gun_and_soup(h: int, w: int, ring: int, seed: int = 2) -> np.ndarray:
    """A Gosper gun (top left) firing south-east into a random soup (bottom right).

    On the default 80x48 board with seed 2 the gun is never destroyed and the soup
    stays active until generation 609; after that the gun keeps firing forever."""
    s = np.zeros((h, w), np.uint8)
    y0, x0 = h * 3 // 8, w * 9 // 20
    s[y0:, x0:] = soup(h, w, ring, 0.3, seed)[y0:, x0:]
    return np.maximum(s, gun(h, w, ring))


def rle(path: Path, h: int, w: int, ring: int) -> np.ndarray:
    """Standard Life RLE file (b = dead, o = alive, $ = new line, ! = end), centred."""
    body = "".join(l for l in Path(path).read_text().splitlines()
                   if l and not l.startswith("#") and not l.lstrip().startswith("x"))
    rows, row = [], []
    for n, tag in re.findall(r"(\d*)([bo$!])", body):
        n = int(n or 1)
        if tag in "bo":
            row += [tag == "o"] * n
        elif tag == "$":
            rows.append(row); rows += [[]] * (n - 1); row = []
        else:
            break
    rows.append(row)
    pw = max(len(r) for r in rows)
    p = np.zeros((len(rows), pw), np.uint8)
    for i, r in enumerate(rows):
        p[i, :len(r)] = np.array(r, np.uint8) * 255
    assert p.shape[0] <= h - 2 * ring and pw <= w - 2 * ring, "pattern larger than the board"
    s = np.zeros((h, w), np.uint8)
    y, x = (h - p.shape[0]) // 2, (w - pw) // 2
    s[y:y + p.shape[0], x:x + pw] = p
    return clear_ring(s, ring)


def make(name: str, h: int, w: int, ring: int, seed: int = 2) -> np.ndarray:
    if name == "soup":
        return soup(h, w, ring, seed=seed)
    if name == "gun":
        return gun(h, w, ring)
    if name == "gun+soup":
        return gun_and_soup(h, w, ring, seed)
    return rle(Path(name), h, w, ring)
