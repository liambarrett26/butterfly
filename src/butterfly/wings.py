"""Every reel's own butterfly: its shots, small, for the cells of the wings, and the colour the footage has most of.

One strip of pictures per folder, <folder>/.butterfly/wings.jpg, 160x90 each, with wings.json beside it.
The window draws the butterfly itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import config as C
from . import director, looks
from .engine import source_span
from .project import Project

W, H, MOST = 160, 90, 16
PLAIN = 205.0                                            # the hue of a trip with no colour to speak of


def _shot(folder: Path, c, p: Project) -> np.ndarray:
    path = folder / c.source
    if c.kind == "photo":
        x = director.photo_sample(path, 240)[0]
    else:
        x = director.sample(path, [c.start + source_span(c) / 2], 240)[0]
    from PIL import Image, ImageOps
    x = np.asarray(ImageOps.fit(Image.fromarray(x), (W, H)), np.float32) / 255
    return np.clip(looks.grade(x, c.grade if p.auto_colour else {}, p.look, 1.0), 0, 1)


def hue(x: np.ndarray) -> float:
    """The hue (degrees, OKLCH) that fills most of x, counting vivid pixels for more than dull ones."""
    lin = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).reshape(-1, 3)
    lms = np.cbrt(np.maximum(lin @ np.array([[.4122214708, .2119034982, .0883024619], [.5363325363, .6806995451, .2817188376], [.0514459929, .1073969566, .6299787005]]), 0))
    a, b = lms @ [1.9779984951, -2.4285922050, .4505937099], lms @ [.0259040371, .7827717662, -.8086757660]
    vivid = np.hypot(a, b)
    weight = np.maximum(vivid - .035, 0)
    if weight.mean() < .002:
        return PLAIN
    at = np.degrees(np.arctan2(b, a)) % 360
    n, edges = np.histogram(at, 36, (0, 360), weights=weight)
    spread = sum((1 - .001 * abs(r)) * np.roll(n, r) for r in range(-6, 7))      # a broad sea outweighs a narrow sky; of equals, the middle one
    mid = edges[int(np.argmax(spread))] + 5
    off = (at - mid + 180) % 360 - 180
    near = np.abs(off) < 60
    return float((mid + np.average(off[near], weights=weight[near] + 1e-9)) % 360)


def key(p: Project) -> str:
    return json.dumps([[c.source, round(c.start, 1)] for c in p.cuts] + [p.look, 3])      # 3: how the colour is chosen


def make(folder: Path, p: Project) -> dict:
    """Draw the strip unless it is up to date. -> {"n": pictures in it, "hue": degrees}"""
    from PIL import Image
    out, about = folder / C.OUTPUT_DIR / "wings.jpg", folder / C.OUTPUT_DIR / "wings.json"
    d = read(folder)
    if d and d.get("key") == key(p):
        return d
    cuts = [c for c in p.cuts if (folder / c.source).is_file()]
    if len(cuts) > MOST:
        cuts = [cuts[round(i * (len(cuts) - 1) / (MOST - 1))] for i in range(MOST)]
    shots = []
    for c in cuts:
        try:
            shots.append(_shot(folder, c, p))
        except (OSError, ValueError, IndexError):        # a clip that can't be read leaves no cell
            continue
    if not shots:
        return {}
    strip = np.concatenate(shots, 1)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    Image.fromarray((strip * 255 + .5).astype(np.uint8)).save(tmp, "JPEG", quality=86)
    tmp.replace(out)
    d = {"n": len(shots), "hue": round(hue(strip), 1), "key": key(p)}
    about.write_text(json.dumps(d))
    return d


def read(folder: Path) -> dict:
    try:
        d = json.loads((folder / C.OUTPUT_DIR / "wings.json").read_text())
        return d if (folder / C.OUTPUT_DIR / "wings.jpg").is_file() else {}
    except (OSError, ValueError):
        return {}
