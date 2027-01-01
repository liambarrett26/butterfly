"""Colour: automatic correction per cut, then a look for the whole reel, baked into one 3D LUT.

Everything here maps one RGB value to another, so a cut's entire grade runs inside ffmpeg's
`lut3d` while it decodes. Automatic correction is deliberately gentle, except underwater, where
water has swallowed the reds and the picture needs them rebuilt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722])


def measure(frames: np.ndarray, underwater: float | None = None) -> dict:
    """Colour statistics of a cut -> its correction. frames: uint8 RGB [N, H, W, 3] (small is fine).

    underwater: 0..1 from CLIP when available. Without it, the test is whether even the brightest
    reds are missing: above water something (skin, cloud, glare) always reflects red.
    """
    x = frames.reshape(-1, 3).astype(np.float32) / 255
    if len(x) > 60000:
        x = x[:: len(x) // 60000]
    y = x @ LUMA
    mean = x.mean(0)
    hi = np.percentile(x, 97, axis=0)
    missing = float(np.clip((.80 - hi[0] / max(hi[1:].max(), 1e-3)) / .25, 0, 1))
    water = missing if underwater is None else float(np.clip((underwater - .4) / .3, 0, 1))
    mid = (y > .15) & (y < .9) & (np.ptp(x, axis=1) < .25)      # near-greys carry the colour cast
    ref = x[mid].mean(0) if mid.sum() > .03 * len(x) else mean
    wb = np.clip((ref.mean() / np.maximum(ref, .02)) ** .35, .93, 1.07)
    lo, top, med = (float(np.percentile(y, p)) for p in (1, 99, 50))
    sea = {k: [round(float(v), 4) for v in np.percentile(x, p, axis=0)] for k, p in (("wlo", 3), ("wmid", 50), ("whi", 97))} if water > .02 else {}
    return {**sea, "mean": [round(float(v), 4) for v in mean], "wb": [round(float(v), 4) for v in wb],
            "lo": round(lo, 4), "hi": round(top, 4), "med": round(med, 4), "water": round(water, 3)}


def _clear_water(x: np.ndarray, g: dict) -> np.ndarray:
    """Underwater: give each channel its range back around the water's own colour, and turn green murk towards blue.

    Water takes the reds first, then contrast. Moving the typical colour to a natural blue and stretching each channel
    around it (red most) brings out whatever isn't water. Foam and glare stay white.
    """
    lo, mid, hi = (np.array(g[k]) for k in ("wlo", "wmid", "whi"))
    gone = float(np.clip((.92 - mid[0] / max(mid[1:].max(), 1e-3)) / .45, 0, 1))   # how much red the water took
    target = np.array([1.03 - .50 * gone, 1.0 - .10 * gone, .97 + .01 * gone])
    target = target / (target @ LUMA) * .45
    k = np.clip(.62 / np.maximum(hi - lo, .05), 1.0, 2.0) * np.array([1 + .10 * gone, 1.0, 1.0])
    y = target + (x - mid) * k
    y = np.where(y > .8, .8 + .2 * np.tanh((y - .8) / .2), y)
    y = np.where(y < .12, .12 * np.exp(np.minimum((y - .12) / .12, 0)), y)
    r, gr, b = y[..., 0], y[..., 1], y[..., 2]
    r = np.minimum(r, 1.12 * np.maximum(gr, b) + .01)                       # brown fur and sand, not pink
    gr = np.maximum(gr, .97 * np.minimum(r, b))                             # nothing down there is purple
    y = np.stack([r, gr, b], -1)
    grey = (y @ LUMA)[..., None]
    white = np.clip((x.min(-1, keepdims=True) - np.maximum(mid.min(), hi[0]) - .02) / .12, 0, 1)   # brighter than the water in every channel
    return np.clip(y + (grey - y) * .85 * white, 0, 1)


def correct(x: np.ndarray, g: dict) -> np.ndarray:
    """Apply a measured correction to RGB in 0..1."""
    if not g:
        return x
    w = g.get("water", 0.0)
    if w > .02 and "wmid" in g:
        x = x + (_clear_water(x, g) - x) * w
        if w > .5:
            return x
    else:
        x = x * np.array(g["wb"])
    lo, hi = g["lo"], g["hi"]
    # stretch towards full range, never by much
    k_lo, k_hi = .5, .45
    a, b = lo * k_lo, hi + (1 - hi) * (1 - k_hi)
    max_gain = 1.18
    if b - a < 1 / max_gain:
        mid = (a + b) / 2
        a, b = mid - .5 / max_gain, mid + .5 / max_gain
        a = max(a, 0.0)
    x = np.clip((x - a) / (b - a), 0, 1)
    med = np.clip((g["med"] - a) / (b - a), .05, .95)
    target = np.clip(med, .36, .60)                             # lift gloom, tame glare, leave the rest
    gamma = np.clip(np.log(target) / np.log(med), .72, 1.3)
    return x ** gamma


def _sat(x, k):
    y = (x @ LUMA)[..., None]
    return y + (x - y) * k


def _vibrance(x, k):
    """More saturation where there's little, so skies and water lift without neon skin."""
    s = np.ptp(x, axis=-1)[..., None]
    y = (x @ LUMA)[..., None]
    return y + (x - y) * (1 + k * (1 - s))


def _curve(x, k):
    """S-curve contrast around mid grey; k 0..1."""
    return x + k * (x - .5) * x * (1 - x) * 4 * .9


def _tone(x, shadows, highlights):
    y = (x @ LUMA)[..., None]
    return x + np.array(shadows) * (1 - y) ** 2 + np.array(highlights) * y ** 2 * (1 - y * .5)


def style(x: np.ndarray, look: str) -> np.ndarray:
    if look == "sunny":
        x = _tone(_vibrance(_curve(x, .28), .28), (.004, .0, .0), (.045, .018, -.035))
    elif look == "cinematic":
        x = _tone(_sat(_curve(x, .55), .88), (-.03, .008, .04), (.055, .015, -.05))
        x = .018 + x * .965
    elif look == "vivid":
        x = _vibrance(_curve(x, .5), .45)
    elif look == "film":
        x = _tone(_sat(_curve(x, .2), .84), (.015, .018, .04), (.05, .022, -.035))
        x = .05 + x * .91
    elif look == "mono":
        y = (_curve(x, .6) @ np.array([.35, .5, .15]))[..., None]
        x = np.repeat(y, 3, axis=-1) * np.array([1.0, .985, .96])
    return np.clip(x, 0, 1)


def _no_neon(x: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Stop a look from pushing colours that were strong already."""
    was, now = np.ptp(before, axis=-1)[..., None], np.ptp(x, axis=-1)[..., None]
    allowed = was * (1 + .4 * np.clip(1 - was / .75, 0, 1)) + .08 * np.clip(1 - was / .5, 0, 1)
    y = (x @ LUMA)[..., None]
    return y + (x - y) * np.minimum(1, allowed / np.maximum(now, 1e-6))


def grade(x: np.ndarray, g: dict, look: str, amount: float) -> np.ndarray:
    x = np.clip(np.asarray(x, float), 0, 1)
    x = correct(x, g)
    amount *= 1 - .7 * (g or {}).get("water", 0.0)              # a restored underwater picture is already a strong grade
    return np.clip(x + (_no_neon(style(x, look), x) - x) * amount, 0, 1)


def write_cube(path: Path, g: dict, look: str, amount: float, size: int = 33) -> Path:
    n = np.linspace(0, 1, size)
    b, gr, r = np.meshgrid(n, n, n, indexing="ij")
    out = grade(np.stack([r, gr, b], -1).reshape(-1, 3), g, look, amount)
    path.write_text(f"LUT_3D_SIZE {size}\n" + "\n".join("%.5f %.5f %.5f" % tuple(v) for v in out) + "\n")
    return path
