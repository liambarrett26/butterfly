"""The closing mark: L and B become a butterfly, in clear glass over the last shot.

The L flips over, its foot grows into a mirrored B, and the two Bs flap as wings. The glass has no
colour of its own: it bends, brightens and catches the light of whatever picture is behind it.
"""

from __future__ import annotations

import math

import numpy as np

SECONDS = 4.2            # the whole animation; a shorter closing shot plays it faster
SIZE = .40               # height of the letters, share of the picture's short side
STROKE = .165            # thickness of the glass, share of the letters' height
BEND = .55               # how far the glass shifts the picture behind it, share of its thickness


def _ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _arc(cx, cy, r, a, b, n=28):
    t = np.radians(np.linspace(a, b, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


# A unit letter is 1 high, y down, its spine at x = 0. BOWLS starts as the L's foot and ends as a B.
BOWLS = np.concatenate([[[0, .5]], np.linspace([0, .5], [.31, .5], 14), _arc(.31, .25, .25, 90, -90), np.linspace([.31, 0], [0, 0], 10),
                        np.linspace([0, 0], [.37, 0], 10), _arc(.37, -.25, .25, 90, -90), np.linspace([.37, -.5], [0, -.5], 14)])
_ALONG = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(BOWLS, axis=0).T))])
SPINE = np.array([[0, -.5], [0, .5]])
_T = np.linspace(0, 1, 16)[:, None]
ANTENNA = ((1 - _T) ** 2 * [.015, -.55] + 2 * _T * (1 - _T) * [.04, -.70] + _T ** 2 * [.19, -.735])      # a gentle curve outwards
FOOT = .29 / _ALONG[-1]


def _grown(share: float) -> np.ndarray:
    """The first part of BOWLS, by length."""
    at = share * _ALONG[-1]
    k = int(np.searchsorted(_ALONG, at))
    end = [np.interp(at, _ALONG, BOWLS[:, i]) for i in (0, 1)]
    return np.concatenate([BOWLS[:k], [end]])


def strokes(u: float) -> tuple[list[tuple[np.ndarray, float]], float]:
    """Lines at u (0..1 of the animation) as ([(points, thickness)], opacity), in letter heights around the centre."""
    t = u * SECONDS
    shown = _ease(t / .45)
    join, grow = _ease((t - .55) / .75), _ease((t - 1.05) / .95)
    lift = math.tan(math.radians(10)) * _ease((grow - .6) * 2.5)
    on = min(max((t - 2.05) / .25, 0), 1)
    beat = (t - 2.05) * 2 * math.pi / .95
    flap = 1 - on * .25 * (1 - math.cos(beat))
    bob, tilt = on * .035 * (math.cos(beat - .8) - 1), on * math.radians(3) * math.sin(beat / 2)
    lines = []

    def wing(points, sx, x0):
        p = np.stack([points[:, 0] * sx * flap + x0, points[:, 1] - lift * points[:, 0]], 1)
        lines.append((p, 1.0))

    left, lx = 1 - 2 * join, -.56 * (1 - join)
    for part in (SPINE, _grown(FOOT + (1 - FOOT) * grow)):
        wing(part, left, lx)
    for part in (SPINE, BOWLS):
        wing(part, 1.0, .04 * (1 - join))
    feel = _ease((grow - .75) * 4)
    if feel > .05:
        for side in (-1, 1):
            a = ANTENNA.copy()
            a[:, 0] *= side
            lines.append((a[0] + (a - a[0]) * feel, .36))
    c, s = math.cos(tilt), math.sin(tilt)
    return [(p @ np.array([[c, s], [-s, c]]) + [0, bob], k) for p, k in lines], shown


def place(w: int, h: int, boxes: list) -> list[float]:
    """Where to put the mark, [x, y] in 0..1: the middle, or the nearest spot that leaves these (x0, y0, x1, y1) boxes clear."""
    a, b = SIZE * .74 * min(w, h) / w, SIZE * .76 * min(w, h) / h       # half its width and height, with the shadow
    spots = [(x, y) for x in (.5, .42, .58, .34, .66, .27, .73) for y in (.5, .44, .56, .37, .63, .3, .7)
             if a + .02 <= x <= .98 - a and b + .02 <= y <= .98 - b] or [(.5, .5)]

    def cost(s):
        x, y = s
        hit = sum(max(min(x1, x + a) - max(x0, x - a), 0) * max(min(y1, y + b) - max(y0, y - b), 0) / max((x1 - x0) * (y1 - y0), 1e-6)
                  for x0, y0, x1, y1 in boxes)
        return 9 * hit / max(len(boxes), 1) + abs(x - .5) * w / h + abs(y - .5)
    return list(min(spots, key=cost))


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """A wide Gaussian blur, done on a smaller copy: it looks the same and costs a fraction at 4K."""
    import cv2
    k = int(sigma / 4)
    if k < 2:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(round(w / k), 2), max(round(h / k), 2)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / k), (w, h), interpolation=cv2.INTER_CUBIC)


def draw(img: np.ndarray, u: float, x: float = .5, y: float = .5) -> np.ndarray:
    """The picture with the glass mark over it at u (0..1), centred on (x, y). Returns a new frame; img is BGR uint8."""
    import cv2
    h, w = img.shape[:2]
    size = SIZE * min(w, h)
    lines, shown = strokes(u)
    if shown <= 0:
        return img
    thick = STROKE * size
    pad = int(thick * 2.2)
    mx, my = x * w, y * h
    x0, x1 = max(int(mx - size * .78) - pad, 0), min(int(mx + size * .78) + pad, w)
    y0, y1 = max(int(my - size * .82) - pad, 0), min(int(my + size * .62) + pad, h)
    glare = float(np.clip((cv2.resize(img[y0:y1, x0:x1], (16, 16), interpolation=cv2.INTER_AREA).mean() / 255 - .5) / .3, 0, 1))   # snow, bright sky
    out = cv2.convertScaleAbs(img, alpha=1 - (.10 + .14 * glare) * shown)      # the shot steps back a little, more when it would swallow the glass
    under = out[y0:y1, x0:x1].astype(np.float32)
    rh, rw = under.shape[:2]

    k = 2 if size < 700 else 1                                         # draw the shape finer than the picture: smooth edges
    mask = np.zeros((rh * k, rw * k), np.uint8)
    for p, t in lines:
        q = ((p * size + [mx - x0, my - y0]) * k * 16).round().astype(np.int32)
        cv2.polylines(mask, [q.reshape(-1, 1, 2)], False, 255, max(int(round(thick * t * k)), 1), cv2.LINE_AA, 4)
    out[y0:y1, x0:x1] = glass(under, mask, thick, shown, k, glare)
    return out


def glass(under: np.ndarray, mask: np.ndarray, thick: float, shown: float = 1.0, k: int = 1, glare: float = 0.0) -> np.ndarray:
    """Clear glass in the shape of mask (uint8, k times finer than the picture) over `under` (BGR float32). thick: of its strokes, px.
    glare: 0..1, how near white the picture is: the rim and the shadow deepen with it."""
    import cv2
    rh, rw = under.shape[:2]
    deep = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    deep = cv2.resize(deep, (rw, rh), interpolation=cv2.INTER_AREA) / k
    a = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    # a rounded rim that flattens towards the middle, like a polished slab
    r = thick / 2
    d = np.clip(deep / (r * .92), 0, 1)
    height = cv2.GaussianBlur(np.sqrt(1 - (1 - d) ** 2), (0, 0), max(thick * .045, .6))
    gx, gy = cv2.Sobel(height, cv2.CV_32F, 1, 0, scale=r / 8), cv2.Sobel(height, cv2.CV_32F, 0, 1, scale=r / 8)
    steep = np.sqrt(gx * gx + gy * gy)
    soft = np.minimum(1, 1.6 / (steep + 1e-6))
    gx, gy, steep = gx * soft, gy * soft, steep * soft

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    clear = cv2.GaussianBlur(under, (0, 0), max(thick * .035, .5))
    bend = BEND * thick
    glass = np.stack([cv2.remap(clear[..., c], xx + gx * bend * s, yy + gy * bend * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                      for c, s in ((0, 1.10), (1, 1.0), (2, .90))], 2)   # colours part slightly at the rim
    glass = glass + (255 - glass) * .07                                # light adds to what's there: bright skies stay blue, not white
    nx, ny = gx / 1.6, gy / 1.6                                        # light from the upper left, and its echo opposite
    lit = np.clip(nx * .55 + ny * .83, 0, 1) ** 2.2 * 235 + np.clip(-nx * .55 - ny * .83, 0, 1) ** 3 * 120
    bright = _blur(cv2.transform(under, np.full((1, 3), 1 / 3, np.float32)), thick * .6) / 255    # over a bright picture the rim shows by its shade
    shade = np.clip(steep / 1.6, 0, 1) ** 1.5 * (1 - d) * (.16 + .34 * bright + .25 * glare)
    glass = glass * (1 - shade)[..., None]
    lit = np.clip(lit / 235 + .22 * np.clip(steep / 1.6, 0, 1) ** 4, 0, .95)[..., None]
    glass = glass + (255 - glass) * lit

    drop = np.clip(_blur(a, thick * .42), 0, 1)
    drop = cv2.warpAffine(drop, np.float32([[1, 0, 0], [0, 1, thick * .22]]), (rw, rh), borderMode=cv2.BORDER_REPLICATE)
    base = under * (1 - (.34 + .24 * glare) * shown * drop)[..., None]
    a = (a * shown)[..., None]
    return np.clip(base * (1 - a) + glass * a + .5, 0, 255).astype(np.uint8)
