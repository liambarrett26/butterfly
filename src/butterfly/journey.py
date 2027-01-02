"""Where a clip went: speed, height and route from the camera's own GPS, and the gauges that show them.

Everything is read from the video file itself. Positions are only used to draw the shape of the route and add
up distances; they are never written into a reel, a project or a report.
"""

from __future__ import annotations

import math
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import config as C

HZ = 10                          # samples per second of a cleaned track
MOVING_KMH = 8                   # slower than this all through a cut: no gauge
GAUGES = {"off": "No gauges", "speed": "Speed", "full": "Speed, height and route"}
UNITS = {"metric": (3.6, "KM/H", 1.0, "M"), "imperial": (2.23694, "MPH", 3.28084, "FT")}
_turn = threading.Lock()


def clean(gps: tuple[np.ndarray, np.ndarray], dur: float) -> dict | None:
    """(times, [lat, lon, height m, speed m/s]) -> evenly spaced, smoothed, without glitches. None when too little is left."""
    t, v = np.asarray(gps[0], float), np.asarray(gps[1], float)
    if len(t) < 10:
        return None
    lat0 = np.median(v[:, 0])
    k = 111_320.0
    x, y = (v[:, 1] - np.median(v[:, 1])) * k * math.cos(math.radians(lat0)), (v[:, 0] - lat0) * k
    ok = (v[:, 3] >= 0) & (v[:, 3] < 70) & (np.abs(x - median_filter(x, 9, mode="nearest")) < 30) & (np.abs(y - median_filter(y, 9, mode="nearest")) < 30)
    ok &= np.abs(v[:, 2] - median_filter(v[:, 2], 31, mode="nearest")) < 25
    if ok.sum() < 10:
        return None
    t, x, y, v = t[ok], x[ok], y[ok], v[ok]
    grid = np.arange(0, max(dur, t[-1]) + 1 / HZ, 1 / HZ)
    near = np.abs(grid - t[np.clip(np.searchsorted(t, grid), 0, len(t) - 1)])
    near = np.minimum(near, np.abs(grid - t[np.clip(np.searchsorted(t, grid) - 1, 0, len(t) - 1)]))
    at = lambda z, s: gaussian_filter1d(np.interp(grid, t, z), s * HZ, mode="nearest")
    return {"t": grid, "x": at(x, .5), "y": at(y, .5), "alt": at(v[:, 2], 1.5), "speed": at(median_filter(v[:, 3], 5, mode="nearest"), .35), "ok": near < 2.0}


@lru_cache(maxsize=256)
def _track(path: str, stamp: int) -> dict | None:
    from .engine import info_of
    from .analyse import read_cache, write_cache
    from .gpmf import load_gps
    p = Path(path)
    if p.suffix.lower() in C.PHOTO_EXTS:
        return None
    cache = p.parent / C.OUTPUT_DIR / "cache" / f"{p.name}_{stamp}_gps1.npz"
    if (z := read_cache(cache)) is not None:
        return z or None
    try:
        gps = load_gps(p)
    except Exception:                                    # noqa: BLE001 - odd telemetry: no gauges for this clip
        gps = None
    tr = clean(gps, info_of(p)["dur"]) if gps is not None else None
    write_cache(cache, **(tr or {}))
    return tr


def track(path: Path) -> dict | None:
    """The clip's cleaned GPS track, or None without a good fix. Kept on disk next to the analysis."""
    try:
        with _turn:
            return _track(str(path), int(path.stat().st_mtime))
    except Exception:                                    # noqa: BLE001 - odd telemetry must never stop a reel
        return None


def stats(paths: list[Path]) -> dict:
    """Totals over the clips that know where they were: {} or km, top speed (m/s), highest and lowest point (m), clips, where the top speed is."""
    km = 0.0
    top, high, low, n = (0.0, "", 0.0), -1e9, 1e9, 0
    for p in paths:
        tr = track(p)
        if tr is None or tr["ok"].sum() < 2 * HZ:
            continue
        ok = tr["ok"].astype(bool)
        n += 1
        km += float(np.where(ok & (tr["speed"] > .6), tr["speed"], 0).sum()) / HZ / 1000
        held = np.where(ok, gaussian_filter1d(tr["speed"], .4 * HZ), 0)       # a speed held for a moment, not a spike
        i = int(held.argmax())
        if held[i] > top[0]:
            top = (float(held[i]), p.name, float(tr["t"][i]))
        high, low = max(high, float(tr["alt"][ok].max())), min(low, float(tr["alt"][ok].min()))
    return {"clips": n, "km": km, "top": top[0], "top_source": top[1], "top_at": top[2], "high": high, "low": low} if n else {}


def readings(p, folder: Path, starts: list[int], total: int, fps: int, until: int) -> dict | None:
    """What the gauges show on every frame of the reel; None when they're off or nothing moves. until: hidden from this frame on."""
    from .engine import source_times
    if p.gauge == "off" or not p.cuts:
        return None
    out = {k: np.zeros(total) for k in ("speed", "alt", "seen", "route")}
    shapes: dict[int, np.ndarray] = {}
    of = np.zeros(total, int)
    for i, c in enumerate(p.cuts):
        a, b = starts[i], starts[i + 1] if i + 1 < len(starts) else total
        tr = track(folder / c.source) if c.kind == "video" else None
        if tr is None or b <= a:
            continue
        s = source_times(c, (np.arange(a, b) - a) / fps)
        sp = np.interp(s, tr["t"], tr["speed"])
        if np.interp(s, tr["t"], tr["ok"].astype(float)).min() < .5 or sp.max() * 3.6 < MOVING_KMH:
            continue
        out["speed"][a:b], out["alt"][a:b], out["seen"][a:b], of[a:b] = sp, np.interp(s, tr["t"], tr["alt"]), 1, i
        lo, hi = max(float(s[0]) - 20, 0), float(s[-1]) + 20                    # the stretch around this moment
        m = (tr["t"] >= lo) & (tr["t"] <= hi)
        shapes[i] = np.stack([tr["x"][m], -tr["y"][m]], 1)
        out["route"][a:b] = (s - tr["t"][m][0]) * HZ
    if not out["seen"].any():
        return None
    out["seen"][max(until, 0):] = 0
    for i, c in enumerate(p.cuts):                                            # a dip to black takes the gauges with it
        if i and c.transition == "dip" and c.tdur > 0:
            n, half = np.arange(total), c.tdur * fps / 2
            out["seen"] *= np.clip((np.abs(n - starts[i]) / half - .25) / .5, 0, 1)
    ramp = np.ones(7) / 7                                                     # fade in and out instead of popping
    out["seen"] = np.convolve(np.pad(out["seen"], 3, mode="edge"), ramp, "valid")
    top = float(out["speed"].max())
    return {**out, "of": of, "shapes": shapes, "top": top}


def _font(name: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(str(Path(__file__).parent / "assets" / name), max(size, 6))


@lru_cache(maxsize=512)
def _label(text: str, font: str, size: int) -> np.ndarray:
    """Text as a tight alpha mask, 0..1."""
    from PIL import Image, ImageDraw
    f = _font(font, size)
    x0, y0, x1, y1 = f.getbbox(text)
    asc = f.getbbox("0")                                 # digits share one height, and a comma may hang below it
    im = Image.new("L", (max(x1 - x0, 1) + 2, max(asc[3], y1) - asc[1] + 2), 0)
    ImageDraw.Draw(im).text((1 - x0, 1 - asc[1]), text, font=f, fill=255)
    return np.asarray(im, np.float32) / 255


def _blend(roi: np.ndarray, mask: np.ndarray, bgr, k: float) -> None:
    """Paint a colour through a mask, in place."""
    a = (mask * k)[..., None]
    roi *= 1 - a
    roi += a * np.asarray(bgr, np.float32)


def _paste(canvas: np.ndarray, mask: np.ndarray, x: float, y: float) -> None:
    """Lay a small mask into a larger one, keeping the stronger of the two."""
    h, w = canvas.shape
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + mask.shape[1], w), min(y + mask.shape[0], h)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], mask[y0 - y:y1 - y, x0 - x:x1 - x])


def draw(img: np.ndarray, r: dict, n: int, kind: str, units: str) -> np.ndarray:
    """One frame with its gauges: a speed dial, and with "full" the height and the route so far."""
    import cv2
    k = float(r["seen"][n])
    if k <= .01:
        return img
    h, w = img.shape[:2]
    short = min(w, h)
    per_ms, unit, per_m, munit = UNITS.get(units, UNITS["metric"])
    size = int(short * .235)
    m = int(short * .055)
    base = (m if r.get("high") else h - m - size) if w >= h else int(h * .80) - size      # clear of captions, and of the buttons phones lay over the bottom
    box = img[base:base + size, m:m + size]
    if box.shape[0] < size or box.shape[1] < size:
        return img
    out = img.copy()
    v = r["speed"][n] * per_ms
    full = max(math.ceil(r["top"] * per_ms * 1.12 / 10) * 10, 20)
    s2 = 2 if size < 500 else 1
    S = size * s2
    line = np.zeros((S, S), np.uint8)
    bar = np.zeros((S, S), np.uint8)
    c, rad, th = (S // 2, S // 2), int(S * .42), max(int(S * .042), 2)
    a0, sweep = 135, 270
    cv2.ellipse(line, c, (rad, rad), 0, a0, a0 + sweep, 255, th, cv2.LINE_AA)
    cv2.ellipse(bar, c, (rad, rad), 0, a0, a0 + max(sweep * min(v / full, 1), .5), 255, th, cv2.LINE_AA)
    down = lambda z: cv2.resize(z, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 if s2 > 1 else z.astype(np.float32) / 255
    line, bar = down(line), down(bar)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.hypot(xx - size / 2, yy - size / 2)
    disc = np.clip(size * .47 - dist, 0, 1)
    roi = out[base:base + size, m:m + size].astype(np.float32)
    frost = cv2.GaussianBlur(roi, (0, 0), size * .05)
    a = (disc * k)[..., None]
    roi = roi * (1 - a) + (frost * .62) * a                               # smoked glass: readable over snow and sky
    _blend(roi, np.clip(1 - np.abs(dist - size * .465) / 1.2, 0, 1), (255, 255, 255), .35 * k)
    _blend(roi, line, (255, 255, 255), .22 * k)
    heat = min(v / full, 1)
    _blend(roi, bar, (61 + 60 * (1 - heat), 138 + 70 * (1 - heat), 255), k)
    num = _label(str(int(round(v))), "BebasNeue-Regular.ttf", int(size * .44))
    lab = _label(unit, "Poppins-SemiBold.ttf", int(size * .088))
    ink = np.zeros((size, size), np.float32)
    _paste(ink, num, (size - num.shape[1]) / 2, size * .5 - num.shape[0] * .58)
    _paste(ink, lab, (size - lab.shape[1]) / 2, size * .5 + num.shape[0] * .58)
    _blend(roi, ink, (255, 255, 255), k)
    out[base:base + size, m:m + size] = np.clip(roi + .5, 0, 255).astype(np.uint8)
    if kind == "full":
        _extras(out, r, n, k, m, base, size, per_m, munit)
    return out


def _extras(out: np.ndarray, r: dict, n: int, k: float, m: int, base: int, size: int, per_m: float, munit: str) -> None:
    """The route so far on a smoked plate beside the dial, with the height above sea level."""
    import cv2
    pw, ph = int(size * 1.25), int(size * .72)
    x0, y0 = m + size + int(size * .09), base + (size - ph) // 2
    roi = out[y0:y0 + ph, x0:x0 + pw]
    if roi.shape[0] < ph or roi.shape[1] < pw:
        return
    roi = roi.astype(np.float32)
    plate = np.zeros((ph, pw), np.uint8)
    rr = int(ph * .2)
    for a, b in (((rr, 0), (pw - rr - 1, ph - 1)), ((0, rr), (pw - 1, ph - rr - 1))):
        cv2.rectangle(plate, a, b, 255, -1)
    for p in ((rr, rr), (pw - rr - 1, rr), (rr, ph - rr - 1), (pw - rr - 1, ph - rr - 1)):
        cv2.circle(plate, p, rr, 255, -1, cv2.LINE_AA)
    a = (plate.astype(np.float32) / 255 * k)[..., None]
    roi = roi * (1 - a) + cv2.GaussianBlur(roi, (0, 0), size * .05) * .62 * a
    metres = float(r["alt"][n])
    if -100 < metres < 0:                                          # GPS heights are loose by tens of metres: at sea they dip under it
        metres = 0.0
    alt = _label(f"{int(round(metres * per_m)):,}", "BebasNeue-Regular.ttf", int(size * .2))
    lab = _label(munit, "Poppins-SemiBold.ttf", int(size * .075))
    ink = np.zeros((ph, pw), np.float32)
    _paste(ink, alt, pw * .1, ph * .34)
    _paste(ink, lab, pw * .1, ph * .34 + size * .2)
    _blend(roi, ink, (255, 255, 255), k)
    pts = r["shapes"].get(int(r["of"][n]))
    if pts is not None and len(pts) > 3:
        lo, hi = pts.min(0), pts.max(0)
        area = np.array([pw * .36, ph * .7])
        z = min(*(area / np.maximum(hi - lo, 25)))                         # never blow up GPS noise into a route
        q = (pts - (lo + hi) / 2) * z + [pw * .74, ph * .5]
        at = int(np.clip(r["route"][n], 0, len(q) - 1))
        whole, done = np.zeros((ph, pw), np.uint8), np.zeros((ph, pw), np.uint8)
        th = max(int(size * .018), 1)
        fix = lambda z_: (z_ * 16).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(whole, [fix(q)], False, 255, th, cv2.LINE_AA, 4)
        cv2.polylines(done, [fix(q[:at + 1])], False, 255, th + 1, cv2.LINE_AA, 4)
        _blend(roi, whole.astype(np.float32) / 255, (255, 255, 255), .32 * k)
        _blend(roi, done.astype(np.float32) / 255, (61, 138, 255), k)
        dot = np.zeros((ph, pw), np.uint8)
        cv2.circle(dot, tuple(int(c * 16) for c in q[at]), int(size * .03 * 16), 255, -1, cv2.LINE_AA, 4)
        _blend(roi, dot.astype(np.float32) / 255, (255, 255, 255), k)
    out[y0:y0 + ph, x0:x0 + pw] = np.clip(roi + .5, 0, 255).astype(np.uint8)
