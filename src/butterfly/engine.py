"""The compositor: turns a Project into a finished video.

Every output frame is composed here rather than by chaining ffmpeg filters, so transitions, speed
ramps, subject-following crops, beat punches and titles share one clock and land on exact frames.
ffmpeg decodes (with the cut's colour grade baked into a LUT) and encodes; numpy and OpenCV do the
rest. Frames are composed in parallel, in order, and never all held in memory.
"""

from __future__ import annotations

import math
import os
import platform
import queue
import re
import subprocess
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import soundtrack as S
from .colour import ENCODER_TAGS, EXACT, HDR_TRANSFERS, photo_to_srgb, probe_colour, to_reel, write_lut
from . import journey, logo
from .looks import write_cube
from .project import FPS, LETTERING, STYLES, Cut, Project
from .vision import display_size

ASSETS = Path(__file__).parent / "assets"
ZOOM_MOVE = 0.06            # slow push in / out over a cut
PAN_MOVE = 0.05             # slow sideways drift, share of the frame
RAMP_FAST, RAMP_S = 4.0, 0.45   # speed ramps: peak speed-up, and seconds to settle
TITLE_S = 2.8
LOGO_MIN_S = 1.8            # a closing shot shorter than this has no time for the logo
SPARE = 14                  # extra frames kept with each cached cut, so small trims stay instant


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ time

def speed_at(c: Cut, t: np.ndarray) -> np.ndarray:
    """Playback speed at t seconds into the cut (also defined just outside it, for transitions)."""
    v = np.full(np.shape(t), c.speed, float)
    w = min(RAMP_S, c.dur * .4)
    rush = lambda u: 1 + (RAMP_FAST - 1) * np.clip(1 - u / w, 0, 1) ** 2
    if c.ramp in ("in", "punch"):
        v = v * rush(np.clip(t, 0, None))
    if c.ramp in ("out", "punch"):
        v = v * rush(np.clip(c.dur - t, 0, None))
    return v


def source_span(c: Cut) -> float:
    """Seconds of source the cut uses."""
    t = np.linspace(0, c.dur, 241)
    return float(np.trapezoid(speed_at(c, t), t))


def source_times(c: Cut, t: np.ndarray) -> np.ndarray:
    """Output seconds into the cut -> source seconds. c.start plays at t = 0."""
    g = np.linspace(min(float(t.min()), 0) - 1e-6, max(float(t.max()), c.dur) + 1e-6, 600)
    v = speed_at(c, g)
    acc = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(g))])
    return c.start + np.interp(t, g, acc) - np.interp(0.0, g, acc)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


# ------------------------------------------------------------------ sources

@lru_cache(maxsize=512)
def _probe(path: str, mtime: float) -> dict:
    import json
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,avg_frame_rate",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    fps = 0.0
    for s in d.get("streams", []):
        if s.get("codec_type") == "video":
            a, _, b = s.get("avg_frame_rate", "0/1").partition("/")
            fps = float(a) / float(b or 1) if float(b or 1) else 0.0
            break
    w, h = display_size(Path(path))
    return {"dur": float(d["format"].get("duration", 0)), "fps": fps or 30.0, "w": w, "h": h,
            "audio": any(s.get("codec_type") == "audio" for s in d.get("streams", [])), "colour": probe_colour(Path(path))}


def info_of(path: Path) -> dict:
    return _probe(str(path), path.stat().st_mtime)


LIGHT: dict[str, Path] = {}                                        # original -> small copy for previews (app.Proxies)


def light(path: Path) -> Path:
    """The small copy of a clip if there is one. Only for previews and measuring: exports read the original."""
    small = LIGHT.get(str(path))
    return small if small is not None and small.is_file() else path


def placement(c: Cut, sw: int, sh: int, w: int, h: int) -> tuple[str, int, int]:
    """-> (mode, decode width, decode height). 'fill' covers the frame and crops; 'fit' shows it all
    over a blurred copy. Auto fills unless that would throw away most of the picture upright-in-wide."""
    mode = c.fit
    if mode == "auto":
        keep = min((sw / sh) / (w / h), (w / h) / (sw / sh))          # share of the picture a crop keeps
        mode = "fill" if keep > .6 or (sw > sh and h >= w) else "fit"
    k = max(w / sw, h / sh) if mode == "fill" else min(w / sw, h / sh)
    return mode, max(2, round(sw * k / 2) * 2), max(2, round(sh * k / 2) * 2)


class Frames:
    """Decoded, graded frames of one cut for output frames n0..n1 (relative to the cut's start)."""

    def __init__(self, c: Cut, path: Path, p: Project, n0: int, n1: int, w: int, h: int, tmp: Path, luts: dict, cache=None, draft: bool = False):
        self.c, self.n0, self.count = c, n0, n1 - n0
        self.proc, self.ended = None, False
        cube = write_cube(tmp / f"grade_{c.id}_{id(self)}.cube", c.grade if p.auto_colour else {}, p.look, p.look_amount)
        grade = f"scale=in_color_matrix=bt709:in_range=tv:{EXACT},format=gbrp,lut3d=file='{cube}':interp=tetrahedral,format=bgr24"
        if c.kind == "photo":
            self._photo(path, w, h, grade)
            return
        i = info_of(path)
        sw, sh = (i["h"], i["w"]) if c.turn % 2 else (i["w"], i["h"])
        self.mode, self.w, self.h = placement(c, sw, sh, w, h)
        if self.mode == "fill" and min(w, h) >= 1000:             # levelling zooms in: decode that much bigger, so it stays sharp
            k = min(roll_zoom(c, self.w, self.h, w, h), sw / self.w)
            if k > 1.04:
                self.w, self.h = round(self.w * k / 2) * 2, round(self.h * k / 2) * 2
        self.x0, full = 0, self.w                # a vertical reel shows a third of each frame: only fetch that
        if self.mode == "fill" and self.w > w * 1.3 and min(w, h) >= 1000:
            edges = []
            for t in np.append(np.arange(n0, n1, 3), n1) / FPS:
                s, roll, cx, _ = camera(c, self.w, self.h, t, 0.0, w, h)
                half = (w * math.cos(math.radians(roll)) + h * abs(math.sin(math.radians(roll)))) / s / 2 + 8
                edges += [cx - half, cx + half]
            self.x0 = max(int(min(edges)) // 2 * 2, 0)
            self.w = min(math.ceil(max(edges) / 2) * 2, full) - self.x0
        src = source_times(c, np.arange(n0, n1) / FPS)
        src = np.clip(src, 0, max(i["dur"] - .05, 0))
        slow = float(speed_at(c, np.arange(n0, n1) / FPS).min())
        self.rate = min(max(FPS, math.ceil(FPS / slow / 10 - 1e-6) * 10 if slow < .99 else FPS), max(round(i["fps"]), FPS))
        t0 = max(float(src[0]) - .02, 0)
        self.index = np.maximum(np.round((src - t0) * self.rate), 0).astype(int)
        self.need = int(self.index[-1]) + 1
        key = (str(path), round(t0, 3), self.rate, self.x0, self.w, self.h, c.turn, str(sorted(c.grade.items())) if p.auto_colour else "",
               p.look, round(p.look_amount, 3))
        self.cache, self.key = cache, key
        self.strip = (self.x0, full) if self.w < full else None
        self.store = cache.get(key, self.need) if cache is not None else None
        self.filling: list | None = [] if cache is not None and self.store is None else None
        if self.store is None:
            turn = {0: "", 1: "transpose=1,", 2: "hflip,vflip,", 3: "transpose=2,"}[c.turn]
            vf = (f"fps={self.rate},{turn}" + to_reel(i["colour"], full, self.h, luts)
                  + f",scale={full}:{self.h}:flags=bicubic,setsar=1" + (f",crop={self.w}:{self.h}:{self.x0}:0" if self.w < full else "") + f",{grade}")
            cmd = ["ffmpeg", "-v", "error"] + (["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else [])
            cmd += ["-ss", f"{t0:.4f}", "-i", str(light(path) if draft else path), "-map", "0:v:0", "-frames:v", str(self.need + (SPARE if self.filling is not None else 0)), "-vf", vf,
                    "-f", "rawvideo", "-"]
            self.err = tempfile.TemporaryFile()
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.err, bufsize=self.w * self.h * 3)
        self.at, self.cur, self.prev = -1, None, None

    def _photo(self, path, w, h, grade):
        from PIL import Image
        from .photos import open_photo
        im = photo_to_srgb(open_photo(path)[0])
        if self.c.turn:
            im = im.transpose({1: Image.Transpose.ROTATE_270, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_90}[self.c.turn])
        self.mode, self.w, self.h = placement(self.c, *im.size, w, h)
        self.strip = None
        k = 1.12 if self.mode == "fill" else 1.0                       # a little spare resolution for the slow zoom
        im = im.resize((round(self.w * k), round(self.h * k)), Image.Resampling.LANCZOS)
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{im.width}x{im.height}", "-i", "-",
                            "-vf", grade.split(",", 1)[1], "-f", "rawvideo", "-"], input=np.asarray(im).tobytes(), capture_output=True)
        if r.returncode:
            raise RuntimeError(f"can't grade {path.name}: {r.stderr.decode()[-300:]}")
        self.still = np.frombuffer(r.stdout, np.uint8).reshape(im.height, im.width, 3)

    def _read(self) -> np.ndarray | None:
        size = self.w * self.h * 3
        buf = self.proc.stdout.read(size)
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3) if len(buf) == size else None

    def _advance(self) -> bool:
        if self.store is not None:
            if self.at + 1 >= len(self.store):
                return False
            import cv2
            f = cv2.imdecode(self.store[self.at + 1], cv2.IMREAD_COLOR)
        else:
            f = self._read()
            if f is None:
                self.ended = True
                return False
            if self.filling is not None:
                import cv2
                self.filling.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 88])[1])
        self.prev, self.cur, self.at = self.cur, f, self.at + 1
        return True

    def get(self, k: int) -> np.ndarray:
        """The k-th frame (call in order). Sped-up moments blend the frames they skip, like a longer shutter."""
        if self.c.kind == "photo":
            return self.still
        want, step = int(self.index[k]), int(self.index[k] - self.index[max(k - 1, 0)])
        acc, got = None, 0
        if self.store is not None and want - self.at > 4:          # starting part-way: skip without decoding
            self.at = min(want - 4, len(self.store) - 2)
        while self.at < want:
            if not self._advance():
                break
            if step >= 2 and self.cur is not None and want - self.at < 4:
                acc = self.cur.astype(np.uint16) if acc is None else acc + self.cur
                got += 1
        if self.cur is None:
            self.close()
            msg = ""
            if self.proc:
                self.err.seek(0)
                msg = self.err.read().decode(errors="replace")[-400:]
            raise RuntimeError(f"no picture from {self.c.source} at {self.c.start:.1f} s {msg}")
        return (acc // got).astype(np.uint8) if got > 1 else self.cur

    def close(self):
        if getattr(self, "filling", None) is not None and self.at + 1 >= self.need:
            while self._advance():                                 # the spare frames, for a slightly longer trim later
                pass
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        if self.proc:
            self.proc.stdout.close()
            self.proc.wait()
        if getattr(self, "filling", None) and (self.ended or len(self.filling) >= self.need):
            self.cache.put(self.key, self.filling, self.ended)


class FrameCache:
    """Recently decoded cuts as JPEGs, so a re-render after a small edit only decodes what changed."""

    def __init__(self, limit_mb: int = 600):
        self.limit, self.used, self.d, self.lock = limit_mb * 2 ** 20, 0, OrderedDict(), threading.Lock()
        self.sound: tuple[str, bytes] | None = None
        self.pieces: OrderedDict[str, bytes] = OrderedDict()       # finished cuts of the preview, encoded (a few hundred KB each)

    def keep_pieces(self, used: dict[str, bytes]) -> None:
        for k, v in used.items():
            self.pieces[k] = v
            self.pieces.move_to_end(k)
        while len(self.pieces) > 300:                              # enough to undo a few changes of style instantly
            self.pieces.popitem(last=False)

    def get(self, key, need: int):
        with self.lock:
            frames, whole = self.d.get(key, ((), False))
            if not frames or len(frames) < need and not whole:
                return None
            self.d.move_to_end(key)
            return frames

    def put(self, key, frames, whole: bool):
        """whole: the clip ends here, so there will never be more frames than these."""
        size = sum(f.nbytes for f in frames)
        with self.lock:
            if size > self.limit:
                return
            self.used += size - sum(f.nbytes for f in self.d.pop(key, ((), False))[0])
            self.d[key] = (frames, whole)
            while self.used > self.limit:
                self.used -= sum(f.nbytes for f in self.d.popitem(last=False)[1][0])


# ------------------------------------------------------------------ one layer

def roll_at(c: Cut, t: float) -> float:
    if not c.sway:
        return c.roll
    s = np.asarray(c.sway, float)
    return c.roll + float(np.interp(t, s[:, 0], s[:, 1]))


def roll_zoom(c: Cut, iw: float, ih: float, w: int, h: int) -> float:
    """Zoom (on top of filling the frame) that keeps the corners covered at the cut's steepest correction."""
    steepest = max([abs(c.roll)] + [abs(c.roll + y) for _, y in c.sway])
    if not steepest:
        return 1.0
    r, base = math.radians(steepest), max(w / iw, h / ih)
    return max((w * math.cos(r) + h * math.sin(r)) / (iw * base), (h * math.cos(r) + w * math.sin(r)) / (ih * base), 1.0)


def focus_at(c: Cut, t: float) -> tuple[float, float]:
    if not c.focus:
        return .5, .5
    f = np.asarray(c.focus, float)
    return float(np.interp(t, f[:, 0], f[:, 1])), float(np.interp(t, f[:, 0], f[:, 2]))


def camera(c: Cut, iw: int, ih: int, t: float, kick: float, w: int, h: int) -> tuple[float, float, float, float]:
    """(scale, degrees, centre x, centre y): how a cut that fills the frame is shown at t seconds."""
    u = float(np.clip(t / max(c.dur, 1e-6), -.2, 1.2))
    z, dx = 1.0 + kick, 0.0
    still = c.kind == "video" and c.room < 1 and c.fit == "auto"     # stepped back to hold everyone: no slow move on top
    if still:
        pass
    elif c.move in ("in", "out"):
        z *= 1 + ZOOM_MOVE * max(u if c.move == "in" else 1 - u, 0)
    elif c.move in ("left", "right"):
        z *= 1 + 2 * PAN_MOVE
        dx = PAN_MOVE * (1 - 2 * u) * (1 if c.move == "right" else -1)
    roll = roll_at(c, t)
    z *= roll_zoom(c, iw, ih, w, h)                              # constant over the cut, so the picture never breathes
    base = max(w / iw, h / ih)                                   # 1 for video (decoded to size)
    s = base * z * (c.room if c.fit == "auto" else 1)
    fx, fy = focus_at(c, t)
    vw, vh = w / s, h / s                                        # visible source window
    a = math.radians(roll)
    vw, vh = vw * math.cos(a) + vh * abs(math.sin(a)), vh * math.cos(a) + vw * abs(math.sin(a))   # what the turned window covers
    cx = np.clip(fx * iw, vw / 2, iw - vw / 2) if iw > vw else iw / 2
    cy = np.clip(fy * ih, vh / 2, ih - vh / 2) if ih > vh else ih / 2
    cx += dx * iw / max(z, 1)
    cx = float(np.clip(cx, vw / 2, iw - vw / 2)) if iw > vw else iw / 2
    return s, roll, cx, cy


def matrix(s: float, roll: float, cx: float, cy: float, w: int, h: int) -> np.ndarray:
    a = math.radians(roll)
    ca, sa = math.cos(a) * s, math.sin(a) * s
    return np.array([[ca, -sa, w / 2 - ca * cx + sa * cy], [sa, ca, h / 2 - sa * cx - ca * cy]], np.float32)


def layer(img: np.ndarray, c: Cut, mode: str, t: float, kick: float, w: int, h: int, strip: tuple[int, int] | None = None) -> np.ndarray:
    """Place a decoded frame on the w×h canvas: crop or surround, level, slow move and beat kick.

    strip: (left edge, full width) when img is only an upright strip of the frame."""
    import cv2
    ih, iw = img.shape[:2]
    if mode == "fit":
        u = float(np.clip(t / max(c.dur, 1e-6), -.2, 1.2))
        z = (1 + kick) * (1 + ZOOM_MOVE * max({"in": u, "out": 1 - u}.get(c.move, 0), 0))
        bg = _surround(img, w, h)
        k = z
        nw, nh = min(round(iw * k), w if iw * k >= w else 10 ** 9), min(round(ih * k), 10 ** 9)
        fg = cv2.resize(img, (round(iw * k), round(ih * k)), interpolation=cv2.INTER_LINEAR) if abs(k - 1) > 1e-3 else img
        fh, fw = fg.shape[:2]
        x0, y0 = (fw - min(fw, w)) // 2, (fh - min(fh, h)) // 2
        fg = fg[y0:y0 + min(fh, h), x0:x0 + min(fw, w)]
        x1, y1 = (w - fg.shape[1]) // 2, (h - fg.shape[0]) // 2
        if c.move in ("left", "right"):                            # the whole picture glides across its surround
            x1 += int((u - .5) * (1 if c.move == "right" else -1) * min(.05 * w, max(2 * x1, .03 * w)))
            a, b = max(-x1, 0), min(fg.shape[1], w - x1)
            fg, x1 = fg[:, a:b], max(x1, 0)
        bg[y1:y1 + fg.shape[0], x1:x1 + fg.shape[1]] = fg
        return bg
    left, iw = strip or (0, iw)
    s, roll, cx, cy = camera(c, iw, ih, t, kick, w, h)
    cx -= left
    if s * ih < h - 1:                                           # stepped back to fit everyone in: soft bands above and below
        out = cv2.warpAffine(img, matrix(s, 0.0, cx, cy, w, h), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        y, soft = math.ceil((h - s * ih) / 2), max(round(h * .03), 2)
        melt = np.clip((np.arange(y + soft) - y + 1) / soft, 0, 1)[:, None, None].astype(np.float32)    # the edge melts into the band
        for band in (out[:y + soft], out[::-1][:y + soft]):        # the picture's own top and bottom, mirrored, blurred and dimmed
            far = cv2.GaussianBlur(cv2.resize(band, (max(w // 16, 2), max(len(band) // 16, 2)), interpolation=cv2.INTER_AREA), (0, 0), 2.5)
            band[:] = (cv2.resize(far, (w, len(band))) * (.72 * (1 - melt)) + band * melt).astype(np.uint8)
        return out
    if not roll and abs(s - 1) < 1e-4:
        x0, y0 = max(int(round(cx - w / 2)), 0), int(round(cy - h / 2))
        out = img[y0:y0 + h, x0:x0 + w]
        if out.shape[:2] == (h, w):
            return out
    return cv2.warpAffine(img, matrix(s, roll, cx, cy, w, h), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _surround(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """A dim, blurred copy of the picture that fills the frame, to lay the sharp one on."""
    import cv2
    ih, iw = img.shape[:2]
    sm = cv2.resize(img, (max(w // 16, 2), max(h // 16, 2)), interpolation=cv2.INTER_AREA) if abs(iw / ih - w / h) < .05 else \
        _cover(img, max(w // 16, 2), max(h // 16, 2))
    bg = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 3), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.convertScaleAbs(bg, alpha=.6)


def _cover(img, w, h):
    import cv2
    ih, iw = img.shape[:2]
    k = max(w / iw, h / ih)
    r = cv2.resize(img, (max(round(iw * k), w), max(round(ih * k), h)), interpolation=cv2.INTER_AREA)
    y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y:y + h, x:x + w]


# ------------------------------------------------------------------ transitions

def _zoomed(img, z, blur=0.0):
    """Scale about the centre; blur > 0 smears outwards like a real zoom."""
    import cv2
    h, w = img.shape[:2]
    def one(k):
        m = np.array([[k, 0, w / 2 * (1 - k)], [0, k, h / 2 * (1 - k)]], np.float32)
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if blur < .01:
        return one(z)
    out, full = one(z), (w, h)
    if blur > .06:                                               # nothing sharp is left: half size looks the same
        out = cv2.resize(out, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        h, w = out.shape[:2]
    # averaging with a zoomed copy of itself doubles the samples each time, until they're ~4 px apart: a smear, not ghosts
    n = max(math.ceil(math.log2(max(blur * max(w, h) / 2 / 4, 2))), 1)
    step = (1 + blur) ** (1 / (2 ** n - 1))
    for i in range(n):
        k = step ** (2 ** i)
        m = np.array([[k, 0, w / 2 * (1 - k)], [0, k, h / 2 * (1 - k)]], np.float32)
        out = cv2.addWeighted(out, .5, cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), .5, 0)
    return out if (w, h) == full else cv2.resize(out, full, interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=4)
def _leak(w: int, h: int) -> np.ndarray:
    """A warm light leak, twice the frame's width, to slide across."""
    import cv2
    y, x = np.mgrid[0:90, 0:320].astype(np.float32)
    a = np.zeros((90, 320, 3), np.float32)
    for cx, cy, r, bgr in ((120, 20, 46, (40, 120, 255)), (165, 70, 60, (25, 70, 255)), (205, 30, 38, (120, 200, 255)), (150, 45, 26, (200, 235, 255))):
        a += np.exp(-(((x - cx) / r) ** 2 + ((y - cy) / (r * 1.3)) ** 2))[..., None] * np.array(bgr, np.float32)
    return cv2.resize(np.clip(a, 0, 255).astype(np.uint8), (2 * w, h), interpolation=cv2.INTER_CUBIC)


def transition(a: np.ndarray, b: np.ndarray, p: float, kind: str) -> np.ndarray:
    """Blend outgoing a into incoming b at progress p in 0..1."""
    import cv2
    h, w = a.shape[:2]
    e = float(ease(p))
    if kind == "fade":
        return cv2.addWeighted(a, 1 - e, b, e, 0)
    if kind == "dip":
        return cv2.convertScaleAbs(a, alpha=1 - float(ease(p * 2))) if p < .5 else cv2.convertScaleAbs(b, alpha=float(ease(p * 2 - 1)))
    if kind == "flash":
        src, k = (a, (p / .5) ** 3) if p < .5 else (b, (1 - (p - .5) / .5) ** 2)
        return cv2.addWeighted(src, 1 - .85 * k, np.full_like(src, 255), .85 * k, 0)
    if kind in ("whip", "whip_up", "slide"):
        vert = kind == "whip_up"
        n = h if vert else w
        off = int(round(e * n))
        out = np.empty_like(a)
        if vert:
            out[: h - off], out[h - off:] = a[off:], b[:off]
        else:
            out[:, : w - off], out[:, w - off:] = a[:, off:], b[:, :off]
        if kind != "slide":
            k = int(30 * p * p * (1 - p) ** 2 * n * .16) | 1        # smear in step with the speed
            if k > 3:
                out = cv2.blur(out, (1, k) if vert else (k, 1))
        return out
    if kind == "zoom":
        if p < .5:
            q = p * 2
            return _zoomed(a, 1 + .9 * q ** 3, .22 * q ** 2)
        q = (1 - p) * 2
        return _zoomed(b, 1 + .55 * q ** 3, .22 * q ** 2)
    if kind == "leak":
        m = cv2.addWeighted(a, 1 - e, b, e, 0)
        x = int((1 - p) * w)
        glow = cv2.convertScaleAbs(_leak(w, h)[:, x:x + w], alpha=math.sin(math.pi * p))
        return cv2.subtract(255, cv2.multiply(cv2.subtract(255, m), cv2.subtract(255, glow), scale=1 / 255))   # screen
    return b if p >= .5 else a


# ------------------------------------------------------------------ words

def _font(name: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(str(ASSETS / name), size)


def _has_glyphs(text: str) -> bool:
    return all(ord(ch) < 0x250 or ch in "–—‘’“”…·•" for ch in text)


def plain(text: str) -> str:
    """Text without emoji: the title fonts have none, and an empty box is worse than nothing."""
    keep = "".join(c for c in text if ord(c) < 0x1F000 and not 0x2600 <= ord(c) < 0x27C0 and not 0xFE00 <= ord(c) < 0xFE10 and ord(c) not in (0x200D, 0x20E3, 0x2B50, 0x2B55))
    return "\n".join(re.sub(r" {2,}", " ", x).strip() for x in keep.split("\n"))


def shade(img: np.ndarray, block, k: float) -> np.ndarray:
    """Darken a soft band behind a title, only as much as the picture is bright there. k: 0..1."""
    import cv2
    _, a, x, y = block
    h, w = img.shape[:2]
    bright = float(img[y:y + a.shape[0]:4, x:x + a.shape[1]:4].mean()) / 255
    deep = .36 * float(np.clip((bright - .30) / .35, 0, 1)) * k
    if deep < .01:
        return img
    m = _band(w, h, y + a.shape[0] // 2, max(a.shape[0] * 1.1, h * .3))
    return cv2.multiply(img, cv2.merge([(255 - m * deep).astype(np.uint8)] * 3), scale=1 / 255)


@lru_cache(maxsize=8)
def _band(w: int, h: int, cy: int, r: float) -> np.ndarray:
    """A soft horizontal band, 0..255, across the whole picture, so that it reads as light and not as a box."""
    m = 255 * np.exp(-.5 * ((np.arange(h) - cy) / (r * .62)) ** 2)
    return np.repeat(m.astype(np.float32)[:, None], w, 1)


@lru_cache(maxsize=64)
def words(text: str, sub: str, font: str, w: int, h: int, small: bool, heavy: bool = False) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Rendered text -> (BGR block, alpha 0..1 block, x, y). Big and centred, or a small caption."""
    from PIL import Image, ImageDraw, ImageFilter
    if not text and not sub:
        return None
    text, sub = plain(text), plain(sub)
    if not text and not sub:
        return None
    short = min(w, h)
    caps = font.startswith("Bebas")
    size = int(short * (.055 if small else (.17 if caps else .125)))
    size = int(size * 1.2) if heavy else size
    lines = [x for x in (text.upper() if caps else text).split("\n") if x]
    def face(name, px):
        if _has_glyphs(text + sub):
            return _font(name, px)
        for p in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/Hiragino Sans GB.ttc",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            if Path(p).exists():
                from PIL import ImageFont
                return ImageFont.truetype(p, px)
        return _font(name, px)
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    def wrap(size):
        f, out = face(font, size), []
        for ln in lines:
            cur = ""
            for word in ln.split(" "):
                t = (cur + " " + word).strip()
                if cur and d.textlength(t, font=f) > w * .84:
                    out.append(cur)
                    cur = word
                else:
                    cur = t
            out.append(cur)
        return f, out
    f, rows = wrap(size)
    while (len(rows) > 3 or any(d.textlength(r, font=f) > w * .88 for r in rows)) and size > 14:
        size = int(size * .9)
        f, rows = wrap(size)
    sf = face("Poppins-SemiBold.ttf", max(int(short * .034), 12))
    small_px = max(int(short * .034), 12)
    spaced = lambda s: sum(d.textlength(ch, font=sf) + short * .0075 for ch in s) - short * .0075
    while sub and spaced(sub.upper()) > w * .9 and small_px > max(short * .026, 10):
        small_px = int(small_px * .94)
        sf = face("Poppins-SemiBold.ttf", small_px)
    subs = [""] if sub else []
    for word in sub.upper().split(" ") if sub else []:
        t = (subs[-1] + " " + word).strip()
        if subs[-1] and spaced(t) > w * .9:
            subs.append(word)
        else:
            subs[-1] = t
    subs = subs[:3]
    lh, sh = int(size * (.98 if caps else 1.16)), int(short * .046)
    block = lh * len(rows) + (int(short * .065) + sh * (len(subs) - 1) if sub else 0)
    y = h - int(short * .09) - block if small else (h - block) // 2
    for r in rows:
        d.text((w / 2, y + lh / 2), r, font=f, fill=255, anchor="mm", stroke_width=round(size * .022) if heavy else 0, stroke_fill=255)
        y += lh
    for line in subs:                                             # letter-spaced, under the title
        if any(ord(ch) > 0x58F for ch in line):                   # scripts whose letters join, or that have no capitals
            d.text((w / 2, y + short * .04), line, font=sf, fill=255, anchor="mm")
            y += sh
            continue
        x = (w - spaced(line)) / 2
        for ch in line:
            d.text((x, y + short * .04), ch, font=sf, fill=255, anchor="lm")
            x += d.textlength(ch, font=sf) + short * .0075
        y += sh
    box = im.getbbox()
    if not box:
        return None
    m = int(short * .05)
    x0, y0, x1, y1 = max(box[0] - m, 0), max(box[1] - m, 0), min(box[2] + m, w), min(box[3] + m, h)
    crop = im.crop((x0, y0, x1, y1))
    glyph = np.asarray(crop, np.float32) / 255
    shade = np.asarray(crop.filter(ImageFilter.GaussianBlur(short * .014)), np.float32) / 255
    alpha = np.clip(glyph + (1 - glyph) * np.clip(shade * 1.1, 0, .5), 0, 1)
    colour = np.where(alpha > 0, glyph / np.maximum(alpha, 1e-6), 0)[..., None] * 255
    return np.repeat(colour, 3, 2).astype(np.float32), alpha.astype(np.float32), x0, y0


def draw_glass(img: np.ndarray, block, t: float, dur: float) -> np.ndarray:
    """A title cast in the same clear glass as the closing mark; the line below it stays plain."""
    import cv2
    if block is None or not 0 <= t <= dur:
        return img
    k = float(ease(min(t / .6, (dur - t) / .45, 1.0)))
    if k <= .002:
        return img
    col, a, x, y = block
    h, w = a.shape
    shape = (np.clip(col[..., 0] / 255 * a, 0, 1) * 255).astype(np.uint8)
    rows = np.flatnonzero(shape.max(1) > 40)
    gaps = np.flatnonzero(np.diff(rows) > 1)                           # lines well under the first one's height are the small ones
    thick = min(img.shape[:2]) * .03
    cut = h
    lines = np.split(rows, gaps + 1)
    for above, line in zip(lines, lines[1:]):
        if len(line) < .5 * len(lines[0]) and all(len(x) < .5 * len(lines[0]) for x in lines if x[0] >= line[0]):
            cut = int(above[-1] + line[0]) // 2
            break
    y = min(y + int((1 - float(ease(min(t / .7, 1)))) * img.shape[0] * .022), img.shape[0] - h)
    out = cv2.convertScaleAbs(shade(img, block, k), alpha=1 - .10 * k)
    roi = out[y:y + cut, x:x + w].astype(np.float32)
    big = cv2.resize(shape[:cut], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    roi = logo.glass(roi, big, thick, k, 2).astype(np.float32)
    body = (shape[:cut].astype(np.float32) / 255 * .34 * k)[..., None]  # a breath of white, so words read on any picture
    out[y:y + cut, x:x + w] = (roi + (255 - roi) * body + .5).astype(np.uint8)
    if cut < h:
        al = (a[cut:] * k)[..., None]
        low = out[y + cut:y + h, x:x + w].astype(np.float32)
        out[y + cut:y + h, x:x + w] = (low * (1 - al) + col[cut:] * al + .5).astype(np.uint8)
    return out


def draw(img: np.ndarray, block, t: float, dur: float, behind: bool = False) -> np.ndarray:
    """Composite a text block, easing in and out; t runs 0..dur. behind: also shade the picture there."""
    if block is None or not 0 <= t <= dur:
        return img
    col, a, x, y = block
    k = float(ease(min(t / .5, (dur - t) / .4, 1.0)))
    if k <= .002:
        return img
    rise = int((1 - float(ease(min(t / .6, 1)))) * img.shape[0] * .022)
    y = min(y + rise, img.shape[0] - a.shape[0])
    out = shade(img, block, k).copy() if behind else img.copy()
    roi = out[y:y + a.shape[0], x:x + a.shape[1]].astype(np.float32)
    al = (a * k)[..., None]
    out[y:y + a.shape[0], x:x + a.shape[1]] = (roi * (1 - al) + col * al + .5).astype(np.uint8)
    return out


# ------------------------------------------------------------------ sound

def music_for(p: Project, synth: bool = True) -> S.Music | None:
    """The project's music, cut to the reel's length (None when off). synth=False: beats only."""
    m, length = p.music, p.total or p.length
    if m["mode"] == "none":
        return None
    if m["mode"] == "file":
        return _song(str(Path(m["path"]).expanduser()), m["start"], round(length, 4))
    return _composed(m["vibe"], round(length, 4), m["seed"], m["bpm"]) if synth else S.grid(m["vibe"], length, m["bpm"])


@lru_cache(maxsize=4)
def _song(path: str, start: float, length: float) -> S.Music:
    return S.analyse_song(Path(path), start, length)


@lru_cache(maxsize=4)
def _composed(vibe: str, length: float, seed: int, bpm: float) -> S.Music:
    return S.compose(vibe, length, seed, bpm)


def _fade(x: np.ndarray, a: float, b: float) -> np.ndarray:
    n = len(x)
    i, o = min(int(a * S.SR), n // 2), min(int(b * S.SR), n // 2)
    if i:
        x[:i] *= np.sin(np.linspace(0, np.pi / 2, i))[:, None]
    if o:
        x[-o:] *= np.cos(np.linspace(0, np.pi / 2, o))[:, None]
    return x


@lru_cache(maxsize=80)
def _clip_sound(path: str, start: float, length: float) -> np.ndarray:
    """Shared between previews: don't write to it."""
    return S.load_audio(Path(path), start, length)


def mix_audio(p: Project, folder: Path, music: S.Music | None) -> np.ndarray:
    """Clips' own sound (crossfaded, matched in level) under the music, which ducks for voices."""
    n = int(round(p.total * S.SR))
    bed, duck = np.zeros((n, 2), np.float32), np.ones(n, np.float32)
    at = 0.0
    for i, c in enumerate(p.cuts):
        t0, at = at, at + c.dur
        path = folder / c.source
        if c.kind != "video" or c.volume <= 0 or not info_of(path)["audio"]:
            continue
        pre = c.tdur / 2 if i else 0.0
        post = p.cuts[i + 1].tdur / 2 if i + 1 < len(p.cuts) else 0.0
        steady = c.ramp == "none" and abs(c.speed - 1) < .01
        src0 = float(source_times(c, np.array([-pre]))[0])
        want = c.dur + pre + post
        if steady:
            x = _clip_sound(str(path), max(src0, 0), want).copy()
            if src0 < 0:                                          # the picture waits on its first frame: so does the sound
                x = np.concatenate([np.zeros((int(-src0 * S.SR), 2), np.float32), x])[: int(want * S.SR)]
        else:                                                     # resample along the ramp: pitch rides the speed
            t = np.arange(int(want * S.SR)) / S.SR - pre
            st = source_times(c, t)
            raw = _clip_sound(str(path), max(float(st[0]), 0), float(st[-1] - st[0]) + .1)
            pos = (st - max(float(st[0]), 0)) * S.SR
            x = np.stack([np.interp(pos, np.arange(len(raw)), raw[:, k]) for k in (0, 1)], 1).astype(np.float32) if len(raw) else raw
        if len(x) < 100:
            continue
        rms = float(np.sqrt((x ** 2).mean()))
        if rms > 1e-5:                                            # even out clips, without raising silence to a roar
            x = x * min(.11 / rms, 4.0)
        x = np.tanh(_fade(x, max(2 * pre, .04), max(2 * post, .04)) * c.volume)
        a = int((t0 - pre) * S.SR)
        x = x[max(-a, 0):]
        a = max(a, 0)
        k = min(len(x), n - a)
        bed[a:a + k] += x[:k]
        if c.volume > 1.2 and music is not None:                  # the director marks laughter and voices this way
            duck[a:a + k] = np.minimum(duck[a:a + k], .42)
    if music is None:
        out = bed * .9
    else:
        from scipy.ndimage import uniform_filter1d
        g = uniform_filter1d(duck, int(.35 * S.SR), mode="nearest")[:, None]
        mus = np.zeros((n, 2), np.float32)
        mus[: min(n, len(music.audio))] = music.audio[:n]
        out = mus * g * p.music["volume"] * .85 + bed * p.clip_audio
    at = 0.0
    for i, c in enumerate(p.cuts):
        if i and c.transition in ("whip", "whip_up", "zoom") and c.tdur > .1:
            x = S.whoosh(.55, i)
            a = max(int((at - .3) * S.SR), 0)
            k = min(len(x), n - a)
            out[a:a + k] += x[:k, None] * .30
        at += c.dur
    if p.ending:
        _fade(out, 0.02, min(1.2, p.total / 5))
    return S.master(out)


# ------------------------------------------------------------------ render

@lru_cache(maxsize=1)
def _encoders() -> str:
    return subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout


def _encoder(w: int, h: int, draft: bool) -> list[str]:
    px = w * h / (1920 * 1080)
    if "h264_videotoolbox" in _encoders():
        return ["-c:v", "h264_videotoolbox", "-b:v", f"{max(18 * px ** .8, 2.5):.1f}M", "-allow_sw", "1", "-profile:v", "high"]
    return ["-c:v", "libx264", "-preset", "ultrafast" if draft else "veryfast", "-crf", "23" if draft else "18"]


def lanes_for(w: int, h: int) -> int:
    """How many stretches of the reel to paint side by side: what the processor and memory comfortably hold."""
    if platform.system() == "Darwin":                              # one stretch already fills the video chip and the cores: on an M3 Pro
        return 2 if w * h < 1e6 else 1                             # a second lane helps small previews a little and slows 4K by a tenth
    cores = os.cpu_count() or 4
    return max(1, min(cores // 4, 4 if w * h < 2e6 else 3 if w * h < 4e6 else 2))


def frame_plan(p: Project) -> tuple[list[int], int]:
    """Frame number where each cut starts, and the total."""
    edges = np.round(np.concatenate([[0], np.cumsum([c.dur for c in p.cuts])]) * FPS).astype(int)
    return [int(x) for x in edges[:-1]], int(edges[-1])


def render_project(p: Project, out: Path, res: int = 1080, progress=None, draft: bool = False, cache: FrameCache | None = None,
                   cancel: threading.Event | None = None, workers: int = 6) -> Path:
    """Render to out (mp4). progress(share 0..1, message). Raises Cancelled when cancel is set.

    With draft and a cache, each cut is encoded on its own and kept, so an edit only repaints the cuts it touched."""
    folder = Path(p.folder).expanduser()
    if not p.cuts:
        raise ValueError("this edit has no cuts")
    for c in p.cuts:
        if not (folder / c.source).is_file():
            raise FileNotFoundError(f"{c.source} is no longer in {folder}")
    progress = progress or (lambda share, msg: None)
    w, h = p.size(res)
    starts, total = frame_plan(p)
    font = LETTERING[p.lettering] or STYLES[p.style]["font"]
    title = words(p.title, p.subtitle, font, w, h, False, p.lettering == "glass") if p.title or p.subtitle else None
    if title is not None:                                          # clear of whoever is in the opening shot
        y = title[3] + int((p.cuts[0].head - .5) * h)
        title = (*title[:3], min(max(y, 0), h - title[1].shape[0]))
    title_s = min(TITLE_S, total / FPS)
    if len(p.cuts) > 1 and p.cuts[0].dur >= 1.6:                 # the title belongs to the opening shot: gone before the first join
        title_s = min(title_s, p.cuts[0].dur - p.cuts[1].tdur / 2 - .2)
    with tempfile.TemporaryDirectory(prefix="butterfly_") as td, ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as side:
        tmp = Path(td)
        sound = side.submit(_sound, p, folder, tmp / "sound.m4a", cache)
        luts = {t: write_lut(tmp / f"{t}.cube", t) for t in HDR_TRANSFERS
                if any(c.kind == "video" and info_of(folder / c.source)["colour"]["transfer"] == t for c in p.cuts)}
        half = [int(round(c.tdur * FPS / 2)) if i and c.transition != "cut" else 0 for i, c in enumerate(p.cuts)]
        ends = starts[1:] + [total]
        for i in range(1, len(half)):                              # a transition never reaches past its neighbours' middles
            half[i] = min(half[i], (ends[i] - starts[i]) // 2, (ends[i - 1] - starts[i - 1]) // 2)
        kicks = np.zeros(total)
        if p.punch > 0 and p.music["mode"] != "none":
            m = music_for(p, synth=False)
            for k, b in enumerate(m.beats):
                if m.energy(b) >= .8 and (k - m.downbeat) % 2 == 0:
                    f = int(round(b * FPS))
                    tail = np.exp(-np.arange(12) / 3.2)
                    kicks[f:f + 12] = np.maximum(kicks[f:f + 12], p.punch * tail[: max(total - f, 0)])
        pieces = draft and cache is not None and "libx264" in _encoders()
        errf = open(tmp / "enc.log", "w+b")

        def encoder(path: Path) -> subprocess.Popen:
            how = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-bf", "0", "-g", "30", "-f", "h264"] if pieces else _encoder(w, h, draft)
            return subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                     "-vf", f"scale=in_range=pc:out_color_matrix=bt709:out_range=tv:{EXACT},format=yuv420p", *how, *ENCODER_TAGS, str(path)],
                                    stdin=subprocess.PIPE, stderr=errf)
        halt = threading.Event()                                   # one part failed or was cancelled: stop them all

        def feed(fr: Frames, q: queue.Queue, stop: threading.Event, k0: int):
            try:
                for k in range(k0, fr.count):
                    item = fr.get(k)
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=.2)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set():
                        break
            except Exception as e:                                 # noqa: BLE001 - handed to the consumer
                q.put(e)
            finally:
                fr.close()

        def open_cut(live, i, lo):
            a = starts[i] - half[i]
            b = ends[i] + (half[i + 1] if i + 1 < len(half) else 0)
            c = p.cuts[i]
            fr = Frames(c, folder / c.source, p, a - starts[i], b - starts[i], w, h, tmp, luts, cache, draft)
            q, stop = queue.Queue(maxsize=8), threading.Event()
            threading.Thread(target=feed, args=(fr, q, stop, max(lo - a, 0)), daemon=True).start()
            live[i] = (fr, q, stop)

        def pull(live, i):
            x = live[i][1].get(timeout=120)
            if isinstance(x, Exception):
                raise x
            return x

        caps = [words(c.text, "", font, w, h, True) if c.text else None for c in p.cuts]

        last = total - starts[-1] - (half[-1] if len(p.cuts) > 1 else 0)
        logo_n = min(int(logo.SECONDS * FPS), last) if p.logo and last >= LOGO_MIN_S * FPS else 0
        fade_n = int(min(.6 if logo_n else 1.0, total / FPS / 6) * FPS) if p.ending else 0

        dials = journey.readings(p, folder, starts, total, FPS, total - logo_n - 8 if logo_n else total)
        if dials:
            dials["high"] = any(c.text for c in p.cuts)               # captions run along the bottom

        def compose(n, i, img, other, prog):
            c = p.cuts[i]
            t = (n - starts[i]) / FPS
            x = layer(img, c, live_mode[i], t, kicks[n], w, h, strips[i])
            if other is not None:
                j = i - 1
                y = layer(other, p.cuts[j], live_mode[j], (n - starts[j]) / FPS, kicks[n], w, h, strips[j])
                x = transition(y, x, prog, c.transition)
            for j in ((i - 1, i) if other is not None else (i,)):
                if caps[j] is not None:
                    d = p.cuts[j].dur
                    x = draw(x, caps[j], (n - starts[j]) / FPS, min(d, 4.0))
            if dials is not None:
                x = journey.draw(x, dials, n, p.gauge, p.units)
            x = draw_glass(x, title, n / FPS - .15, title_s) if p.lettering == "glass" else draw(x, title, n / FPS - .15, title_s, True)
            if logo_n and n >= total - logo_n:
                x = logo.draw(x, (n - total + logo_n) / logo_n, *p.cuts[-1].mark)
            if fade_n and n >= total - fade_n:
                import cv2
                x = cv2.convertScaleAbs(x, alpha=float((total - 1 - n) / fade_n))
            return np.ascontiguousarray(x).tobytes()

        live_mode: dict[int, str] = {}
        strips: dict[int, tuple[int, int] | None] = {}
        joins = [starts[i] - half[i] for i in range(len(p.cuts))] + [total]     # where each cut first shows
        painted, work = [0], [total]
        lanes = lanes_for(w, h)
        enc: list[subprocess.Popen] = []

        def paint(first: int, last: int, path_of) -> None:
            """Compose cuts first..last. path_of(i) -> a file to start at cut i, or None to carry on with the one before."""
            live: dict[int, tuple[Frames, queue.Queue, threading.Event]] = {}
            try:
                _paint(live, first, last, path_of)
            except BaseException:
                halt.set()
                raise
            finally:
                for _, _, stop in live.values():
                    stop.set()

        def _paint(live, first, last, path_of) -> None:
            pending: list = []                                     # (future, encoder)
            mine = None
            todo = iter(range(max(first - (half[first] > 0), 0), last + 1))
            nxt = next(todo, None)
            i = first - 1
            for n in range(joins[first], joins[last + 1]):
                if halt.is_set() or cancel is not None and cancel.is_set():
                    raise Cancelled
                while nxt is not None and (len(live) < 3 or joins[nxt] <= n):    # keep two cuts warming up
                    open_cut(live, nxt, joins[first])
                    live_mode[nxt], strips[nxt] = live[nxt][0].mode, live[nxt][0].strip
                    nxt = next(todo, None)
                while i < last and n >= joins[i + 1]:
                    i += 1
                    path = path_of(i)
                    if path is not None:
                        mine = encoder(path)
                        enc.append(mine)
                a, b = starts[i] - half[i], starts[i] + half[i]
                other = pull(live, i - 1) if i and n < b else None
                prog = (n - a + .5) / max(b - a, 1)
                for j in [j for j in live if j < i and not (j == i - 1 and n < b)]:
                    live.pop(j)[2].set()
                pending.append((pool.submit(compose, n, i, pull(live, i), other, prog), mine))
                if len(pending) > 2 * workers:
                    f, to = pending.pop(0)
                    to.stdin.write(f.result())
                painted[0] += 1
                if painted[0] % 15 == 0:
                    progress(.97 * painted[0] / work[0], f"Cut {i + 1} of {len(p.cuts)}")
            for f, to in pending:
                to.stdin.write(f.result())

        def split(cuts: list[int], parts: int) -> list[tuple[int, int]]:
            """Runs of neighbouring cuts -> about `parts` stretches of similar length, parted at plain cuts where possible."""
            runs: list[list[int]] = []
            for i in cuts:
                if runs and runs[-1][-1] == i - 1:
                    runs[-1].append(i)
                else:
                    runs.append([i])
            size = lambda a: joins[a[-1] + 1] - joins[a[0]]
            while len(runs) < parts and len(big := max(runs, key=size)) > 1 and size(big) > 4 * FPS:
                mid = joins[big[0]] + size(big) / 2
                at = min(range(1, len(big)), key=lambda k: abs(joins[big[k]] - mid) + (FPS if half[big[k]] else 0))
                k = runs.index(big)
                runs[k:k + 1] = [big[:at], big[at:]]
            return [(a[0], a[-1]) for a in runs]

        def paint_all(stretches: list[tuple[int, int]], path_of) -> None:
            """Paint stretches side by side: each has its own decoders and encoder."""
            with ThreadPoolExecutor(lanes) as ex:
                jobs = [ex.submit(paint, a, b, path_of) for a, b in stretches]
                errors = [e for e in (j.exception() for j in jobs) if e is not None]
            if errors:                                             # the first real one, not the stops it caused
                raise next((e for e in errors if not isinstance(e, Cancelled)), errors[0])

        def finish_encoding() -> None:
            for e in enc:
                e.stdin.close()
            if any([e.wait() for e in enc]):
                raise BrokenPipeError

        def recipe(i: int) -> str:
            """Everything that decides how cut i looks on screen, its way in included."""
            lo, hi = joins[i], joins[i + 1]
            shown = [i - 1, i] if half[i] else [i]
            cuts = [{k: v for k, v in vars(p.cuts[j]).items() if k not in ("id", "why", "score", "locked", "volume")} for j in shown]
            files = [(folder / p.cuts[j].source).stat().st_mtime_ns for j in shown]
            over = (p.title, p.subtitle, font, p.lettering == "glass", title_s, p.cuts[0].head, lo) if title is not None and lo <= (title_s + .2) * FPS else None
            end = (total - lo, fade_n) if fade_n and hi > total - fade_n else None
            mark = (total - lo, logo_n) if logo_n and hi > total - logo_n else None
            return repr((str(folder), w, h, p.look, p.look_amount, p.auto_colour, font, half[i], [starts[j] - lo for j in shown], hi - lo, cuts, files, over, end, mark,
                         [round(float(k), 4) for k in kicks[lo:hi]],
                         (p.gauge, p.units, dials["high"], dials["top"], dials["seen"][lo:hi].round(3).tobytes(), dials["speed"][lo:hi].round(3).tobytes()) if dials is not None else None))

        try:
            if pieces:
                silent = tmp / "video.h264"
                keys = [recipe(i) for i in range(len(p.cuts))]
                have = {k: cache.pieces.get(k) for k in keys}
                new = [i for i, k in enumerate(keys) if have[k] is None and joins[i + 1] > joins[i]]
                work[0] = max(sum(joins[i + 1] - joins[i] for i in new), 1)
                paint_all(split(new, lanes) if new else [], lambda i: tmp / f"{i}.h264")
                finish_encoding()
                for i in new:
                    have[keys[i]] = (tmp / f"{i}.h264").read_bytes()
                cache.keep_pieces({k: v for k, v in have.items() if v})
                silent.write_bytes(b"".join(have[k] or b"" for k in keys))
            else:
                stretches = split([i for i in range(len(p.cuts)) if joins[i + 1] > joins[i]], lanes)
                files = {a: tmp / f"part{a}.mp4" for a, _ in stretches}
                paint_all(stretches, files.get)
                finish_encoding()
                silent = tmp / "video.txt"
                silent.write_text("".join(f"file '{f.name}'\n" for f in files.values()))
        except BrokenPipeError:
            errf.seek(0)
            raise RuntimeError(f"encoding failed: {errf.read().decode(errors='replace')[-800:]}") from None
        finally:
            for e in enc:
                if e.poll() is None:
                    e.kill()
                    e.wait()
            errf.close()
        progress(.98, "Mixing sound")
        wav = sound.result()
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.stem + ".part" + out.suffix)
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", *(["-r", str(FPS), "-f", "h264"] if pieces else ["-f", "concat"]), "-i", str(silent), "-i", str(wav), "-map", "0:v", "-map", "1:a",
                            "-c", "copy", "-movflags", "+faststart", str(part)], capture_output=True, text=True)
        if r.returncode:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"joining sound and picture failed: {r.stderr[-800:]}")
        part.replace(out)
    progress(1.0, "Done")
    return out


def render_still(p: Project, t: float, out: Path, res: int = 2160) -> Path:
    """The picture at t seconds into the reel as a photo: graded, levelled and framed, without words, gauges or logo."""
    from PIL import Image
    folder, (w, h) = Path(p.folder).expanduser(), p.size(res)
    starts, total = frame_plan(p)
    n = min(max(int(t * FPS), 0), total - 1)
    i = max(k for k, s in enumerate(starts) if s <= n)
    c = p.cuts[i]
    if not (folder / c.source).is_file():
        raise FileNotFoundError(f"{c.source} is no longer in {folder}")
    with tempfile.TemporaryDirectory(prefix="butterfly_") as td:
        tmp = Path(td)
        luts = {}
        if c.kind == "video":
            curve = info_of(folder / c.source)["colour"]["transfer"]
            if curve in HDR_TRANSFERS:
                luts[curve] = write_lut(tmp / f"{curve}.cube", curve)
        k = n - starts[i]
        fr = Frames(c, folder / c.source, p, k, k + 1, w, h, tmp, luts)
        try:
            x = layer(fr.get(0), c, fr.mode, k / FPS, 0.0, w, h, fr.strip)
        finally:
            fr.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x[:, :, ::-1]).save(out, quality=95, subsampling=0)
    return out


def _sound(p: Project, folder: Path, path: Path, cache: FrameCache | None = None) -> Path:
    """The finished mix as AAC; with a cache, kept for the next preview that sounds the same."""
    from scipy.io import wavfile
    key = repr((str(folder), p.music, p.clip_audio, p.ending,
                [(c.source, c.kind, c.start, c.dur, c.speed, c.ramp, c.transition, c.tdur, c.volume) for c in p.cuts]))
    if cache is not None and cache.sound and cache.sound[0] == key:
        path.write_bytes(cache.sound[1])
        return path
    wav = path.with_suffix(".wav")
    mix = mix_audio(p, folder, music_for(p))
    # AAC can overshoot: turn down by what it adds above -1 dB. Its noise substitution (PNS) is off because it makes every
    # player decode different peaks out of wind and snow.
    for _ in range(4):
        wavfile.write(wav, S.SR, mix)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "aac", "-aac_pns", "0", "-b:a", "256k", str(path)], check=True, capture_output=True)
        over = S.true_peak(S.load_audio(path)) / 10 ** (-1 / 20)
        if over <= 1:
            break
        mix = S.soften(mix, S.true_peak(mix) / over)
    if cache is not None:
        cache.sound = (key, path.read_bytes())
    return path
