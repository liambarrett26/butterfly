"""The director: turns scored footage into an edit with a shape.

1. The music gives a grid of cut lengths: long in quiet sections, short when it's loud.
2. The best, most varied moments are picked for those slots (select_moments).
3. They're ordered like a story: a striking opener, then time order, then a closing shot.
4. Each cut is fitted to its slot, graded, levelled, framed, and joined to the next one in a way
   that suits the style and the music.
"""

from __future__ import annotations

import copy
import math
import platform
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import config as C
from . import soundtrack as S
from .analyse import Clip
from .colour import HDR_TRANSFERS, photo_to_srgb, to_reel, write_lut
from . import logo
from .engine import camera, info_of, light, matrix, placement, source_span, source_times, words
from .looks import correct, measure
from .project import LETTERING, STYLES, Cut, Project
from .score import why
from .select_moments import Pick, candidates, fresh, moment, photo_candidate, select, shots, spare, window_score

TDUR = {"cut": 0.0, "fade": .55, "dip": .9, "flash": .4, "whip": .4, "whip_up": .4, "zoom": .45, "slide": .45, "leak": .8}
LINGER_S = 3.9
MAC = ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []
CONTRACTS = {"opening": .9, "min_cut": .75}


# ------------------------------------------------------------------ slots

def plan_slots(music: S.Music | None, length: float, pace: float) -> list[dict]:
    """Cut slots covering the reel: {'start', 'dur', 'section', 'energy', 'first'} on beats."""
    if music is None:
        n = max(1, round(length / (2.4 * pace)))
        return [{"start": i * length / n, "dur": length / n, "section": "main", "energy": .6, "first": i == 0} for i in range(n)]
    beats = [b for b in music.beats if b < length - 1e-3] + [length]
    if beats[0] > .05:
        beats = [0.0] + beats
    period = float(np.median(np.diff(beats[:-1]))) if len(beats) > 3 else length
    slots = []
    for s in music.sections:
        idx = [i for i, b in enumerate(beats[:-1]) if s["start"] - .02 <= b < s["end"] - .02]
        if not idx:
            continue
        target = (3.4 - 2.0 * s["energy"]) * pace                 # 2.8 s when quiet, 1.4 s when loud
        k = min((2, 4, 8), key=lambda k: abs(math.log(k * period / target)))
        i, j, m = idx[0], 0, idx[-1] + 1
        while i < m:
            step = k
            if s["energy"] >= .8 and k >= 4 and k / 2 * period >= CONTRACTS["min_cut"] and j % 5 in (2, 3):
                step = k // 2                                     # long, long, short-short, long
            if s["energy"] >= .8 and k == 2 and j % 5 == 0:
                step = 4                                          # let something breathe between fast cuts
            if not slots:
                step = max(step, math.ceil(2.9 / period))         # the opener carries the title
            e = min(i + step, m)
            if m - e < max(k // 2, 1):
                e = m
            slots.append({"start": beats[i], "dur": beats[e] - beats[i], "section": s["name"], "energy": s["energy"], "first": j == 0})
            i, j = e, j + 1
    if slots and slots[0]["start"] > 0:
        slots[0]["dur"] += slots[0]["start"]
        slots[0]["start"] = 0.0
    while len(slots) > 1 and slots[-1]["dur"] < 1.2:
        last = slots.pop()
        slots[-1]["dur"] += last["dur"]
    return slots


# ------------------------------------------------------------------ looking at frames

def closing(slots: list[dict], length: float) -> list[dict]:
    """Let the last shot linger, long enough for the logo to play over it."""
    want = min(LINGER_S, .25 * length)
    while len(slots) > 3 and slots[-1]["dur"] < want - .05:
        last = slots.pop()
        slots[-1] = {**slots[-1], "dur": slots[-1]["dur"] + last["dur"]}
    return slots


def sample(path: Path, times: list[float], width: int = 192) -> np.ndarray:
    """A few small frames as uint8 RGB [N, H, W, 3], in reel colours (HDR converted)."""
    import tempfile
    i = info_of(path)
    w, h = width, max(2, round(width * i["h"] / i["w"] / 2) * 2)
    with tempfile.TemporaryDirectory() as td:
        tr = i["colour"]["transfer"]
        luts = {tr: write_lut(Path(td) / "hdr.cube", tr)} if tr in HDR_TRANSFERS else {}
        vf = f"{to_reel(i['colour'], w, h, luts)},scale={w}:{h}:in_color_matrix=bt709:in_range=tv,format=rgb24"
        def grab(t, chip):                                         # half on the video chip, half on the cores: both are kept busy
            return subprocess.run(["ffmpeg", "-v", "error", *(MAC if chip else []), "-ss", f"{max(min(t, i['dur'] - .1), 0):.3f}", "-i", str(light(path)), "-frames:v", "1",
                                   "-vf", vf, "-f", "rawvideo", "-"], capture_output=True).stdout
        with ThreadPoolExecutor(8) as ex:
            out = [np.frombuffer(r, np.uint8).reshape(h, w, 3) for r in ex.map(grab, times, [k % 2 for k in range(len(times))]) if len(r) == w * h * 3]
    return np.stack(out) if out else np.zeros((0, h, w, 3), np.uint8)


def photo_sample(path: Path, width: int = 384) -> np.ndarray:
    from .photos import open_photo
    im = photo_to_srgb(open_photo(path)[0])
    im.thumbnail((width, width))
    return np.asarray(im)[None]


def salient(rgb: np.ndarray) -> tuple[float, float]:
    """Where the eye goes without a person detector: detail and colour that stand out, near the middle."""
    import cv2
    f = cv2.resize(rgb, (96, max(2, round(96 * rgb.shape[0] / rgb.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
    lab = cv2.cvtColor(f / 255, cv2.COLOR_RGB2LAB)
    diff = np.linalg.norm(cv2.GaussianBlur(lab, (0, 0), 2) - lab.mean((0, 1)), axis=2)
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    edge = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 3)), (0, 0), 3)
    h, w = g.shape
    y, x = np.mgrid[0:h, 0:w]
    centre = np.exp(-(((x / w - .5) / .38) ** 2 + ((y / h - .5) / .45) ** 2) / 2)
    s = (diff / (diff.max() + 1e-6) + edge / (edge.max() + 1e-6)) * centre
    s = np.clip(s - np.percentile(s, 70), 0, None) ** 2 + 1e-9
    return float((s * x).sum() / s.sum() / w), float((s * y).sum() / s.sum() / h)


def _warmest(x: np.ndarray) -> tuple[float, float]:
    """Underwater, colour-corrected (0..1 RGB): animals and people are warmer than the water around them; foam is not."""
    import cv2
    f = cv2.resize(x.astype(np.float32), (96, max(2, round(96 * x.shape[0] / x.shape[1]))), interpolation=cv2.INTER_AREA)
    warm = cv2.GaussianBlur(f[..., 0] - f[..., 1:].mean(2), (0, 0), 2.5)
    warm = warm - cv2.GaussianBlur(warm, (0, 0), 14)
    h, w = warm.shape
    y, x_ = np.mgrid[0:h, 0:w]
    warm = (warm - np.percentile(warm, 60)) * np.exp(-(((x_ / w - .5) / .5) ** 2 + ((y / h - .55) / .28) ** 2) / 2)
    s = np.clip(warm / (warm.max() + 1e-6) - .5, 0, None) ** 2 + 1e-9
    return float((s * x_).sum() / s.sum() / w), float((s * y).sum() / s.sum() / h)


def subject(rgb: np.ndarray, people=None, grade: dict | None = None) -> tuple[float, float]:
    """Centre of interest in 0..1: faces first, then bodies, then objects, then whatever stands out.

    grade: the cut's measured colour correction; things are easier to find with it applied."""
    if people is not None:
        faces, bodies = people.boxes(rgb)
        big = max((b[2] * b[3] for b in faces), default=0)
        faces = [b for b in faces if b[2] * b[3] > .25 * big]       # ignore passers-by behind a selfie
        for group in (faces, bodies):
            if group:
                a = np.array(group)
                wt = a[:, 2] * a[:, 3]
                return float((a[:, 0] * wt).sum() / wt.sum()), float((a[:, 1] * wt).sum() / wt.sum())
    if grade:
        fixed = correct(rgb / 255., grade)
        rgb = np.ascontiguousarray((np.clip(fixed, 0, 1) * 255).astype(np.uint8))
    if people is not None and hasattr(people, "things"):
        box = max(people.things(rgb), key=lambda b: b[2] * b[3], default=None)
        if box and box[2] < .6:
            return box[0], box[1]
    if grade and grade.get("water", 0) > .5:
        return _warmest(fixed)
    return salient(rgb)


def follow(seen: list, people=None, grade: dict | None = None) -> list:
    """[[t, x, y]] for the crop to keep in view. seen: [(t, rgb)]. Somebody found in some frames is followed through the
    others too: a skier far off is often missed for a moment, and the crop shouldn't wander off to the trees meanwhile."""
    if people is not None:
        found = [(t, f) for t, f in seen if any(people.boxes(f))]
        if len(found) * 3 >= len(seen):
            return [[t, *subject(f, people)] for t, f in found]
        far = [(t, max(b, key=lambda b: b[2] * b[3])) for t, f in seen if (b := far_off(f, people))]
        if len(far) * 3 >= len(seen):
            return [[t, b[0], b[1]] for t, b in far]
    return [[t, *subject(f, people, grade)] for t, f in seen]


def far_off(rgb: np.ndarray, people) -> list[tuple[float, float, float, float]]:
    """Bodies too small to be found in the whole picture: looked for in six overlapping parts of it. Boxes in 0..1."""
    h, w = rgb.shape[:2]
    tw, th, out = int(w * .4), int(h * .571), []
    for x0 in (0, int(w * .3), w - tw):
        for y0 in (0, h - th):
            for x, y, bw, bh in people.boxes(np.ascontiguousarray(rgb[y0:y0 + th, x0:x0 + tw]))[1]:
                out.append(((x * tw + x0) / w, (y * th + y0) / h, bw * tw / w, bh * th / h))
    return out


def smooth_path(pts: list, dur: float) -> list:
    """Subject samples -> a camera path that holds still, or glides once if the subject really moves."""
    if len(pts) < 2:
        return [[0.0, *map(float, pts[0][1:])]] if pts else []
    a = np.array(pts, float)
    med = np.median(a[:, 1:], axis=0)
    k = max(len(a) // 3, 1)
    p0, p1 = np.median(a[:k, 1:], axis=0), np.median(a[-k:, 1:], axis=0)
    if np.abs(p1 - p0)[0] < .10:
        return [[0.0, round(float(med[0]), 3), round(float(med[1]), 3)]]
    step = np.clip(p1 - p0, -.16 * dur, .16 * dur)                 # a calm pan at most
    mid = (p0 + p1) / 2
    return [[0.0, *np.round(mid - step / 2, 3).tolist()], [round(dur, 2), *np.round(mid + step / 2, 3).tolist()]]


# ------------------------------------------------------------------ finishing one cut

def tilt(c: Clip) -> np.ndarray | None:
    """How far the picture is turned from upright, degrees per DT step (+ = needs turning clockwise); None without gravity."""
    if "grav_x" not in c.feats:
        return None
    return np.degrees(np.unwrap(np.arctan2(c.feats["grav_x"], c.feats["grav_y"])))


def level(c: Clip, cut: Cut) -> tuple[float, list, int]:
    """(roll in degrees, its changes over the cut, quarter turns) that keep the horizon level, from the camera's gravity vector."""
    a = tilt(c)
    if a is None:
        return 0.0, [], 0
    t = np.arange(0, cut.dur + .1, .1)
    at = np.clip(source_times(cut, t) / C.DT, 0, len(a) - 1)
    idx = np.arange(len(a))
    flat = np.hypot(c.feats["grav_x"], c.feats["grav_y"])
    if np.interp(at, idx, flat).min() < .6:
        return 0.0, [], 0                                           # pointing up or down: there is no horizon
    a = np.interp(at, idx, gaussian_filter1d(a, C.LEVEL_SMOOTH_S / C.DT, mode="nearest"))
    mid = float(np.median(a))
    turn = 2 if abs((mid + 180) % 360 - 180) > 135 else 0
    base = mid - ((mid - 90 * turn + 180) % 360 - 180)              # upright, or exactly upside down
    a = a - base
    lo, hi = C.LEVEL_OFF_DEG
    worst = float(np.abs(a).max())
    if worst < C.LEVEL_MIN_DEG or worst > hi:
        return 0.0, [], turn
    a = C.LEVEL_SIGN * np.clip(a, -C.LEVEL_MAX_DEG, C.LEVEL_MAX_DEG) * np.clip((hi - worst) / (hi - lo), 0, 1)
    roll = round(float(a.mean()), 2)
    if np.ptp(a) < .8:
        return roll, [], turn
    return roll, [[round(float(x), 2), round(float(y) - roll, 2)] for x, y in zip(t[::2], a[::2])], turn


def _heads(rgb: np.ndarray, people) -> list[tuple[float, float, float, float]]:
    """Boxes (x0, y0, x1, y1 in 0..1) that a crop shouldn't cut: faces with their hair, and the tops of bodies."""
    faces, bodies = people.boxes(rgb)
    out = [(x - .6 * w, y - .9 * h, x + .6 * w, y + .6 * h) for x, y, w, h in faces if h > .03]
    return out + [(x - .3 * w, y - .5 * h, x + .3 * w, y - .25 * h) for x, y, w, h in bodies if h > .15]


def _lost(cut: Cut, heads: list, iw: int, ih: int, w: int, h: int) -> float:
    """Share of the heads' area that the cut's framing leaves outside the picture. heads: [(t, boxes)]."""
    gone = total = 0.0
    for t, boxes in heads:
        m = matrix(*camera(cut, iw, ih, t, 0.0, w, h), w, h)
        for x0, y0, x1, y1 in boxes:
            gx, gy = np.meshgrid(np.linspace(max(x0, 0), min(x1, 1), 6) * iw, np.linspace(max(y0, 0), min(y1, 1), 6) * ih)
            x, y = m @ np.stack([gx.ravel(), gy.ravel(), np.ones(36)])
            gone += float(((x < 0) | (x > w) | (y < 0) | (y > h)).mean())
            total += 1
    return gone / total if total else 0.0


def whole_faces(cut: Cut, seen: list, iw: int, ih: int, w: int, h: int) -> None:
    """Slide a still crop so that faces are whole: everyone if they fit, otherwise it would rather leave one out than cut
    through two. seen: [(t, faces)]. The main faces only, not passers-by."""
    if len(cut.focus) != 1 or not any(f for _, f in seen):
        return
    main = []
    for t, faces in seen:
        big = max((b[2] * b[3] for b in faces), default=0)
        main += [(t, (x - .55 * bw, y - .7 * bh, x + .55 * bw, y + .55 * bh), (bw * bh / big) ** .5) for x, y, bw, bh in faces if bw * bh > .25 * big]
    was = list(cut.focus[0])

    def cost(fx):
        cut.focus = [[was[0], fx, was[2]]]
        total = 0.0
        for t, box, weight in main:
            out = _lost(cut, [(t, [box])], iw, ih, w, h)
            total += weight * (out + 1.4 * out * (1 - out))            # half a face is worse than none
        return total / len(main)
    now = cost(was[1])
    best, x = min((cost(was[1] + d) + .15 * abs(d), was[1] + d) for d in np.arange(-.3, .31, .02)) if now > .05 else (now, was[1])
    cut.focus = [[was[0], round(float(np.clip(x, 0, 1)), 3), was[2]]] if best < now - .04 else [was]


def step_back(cut: Cut, seen: list, iw: int, ih: int, w: int, h: int) -> bool:
    """When two faces or more don't fit an upright crop, show more of the picture, as much as they need, over a soft
    surround. seen: [(t, faces)]. Close faces only: nobody minds a passer-by at the edge."""
    if cut.fit != "auto" or iw * h <= ih * w * 1.03:
        return False
    groups = []
    for t, faces in seen:
        big = max((b[2] * b[3] for b in faces), default=0)
        main = [(x - .6 * bw, y - .7 * bh, x + .6 * bw, y + .55 * bh) for x, y, bw, bh in faces if bw * bh > .3 * big and bh > .1]
        if len(main) > 1:
            groups.append((t, main))
    if len(groups) < max(.4 * sum(bool(f) for _, f in seen), 1):
        return False
    if max(_lost(cut, [(t, [b])], iw, ih, w, h) for t, main in groups for b in main) < .12:
        return False                                               # everybody is in already
    spans = [(t, max(min(b[0] for b in m), 0), min(max(b[2] for b in m), 1)) for t, m in groups]
    path = smooth_path([[t, (a + b) / 2, .5] for t, a, b in spans], cut.dur)
    centre = lambda t: float(np.interp(t, [q[0] for q in path], [q[1] for q in path]))
    need = 2 * max(max(centre(t) - a, b - centre(t)) for t, a, b in spans)
    shown = w / h * ih / iw                                        # share of the width a full-height crop shows
    cut.room = round(float(np.clip(shown / max(need, 1e-3), max(C.STEP_BACK_MOST, shown), .88)), 3)     # a sliver of a band looks like a mistake
    cut.focus, cut.roll, cut.sway, cut.move = path, 0.0, [], "none"
    return True


def keep_heads(cut: Cut, heads: list, iw: int, ih: int, w: int, h: int) -> None:
    """Ease off the slow zoom, then the levelling, when they would crop someone's head."""
    full = (cut.roll, cut.sway, cut.move)
    if not any(b for _, b in heads) or (not cut.roll and not cut.sway and cut.move == "none"):
        return
    cut.roll, cut.sway, cut.move = 0.0, [], "none"
    least = _lost(cut, heads, iw, ih, w, h) + .06
    for k, move in ((1, full[2]), (1, "none"), (.75, "none"), (.5, "none"), (.25, "none")):
        cut.roll, cut.sway, cut.move = round(full[0] * k, 2), [[t, round(a * k, 2)] for t, a in full[1]], move
        if _lost(cut, heads, iw, ih, w, h) <= least:
            return
    cut.roll, cut.sway = 0.0, []


def _who(rgb: np.ndarray, people) -> tuple[list, list]:
    """(faces, bodies), or whatever small thing stands out if nobody is found: a swimmer far off is no body to the detector."""
    faces, bodies = people.boxes(rgb)
    if not faces and not bodies and hasattr(people, "things"):
        bodies = [b for b in people.things(rgb) if b[2] * b[3] < .12]
    return faces, bodies


def _on_screen(cut: Cut, seen: list, iw: int, ih: int, w: int, h: int, mode: str) -> list[tuple]:
    """People as boxes (x0, y0, x1, y1) in the finished frame, 0..1. seen: [(t, (faces, bodies))]."""
    boxes = []
    for t, (faces, bodies) in seen:
        for x, y, bw, bh in faces + bodies:
            face = (x, y, bw, bh) in faces
            near, above = (.35, .7) if face else (.05, .05)        # hair and hats sit above the face that is found
            c = np.array([[x - bw * (.5 + near), y - bh * (.5 + above)], [x + bw * (.5 + near), y + bh * (.5 + near)]])
            if mode == "fill":
                m = matrix(*camera(cut, iw, ih, t, 0.0, w, h), w, h)
                (x0, x1), (y0, y1) = m @ np.stack([c[:, 0] * iw, c[:, 1] * ih, np.ones(2)])
            else:
                (x0, y0), (x1, y1) = (c - .5) * [iw, ih] + [w / 2, h / 2]
            x0, x1, y0, y1 = max(x0 / w, 0), min(x1 / w, 1), max(y0 / h, 0), min(y1 / h, 1)
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1, y1))
    return boxes


def title_height(p: Project, boxes: list, w: int, h: int) -> float:
    """Where the title leaves the people in the opening shot visible: the middle, or the nearest height that does."""
    font = LETTERING[p.lettering] or STYLES[p.style]["font"]
    block = words(p.title or "Title", p.subtitle, font, w, h, False, p.lettering == "glass")
    if not boxes or block is None:
        return .5
    _, a, x, _ = block
    x0, x1, tall = x / w, (x + a.shape[1]) / w, a.shape[0] / h / 2
    def cost(y):
        hit = sum(max(min(r, x1) - max(l, x0), 0) * max(min(b, y + tall) - max(t, y - tall), 0) / max((r - l) * (b - t), 1e-6) for l, t, r, b in boxes)
        return 4 * hit / len(boxes) + abs(y - .5)
    return float(min((y for y in np.arange(.14, .87, .02) if tall * .8 <= y <= 1 - tall * .8 or abs(y - .5) < .02), key=cost))


def sound_level(c: Clip, start: float, span: float) -> float:
    """Clip sound: up for laughter, cheering and voices on camera; down for wind."""
    lo, hi = int(start / C.DT), max(int((start + span) / C.DT), int(start / C.DT) + 1)
    top = lambda k: float(np.percentile(c.feats[k][lo:hi], 80)) if k in c.feats and len(c.feats[k][lo:hi]) else 0.0
    if max(top("ev_laughter"), top("ev_cheering")) > .3 or (top("ev_speech") > .6 and top("face_area") > C.FACE_LO):
        return 1.6
    if top("ev_wind") > .5:
        return .25
    return 1.0


def finish(cut: Cut, clip: Clip | None, p: Project, people=None) -> Cut:
    """Measure what the cut needs: colour, level, framing and sound. Safe to call again after an edit."""
    path = Path(p.folder) / cut.source
    if cut.kind == "photo":
        frames = photo_sample(path)
        cut.focus = [[0.0, *subject(frames[0], people)]] if len(frames) else []
        cut.grade, cut.room = measure(frames), 1.0
        if len(frames) and people is not None:
            w, h = p.size(1080)
            mode, dw, dh = placement(cut, frames[0].shape[1], frames[0].shape[0], w, h)
            move = cut.move
            if mode == "fill" and step_back(cut, [(0.0, people.boxes(np.ascontiguousarray(frames[0]))[0])], dw, dh, w, h):
                cut.move = move                                    # a still picture needs its slow drift
        return cut
    i, span = info_of(path), source_span(cut)
    w, h = p.size(1080)
    under = None
    if clip is not None and "underwater" in clip.feats:
        lo, hi = int(cut.start / C.DT), max(int((cut.start + span) / C.DT), int(cut.start / C.DT) + 1)
        under = float(clip.feats["underwater"][lo:hi].mean())
    if clip is not None:
        cut.roll, cut.sway, cut.turn = level(clip, cut)
        if under is not None and under > .6:
            cut.roll, cut.sway = 0.0, []                            # no horizon down there
        cut.volume = sound_level(clip, cut.start, span)
    mode, dw, dh = placement(cut, i["w"], i["h"], w, h)
    crops = mode == "fill" and (dw > w * 1.03 or dh > h * 1.03)
    check = people is not None and mode == "fill" and bool(cut.roll or cut.sway or cut.move != "none")
    n = min(max(4, int(cut.dur * 2)), 8) if crops or check else 3
    at = [(k + .5) / n for k in range(n)]
    frames = sample(path, [cut.start + a * span for a in at], 1280 if crops else 320 if check else 160)
    if not len(frames):
        return cut
    cut.grade = measure(frames, under)
    if cut.turn == 2:
        frames = frames[:, ::-1, ::-1]
    cut.room = 1.0
    if crops:
        cut.focus = smooth_path(follow([(a * cut.dur, np.ascontiguousarray(f)) for a, f in zip(at, frames)], people, cut.grade), cut.dur)
        if people is not None:
            faces = [(a * cut.dur, people.boxes(np.ascontiguousarray(f))[0]) for a, f in zip(at, frames)]
            whole_faces(cut, faces, dw, dh, w, h)
            step_back(cut, faces, dw, dh, w, h)
    if check:
        keep_heads(cut, [(a * cut.dur, _heads(np.ascontiguousarray(f), people)) for a, f in zip(at, frames)], dw, dh, w, h)
    cut.mark = []
    if p.logo and people is not None and p.cuts and cut is p.cuts[-1]:
        late = [.35, .5, .65, .8, .95]
        big = sample(path, [cut.start + a * span for a in late], 800)
        big = big[:, ::-1, ::-1] if cut.turn == 2 else big
        boxes = _on_screen(cut, [(a * cut.dur, _who(np.ascontiguousarray(f), people)) for a, f in zip(late, big)], dw, dh, w, h, mode)
        cut.mark = logo.place(w, h, boxes) if boxes else []
    cut.head = .5
    if people is not None and p.cuts and cut is p.cuts[0]:
        early = [min(x / max(cut.dur, .1), .95) for x in (.3, 1.2, 2.1, 3.0)]
        big = sample(path, [cut.start + a * span for a in early], 800)
        big = big[:, ::-1, ::-1] if cut.turn == 2 else big
        cut.head = title_height(p, _on_screen(cut, [(a * cut.dur, _who(np.ascontiguousarray(f), people)) for a, f in zip(early, big)], dw, dh, w, h, mode), w, h)
    return cut


# ------------------------------------------------------------------ the whole edit

def _fit_window(clip: Clip, centre: float, span: float, taken: list[tuple[float, float]], reach: float = 2.5,
                least: float = 0.0, still: bool = False) -> float | None:
    """Best start for `span` seconds of a clip near `centre`: high score (at least `least`), no bad moment, inside one shot.

    still: the picture has to last, so count how steady it is too."""
    if span > clip.duration - .1:
        return None
    lo_t, hi_t = 0.0, clip.duration
    for a, b in shots(clip) or []:
        a, b = a + C.SHOT_MARGIN_S * (a > 0), b - C.SHOT_MARGIN_S * (b < clip.duration)
        if a <= centre < b and b - a >= span:
            lo_t, hi_t = a, b
    first, last = max(lo_t, centre - span / 2 - reach), min(hi_t - span, centre - span / 2 + reach)
    best, best_s = -1.0, None
    for s in np.arange(max(first, 0), max(last, first) + 1e-6, C.DT):
        if s + span > clip.duration + 1e-6 or any(s < e and s + span > b for b, e in taken):
            continue
        lo, hi = int(round(s / C.DT)), max(int(round((s + span) / C.DT)), int(round(s / C.DT)) + 1)
        v = window_score(clip, lo, hi)
        if still and v > 0:
            v *= steady(clip, lo, hi)
        if v > max(best, least, 0):
            best, best_s = v, float(s)
    return best_s


def steady(c: Clip, lo: int, hi: int) -> float:
    """Can steps lo..hi be held as a closing shot? 1 = the same calm picture throughout; near 0 = the lens dips
    under water, the focus or the light goes, or the camera swings about."""
    f, s = c.feats, 1.0
    spread = lambda k: float(np.ptp(np.percentile(f[k][lo:hi], [4, 96])))
    drop = lambda x, a, b: 1 - .9 * float(np.clip((x - a) / (b - a), 0, 1))
    if "underwater" in f:
        s *= drop(spread("underwater"), .25, .7)
    for k, a, b in (("sharpness", .5, 1.0), ("luma", .25, .6)):
        if k in f:
            s *= drop(spread(k) / max(float(np.median(f[k][lo:hi])), 1e-6), a, b)
    if "camera_shake" in f:
        s *= drop(float(np.median(f["camera_shake"][lo:hi])), .08, .3)
    return s


def _spare(clips: list[Clip], near, span: float, taken: dict, k: int, n: int):
    """(clip, start, pick) for an unused moment, preferring good ones shot around the same time."""
    pool = [x for c in clips if c.kind == "video" for x in candidates(c, span) if x.dur >= span - .01]
    pool = [x for x in pool if not any(x.start < e and x.start + span > b for b, e in taken.get(x.clip.path.name, []))]
    pool = [x for x in pool if x.score >= .3 * near.score]            # better a longer last shot than a poor extra one
    if not pool or k == 0:
        return None, None, None
    gap = lambda x: abs((moment(x) - moment(near)).total_seconds())
    far = max(gap(x) for x in pool) or 1
    top = max(x.score for x in pool) or 1
    best = max(pool, key=lambda x: x.score / top - .6 * gap(x) / far)
    return best.clip, best.start, best


def _leftover(clips: list[Clip], near: Clip, d: float, taken: dict, rough: bool):
    """A free window for a slot nothing good fits whole: shorter if need be, from the same clip if it has one.
    rough: below the quality bar too, when the length matters more."""
    used = [Pick(c, a, b - a, 0.0, "") for c in clips for a, b in taken.get(c.path.name, [])]
    for usable in (True, False) if rough else (True,):
        for share in (1, .5):
            if d * share >= CONTRACTS["min_cut"] * 1.2:
                for where in ([near], clips):
                    if got := spare([c for c in where if c.kind == "video" and c.duration > d * share + .1], d * share, used, 1, usable):
                        return got[0]
    return None


def _quality(p, key: str) -> float:
    """Mean unweighted interest part over a pick."""
    c = p.clip
    if key not in c.raw:
        return 0.0
    if c.kind == "photo":
        return float(c.raw[key][0])
    lo = int(p.start / C.DT)
    return float(c.raw[key][lo:max(int((p.start + p.src_dur) / C.DT), lo + 1)].mean())


def _calm(c: Clip, start: float, span: float, chip: bool = True) -> float:
    """1 = the picture holds still; near 0 = it jumps (a wave over the lens, a sudden turn). Looks at the frames themselves,
    because the analysis samples too sparsely to see a splash of a third of a second."""
    w, h = 96, 54
    r = subprocess.run(["ffmpeg", "-v", "error", *(MAC if chip else []), "-ss", f"{start:.3f}", "-t", f"{span:.3f}", "-i", str(light(c.path)),
                        "-vf", f"fps=8,scale={w}:{h},format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
    x = np.frombuffer(r[: len(r) // (w * h * 3) * (w * h * 3)], np.uint8).reshape(-1, h, w, 3).astype(np.float32)
    if len(x) < 4:
        return 1.0
    jump = float(np.abs(np.diff(x, axis=0)).mean((1, 2, 3)).max())
    restless = float(np.median(np.abs(x - np.median(x, 0)).mean((1, 2, 3))))
    return (1 - .9 * float(np.clip((jump - 10) / 12, 0, 1))) * (1 - .5 * float(np.clip((restless - 12) / 14, 0, 1)))


def order(picks: list, linger: float = 0.0, clips: list[Clip] = (), seen: list = ()) -> list:
    """Time order, except a striking opener and a beautiful, steady shot to end on.

    linger: how long the closing shot has to last, in seconds. clips: where to look for one if it isn't among the picks;
    it then takes the place of the weakest pick. seen: moments of earlier takes, so that another take opens and ends differently."""
    picks = sorted(picks, key=lambda p: (moment(p), p.clip.path.name))
    if len(picks) < 5:
        return picks
    top = max(p.score for p in picks) or 1
    look = lambda p: (p.score / top + .55 * _quality(p, "aesthetic") + .35 * _quality(p, "colour") + .2 * _quality(p, "semantic")) * fresh(p, seen) ** 2
    videos = [p for p in picks if p.clip.kind == "video"] or picks
    opener = max(videos, key=look)
    rest = [p for p in picks if p is not opener]
    clear = lambda x, others: all(x.start + x.src_dur <= q.start or x.start >= q.start + q.src_dur for q in others if q.clip is x.clip)
    ends = []                                                      # (steadiness, pick): each moment at the length it has to last
    if linger:
        for x in [x for c in clips if c.kind == "video" for x in candidates(c, linger) if x.dur >= linger - .01]:
            s = steady(x.clip, int(round(x.start / C.DT)), int(round((x.start + linger) / C.DT)))
            if s > .5 and clear(x, [opener]) and sum(not clear(x, [p]) for p in rest) < 2:
                ends.append((s, x))
    ends = ends or [(0.0, p) for p in rest]
    # the last shot lingers: calm, good-looking, better still with people, and from late in the day if there's a choice
    first, last = moment(picks[0]), moment(picks[-1])
    late = lambda p: float(np.clip((moment(p) - first) / max(last - first, timedelta(seconds=1)), 0, 1))
    wet = lambda p: float(p.clip.feats["underwater"][int(p.start / C.DT):int((p.start + p.src_dur) / C.DT)].mean()) if "underwater" in p.clip.feats else 0.0
    again = lambda p: max(1 - abs(p.start - opener.start) / C.SAME_SCENE_S, 0) if p.clip is opener.clip else 0.0     # ending where it began
    worth = lambda e: 2 * e[0] + look(e[1]) - .5 * _quality(e[1], "action") + .25 * _quality(e[1], "faces") + .5 * late(e[1]) - .6 * wet(e[1]) - 1.2 * again(e[1])
    ends = sorted(ends, key=worth, reverse=True)
    if linger and ends[0][0]:
        looked, left = [], ends[:8]                                  # best first; a look at the frames can only lower a shot's worth,
        with ThreadPoolExecutor(3) as ex:                          # so stop once nothing left can beat the best one seen
            while left and (not looked or worth(left[0]) > max(map(worth, looked))):
                now, left = left[:3], left[3:]
                looked += [(s * k, x) for (s, x), k in zip(now, ex.map(lambda e: _calm(e[1].clip, e[1].start, linger, e is now[0]), now))]
        ends = sorted(looked, key=worth, reverse=True)
    close = ends[0][1]
    if not any(close is p for p in rest):
        rest = [p for p in rest if clear(close, [p])] if sum(not clear(close, [p]) for p in rest) else \
            [p for p in rest if p is not min(rest, key=lambda p: p.score)]
    return [opener] + [p for p in rest if p is not close] + [close]


GENERIC = re.compile(r"^(gopro|dcim|\d{3}gopro|videos?|movies|clips?|footage|downloads?|photos?|camera|media|tmp|temp|test.*|.*test|untitled.*|new folder.*|\d+)$", re.I)


def name_for(folder: Path, clips: list[Clip]) -> tuple[str, str]:
    """A title and a date line: the folder's name if it says something, else the month."""
    when = sorted(c.created for c in clips)
    a, b = when[0], when[-1]
    if a.date() == b.date():
        span = f"{a.day} {a:%B %Y}"
    elif (a.year, a.month) == (b.year, b.month):
        span = f"{a.day}–{b.day} {a:%B %Y}"
    elif a.year == b.year:
        span = f"{a:%B} – {b:%B %Y}"
    else:                                                          # years apart: a camera clock was wrong, or it isn't one trip
        span = f"{a:%Y} – {b:%Y}" if b.year - a.year == 1 and (b - a).days < 120 else ""
    name = re.sub(r"[_\-]+", " ", folder.name).strip()
    if GENERIC.match(name) or not re.search(r"[^\W\d_]{3}", name):
        return f"{a:%B %Y}", span if a.date() != b.date() else f"{a:%A} {a.day} {a:%B}"
    return (name.title() if name == name.lower() else name)[:48], span


def auto_style(clips: list[Clip]) -> str:
    """Match the style to the footage: fast and busy, mostly people, or scenery."""
    vids = [c for c in clips if c.kind == "video" and c.q is not None]
    if not vids:
        return "chill"
    good = lambda k: np.concatenate([c.feats[k][c.q > .3] for c in vids if k in c.feats] or [np.zeros(1)])
    speed, people = good("speed"), good("n_people")
    if speed.size > 1 and np.percentile(speed, 60) > 5:
        return "action"
    motion = good("camera_shake")
    if motion.size > 1 and np.median(motion) > .08:
        return "action"
    return "sunny" if people.size > 1 and (people > 0).mean() > .15 else "cinematic" if len(vids) >= 4 else "sunny"


def make(clips: list[Clip], folder: Path, *, length: float = 30.0, style: str = "auto", aspect: str = "16:9", music: dict | None = None,
         photos: str = "auto", title: str | None = None, diversity: float = C.DIVERSITY, slowmo: bool = True, keep: Project | None = None,
         people=None, seed: int = 0, progress=None, fill: bool = False, seen: list = ()) -> Project:
    """Scored clips -> a finished edit. keep: an earlier edit whose locked cuts must stay. fill: reach the length even
    if that takes weaker shots; otherwise the reel gets shorter when the good footage runs out.
    seen: moments of earlier takes (see select)."""
    progress = progress or (lambda share, msg: None)
    style = auto_style(clips) if style == "auto" else style
    st = STYLES[style]
    rng = np.random.default_rng([seed, 7])
    p = Project(str(folder), style=style, look=st["look"], aspect=aspect, length=length, punch=st["punch"])
    p.music.update({"vibe": st["vibe"], "seed": seed})
    p.music.update(music or {})
    p.title, p.subtitle = name_for(folder, clips)
    if title is not None:
        p.title, p.subtitle = title, p.subtitle if title else ""

    def grid(length):
        m = p.music
        if m["mode"] == "none":
            return None
        return S.grid(m["vibe"], length) if m["mode"] == "original" else S.analyse_song(Path(m["path"]).expanduser(), m["start"], length)

    progress(.05, "Listening to the music")
    pace, tries, wish = st["pace"], 0, length
    while True:                                                    # match the number of cuts to the good footage there is
        mus = grid(length)
        slots = closing(plan_slots(mus, length, pace), length)
        picks = select(clips, [s["dur"] for s in slots], diversity, photos, False, seen)
        if not picks and photos == "auto" and not any(c.kind == "video" for c in clips):
            photos = "only"                                        # a folder of photos makes a photo reel
            continue
        have = len(picks)
        if 2 <= tries and len(picks) < len(slots):                 # more of the same good scenes before a shorter reel
            more = spare(clips, float(np.median([s["dur"] for s in slots])), picks, len(slots) - len(picks), True)
            have += len(more)
            if have >= len(slots):
                picks = sorted([*picks, *more], key=lambda p: (p.clip.created, p.start))
        if (fill or not picks) and len(picks) < len(slots):
            want = len(slots) if fill else min(len(slots), 4)
            picks = sorted([*picks, *spare(clips, float(np.median([s["dur"] for s in slots])), picks, want - len(picks))], key=lambda p: (p.clip.created, p.start))
        if len(picks) >= len(slots) or tries >= 15:
            break
        if tries < 2:
            pace *= 1.35
        else:
            length = max(length * float(np.clip(have / len(slots), .75, .94)), 4.0)
        tries += 1
    if not picks:
        return p
    if len(picks) < len(slots):
        extra = sum(s["dur"] for s in slots[len(picks):])
        slots = slots[: len(picks)]
        length -= extra
    p.length = round(sum(s["dur"] for s in slots), 4)
    p.asked = float(wish) if p.length < .9 * wish else 0.0
    if p.music["mode"] == "original":
        p.music["bpm"] = float(mus.bpm)                            # later edits by hand keep this tempo
    picks = order(picks[: len(slots)], slots[-1]["dur"], clips, seen)

    locked = [copy.deepcopy(c) for c in (keep.cuts if keep else []) if c.locked]     # never touch the edit they come from
    by_name = {c.path.name: c for c in clips}
    taken: dict[str, list] = {}
    for c in locked:
        if c.kind == "video":
            taken.setdefault(c.source, []).append((c.start, c.start + source_span(c)))
    cuts: list[Cut] = []
    slow_left = C.SLOWMO_MAX_CUTS if slowmo else 0
    end, close_at = len(slots) - 1, None
    if end > 0 and picks[end].clip.kind == "video":                # the closing shot has to last: it gets its place first
        x, d = picks[end], slots[end]["dur"]
        others = taken.setdefault(x.clip.path.name, [])
        close_at = _fit_window(x.clip, x.start + x.src_dur / 2, d, others, still=True)
        if close_at is not None:
            others.append((close_at, close_at + d))
    for k, (slot, pk) in enumerate(zip(slots, picks)):
        c, d = pk.clip, slot["dur"]
        cut = Cut(c.path.name, 0.0, d, c.kind, score=round(float(pk.score), 3), why=pk.reasons)
        if c.kind == "photo":
            cut.move = ("in", "out", "left", "right")[k % 4]
            cuts.append(cut)
            continue
        if k == end and close_at is not None:
            cut.start, cut.why = round(close_at, 3), why(c, int(close_at / C.DT), int((close_at + d) / C.DT) + 1)
            cut.move = "in"
            cuts.append(cut)
            continue
        if slow_left and c.fps >= C.SLOWMO_MIN_FPS and (slot["energy"] < .6 or pk.score >= np.median([x.score for x in picks])):
            cut.speed = .5 if c.fps < 200 else .35
            slow_left -= 1
        centre = pk.start + pk.src_dur / 2
        others = taken.setdefault(c.path.name, [])
        for _ in range(5):
            s = _fit_window(c, centre, source_span(cut), others, least=C.WORTH_KEEPING * float(pk.score) if k else 0.0)
            if s is not None:
                break
            cut.speed = max(cut.speed * .8, .5 if c.fps >= 50 else .8)   # short of footage: ease the speed down a touch
        if s is None:                                             # no room left here: use the best spare moment nearby
            cut.speed = 1.0
            pk_clip = c
            c, s, pk = _spare(clips, pk, source_span(cut), taken, k, len(slots))
            if c is None and not cuts:                            # the opening shot: show it even if it isn't perfect
                lo = float(np.clip(centre - d / 2, 0, max(pk_clip.duration - .05 - d, 0)))
                if any(lo < e and lo + d > b for b, e in others) and (found := _leftover(clips, pk_clip, d, taken, True)):
                    pk, c, s, cut.dur = found, found.clip, found.start, found.dur
            if c is None and not cuts:
                c = by_name[cut.source]
                cut.speed = min(1.0, max((c.duration - .1) / d, .1))
                s, others = float(np.clip(centre - source_span(cut) / 2, 0, max(c.duration - .05 - source_span(cut), 0))), taken[c.path.name]
                pk = picks[k]
            elif c is None:
                found = None if k == 0 else _leftover(clips, picks[k].clip, d, taken, fill)
                if found is None:
                    _run_on(cuts[-1], d, by_name, taken)          # nothing left: the previous shot runs on, or the reel is shorter
                    continue
                pk, c, s, cut.dur = found, found.clip, found.start, found.dur
            cut.source, cut.score, others = c.path.name, round(float(pk.score), 3), taken.setdefault(c.path.name, [])
        cut.start = round(s, 3)
        others.append((s, s + source_span(cut)))
        cut.why = why(c, int(s / C.DT), int((s + source_span(cut)) / C.DT) + 1)
        still = c.feats.get("camera_shake")
        if still is not None:
            lo = int(s / C.DT)
            calm = float(np.median(still[lo:lo + max(int(cut.dur / C.DT), 1)])) < .04 and \
                float(np.median(c.feats["change"][lo:lo + max(int(cut.dur / C.DT), 1)])) < np.median(c.feats["change"]) * 1.1
            cut.move = ("in", "out")[k % 2] if calm and cut.dur > 1.6 else "none"
        cuts.append(cut)
    used = set()
    if len(locked) >= len(cuts):                                   # every lock is kept, even if the reel runs over its length
        cuts, locked = locked, []
    for old in locked:                                             # locked cuts return to where they were
        want = min([x.id for x in keep.cuts].index(old.id), len(cuts) - 1)
        j = min((i for i in range(len(cuts)) if i not in used), key=lambda i: abs(i - want))
        used.add(j)
        cuts[j] = old
    p.cuts = cuts = forwards(cuts)
    if abs(p.total - p.length) > .02:
        settle(p)
        p.length = round(p.total, 4)
    starts = np.concatenate([[0], np.cumsum([c.dur for c in cuts])[:-1]])
    join(p, [min(slots, key=lambda s: abs(s["start"] - t)) for t in starts], rng, by_name)
    progress(.3, "Grading and framing")
    done = [0]
    def one(cut):
        mine = (cut.roll, cut.sway, cut.turn, cut.volume) if cut.locked and cut.grade else None
        if not (folder / cut.source).is_file():                    # a locked cut whose clip has gone: marked in the app
            return cut
        out = finish(cut, by_name.get(cut.source), p, people)      # Vision makes a new request each time, so threads can share it
        if mine:
            cut.roll, cut.sway, cut.turn, cut.volume = mine        # a locked cut stays as it was left
        done[0] += 1
        progress(.3 + .7 * done[0] / len(cuts), "Grading and framing")
        return out
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, cuts))
    if style == "action" and quick(p, folder) >= .4:
        p.gauge = "speed"
    return p


def _run_on(c: Cut, more: float, by_name: dict, taken: dict) -> None:
    """Hold a cut for `more` seconds longer, if its clip goes on that long and the reel doesn't use that part elsewhere."""
    if c.dur + more > 6.5:
        return
    if c.kind == "video":
        a, b = c.start + source_span(c) - .01, c.start + source_span(Cut(c.source, c.start, c.dur + more, speed=c.speed, ramp=c.ramp))
        if b > by_name[c.source].duration - .1 or any(s < b and e > a + .02 for s, e in taken.get(c.source, [])):
            return
        taken.setdefault(c.source, []).append((a, b))
    c.dur += more


def forwards(cuts: list[Cut]) -> list[Cut]:
    """Neighbouring cuts from one clip play in the order they were filmed. The opener, the last shot and locked cuts stay put."""
    out, i = list(cuts), 1
    while i < len(out) - 1:
        j = i
        while j < len(out) - 1 and out[j].source == out[i].source and out[j].kind == "video" and not out[j].locked:
            j += 1
        out[i:j] = sorted(out[i:j], key=lambda c: c.start)
        i = max(j, i + 1)
    return out


def settle(p: Project) -> None:
    """Put the joins back on the beat after the reel's length changed, by shortening cuts a touch. Locked cuts keep their length."""
    from .engine import music_for
    mus = music_for(p, synth=False)
    if mus is None:
        return
    beats, t = np.array(mus.beats), 0.0
    for c in p.cuts[:-1]:
        if not c.locked:
            ok = beats[(beats > t + CONTRACTS["min_cut"] * .6) & (beats <= t + c.dur + .04)]
            c.dur = float(ok[-1]) - t if len(ok) else c.dur
        t += c.dur


def quick(p: Project, folder: Path, kmh: float = 20) -> float:
    """Share of the reel's cuts where GPS says the camera was really moving."""
    from .journey import track
    n = 0
    for c in p.cuts:
        tr = track(Path(folder) / c.source) if c.kind == "video" else None
        if tr is not None:
            m = (tr["t"] >= c.start) & (tr["t"] <= c.start + source_span(c)) & (tr["ok"] > 0)
            n += bool(m.any() and tr["speed"][m].max() * 3.6 > kmh)
    return n / max(len(p.cuts), 1)


def join(p: Project, slots: list[dict], rng, by_name: dict) -> None:
    """Choose transitions and speed ramps for a style, in step with the music's sections."""
    st, busy = STYLES[p.style], 0
    cuts = p.cuts
    for i, (c, slot) in enumerate(zip(cuts, slots)):
        if i == 0:
            continue
        if c.locked and c.transition != "cut":                     # joined by hand
            busy = c.transition not in ("cut", "fade")
            continue
        prev = cuts[i - 1]
        big = slot["first"]
        kind = st["big"][int(rng.integers(len(st["big"])))] if big else st["small"][int(rng.integers(len(st["small"])))]
        if not big and busy:
            kind = "cut"                                            # never two flourishes in a row
        t = TDUR[kind] * (1.4 if p.style == "calm" else 1)
        if t and min(c.dur, prev.dur) < 1.0 and not big:
            kind, t = "cut", 0.0
        c.transition, c.tdur = kind, round(min(t, .6 * min(c.dur, prev.dur)), 3)
        busy = kind not in ("cut", "fade")
        if kind in ("whip", "whip_up", "zoom", "flash") and rng.random() < st["ramps"] * 1.6:
            _ramp(prev, "out", by_name, cuts)
            _ramp(c, "in", by_name, cuts)


def _ramp(c: Cut, kind: str, by_name: dict, cuts: list[Cut] = ()) -> None:
    """Add a speed ramp if the clip has usable footage for it; otherwise leave the cut alone."""
    clip = by_name.get(c.source)
    if c.kind != "video" or c.locked or clip is None or c.ramp != "none" or c.dur < 1.3 or c.speed < .95:
        return
    span0 = source_span(c)
    c.ramp = kind
    extra = source_span(c) - span0
    s = c.start - extra if kind == "in" else c.start              # the original moment stays at normal speed
    e = s + span0 + extra
    if s < 0 or e > clip.duration - .05 or any(o is not c and o.source == c.source and s < o.start + source_span(o) and e > o.start for o in cuts):
        c.ramp = "none"
        return
    lo, hi = int(s / C.DT), int((s + span0 + extra) / C.DT)
    if float(np.percentile(clip.q[lo:hi], 5)) < C.GATES["window_min_q"]:
        c.ramp = "none"
        return
    c.start = round(s, 3)


def moments(clips: list[Clip], L: float = 2.5) -> list[dict]:
    """Every usable moment, in time order: the pool the editor offers for swaps. A clip with none still offers its best, marked weak."""
    out, weak = [], set()
    for c in clips:
        if c.kind == "video":
            found = candidates(c, L)
            if not found:
                found = spare([c], L, [], 1)
                weak |= {id(p) for p in found}
            out += [(p, p.start) for p in found]
        elif c.kind == "photo":
            p = photo_candidate(c, L)
            out += [(p, 0.0)] if p else []
    out.sort(key=lambda x: (x[0].clip.created + timedelta(seconds=x[1]), x[0].clip.path.name))
    return [{"source": p.clip.path.name, "start": round(float(s), 2), "dur": round(float(min(L, p.clip.duration or L)), 2), "kind": p.clip.kind,
             "score": round(float(p.score), 3), "why": p.reasons, "length": round(p.clip.duration, 2), "weak": id(p) in weak} for p, s in out]


def snap(p: Project, changed: set[str] | None = None) -> None:
    """Move cut points to the nearest beat after an edit.

    Without `changed` the reel keeps its total length and the last cut takes up the slack. changed: ids of the cuts that were touched. The others only follow the beat as it shifts a little under them;
    one that was deliberately placed off the beat stays there."""
    if p.music["mode"] == "none" or len(p.cuts) < 2:
        return
    from .engine import music_for
    beats = np.array(music_for(p, synth=False).beats)
    total, t = p.total, 0.0
    ends = np.cumsum([c.dur for c in p.cuts])[:-1]
    left = len(ends)
    for c, e in zip(p.cuts, ends):
        left -= 1
        ok = beats[(beats >= t + CONTRACTS["min_cut"] * .6) & (beats <= total - .5 * (left + 1))]
        b = float(ok[np.argmin(np.abs(ok - e))]) if len(ok) else float(e)
        want = t + c.dur if changed is not None else float(e)
        if changed is not None and len(ok):
            b = float(ok[np.argmin(np.abs(ok - want))])
        if abs(b - want) > (.6 if changed is None or c.id in changed else .15):
            b = want
        c.dur = max(b - t, .25)                            # never a cut too short to show
        t += c.dur
    if changed is None:
        p.cuts[-1].dur = max(total - t, .5)
