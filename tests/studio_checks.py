"""Checks for the edit itself: soundtracks, the director, the compositor and the app. No network, no models."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import http.client
import json
import re
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from butterfly import director, engine, gpmf, journey, logo, looks, proxies, search, soundtrack, stills, wings
from butterfly.cli import score_folder
from butterfly.photos import analyse_photo
from butterfly.app import Studio, serve
from butterfly.project import ASPECTS, RAMPS, STYLES, TRANSITIONS, Cut, Project

QUIET = {"mode": "none"}


def refused(f, *a) -> bool:
    try:
        f(*a)
    except ValueError:
        return True
    return False


def run(*a) -> bytes:
    return subprocess.run(a, check=True, capture_output=True).stdout


def read(path: Path, w: int = 64, h: int = 36) -> np.ndarray:
    raw = run("ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=area,format=yuv420p", "-f", "rawvideo", "-")
    y = np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:, :h].astype(float)       # luma as stored: no conversion to trust
    return np.clip((y - 16) * 255 / 219, 0, 255)


def soundtrack_checks() -> dict:
    ok_grid, ok_sound = [], []
    for vibe in soundtrack.VIBES:
        for length in (8.0, 30.0, 61.3):
            g = soundtrack.grid(vibe, length)
            ok_grid.append(np.all(np.diff(g.beats) > .2) and g.beats[-1] <= length + 1e-6 and abs(g.sections[-1]["end"] - length) < .05
                           and all(abs(a["end"] - b["start"]) < 1e-6 for a, b in zip(g.sections, g.sections[1:])))
    for vibe in ("sunny", "calm"):
        m = soundtrack.compose(vibe, 9.0, seed=3)
        rms = float(np.sqrt(np.mean(m.audio ** 2)))
        ok_sound.append(abs(len(m.audio) - 9 * soundtrack.SR) <= 2 and np.isfinite(m.audio).all() and np.abs(m.audio).max() <= 1 and rms > .02
                        and np.allclose(m.beats, soundtrack.grid(vibe, 9.0).beats))
    t = np.arange(20 * soundtrack.SR) / soundtrack.SR
    clicks = (np.sin(2 * np.pi * 900 * t) * np.exp(-((t - .1) % .5) * 60)).astype(np.float32)
    beats = np.asarray(soundtrack.track_beats(clicks)[0])
    return {
        "soundtrack: beat grid and sections cover any length": all(ok_grid),
        "soundtrack: original music has the exact length, no clipping, beats where planned": all(ok_sound),
        "soundtrack: beats found in a 120 bpm click track": abs(float(np.median(np.diff(beats))) - .5) < .02,
    }


def project_checks() -> dict:
    p = Project("/x", [Cut("a.mp4", 1.5, 2.0, text="hé"), Cut("b.jpg", kind="photo")], title="T")
    good = p.to_dict()
    def bad(**k):
        return refused(Project.from_dict, {**good, "cuts": [{**good["cuts"][0], **k}]})
    return {
        "project: saved and loaded unchanged": Project.from_dict(json.loads(json.dumps(good))).to_dict() == good,
        "project: bad values and paths outside the folder refused": bad(source="../a.mp4") and bad(source="/etc/passwd") and bad(source=".x.mp4")
            and bad(transition="explode") and bad(dur=float("nan")) and refused(Project.from_dict, {**good, "aspect": "2:1"}),
    }


def engine_checks(tmp: Path) -> dict:
    """A clip whose brightness is its clock (20 + 20 per second) shows exactly which source moment is on screen."""
    clock, white, tall = tmp / "clock.mp4", tmp / "white.mp4", tmp / "tall.jpg"
    enc = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-y"]
    run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=160x90:r=30:d=10,format=gray,geq=lum='20+20*T'", "-f", "lavfi", "-i", "sine=d=10",
        "-vf", "scale=out_range=tv", *enc, str(clock))
    run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=320x180:r=30:d=6", *enc, str(white))
    cv2.imwrite(str(tall), np.full((400, 200, 3), 200, np.uint8))

    def render(cuts, res=90, **k) -> np.ndarray:
        p = Project(str(tmp), cuts, look="natural", look_amount=0, auto_colour=False, ending=False, **{"logo": False, "music": dict(QUIET), **k})
        p.music = {**Project("").music, **p.music}
        out = tmp / "out.mp4"
        engine.render_project(p, out, res)
        render.size = run("ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(out)).decode().strip()
        return read(out)

    def clock_of(frames):
        return (frames.mean((1, 2)) - 20) / 20

    x = clock_of(render([Cut("clock.mp4", 1, 2), Cut("clock.mp4", 2, 2, speed=2), Cut("clock.mp4", 1, 2, speed=.5)]))
    err = [abs(x[15] - 1.5), abs(x[75] - 3.0), abs(x[150] - 1.5)]
    ramps_ok = True
    for r in RAMPS:
        c = Cut("clock.mp4", 1, 2, ramp=r)
        y = clock_of(render([c]))
        ramps_ok &= len(y) == 60 and np.diff(y).min() > -.06 and abs(y[-1] - engine.source_times(c, np.array([59 / 30]))[0]) < .2
    joins_ok = True
    for t in TRANSITIONS:
        y = render([Cut("clock.mp4", 1, 1.2), Cut("white.mp4", 1, 1.2, transition=t, tdur=.4)])
        m = y.mean((1, 2))
        joins_ok &= len(y) == 72 and abs(clock_of(y[10:11])[0] - 1.33) < .15 and m[-5] > 235
    sizes = {}
    for a in ASPECTS:
        render([Cut("clock.mp4", 1, .4)], 180, aspect=a)
        sizes[a] = render.size.replace(",", "x")
    tilted = render([Cut("white.mp4", 0, .5, roll=9, fit="fill")])
    photo = render([Cut("tall.jpg", 0, 1, "photo", move="in")])
    words = render([Cut("clock.mp4", 0, 3)], 180, title="HELLO")
    plain = render([Cut("clock.mp4", 0, 3)], 180)
    ok = {
        f"engine: every frame comes from the right source moment (worst {max(err):.2f} s)": max(err) < .12,
        "engine: speed ramps never run backwards and end where planned": ramps_ok,
        "engine: every transition keeps the length and lands on the next cut": joins_ok,
        "engine: sizes for each format": sizes == {"16:9": "320x180", "9:16": "180x320", "1:1": "180x180", "4:5": "180x224"} or sizes,
        "engine: levelling a horizon leaves no black corners": tilted[:, [0, 0, -1, -1], [0, -1, 0, -1]].min() > 225,
        "engine: a tall photo gets a filled background": photo[15, 18, 32] > 185 and photo[15, 18, 2] > 30,
        "engine: the title appears": np.abs(words[45] - plain[45]).max() > 60,
    }
    many = [Cut("clock.mp4", .5 + i, .8, transition="fade" if i % 3 == 1 else "cut", tdur=.3) for i in range(8)]
    lanes_for, shown = engine.lanes_for, {}
    try:
        for n in (1, 3):
            engine.lanes_for = lambda w, h, n=n: n
            shown[n] = render(many)
    finally:
        engine.lanes_for = lanes_for
    ok["engine: painting in three stretches at once gives the same reel"] = shown[1].shape == shown[3].shape and np.abs(shown[1] - shown[3]).max() < 6 or float(np.abs(shown[1] - shown[3]).max())
    bare, marked = render([Cut("clock.mp4", 1, 1), Cut("clock.mp4", 5, 3)], 180), render([Cut("clock.mp4", 1, 1), Cut("clock.mp4", 5, 3)], 180, logo=True)
    off = np.abs(marked - bare).max((1, 2))
    ok["logo: glass over the closing shot only, same length"] = len(bare) == len(marked) and off[:29].max() < 6 and off[75] > 25
    spot = np.zeros((600, 800), np.float32)
    spot[200:400, 300:500] = 1
    from cv2 import GaussianBlur
    ok["logo: the quick wide blur matches the real one"] = np.abs(logo._blur(spot, 40) - GaussianBlur(spot, (0, 0), 40)).max() < .02
    letters, wings = logo.strokes(.1)[0], logo.strokes(.47)[0]
    spans = lambda lines: (min(p[:, 0].min() for p, _ in lines), max(p[:, 0].max() for p, _ in lines))
    ok["logo: L and B end as one butterfly, the same on both sides"] = len(letters) == 4 and len(wings) == 6 and abs(sum(spans(wings))) < .03
    gray = np.random.default_rng(0).uniform(.3, .7, (4, 40, 40, 3)).astype(np.float32)
    blue = np.clip(gray * [.35, 1.0, 1.1], 0, 1)
    cast = looks.correct(blue, looks.measure((blue * 255).astype(np.uint8), 1.0)).mean((0, 1, 2))
    from datetime import datetime
    from butterfly import score as scoring
    from butterfly.analyse import Clip
    walk = Clip(Path("a.mp4"), 20.0, datetime(2026, 1, 1), False, 30.0, feats={"semantic": np.full(200, .2), "eventful": np.r_[np.full(100, -.02), np.full(100, .05)]})
    scoring.compute([walk])
    ok["score: something happening beats standing around"] = walk.score[120:180].mean() > 1.5 * walk.score[20:80].mean()
    from butterfly.vision import covered
    scene = np.random.default_rng(2).integers(60, 255, (1, 270, 480, 3)).astype(np.uint8)
    door = scene.copy()
    door[:, :, :300] = 10
    share = [float(covered(x)[0]) for x in (scene, door, door * 0)]
    ok["vision: something black in front of the lens is measured, plain darkness isn't"] = share[0] < .02 and share[1] > .5 and share[2] == 0 or share
    sweep = lambda usual: Clip(Path("b.mp4"), 20.0, datetime(2026, 1, 1), False, 30.0, feats={"semantic": np.full(200, .2), "covered": np.r_[np.full(120, usual), np.full(30, .6), np.full(50, usual)]})
    hall, night = sweep(0.0), sweep(.55)
    scoring.compute([hall, night])
    ok["score: a covered lens is never picked, a night scene may be"] = bool(hall.q[125:145].max() < .3 and night.q[125:145].min() > .9)
    ok["looks: underwater blue cast is reduced"] = cast[0] / cast[2] > 1.25 * (.35 / 1.1)
    hill = np.empty((1, 90, 160, 3))
    hill[:] = [.52, .53, .55]                                    # snow the way a camera meters it: grey
    hill[:, 60:] = [.34, .40, .52]                               # …blue in the shade
    hill[:, :20] = [.10, .22, .50]                               # a deep sky
    hill[:, 40:50, 70:80] = .03                                  # a skier in black
    hill += np.random.default_rng(1).normal(0, .012, hill.shape)
    hill = np.clip(hill, 0, 1)
    done = looks.grade(hill, looks.measure((hill * 255).astype(np.uint8), 0.0), "sunny", 1.0)[0]
    sun, shade = done[25:38].mean((0, 1)), done[65:].mean((0, 1))
    ok["looks: grey snow turns white, keeps blue shade and isn't blown out"] = bool(sun.min() > .80 and np.ptp(sun) < .05 and shade[2] - shade[0] > .08 and (done.min(-1) > .985).mean() < .01) or (sun.round(2).tolist(), shade.round(2).tolist())
    ramp = np.linspace(0, 1, 256)[:, None].repeat(3, 1)
    dark = lambda g: float((looks.grade(ramp, g, "vivid", 1.0) @ looks.LUMA < 8 / 255).mean())
    ok["looks: a contrasty clip gets less extra contrast"] = dark({"lo": 0.0, "hi": 1.0, "med": .5, "wb": [1, 1, 1]}) < .6 * float((looks.style(ramp, "vivid") @ looks.LUMA < 8 / 255).mean())
    # wind and snow: the encoded sound stays under -1 dB, and every player decodes the same thing
    loud, real = soundtrack.master(np.random.default_rng(4).normal(0, .25, (8 * soundtrack.SR, 2))), engine.mix_audio
    engine.mix_audio = lambda *a: loud
    try:
        aac = engine._sound(Project(folder=str(tmp), cuts=[]), tmp, tmp / "gusts.m4a")
    finally:
        engine.mix_audio = real
    plain = np.frombuffer(run("ffmpeg", "-v", "error", "-i", str(aac), "-f", "f32le", "-"), np.float32).reshape(-1, 2)
    again = soundtrack.load_audio(aac)
    n, k = min(len(plain), len(again)), soundtrack.SR // 10
    ok["engine: windy sound stays under -1 dB once encoded, and decodes the same every time"] = bool(soundtrack.true_peak(plain) < 10 ** (-.95 / 20) and np.abs(plain[k:n] - again[k:n]).max() < 1e-3)
    return ok


def preview_checks(tmp: Path) -> dict:
    """Previews reuse finished cuts and read small copies of big clips. Neither may change the picture."""
    folder = tmp / "big"
    folder.mkdir()
    shutil.copy(tmp / "clock.mp4", folder / "clock.mp4")
    shutil.copy(tmp / "white.mp4", folder / "white.mp4")
    p = Project(str(folder), [Cut("clock.mp4", 1, 1), Cut("white.mp4", 1, 1, transition="whip", tdur=.4), Cut("clock.mp4", 4, 1, transition="fade", tdur=.4),
                              Cut("clock.mp4", 6, 1, speed=2)], title="Hi", logo=False)
    p.music["mode"] = "none"
    cache, made, real = engine.FrameCache(), [], engine.Frames

    def draft(name, c=None) -> np.ndarray:
        engine.render_project(p, tmp / name, 180, draft=True, cache=c)
        return read(tmp / name)

    class Counted(real):
        def __init__(self, c, *a, **k):
            made.append(c.start)
            super().__init__(c, *a, **k)

    engine.Frames = Counted
    try:
        first = draft("a.mp4", cache)
        made.clear()
        same = draft("a.mp4", cache)
        idle = not made
        p.cuts[3].start = 7
        edited, touched = draft("b.mp4", cache), sorted(made)
    finally:
        engine.Frames = real
    fresh = draft("c.mp4")
    # 1440p, with a frame dropped here and there, like a phone's variable frame rate
    run("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=2560x1440:r=30:d=4", "-vf", "select='mod(n,7)'", "-fps_mode", "vfr", "-c:v", "libx264",
        "-preset", "ultrafast", str(folder / "moving.mp4"))
    p.cuts, p.title = [Cut("moving.mp4", 1, 1), Cut("white.mp4", 1, .5), Cut("moving.mp4", 2.2, 1, speed=.5)], ""
    full = draft("d.mp4")
    work = proxies.Proxies(lambda: False)
    work.start(folder, [folder / "moving.mp4", folder / "white.mp4"])
    end = time.time() + 30
    while not engine.LIGHT and time.time() < end:
        time.sleep(.1)
    small = dict(engine.LIGHT)
    copies = draft("e.mp4")
    work.stop()
    engine.LIGHT.clear()
    gap = lambda k: np.abs(copies[2 + k:28 + k] - full[2:28]).mean()          # k frames early or late
    return {
        "preview: nothing repainted when nothing changed": idle and np.array_equal(first, same),
        "preview: one changed cut repaints only itself": touched == [7] and len(edited) == 120,
        "preview: kept cuts look like a full render": np.abs(edited - fresh).mean((1, 2)).max() < 4,
        "preview: small copies only for big clips, and they show the same moments": list(small) == [str(folder / "moving.mp4")]
            and len(copies) == len(full) and gap(0) < .5 * min(gap(-1), gap(1)),
    }


def director_checks(clips, folder: Path) -> dict:
    full, beat, apart, inside, safe, kept = [], [], [], [], [], True
    for style in STYLES:
        p = director.make(clips, folder, length=12, style=style, aspect="9:16" if style == "action" else "16:9")
        full.append(abs(p.total - 12) < .05 or p.total < 12 and len(p.cuts) > 3)
        beats = np.array(soundtrack.grid(p.music["vibe"], p.length).beats)
        ends = np.cumsum([c.dur for c in p.cuts])[:-1]
        beat.append(all(np.abs(beats - e).min() < .03 for e in ends))
        spans = {}
        for c in p.cuts:
            spans.setdefault(c.source, []).append((c.start, c.start + engine.source_span(c)))
        for src, s in spans.items():
            s.sort()
            apart.append(all(a[1] <= b[0] + .02 for a, b in zip(s, s[1:])))
            inside.append(s[0][0] >= 0 and s[-1][1] <= engine.info_of(folder / src)["dur"] + .02)
        safe.append(not any(c.source == "GX010061.MP4" and c.start < 26.5 and c.start + engine.source_span(c) > 23.2 for c in p.cuts))
    for c in p.cuts[:2]:
        c.locked = True
    ids = [c.id for c in p.cuts[:2]]
    q = director.make(clips, folder, length=12, style="sunny", keep=p)
    kept = set(ids) <= {c.id for c in q.cuts}
    q.cuts[0].dur += .31
    total = q.total
    director.snap(q)
    ids2 = {"roll": 5.0, "volume": 0.0, "dur": 1.3, "transition": "whip", "tdur": .4}
    lk = copy.deepcopy(q)
    lk.cuts[2].locked = True
    vars(lk.cuts[2]).update(ids2)
    before_keep = lk.to_dict()
    held = next(c for c in director.make(clips, folder, length=12, style="chill", keep=lk).cuts if c.id == lk.cuts[2].id)
    stays = all(getattr(held, k) == v for k, v in ids2.items()) and lk.to_dict() == before_keep
    allk = copy.deepcopy(far := director.make(clips, folder, length=60, style="calm"))
    for c in allk.cuts:
        c.locked = True
    tight = director.make(clips, folder, length=10, style="sunny", keep=allk)
    everyone = [c.id for c in tight.cuts] == [c.id for c in allk.cuts] and abs(tight.total - tight.length) < .02
    first = director.make(clips, folder, length=6, style="sunny")
    spans = [(c.source, c.start, engine.source_span(c)) for c in first.cuts]
    again = director.make(clips, folder, length=6, style="sunny", seen=spans)
    fresh = sum(all(c.source != n or c.start >= a + d or c.start + engine.source_span(c) <= a for n, a, d in spans) for c in again.cuts)
    runs = [(a, b) for a, b in zip(far.cuts[1:-1], far.cuts[2:-1]) if a.source == b.source]
    onward = all(a.start < b.start for a, b in runs)
    for x in (far, director.make(clips, folder, length=45, style="sunny", fill=True)):
        for a in x.cuts:
            for b in x.cuts:
                if a is not b and a.source == b.source:
                    apart.append(min(a.start + engine.source_span(a), b.start + engine.source_span(b)) - max(a.start, b.start) < .3)
    someone = type("P", (), {"boxes": lambda self, rgb: ([], [(.5, .55, .3, .3)])})()
    low = director.title_height(Project(str(folder), [Cut("x")], title="Trip", subtitle="today"), director._on_screen(Cut("x", fit="fit"), [(0, someone.boxes(None))], 1280, 720, 1280, 720, "fit"), 1280, 720)
    two = Cut("x", dur=2, focus=[[0.0, .40, .5]])                  # a selfie: the bigger face pulled the crop off the smaller one
    director.whole_faces(two, [(t, [(.38, .5, .13, .25), (.55, .5, .09, .17)]) for t in (.5, 1.5)], 3414, 1920, 1080, 1920)
    half = 1080 / 3414 / 2
    both = two.focus[0][1] - half < .32 and two.focus[0][1] + half > .595
    apart2 = Cut("x", dur=2, focus=[[0.0, .5, .5]])                # too far apart for the crop: one of them, whole
    director.whole_faces(apart2, [(1.0, [(.34, .5, .12, .22), (.66, .5, .12, .22)])], 3414, 1920, 1080, 1920)
    one = apart2.focus[0][1]
    alone = min(abs(one - .34), abs(one - .66)) < half - .06
    pair, room = [(.33, .45, .12, .22), (.62, .5, .065, .12)], Cut("x", dur=2, focus=[[0.0, .33, .5]], roll=3.0)
    stepped = director.step_back(room, [(t, pair) for t in (.5, 1.5)], 3414, 1920, 1080, 1920) and .55 < room.room < .9 and room.roll == 0 and engine.camera(dataclasses.replace(room, move="in"), 3414, 1920, 0, 0, 1080, 1920)[0] == engine.camera(dataclasses.replace(room, move="in"), 3414, 1920, 2, 0, 1080, 1920)[0]
    near = Cut("x", dur=2, focus=[[0.0, .5, .5]])
    stays_full = not director.step_back(near, [(1.0, [(.44, .5, .08, .2), (.56, .5, .08, .2)])], 3414, 1920, 1080, 1920) and near.room == 1
    flat = np.full((1920, 3414, 3), 200, np.uint8)
    flat[:, int(.25 * 3414):int(.27 * 3414)] = flat[:, int(.635 * 3414):int(.65 * 3414)] = 0      # the outer edges of both faces, the second much further off
    shown = engine.layer(flat, room, "fill", 1.0, 0.0, 1080, 1920)
    bands = shown.shape == (1920, 1080, 3) and shown[20, 540, 0] < 160 and shown[960, 540, 0] == 200 and (shown[960, :540, 0] == 0).any() and (shown[960, 540:, 0] == 0).any()
    whole = director.make(clips, folder, length=45, style="sunny", fill=True).total
    album = folder / "album"
    album.mkdir(exist_ok=True)
    for i in range(3):
        cv2.imwrite(str(album / f"p{i}.jpg"), cv2.resize(np.random.default_rng(i).integers(0, 255, (18, 24, 3), np.uint8), (960, 720), interpolation=cv2.INTER_CUBIC))
    still = [analyse_photo(f, None, album / ".c", "x") for f in sorted(album.glob("*.jpg"))]
    score_folder(still)
    reel = director.make(still, album, length=15, style="calm")
    f = copy.deepcopy(q)
    was = [c.dur for c in f.cuts]
    f.cuts[1].dur += .4
    director.snap(f, {f.cuts[1].id})
    others = max(abs(a - c.dur) for k, (a, c) in enumerate(zip(was, f.cuts)) if k != 1)
    beats = np.array(soundtrack.grid(q.music["vibe"], total, q.music["bpm"]).beats)
    moved = np.cumsum([c.dur for c in q.cuts])[:-1]
    return {
        "director: every style fills the length": all(full),
        "director: cuts land on beats": all(beat),
        "director: no moment shown twice, never past a clip's end": all(apart) and all(inside),
        "director: never uses the drop": all(safe),
        "director: locked cuts survive a change of style": kept,
        "director: an upright crop keeps both faces of a pair, or one of them whole": both and alone,
        "director: an upright reel steps back to fit two faces in, over a soft surround": stepped and stays_full and bands,
        "director: another take shows other moments": fresh >= 1,
        "director: every locked cut stays when the reel is made shorter": everyone,
        "director: changing one cut leaves the others alone": others < .16 or others,
        "director: a locked cut keeps its length, join, level and sound, and the edit it came from is untouched": stays,
        "director: one clip's neighbouring cuts play forwards": onward,
        "director: the title moves off whoever is in the opening shot": low < .3 or low > .8 or low,
        "director: fills the length when asked to, whatever the footage": abs(whole - 45) < .05 or whole,
        "director: a folder of photos makes a reel": len(reel.cuts) == 3 and {c.kind for c in reel.cuts} == {"photo"} or len(reel.cuts),
        "director: an edit snaps to the beat and keeps its length": abs(q.total - total) < 1e-6 and all(np.abs(beats - e).min() < .03 for e in moved),
        "director: moments to swap in": len(director.moments(clips)) > 5,
    }


def journey_checks(tmp: Path) -> dict:
    """Gauges and GPS, with made-up tracks."""
    def box(key, kind, size, repeat, data):
        return struct.pack(">4sBBH", key, ord(kind) if kind else 0, size, repeat) + data + b"\0" * (-len(data) % 4)
    def wrap(key, *inside):
        data = b"".join(inside)
        return box(key, "", 1, len(data), data)
    lat = [int((45.1 + i * 1e-5) * 1e7) for i in range(100)]
    gps5 = wrap(b"STRM", box(b"GPSF", "L", 4, 1, struct.pack(">L", 3)), box(b"GPSP", "S", 2, 1, struct.pack(">H", 150)),
                box(b"SCAL", "l", 4, 5, struct.pack(">5l", 10**7, 10**7, 1000, 1000, 100)),
                box(b"GPS5", "l", 20, 100, b"".join(struct.pack(">5l", y, 60700000, 2100000, 15000, 1500) for y in lat)))
    gps9 = wrap(b"STRM", box(b"TYPE", "c", 1, 9, b"lllllllSS"), box(b"SCAL", "l", 4, 9, struct.pack(">9l", 10**7, 10**7, 1000, 1000, 100, 1, 1000, 100, 1)),
                box(b"GPS9", "?", 32, 1, struct.pack(">7l2H", 451000000, 60700000, 2100000, 15000, 1500, 9000, 1000, 150, 3)))
    accl = wrap(b"STRM", box(b"SCAL", "s", 2, 1, struct.pack(">h", 418)), box(b"ACCL", "s", 6, 2, struct.pack(">6h", 4100, 0, 0, 0, 4100, 0)))
    a = gpmf.parse(wrap(b"DEVC", box(b"DVNM", "c", 1, 5, b"Hero6"), accl, gps5))              # a HERO5 to HERO7 has no clock box
    b = gpmf.parse(wrap(b"DEVC", gps9))
    broken = gpmf.parse(wrap(b"DEVC", accl)[:-9]) == {} and gpmf.parse(b"") == {}
    n9 = gpmf._gps({"GPS9": (np.arange(2.0), np.repeat(b["GPS9"], 2, 0))})[1][0]
    t, v = gpmf._gps({"GPS5": (np.arange(100) * .1, a["GPS5"])})
    tr = journey.clean((t, v), 10.0)
    spiky = v.copy()
    spiky[40, 0] += .1
    spiky[60, 3] = 69
    calm = journey.clean((t, spiky), 10.0)
    real = journey.track
    still = {**tr, "speed": tr["speed"] * .05}
    p = Project(str(tmp), [Cut("clock.mp4", 1, 1), Cut("white.mp4", 1, 1)], look="natural", look_amount=0, auto_colour=False, ending=False, logo=False)
    p.music["mode"] = "none"
    shown = {}
    try:
        for name, kind, f in (("off", "off", lambda q: tr), ("on", "full", lambda q: tr if q.name == "clock.mp4" else None), ("slow", "full", lambda q: still), ("none", "speed", lambda q: None)):
            journey.track, p.gauge = f, kind
            engine.render_project(p, tmp / "g.mp4", 360)
            shown[name] = read(tmp / "g.mp4", 160, 90)
        journey.track = lambda q: tr
        p.gauge, p.cuts[1].text = "full", "Hi"
        engine.render_project(p, tmp / "g.mp4", 360)
        captioned = np.abs(read(tmp / "g.mp4", 160, 90)[15] - shown["off"][15])
        sums = journey.stats([tmp / "clock.mp4", tmp / "white.mp4"])
    finally:
        journey.track = real
    diff = {k: np.abs(x - shown["off"]).max((1, 2)) for k, x in shown.items()}
    return {
        "telemetry: read from every GoPro since the HERO5, damaged tracks ignored": broken and abs(np.linalg.norm(a["ACCL"][0]) - 9.81) < .01 and np.allclose(n9, [45.1, 6.07, 2100, 15]),
        "gps: height and speed of older GoPros read right, spikes dropped": abs(v[5, 2] - 2100) < 1 and abs(v[5, 3] - 15) < .01 and abs(calm["speed"] - 15).max() < 1 and np.ptp(calm["y"]) < 200,
        "gps: distance and top speed add up": abs(sums["km"] - .3) < .02 and abs(sums["top"] - 15) < .1 and sums["clips"] == 2,
        "gauges: move to the top when captions need the bottom": captioned[:40, :60].max() > 40 and captioned[50:].max() < 12,
        "gauges: drawn only on cuts that moved, and the picture is untouched without GPS": diff["on"][15] > 40 and diff["on"][45] < 8 and diff["slow"].max() < 8 and diff["none"].max() < 8,
    }


def find_checks(clips) -> dict:
    """Search and the photo finder, with a stand-in for CLIP: three words, three directions."""
    words = {"sea": 0, "snow": 1, "dog": 2}
    fake = type("F", (), {"encode": lambda self, ts: np.array([[1.0 * (w in x) for w in words] + [.2] for x in ts])})()
    made = []
    for k, c in enumerate(c for c in clips if c.kind == "video"):
        d = type(c)(**{f: getattr(c, f) for f in c.__dataclass_fields__})
        d.emb_t = np.arange(0, c.duration, .5)
        d.emb = np.tile(np.eye(4)[3], (len(d.emb_t), 1)).astype(np.float16)
        if k == 1:
            d.emb[8:13] = np.eye(4)[1]
        d.feats = {"aesthetic": np.random.default_rng(k).random(c.n), **c.feats}
        made.append(d)
    hit = search.find(made, fake, "snow")
    alike = search.find(made, None, like=(made[1].path.name, 5.0))
    shots = stills.best(made)
    far = all(a["source"] != b["source"] or abs(a["t"] - b["t"]) > 1.4 for i, a in enumerate(shots) for b in shots[:i])
    return {
        "search: words and look-alikes find the right second": bool(hit and alike) and all(h["source"] == made[1].path.name and abs(h["start"] + 1.25 - 5) < 1.5 for h in (hit[0], alike[0]))
            and search.find(made, fake, " ") == [],
        "photos: several different moments, all inside their clips": len(shots) >= 3 and far and all(0 <= s["t"] < next(c.duration for c in made if c.path.name == s["source"]) for s in shots),
    }


def _app(source: Path, tmp: Path, name: str):
    """The real app, serving a copy of two clips. -> (folder, url, port, the headers it is asked with, ask, settle, stop)"""
    folder = tmp / name
    folder.mkdir()
    for n in ("GX010061.MP4", "GX010063.MP4"):
        shutil.copy(source / n, folder / n)
    st = Studio(no_clip=True)
    st.models = (None, "none", None, None)
    srv, url = serve(st)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    jar = {}

    def ask(path, body=None, **head):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        h = {**jar, **{k.replace("_", "-"): v for k, v in head.items()}}
        if body is not None:
            h.setdefault("Content-Type", "application/json")
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data, r.headers

    def settle(done, limit=90):
        end = time.time() + limit
        while time.time() < end:
            s = json.loads(ask("/api/state")[1])
            if s["error"] or (not s["job"]["kind"] and not s["queued"] and done(s)):
                return s
            time.sleep(.1)
        return s

    def stop():
        srv.shutdown()
        srv.server_close()
    return folder, url, port, jar, ask, settle, stop


def app_checks(source: Path, tmp: Path) -> dict:
    (tmp / "secret.mp4").write_bytes(b"private")
    folder, url, port, jar, ask, settle, stop = _app(source, tmp, "trip")
    digest = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("GX*")}
    before = digest()
    locked_out = ask("/api/state")[0] == 403 and ask("/")[0] == 403 and ask("/?k=wrong")[0] == 403
    cookie = ask("/" + url.split("/", 3)[3])[2]["Set-Cookie"]
    jar["Cookie"] = cookie.split(";")[0]
    private = "HttpOnly" in cookie and "SameSite=Strict" in cookie
    outside = ask("/api/state", Host=f"evil.test:{port}")[0] == 403 and ask("/api/cancel", {}, Origin="http://evil.test")[0] == 403 \
        and ask("/api/cancel", {}, Content_Type="text/plain")[0] == 403
    ask("/api/open", {"folder": str(folder)})
    s = settle(lambda s: s["project"] and s["draft"] == s["rev"])
    opened = bool(s["project"]) and not s["error"] and s["draft"] == s["rev"]
    traversal = all(ask(u)[0] in (400, 404) for u in ("/thumb?source=../secret.mp4", "/preview?source=../secret.mp4", "/thumb?source=.butterfly", "/../secret.mp4"))
    part = ask("/draft.mp4", Range="bytes=10-19")
    thumb = ask(f"/thumb?source={s['project']['cuts'][0]['source']}&t=2")
    p = s["project"]
    p["cuts"] = [{**p["cuts"][0], "text": "hi", "start": 9999.0}, *p["cuts"][1:3]]
    n_cuts = len(p["cuts"])
    p["logo"] = False                                    # the ending has its own checks; four exports are quicker without it
    saved = ask("/api/project", {"project": p, "snap": False})[0] == 200
    s = settle(lambda s: s["draft"] == s["rev"])
    cut = s["project"]["cuts"][0]
    edited = saved and len(s["project"]["cuts"]) == n_cuts and cut["text"] == "hi" and cut["start"] < 30 and bool(cut["grade"])
    on_disk = len(Project.load(folder / ".butterfly/project.json").cuts) == n_cuts
    bad = ask("/api/project", {"project": {**p, "cuts": [{"source": "../secret.mp4"}]}})[0] == 400
    names = []
    for _ in range(2):
        ask("/api/export", {"res": 1080})
        names.append(settle(lambda s: s["exported"] not in ("", *names))["exported"])
    ask("/api/export", {"res": 1080, "aspects": ["9:16", "1:1"]})
    s = settle(lambda s: len(s["exports"]) == 2)
    shapes = [run("ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", f).decode().strip() for f in s["exports"]]
    clips_before = set(folder.iterdir())
    photo = json.loads(ask("/api/still", {"t": .5})[1]).get("file", "")
    shots = json.loads(ask("/api/photos", {"items": [{"source": "GX010061.MP4", "t": 8}]})[1]).get("files", [""])
    pics = [cv2.imread(str(folder / "Butterfly photos" / n)) for n in (photo, *shots)]
    aside = clips_before | {folder / "Butterfly photos"} == set(folder.iterdir())
    now = s["project"]["cuts"]
    ask("/api/make", {"style": "calm"})
    s = settle(lambda s: s["project"]["style"] == "calm" and s["draft"] == s["rev"])
    kept = json.loads(ask("/api/versions")[1])
    ask("/api/restore", {"name": kept[0]["name"]})
    s = settle(lambda s: s["draft"] == s["rev"])
    back = [c["id"] for c in s["project"]["cuts"]] == [c["id"] for c in now] and len(json.loads(ask("/api/versions")[1])) == 2
    escape = ask("/api/restore", {"name": "../project"})[0] == 400 and ask("/api/photos", {"items": [{"source": "../secret.mp4", "t": 1}]})[0] == 400 \
        and ask("/api/export", {"aspects": ["9:99"]})[0] == 400 and ask("/look?source=../secret.mp4&look=sunny")[0] == 400
    extras = ask("/sample?vibe=calm"), json.loads(ask("/api/wave")[1]), ask(f"/look?source={now[0]['source']}&t=2&look=mono")
    stop()
    return {
        "app: closed without its key, to other sites and to other addresses": locked_out and private and outside,
        "app: opens a folder, makes an edit and a preview": opened,
        "app: nothing outside the folder can be read": traversal and bad,
        "app: video seeks by byte range, thumbnails load": part[0] == 206 and len(part[1]) == 10 and thumb[0] == 200 and thumb[1][:2] == b"\xff\xd8",
        "app: an edit is kept inside the clip, measured and saved": edited and on_disk,
        "app: exporting twice keeps both files": len(set(names)) == 2 and all(n and Path(n).stat().st_size > 10_000 for n in names),
        "app: one export, several formats": shapes == ["1080,1920", "1080,1080"] or shapes,
        "app: photos go to their own folder, never among the clips": all(x is not None and min(x.shape[:2]) >= 360 for x in pics) and aside,
        "app: an earlier version can be brought back": back,
        "app: new requests can't reach outside either": escape,
        "app: soundtrack samples, the waveform and look previews load": extras[0][0] == 200 and len(extras[0][1]) > 20_000 and len(extras[1]) == 600 and extras[2][1][:2] == b"\xff\xd8",
        "app: original clips untouched": digest() == before,
    }


def rough_checks(source: Path, tmp: Path) -> dict:
    """What goes wrong in real use."""
    folder, url, _, jar, ask, settle, stop = _app(source, tmp, "rough")
    jar["Cookie"] = ask("/" + url.split("/", 3)[3])[2]["Set-Cookie"].split(";")[0]
    ask("/api/open", {"folder": str(folder)})
    s = settle(lambda s: s["project"] and s["draft"] == s["rev"])
    # choices outlive a remake, an old window can't overwrite a newer edit, a wrong song changes nothing
    p = s["project"]
    p |= {"subtitle": "ours", "look": "mono", "clip_audio": .2, "music": {**p["music"], "mode": "none"}}
    ask("/api/project", {"project": p, "base": s["rev"]})
    late = ask("/api/project", {"project": {**p, "title": "late"}, "base": s["rev"]})[0]
    song = ask("/api/project", {"project": {**p, "music": {**p["music"], "mode": "file", "path": str(folder / "nothing.mp3")}}})
    settle(lambda s: s["draft"] == s["rev"])
    ask("/api/make", {"style": p["style"], "length": 15})
    s = settle(lambda s: s["rev"] > 0 and s["draft"] == s["rev"])
    q = s["project"]
    chosen = (q["subtitle"], q["look"], q["clip_audio"], q["music"]["mode"]) == ("ours", "mono", .2, "none")
    # a format, a lock and silence chosen while a new take is being made all hold
    ask("/api/make", {"seed": 9, "aspect": q["aspect"]})
    for _ in range(200):
        s = json.loads(ask("/api/state")[1])
        if s["job"]["kind"] == "make":
            break
        time.sleep(.01)
    w = s["project"]
    w["cuts"][0] |= {"locked": True, "volume": 0.0, "dur": 1.5}
    ask("/api/project", {"project": {**w, "aspect": "1:1"}})
    s = settle(lambda s: s["draft"] == s["rev"])
    held = [c for c in s["project"]["cuts"] if c["id"] == w["cuts"][0]["id"]]
    during = s["project"]["aspect"] == "1:1" and len(held) == 1 and held[0]["volume"] == 0 and abs(held[0]["dur"] - 1.5) < 1e-6
    q = s["project"]
    for c in q["cuts"]:
        c["locked"] = False
    ask("/api/project", {"project": q})
    s = settle(lambda s: s["draft"] == s["rev"])
    q = s["project"]
    # a clip that goes missing: the rest can still be edited, and the export says what is wrong
    gone = q["cuts"][0]["source"]
    (folder / gone).rename(tmp / gone)
    s = json.loads(ask("/api/state")[1])
    still_ok = ask("/api/project", {"project": {**q, "title": "Still here"}})[0] == 200
    s2 = settle(lambda s: s["draft"] == s["rev"])
    ask("/api/export", {"res": 1080})
    s3 = settle(lambda s: False, 15)
    ask("/api/make", {"style": "action"})
    s4 = settle(lambda s: s["project"]["style"] == "action" and s["draft"] == s["rev"])
    around = not s4["error"] and gone not in {c["source"] for c in s4["project"]["cuts"]}
    missing = s["missing"] == [gone] and still_ok and not s2["error"] and gone in s3["error"]
    (tmp / gone).rename(folder / gone)
    # a damaged file is left out and named; leaving a folder works
    (folder / "GX019999.MP4").write_bytes(b"not a video" * 999)
    run("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(folder / "GX019998.MP4"))       # sound, no picture
    for f in (folder / ".butterfly" / "cache").glob("GX010061*"):
        f.write_bytes(f.read_bytes()[:999])                       # a full disk once cut these short
    (folder / ".butterfly" / "project.json").write_text("{half an ed")
    kept_before = len(list((folder / ".butterfly" / "versions").glob("*.json")))
    ask("/api/open", {"folder": str(folder)})
    s = settle(lambda s: s["project"] and s["draft"] == s["rev"])
    set_by = len(list((folder / ".butterfly" / "versions").glob("*.json"))) == kept_before + 1
    damaged = sorted(s["skipped"]) == ["GX019998.MP4", "GX019999.MP4"] and bool(s["project"]) and not s["error"]
    (folder / "GX019999.MP4").unlink()
    (folder / "GX019998.MP4").unlink()
    card = tmp / "card"
    (card / "DCIM" / "100GOPRO").mkdir(parents=True)
    shutil.copy(folder / "GX010063.MP4", card / "DCIM" / "100GOPRO")
    ask("/api/open", {"folder": str(card)})
    s = settle(lambda s: False, 15)
    inner = s["inside"] == [str(card.resolve() / "DCIM" / "100GOPRO")] and "inside" in s["error"]
    ask("/api/open", {"folder": str(folder)})
    ask("/api/close", {})
    s = settle(lambda s: not s["folder"])
    left = not s["folder"] and not s["project"] and not s["error"]
    stop()
    return {
        "app: words, look, sound and silence outlive a remake": chosen or str((q["subtitle"], q["look"], q["clip_audio"], q["music"])),
        "app: an old window can't overwrite a newer edit, a wrong song is refused": late == 409 and song[0] == 400 and b"as a song" in song[1],
        "app: a missing clip is marked, and the rest can still be edited": missing or str((s["missing"], still_ok, s2["error"], s3["error"])),
        "app: a damaged file is left out and named, a damaged cache made again": damaged or str(s["skipped"]) + s["error"],
        "app: an edit that can't be read is set aside, never overwritten": set_by,
        "app: format, locks and sound changed during a new take all hold": during or str((s["project"]["aspect"], held)),
        "app: a new take works around a missing clip": around or s4["error"],
        "app: points to the folders inside one that has no videos itself": inner,
        "app: a folder can be left while it is being watched": left,
    }


def wings_checks() -> dict:
    """The window's colour comes from the footage: sea is blue, sand is orange, and grey has no say."""
    flat = lambda *c: np.tile(np.array(c, np.float32), (20, 30, 1))
    sea, sand = wings.hue(flat(.05, .35, .7)), wings.hue(flat(.85, .6, .3))
    mostly_sea = np.concatenate([flat(.05, .35, .7)] * 3 + [flat(.85, .6, .3)] + [flat(.5, .5, .5)] * 9)
    return {"wings: the window takes the footage's main colour": 230 < sea < 275 and 50 < sand < 90 and abs(wings.hue(mostly_sea) - sea) < 12 and wings.hue(flat(.5, .5, .5)) == wings.PLAIN}


def web_checks() -> dict:
    """The page can only use what the server lets it: no inline scripts, no other sites."""
    web = Path(director.__file__).parent / "web"
    html, js = (web / "app.html").read_text(), (web / "app.js").read_text().replace("http://www.w3.org/2000/svg", "")     # a name, not an address
    ids = set(re.findall(r'\$\("(\w+)"\)', js))
    return {
        "page: no inline scripts, nothing from other sites": not re.search(r"<script(?! src=\"/)|\son\w+=|https?://", html) and "http://" not in js and "https://" not in js,
        "page: every element the script uses exists": ids <= set(re.findall(r'id="(\w+)"', html)),
    }


def studio_checks(clips, folder: Path) -> dict:
    tmp = folder / "studio"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    return {**soundtrack_checks(), **project_checks(), **engine_checks(tmp), **preview_checks(tmp), **director_checks(clips, folder), **journey_checks(tmp), **find_checks(clips), **app_checks(folder, tmp), **rough_checks(folder, tmp), **wings_checks(), **web_checks()}
