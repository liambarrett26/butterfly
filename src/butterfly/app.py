"""
butterfly-app — make and edit a reel.

  butterfly-app --install          # build Butterfly.app, the Mac app, into ~/Applications
  butterfly-app                    # or use a browser window instead
  butterfly-app ~/Movies/GoPro     # the same, starting with this folder

Runs a small server on 127.0.0.1, reachable only from this computer and only with the key in
the address it opens. Your footage is read in place and never leaves the machine. The edit is
saved as you go in <folder>/.butterfly/project.json. Ctrl+C stops it.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import copy
import hashlib
import hmac
import json
import mimetypes
import os
import platform
import re
import secrets
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import config as C
from . import director, journey, looks, wings
from .engine import Cancelled, FrameCache, info_of, light, music_for, render_project, render_still, source_span
from .proxies import Proxies
from .project import ASPECTS, LETTERING, LOOKS, RAMPS, STYLES, TRANSITIONS, Cut, Project, set_aside
from .soundtrack import SR, VIBES, compose

WEB = Path(__file__).parent / "web"
DRAFT_RES = 480
PHOTOS = "Butterfly photos"                              # a folder of their own, so they never count as footage
RECENT = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "butterfly" / "recent.json"


class Stale(ValueError):
    """An edit made to a version that is no longer the current one."""


def standing_in(p: Project, folder: Path) -> Project:
    """The same edit with a grey card wherever a clip has gone missing, so the preview still lines up."""
    if all((folder / c.source).is_file() for c in p.cuts):
        return p
    from PIL import Image
    card = folder / C.OUTPUT_DIR / "missing.png"
    if not card.exists():
        Image.new("RGB", (640, 360), (38, 42, 46)).save(card)
    q = copy.deepcopy(p)
    for c in q.cuts:
        if not (folder / c.source).is_file():
            c.source, c.kind, c.move, c.text, c.grade, c.fit = f"{C.OUTPUT_DIR}/{card.name}", "photo", "none", "Missing clip", {}, "fill"
    return q


def folders_inside(path: Path, deep: int = 3, most: int = 400) -> list[str]:
    """Folders with videos somewhere inside one that has none: a camera card keeps them in DCIM/100GOPRO."""
    from .cli import find_videos
    found, todo, seen = [], [(path, 0)], 0
    while todo and len(found) < 8 and seen < most:
        d, k = todo.pop(0)
        seen += 1
        try:
            if k and find_videos(d):
                found.append(str(d))
            elif k < deep:
                todo += [(x, k + 1) for x in sorted(d.iterdir()) if x.is_dir() and not x.name.startswith(".") and x.name != PHOTOS]
        except OSError:
            continue
    return found


def check_song(path: str) -> None:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(Path(path).expanduser())],
                       capture_output=True, text=True)
    if r.returncode or "audio" not in r.stdout:
        raise ValueError(f"Can't read “{Path(path).name}” as a song")


@contextlib.contextmanager
def awake(wanted: bool):
    """Keep a Mac from going to sleep in the middle of a long job. The screen may still turn off."""
    p = None
    if wanted and platform.system() == "Darwin" and shutil.which("caffeinate"):
        with contextlib.suppress(OSError):
            p = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        if p:
            p.terminate()
            p.wait()


class Studio:
    """Everything behind the window. One worker thread does the heavy work, newest request first."""

    def __init__(self, no_clip: bool = False):
        self.no_clip = no_clip
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.folder: Path | None = None
        self.clips: list = []
        self.moments: list = []
        self.project: Project | None = None
        self.rev = 0                                     # goes up with every change to the project
        self.draft_rev = -1                              # the revision the draft video shows
        self.job = {"kind": "", "share": 0.0, "msg": ""}
        self.error = ""
        self.exported = ""
        self.exports: list[str] = []
        self.queue: list[tuple[str, dict]] = []
        self.cancel = threading.Event()
        self.models = None
        self.cache = FrameCache()
        self.make_opts: dict = {}
        self.shown: list = []                             # (clip, start, seconds) shown in earlier takes of this style
        self.files: list[str] = []                       # what is being analysed, and which of it is done
        self.done: list[str] = []
        self.skipped: list[str] = []                     # files that could not be read
        self.finished = 0                                # exports completed so far
        self.inside: list[str] = []                      # folders with videos, inside one that has none
        self.hue = wings.PLAIN                           # the colour the footage has most of
        self.trip: dict = {}                             # distance, top speed and heights, once measured
        self.stills: list[str] = []
        self.samples = Path(tempfile.mkdtemp(prefix="butterfly_samples_"))
        atexit.register(shutil.rmtree, self.samples, True)
        self.sample_lock = threading.Lock()
        self.seen = time.monotonic()                     # when the window last asked for anything
        self.measured: dict[str, dict] = {}              # what a cut said before it was measured: id -> values
        self.stale: dict[str, bool] = {}                 # cuts to measure again: id -> from scratch?
        self.thumb_slots = threading.Semaphore(4)
        self.proxies = Proxies(lambda: bool(self.job["kind"] or self.queue))
        threading.Thread(target=self._work, daemon=True).start()

    # ---------------------------------------------------------------- jobs

    def put(self, kind: str, **args) -> None:
        with self.lock:
            if kind in ("open", "make", "draft"):        # these make earlier drafts pointless
                self.queue = [q for q in self.queue if q[0] != "draft" and q[0] != kind]
                if kind != "draft":
                    self.error = ""
                if self.job["kind"] == "draft" or kind == "open":
                    self.cancel.set()
            self.queue.append((kind, args))
            self.wake.notify()

    def _work(self) -> None:
        while True:
            with self.lock:
                while not self.queue:
                    self.job = {"kind": "", "share": 0.0, "msg": ""}
                    self.wake.wait()
                kind, args = self.queue.pop(0)
                self.cancel.clear()
                self.job = {"kind": kind, "share": 0.0, "msg": ""}
                if kind != "draft":
                    self.error = ""
            try:
                with awake(kind in ("open", "make", "export")):
                    getattr(self, "_do_" + kind)(**args)
            except Cancelled:
                pass
            except Exception as e:                       # noqa: BLE001 - shown in the window
                traceback.print_exc()
                with self.lock:
                    self.error = str(e) or type(e).__name__

    def tell(self, share: float, msg: str) -> None:
        if self.cancel.is_set():
            raise Cancelled
        self.job = {"kind": self.job["kind"], "share": float(share), "msg": msg}

    def _load_models(self) -> None:
        if self.models is None:
            from .audio_events import load_tagger
            from .cli import load_scorer
            from .people import load_people
            self.tell(0, "Waking up the vision models")
            scorer, tag = load_scorer(False, self.no_clip, C.CLIP_MODEL, C.CLIP_PRETRAINED)
            tagger, a = load_tagger(not self.no_clip)
            people, b = load_people(not self.no_clip)
            self.models = (scorer, tag + a + b, tagger, people)

    def _do_open(self, folder: str) -> None:
        from .cli import analyse_folder, find_videos, score_folder
        from .photos import find_photos
        from .ranker import load_weights
        path = Path(folder).expanduser().resolve()
        self.inside = []
        if not path.is_dir():
            raise ValueError(f"{path} isn't a folder")
        files, photos = find_videos(path), find_photos(path)
        if not files and not photos:
            with self.lock:
                self.inside = folders_inside(path)
            raise ValueError(f"No videos or photos in “{path.name}” itself." + (" Choose one of the folders inside it." if self.inside else ""))
        with self.lock:
            if self.cancel.is_set():                     # left again before it began
                raise Cancelled
            self.folder, self.clips, self.moments, self.project, self.draft_rev, self.exported = path, [], [], None, -1, ""
            self.files, self.done, self.trip = [f.name for f in [*files, *photos]], [], {}
            self.skipped, self.make_opts, self.shown = [], {}, []
            self.hue = wings.read(path).get("hue", wings.PLAIN)
        self._load_models()
        scorer, tag, tagger, people = self.models
        clips = analyse_folder(path, files, scorer, tag, False, True, photos, tagger, people, progress=self.tell, seen=self.done.append, skipped=self.skipped)
        if not clips:
            raise ValueError("None of these files can be read" if self.skipped else "Nothing usable: every clip is shorter than a second")
        score_folder(clips, weights=load_weights("auto", path)[0])
        saved = path / C.OUTPUT_DIR / "project.json"
        project = None
        if saved.exists():
            try:
                project = Project.load(saved)
                project.folder = str(path)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                project = None
        with self.lock:
            if self.cancel.is_set():
                raise Cancelled
            self.clips, self.moments = clips, director.moments(clips)
            if project and any((path / c.source).is_file() for c in project.cuts):
                self.project, self.rev = project, self.rev + 1
            else:
                project = None
        remember(path)
        self.proxies.start(path, [c.path for c in clips if c.kind == "video"])
        threading.Thread(target=self._measure_trip, args=(path, [c.path for c in clips if c.kind == "video"]), daemon=True).start()
        if project:
            self.put("draft")
        else:
            self.put("make", opts={})

    def close(self) -> None:
        """Leave the folder, even halfway through watching it."""
        with self.lock:
            self.cancel.set()
            self.queue = []
            self.folder, self.project, self.clips, self.moments, self.error, self.files, self.done = None, None, [], [], "", [], []
            self.rev += 1

    def _measure_trip(self, folder: Path, paths: list[Path]) -> None:
        trip = journey.stats(paths)
        with self.lock:
            if folder == self.folder:
                self.trip = trip

    def _do_make(self, opts: dict) -> None:
        folder = self.folder
        clips = [c for c in self.clips if c.path.is_file()]
        if not self.clips or folder is None:
            return
        if not clips:
            raise ValueError("The clips can't be found in the folder any more")
        for left in (2, 1, 0):                           # again if the format, the music or a lock changed meanwhile
            before = self.project
            now = {"style": before.style, "aspect": before.aspect, "length": before.length, "seed": before.music["seed"]} if before else {}
            o = {**now, **self.make_opts, **opts}
            keep = before if o.pop("keep", False) or before and any(c.locked for c in before.cuts) else None
            music = dict(o.pop("music", {}) or {})
            same = before is not None and o.get("style") == before.style
            if before:                                   # the song, its level, or silence were chosen: only the vibe follows the style
                music = {k: v for k, v in before.music.items() if k not in ("seed", "bpm") and (same or before.music["mode"] == "file" or k != "vibe")}
            allowed = {k: o[k] for k in ("length", "style", "aspect", "photos", "title", "seed") if o.get(k) is not None}
            allowed["fill"] = bool(o.pop("fill", False))
            seen = self.shown if same else []
            if same and "seed" in opts:                  # another take: other good moments, if there are any
                seen = seen + [(c.source, c.start, source_span(c) if c.kind == "video" else 0.0) for c in before.cuts if not c.locked]
            p = director.make(clips, folder, music=music, keep=keep, people=self.models[3], progress=self.tell, seen=seen, **allowed)
            if not p.cuts:
                raise ValueError("There is nothing here to make a reel from")
            p = Project.from_dict(p.to_dict())           # same checks as edits from the window
            with self.lock:
                if self.cancel.is_set() or folder != self.folder:
                    raise Cancelled
                after = self.project
                wants = lambda q: (q.aspect, q.music, [vars(c) for c in q.cuts if c.locked])
                if before and after is not before and wants(after) != wants(before):
                    if after.aspect != before.aspect:
                        opts = {**opts, "aspect": after.aspect}
                    if left:
                        continue
                if after:                                # choices about the whole reel outlive a new take
                    for k in ("title", "subtitle", "units", "lettering", "logo", "ending", "auto_colour", "look_amount", "clip_audio"):
                        setattr(p, k, getattr(after, k))
                    if same:
                        p.look, p.punch = after.look, after.punch
                    if same or after.gauge != "off":
                        p.gauge = after.gauge
                set_aside(folder / C.OUTPUT_DIR, after)
                p.save(folder / C.OUTPUT_DIR / "project.json")
                self.make_opts = {k: v for k, v in allowed.items() if k not in ("title", "fill")}
                self.project, self.rev = p, self.rev + 1
                self.stale, self.shown = {}, seen
            break
        self.put("draft")

    def keep_version(self, p: Project) -> None:
        set_aside(self.folder / C.OUTPUT_DIR, p)

    def versions(self) -> list[dict]:
        """Earlier edits of this folder, newest first."""
        out = []
        for f in sorted((self.folder / C.OUTPUT_DIR / "versions").glob("*.json"), reverse=True) if self.folder else []:
            try:
                p = Project.load(f)
                n = len(p.cuts)
                shots = [p.cuts[i] for i in sorted({0, n // 4, n // 2, 3 * n // 4})]      # takes of one style may open alike
                out.append({"name": f.stem, "at": int(f.stem) / 1000, "style": STYLES[p.style]["label"], "aspect": p.aspect, "length": round(p.total, 1),
                            "cuts": len(p.cuts), "title": p.title, "shots": [{"source": c.source, "start": c.start} for c in shots]})
            except (ValueError, TypeError, KeyError, IndexError, OSError):
                continue
        return out

    def restore(self, name: str) -> int:
        """Bring an earlier edit back; the current one is put aside in its place."""
        if not re.fullmatch(r"\d{1,20}", name):
            raise ValueError("no such version")
        with self.lock:
            p = Project.load(self.folder / C.OUTPUT_DIR / "versions" / f"{name}.json")
            p.cuts = [c for c in p.cuts if (self.folder / c.source).is_file()]
            if not p.cuts:
                raise ValueError("the clips in that version are no longer in the folder")
            self.keep_version(self.project)
            return self.edit(p.to_dict(), False)

    def edit(self, d: dict, snap: bool, base: int | None = None) -> int:
        """Take an edited project from the window; re-measure what changed, in the background."""
        with self.lock:
            if self.project is None:
                raise ValueError("no project open")
            if base is not None and base != self.rev:
                raise Stale("The reel changed while you were editing, so that last change wasn't kept")
            p = Project.from_dict({**d, "folder": str(self.folder)})
            m, was = p.music, self.project.music
            if m["mode"] == "file" and (m["path"], m["mode"]) != (was["path"], was["mode"]):
                check_song(m["path"])
            known = {c.source for c in self.project.cuts}
            for c in p.cuts:
                if not (self.folder / c.source).is_file():
                    if c.source not in known:
                        raise ValueError(f"no file {c.source}")
                    continue                             # it went missing: the rest of the reel can still be edited
            old = {c.id: c for c in self.project.cuts}
            if snap:
                director.snap(p, {c.id for c in p.cuts if c.id not in old or abs(old[c.id].dur - c.dur) > .005} if m == was else None)
            for c in p.cuts:
                if not (self.folder / c.source).is_file():
                    continue
                if c.kind == "video":                    # stay inside the clip
                    limit = info_of(self.folder / c.source)["dur"] - .05
                    span = source_span(c)
                    if span > limit:
                        c.speed, c.ramp = max(c.speed * limit / span, .1), "none"
                        span = source_span(c)
                    c.start = min(c.start, max(limit - span, 0))
                o = old.get(c.id)
                if o and o.source == c.source and o.grade:
                    c.grade, c.focus, c.room, c.head, c.mark = o.grade, o.focus, o.room, o.head, o.mark      # measured here; the window's copy may be older
                    for k, v in self.measured.get(c.id, {}).items():     # and so may these, unless they were set by hand
                        if getattr(c, k) == v:
                            setattr(c, k, getattr(o, k))
                if (o and o.source != c.source) or not c.grade:
                    self.stale[c.id] = True
                elif o is None or abs(o.start - c.start) > .3 or o.fit != c.fit or p.aspect != self.project.aspect or abs(o.dur - c.dur) > .3 \
                        or (o.speed, o.ramp) != (c.speed, c.ramp):
                    self.stale.setdefault(c.id, False)
            was_cuts = self.project.cuts
            if was_cuts and abs(p.total - self.project.total) > .01:
                p.asked = 0.0                            # the length is now whatever was made by hand
            for a, b in ((p.cuts[:1], was_cuts[:1]), (p.cuts[-1:], was_cuts[-1:])):    # title and logo look for room in the first and last cut
                if a and ([c.id for c in a] != [c.id for c in b] or (p.lettering, bool(p.subtitle)) != (self.project.lettering, bool(self.project.subtitle))):
                    self.stale.setdefault(a[0].id, False)
            self.project, self.rev = p, self.rev + 1
            self.make_opts = {}                          # the edit itself now says which format and style
            p.save(self.folder / C.OUTPUT_DIR / "project.json")
            self.put("draft")
            return self.rev

    def _do_draft(self) -> None:
        with self.lock:
            p, rev, folder, todo = self.project, self.rev, self.folder, dict(self.stale)
        if p is None or not p.cuts:
            return
        by_name = {c.path.name: c for c in self.clips}
        q = copy.deepcopy(p)                             # measured on a copy: the window must not see half of it
        for c, own in zip(q.cuts, p.cuts):
            if (c.id in todo or not c.grade) and (folder / c.source).is_file():
                was = {k: getattr(own, k) for k in ("roll", "turn", "volume", "sway")}
                director.finish(c, by_name.get(c.source), q, self.models[3] if self.models else None)
                if c.id in todo and not todo[c.id]:      # a trim keeps hand-set levels
                    c.volume = was["volume"]
                    if not was["sway"] and c.room == own.room == 1:     # a picture that steps back is never tilted
                        c.roll, c.turn, c.sway = was["roll"], was["turn"], []
                with self.lock:
                    if p is self.project:                # else a newer edit still needs it
                        self.measured[c.id] = was
                        for k in ("grade", "focus", "room", "head", "mark", *was):
                            setattr(own, k, getattr(c, k))
                        self.stale.pop(c.id, None)
                self.tell(0, "Grading and framing")
        with self.lock:
            if p is self.project:
                p.save(folder / C.OUTPUT_DIR / "project.json")
        out = folder / C.OUTPUT_DIR / "draft.mp4"
        render_project(standing_in(p, folder), out, DRAFT_RES, self.tell, draft=True, cache=self.cache, cancel=self.cancel)
        with self.lock:
            if rev == self.rev:
                self.draft_rev = rev
        drawn = wings.make(folder, p)                    # the reel's own butterfly, for the first screen
        with self.lock:
            if folder == self.folder:
                self.hue = drawn.get("hue", self.hue)

    def _do_export(self, res: int, aspects: list[str] | None = None) -> None:
        with self.lock:
            first = Project.from_dict(self.project.to_dict())
        gone = sorted({c.source for c in first.cuts if not (self.folder / c.source).is_file()})
        if gone:
            raise ValueError(f"{gone[0]}{f' and {len(gone) - 1} more' if gone[1:] else ''} can't be found in the folder. Put it back, or swap or remove the cuts marked in red.")
        todo, made = aspects or [first.aspect], []
        for k, a in enumerate(todo):
            p = first
            if a != first.aspect:                        # another shape: every cut is framed again for it
                p = Project.from_dict({**first.to_dict(), "aspect": a})
                by_name = {c.path.name: c for c in self.clips}
                for c in p.cuts:
                    roll, turn, vol, sway, room = c.roll, c.turn, c.volume, c.sway, c.room
                    director.finish(c, by_name.get(c.source), p, self.models[3] if self.models else None)
                    c.volume = vol
                    if c.room == room == 1:              # a picture that steps back is never tilted
                        c.roll, c.turn, c.sway = roll, turn, sway
            told = f"{a} ({k + 1} of {len(todo)})" if len(todo) > 1 else ""
            made.append(str(self._export_one(p, res, lambda s, m, k=k, told=told: self.tell((k + s) / len(todo), told or m))))
        with self.lock:
            self.exported, self.exports, self.finished = made[-1], made, self.finished + 1

    def _export_one(self, p: Project, res: int, tell) -> Path:
        name = re.sub(r"[^\w\- ]+", "", p.title).strip() or "highlights"
        suffix = "" if p.aspect == "16:9" else "_" + p.aspect.replace(":", "x")
        out = self.folder / f"highlights_{name.replace(' ', '_')}{suffix}{'_4K' if res >= 2160 else ''}.mp4"
        n = 2
        while out.exists():                              # never replace an export you may have liked
            out = out.with_stem(re.sub(r"~\d+$", "", out.stem) + f"~{n}")
            n += 1
        return render_project(p, out, res, tell, cancel=self.cancel)

    def still(self, t: float) -> Path:
        """Save the picture at t as a full-quality photo."""
        with self.lock:
            if self.project is None:
                raise ValueError("no project open")
            p = Project.from_dict(self.project.to_dict())
        name = (re.sub(r"[^\w\- ]+", "", p.title).strip() or "still").replace(" ", "_")
        n = 1
        while (out := self.folder / PHOTOS / f"{name}_{n}.jpg").exists():
            n += 1
        render_still(p, t, out)
        with self.lock:
            self.stills.append(out.name)
        return out

    def photos(self) -> list[dict]:
        from .stills import best
        return best(self.clips)

    def save_photos(self, items: list[dict]) -> list[str]:
        """Save moments of the videos as full-quality photos: the sharpest frame nearby, levelled and balanced, whole frame."""
        from .stills import sharpest
        with self.lock:
            p, folder, by_name = self.project, self.folder, {c.path.name: c for c in self.clips}
        made = []
        for d in items[:40]:
            path = self._source(str(d.get("source", "")))
            c = by_name.get(path.name)
            if c is None or c.kind != "video":
                raise ValueError("no such clip")
            t = sharpest(path, min(max(float(d.get("t", 0)), 0), max(c.duration - .1, 0)))
            i = info_of(path)
            cut = Cut(path.name, max(t - .02, 0), .5)
            one = Project(str(folder), [cut], look=p.look if p else "natural", look_amount=.6, auto_colour=True, aspect="16:9" if i["w"] >= i["h"] else "9:16")
            director.finish(cut, c, one, None)
            cut.move, cut.sway = "none", []
            n = 1
            while (out := folder / PHOTOS / f"{path.stem}_{n}.jpg").exists():
                n += 1
            render_still(one, 0, out, min(i["w"], i["h"], 2160))
            made.append(out.name)
        with self.lock:
            self.stills += made
        return made

    def search(self, text: str, like: tuple[str, float] | None) -> list[dict]:
        from . import search
        scorer = self.models[0] if self.models else None
        if text and not hasattr(scorer, "encode"):
            raise ValueError("Searching by words needs the vision model (the “vision” extra)")
        return search.find(self.clips, scorer, text, like)

    def sample(self, vibe: str) -> Path:
        """A few seconds of a soundtrack, from where it gets going."""
        if vibe not in VIBES:
            raise ValueError("no such soundtrack")
        out = self.samples / f"{vibe}.m4a"
        with self.sample_lock:
            if not out.exists():
                from scipy.io import wavfile
                m = compose(vibe, 30.0, 0)
                at = next((s["start"] for s in m.sections if s["energy"] >= .8), 6.0)
                x = m.audio[int(at * SR):int((at + 12) * SR)].copy()
                n = int(.8 * SR)
                x[-n:] *= np.linspace(1, 0, n)[:, None]
                wavfile.write(out.with_suffix(".wav"), SR, x)
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out.with_suffix(".wav")), "-c:a", "aac", "-b:a", "160k", str(out)], check=True, capture_output=True)
        return out

    def wave(self, n: int = 600) -> list[float]:
        """How loud the reel's music is, n steps along it, 0..1."""
        with self.lock:
            p = self.project
        m = music_for(p) if p and p.cuts else None
        if m is None:
            return []
        x = np.abs(m.audio).max(1) if m.audio.ndim > 1 else np.abs(m.audio)
        edges = np.linspace(0, len(x), n + 1).astype(int)
        v = np.array([np.sqrt((x[a:b] ** 2).mean()) if b > a else 0.0 for a, b in zip(edges, edges[1:])])
        return [round(float(q), 3) for q in v / max(float(v.max()), 1e-6)]

    def look(self, source: str, t: float, look: str) -> Path:
        """One frame as a colour look really shows it."""
        if look not in LOOKS:
            raise ValueError("no such look")
        base = self.thumb(source, t, 320)
        with self.lock:
            p = self.project
        g = next((c.grade for c in p.cuts if c.source == source and c.grade), {}) if p and p.auto_colour else {}
        out = base.with_name(f"{base.stem}_{look}_{hashlib.sha1(json.dumps(g, sort_keys=True).encode()).hexdigest()[:8]}.jpg")
        if not out.exists():
            from PIL import Image
            x = np.asarray(Image.open(base).convert("RGB"), np.float32) / 255
            x = np.clip(looks.grade(x, g, look, 1.0), 0, 1)
            tmp = out.with_suffix(f".{threading.get_ident()}.tmp")
            Image.fromarray((x * 255 + .5).astype(np.uint8)).save(tmp, "JPEG", quality=84)
            tmp.replace(out)
        return out

    # ---------------------------------------------------------------- what the window shows

    def state(self) -> dict:
        self.seen = time.monotonic()
        with self.lock:
            p = self.project
            d = {"folder": str(self.folder) if self.folder else "", "job": self.job, "queued": [q[0] for q in self.queue], "error": self.error,
                 "rev": self.rev, "draft": self.draft_rev, "exported": self.exported, "exports": self.exports, "trip": self.trip, "skipped": self.skipped, "inside": self.inside, "short": p.asked if p else 0, "finished": self.finished, "moments": len(self.moments), "hue": self.hue,
                 "project": p.to_dict() if p else None}
        if not p:
            d["files"], d["done"] = self.files, list(self.done)
        if p and p.cuts:
            try:
                m = music_for(p, synth=False)
                d["beats"], d["sections"] = (m.beats, m.sections) if m else ([], [])
            except Exception as e:                       # noqa: BLE001 - an unreadable song shouldn't stop editing
                d["beats"], d["sections"], d["error"] = [], [], d["error"] or str(e)
            d["missing"] = sorted({c.source for c in p.cuts if not (self.folder / c.source).is_file()})
            d["spans"] = [round(source_span(c), 3) for c in p.cuts]
        return d

    def thumb(self, source: str, t: float, w: int) -> Path:
        path = self._source(source)
        w = min(max(w, 80), 960)
        out = self.folder / C.OUTPUT_DIR / "thumbs" / f"{source}_{int(path.stat().st_mtime)}_{t:.1f}_{w}.jpg"
        if out.exists():
            return out
        from PIL import Image
        with self.thumb_slots:
            out.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix.lower() in C.PHOTO_EXTS:
                im = Image.fromarray(director.photo_sample(path, w)[0])
            else:
                fr = director.sample(path, [t], w)
                im = Image.fromarray(fr[0]) if len(fr) else Image.new("RGB", (w, w * 9 // 16), (30, 30, 34))
            tmp = out.with_suffix(f".{threading.get_ident()}.tmp")
            im.save(tmp, "JPEG", quality=82)
            tmp.replace(out)
        return out

    def preview(self, source: str, start: float, dur: float) -> Path:
        """A tiny silent loop of one moment, made the first time you hover over it."""
        path = self._source(source)
        dur = min(max(dur, .5), 6)
        out = self.folder / C.OUTPUT_DIR / "thumbs" / f"{source}_{int(path.stat().st_mtime)}_{start:.2f}_{dur:.2f}.mp4"
        if out.exists():
            return out
        with self.thumb_slots:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".{threading.get_ident()}.mp4")
            hw = ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", *hw, "-ss", f"{max(start, 0):.3f}", "-t", f"{dur:.3f}", "-i", str(light(path)), "-an",
                                "-vf", "fps=24,scale=400:-2,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27",
                                "-movflags", "+faststart", str(tmp)], capture_output=True)
            if r.returncode:
                tmp.unlink(missing_ok=True)
                raise ValueError("can't preview this moment")
            tmp.replace(out)
        return out

    def _source(self, name: str) -> Path:
        if not self.folder or not name or name != Path(name).name or name.startswith("."):
            raise ValueError("bad file name")
        path = self.folder / name
        if path.suffix.lower() not in C.VIDEO_EXTS + C.PHOTO_EXTS or not path.is_file():
            raise ValueError("no such clip")
        return path


def remember(path: Path) -> None:
    items = [str(path)] + [p for p in recents() if p != str(path)]
    try:
        RECENT.parent.mkdir(parents=True, exist_ok=True)
        RECENT.write_text(json.dumps(items[:8]))
    except OSError:
        pass


def forget(path: str) -> None:
    """Take a folder off the first screen. Nothing in the folder changes."""
    try:
        RECENT.write_text(json.dumps([p for p in recents() if p != path]))
    except OSError:
        pass


def recents() -> list[str]:
    try:
        return [p for p in json.loads(RECENT.read_text()) if isinstance(p, str) and Path(p).is_dir()]
    except (OSError, ValueError):
        return []


def recent_cards() -> list[dict]:
    """The folders on the first screen, with enough about each edit to recognise it."""
    out = []
    for i, r in enumerate(recents()):
        d = {"path": r, "name": Path(r).name}
        try:
            f = Path(r) / C.OUTPUT_DIR / "project.json"
            p = Project.load(f)
            d |= {"title": p.title, "style": STYLES[p.style]["label"], "length": round(p.total, 1), "aspect": p.aspect, "at": f.stat().st_mtime, "cuts": len(p.cuts), "clips": len({c.source for c in p.cuts})}
            w = wings.read(Path(r))
            d |= {"hue": w.get("hue", wings.PLAIN), "shots": w.get("n", min(len(p.cuts), wings.MOST))}
        except (OSError, ValueError, TypeError, KeyError):
            pass
        out.append({**d, "i": i})
    return out


def choose(what: str) -> str:
    """The system's own file dialog (macOS). '' when cancelled."""
    if platform.system() != "Darwin":
        raise ValueError("type the path instead: the file dialog needs macOS")
    script = ('POSIX path of (choose folder with prompt "Choose a folder of videos and photos")' if what == "folder" else
              'POSIX path of (choose file with prompt "Choose a song" of type {"public.audio"})')
    r = subprocess.run(["osascript", "-e", 'tell application "System Events" to activate', "-e",
                        f'tell application "System Events" to {script}'], capture_output=True, text=True)
    return r.stdout.strip().rstrip("/") if r.returncode == 0 else ""


OPTIONS = {
    "styles": {k: {"label": v["label"], "about": v["about"], "look": v["look"], "vibe": v["vibe"], "pace": v["pace"]} for k, v in STYLES.items()},
    "looks": list(LOOKS), "aspects": list(ASPECTS), "transitions": list(TRANSITIONS), "ramps": list(RAMPS), "gauges": journey.GAUGES, "lettering": {k: k.capitalize() for k in LETTERING},
    "vibes": {k: {"label": v["label"], "about": v["about"]} for k, v in VIBES.items()},
}


class Handler(BaseHTTPRequestHandler):
    studio: Studio
    key: str
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                     "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
                     "Referrer-Policy": "no-referrer", **(extra or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _allowed(self) -> bool:
        """Only this computer's own window: right address (no DNS tricks) and the right key."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)
        if host[0] not in ("127.0.0.1", "localhost") or host[-1] != str(self.server.server_address[1]):
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://{h}:{host[-1]}" for h in ("127.0.0.1", "localhost")):
            return False
        cookie = re.search(rf"(?:^|;\s*)butterfly_{self.server.server_address[1]}=([\w-]+)", self.headers.get("Cookie") or "")
        return bool(cookie) and hmac.compare_digest(cookie.group(1), self.key)

    def _file(self, path: Path, ctype: str | None = None, cache: bool = False) -> None:
        """Serve a file, with byte ranges so video can seek."""
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            a, b, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if m and (m[1] or m[2]):
                a = int(m[1]) if m[1] else max(size - int(m[2]), 0)
                b = min(int(m[2]), size - 1) if m[1] and m[2] else size - 1
                if a > b or a >= size:
                    return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(b - a + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "private, max-age=86400" if cache else "no-store")
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0:
                    chunk = f.read(min(left, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):       # the player moved on
                self.close_connection = True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        st = self.studio
        if u.path == "/" and "k" in q and hmac.compare_digest(q["k"].encode(), self.key.encode()):
            return self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": f"butterfly_{self.server.server_address[1]}={self.key}; HttpOnly; SameSite=Strict; Path=/"})
        if not self._allowed():
            return self._send(403, "Open Butterfly with the address it printed in the terminal.".encode(), "text/plain; charset=utf-8")
        try:
            if u.path == "/":
                return self._file(WEB / "app.html", "text/html; charset=utf-8")
            if u.path in ("/app.js", "/wings.js", "/app.css", "/logo.svg"):
                return self._file(WEB / u.path[1:])
            if u.path == "/api/state":
                return self._json(st.state())
            if u.path == "/api/options":
                return self._json({**OPTIONS, "recent": recent_cards(), "dialog": platform.system() == "Darwin", "search": not st.no_clip})
            if u.path == "/api/moments":
                return self._json(st.moments)
            if u.path == "/thumb":
                return self._file(st.thumb(q.get("source", ""), float(q.get("t", 0)), int(q.get("w", 320))), "image/jpeg", True)
            if u.path == "/preview":
                return self._file(st.preview(q.get("source", ""), float(q.get("start", 0)), float(q.get("dur", 2.5))), "video/mp4", True)
            if u.path == "/look":
                return self._file(st.look(q.get("source", ""), float(q.get("t", 0)), q.get("look", "")), "image/jpeg", True)
            if u.path == "/sample":
                return self._file(st.sample(q.get("vibe", "")), "audio/mp4", True)
            if u.path == "/wings":
                folder = Path(recents()[int(q.get("i", 0))])
                if not wings.read(folder):               # a reel from before reels had wings
                    wings.make(folder, Project.load(folder / C.OUTPUT_DIR / "project.json"))
                return self._file(folder / C.OUTPUT_DIR / "wings.jpg", "image/jpeg")
            if u.path == "/names.ttf":
                return self._file(WEB.parent / "assets" / "OldStandard-Italic.ttf", "font/ttf", True)
            if u.path == "/exported.mp4" and st.exports:
                return self._file(Path(st.exports[min(max(int(q.get("i", 0)), 0), len(st.exports) - 1)]), "video/mp4")
            if u.path == "/api/wave":
                return self._json(st.wave())
            if u.path == "/api/versions":
                return self._json(st.versions())
            if u.path == "/api/photos":
                return self._json(st.photos())
            if u.path == "/api/search":
                like = (q["source"], float(q.get("t", 0))) if "source" in q else None
                return self._json(st.search(q.get("q", ""), like))
            if u.path == "/draft.mp4" and st.folder:
                return self._file(st.folder / C.OUTPUT_DIR / "draft.mp4", "video/mp4")
            self._json({"error": "not found"}, 404)
        except (FileNotFoundError, IndexError):
            self._json({"error": "not found"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            self._json({"error": "Something went wrong with that. The details are in Butterfly's log."}, 500)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n < 5_000_000 else b""
        if not self._allowed() or not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json({"error": "not allowed"}, 403)
        st = self.studio
        try:
            d = json.loads(body or b"{}")
            if self.path == "/api/choose":
                return self._json({"path": choose("song" if d.get("what") == "song" else "folder")})
            if self.path == "/api/open":
                if not str(d.get("folder", "")).strip():
                    raise ValueError("choose a folder first")
                st.put("open", folder=str(d["folder"]).strip())
            elif self.path == "/api/make":
                if d.get("style") not in (None, "auto", *STYLES) or d.get("aspect") not in (None, *ASPECTS):
                    raise ValueError("unknown style or format")
                if d.get("length") is not None:
                    d["length"] = min(max(float(d["length"]), 5.0), 300.0)
                st.put("make", opts=d)
            elif self.path == "/api/project":
                return self._json({"rev": st.edit(d["project"], bool(d.get("snap")), d.get("base"))})
            elif self.path == "/api/export":
                shapes = d.get("aspects") or None
                if shapes and (not isinstance(shapes, list) or any(a not in ASPECTS for a in shapes)):
                    raise ValueError("unknown format")
                st.put("export", res=2160 if int(d.get("res", 1080)) >= 2160 else 1080, aspects=list(dict.fromkeys(shapes)) if shapes else None)
            elif self.path == "/api/still":
                return self._json({"file": st.still(float(d.get("t", 0))).name})
            elif self.path == "/api/close":
                st.close()
            elif self.path == "/api/forget":
                forget(str(d.get("path", "")))
            elif self.path == "/api/photos":
                return self._json({"files": st.save_photos(list(d.get("items") or []))})
            elif self.path == "/api/restore":
                return self._json({"rev": st.restore(str(d.get("name", "")))})
            elif self.path == "/api/cancel":
                st.cancel.set()
            elif self.path == "/api/reveal":
                name = str(d.get("still") or "")
                show = str(st.folder / PHOTOS / name) if name and name in st.stills else st.exported
                if show and platform.system() == "Darwin":
                    subprocess.run(["open", "-R", show], check=False)
            elif self.path == "/api/label":
                from .review import upsert_label
                st._source(d.get("clip", ""))
                upsert_label(st.folder / C.OUTPUT_DIR / "labels.json", d)
            else:
                return self._json({"error": "not found"}, 404)
            self._json({"ok": True})
        except Stale as e:
            self._json({"error": str(e), "stale": True}, 409)
        except (ValueError, KeyError, TypeError) as e:
            self._json({"error": str(e) or "bad request"}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:                                # noqa: BLE001 - the window should say something, not lose the line
            traceback.print_exc()
            self._json({"error": "Something went wrong with that. The details are in Butterfly's log."}, 500)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        """Without looking up this computer's name, which makes macOS ask about finding devices on the network."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, *a):                          # a browser dropping a connection is normal
        pass


def serve(studio: Studio, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """-> (server, the address that opens the window). Loopback only."""
    key = secrets.token_urlsafe(24)
    srv = Server(("127.0.0.1", port), type("AppHandler", (Handler,), {"studio": studio, "key": key}))
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/?k={key}"


def app_icon(size: int = 1024):
    """The LB butterfly with footage colours in its wings, on a pale tile, as macOS draws its icons."""
    from PIL import Image, ImageChops, ImageDraw
    from . import logo
    k, pad = 2, .098                                     # drawn at twice the size; the margin Apple's icons have
    n = size * k
    ink, ground = (21, 32, 27, 255), ((244, 247, 242), (211, 220, 211))
    wash = np.linspace(0, 1, n)[:, None, None] * (np.array(ground[1]) - ground[0]) + ground[0]
    im = Image.fromarray(np.broadcast_to(wash, (n, n, 3)).astype(np.uint8)).convert("RGBA")
    tile = Image.new("L", (n, n), 0)
    a, b = int(pad * n), int((1 - pad) * n)
    ImageDraw.Draw(tile).rounded_rectangle((a, a, b, b), radius=int(.185 * n), fill=255)
    scale, mid = .47 * n, np.array([n / 2, n * .54])
    lift = np.tan(np.radians(10))
    lobes = [logo.BOWLS[25 + 28:], logo.BOWLS[:25 + 28]]           # upper and lower bow
    # sea and sky, sun and sand, snow, forest: three cells to a wing, as in the app
    paints = {(1, 0): ("#1f6fb5", "#7fc4e8", "#f6c445"), (-1, 0): ("#0f8a94", "#9ad8dc", "#f28a4b"),
              (1, 1): ("#3f7d4e", "#a9c46c", "#e9dcc0"), (-1, 1): ("#123f6b", "#3d94c6", "#dfeef5")}
    d = ImageDraw.Draw(im)
    veins = []
    for (side, low), colours in paints.items():
        p = lobes[low] * [side, 1]
        p = np.stack([p[:, 0], p[:, 1] - lift * np.abs(p[:, 0])], 1) * scale + mid
        shape = Image.new("L", (n, n), 0)
        ImageDraw.Draw(shape).polygon([tuple(mid), *map(tuple, p)], fill=255)
        start, end = (-90, -10) if not low else (-10, 90)
        for c, colour in enumerate(colours):
            t = np.radians([start + (end - start) * (c + e) / 3 for e in (0, .5, 1)])
            fan = [tuple(mid)] + [(mid[0] + side * n * np.cos(x), mid[1] + n * np.sin(x)) for x in t]
            wedge = Image.new("L", (n, n), 0)
            ImageDraw.Draw(wedge).polygon(fan, fill=255)
            im.paste(Image.new("RGBA", (n, n), colour), (0, 0), ImageChops.multiply(shape, wedge))
            if c:
                edge = np.array([mid + np.array([side * np.cos(t[0]), np.sin(t[0])]) * r for r in np.linspace(0, .5 * n, 300)]).astype(int)
                veins.append([tuple(q) for q in edge if 0 <= q[0] < n and 0 <= q[1] < n and shape.getpixel(tuple(map(int, q)))])
    for v in veins:
        d.line(v, fill=ink, width=int(.009 * n))
    lines, _ = logo.strokes(2.05 / logo.SECONDS)               # wings open, before they start to beat
    for pts, thick in lines:
        r = logo.STROKE * .36 * thick * scale / 2
        pts = np.asarray(pts) * scale + mid
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        for t in np.arange(0, along[-1] + 2, 2):          # a round pen, moved in steps too small to see
            x, y = np.interp(t, along, pts[:, 0]), np.interp(t, along, pts[:, 1])
            d.ellipse((x - r, y - r, x + r, y + r), fill=ink)
    im.putalpha(tile)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def install_app(where: Path | None = None) -> Path:
    """Build Butterfly.app, a Mac app around this installation, into ~/Applications."""
    if platform.system() != "Darwin":
        sys.exit("The Mac app needs macOS")
    import plistlib
    env = {k: v for k, v in os.environ.items() if k != "SDKROOT"}      # conda may leave an empty or stale one
    if subprocess.run(["xcrun", "--sdk", "macosx", "--find", "swiftc"], capture_output=True, env=env).returncode:
        sys.exit("Building the app needs Apple's Command Line Tools. Run `xcode-select --install`, then try again.")
    app = (where or Path.home() / "Applications") / "Butterfly.app"
    with tempfile.TemporaryDirectory() as td:                  # built aside, so a failed build leaves the old app alone
        new = Path(td) / "Butterfly.app"
        mac, art = new / "Contents" / "MacOS", new / "Contents" / "Resources"
        mac.mkdir(parents=True)
        art.mkdir()
        r = subprocess.run(["xcrun", "--sdk", "macosx", "swiftc", "-O", "-swift-version", "5", "-target", f"{platform.machine()}-apple-macos14.0", "-o", str(mac / "Butterfly"),
                            str(Path(__file__).parent / "mac" / "Butterfly.swift")], capture_output=True, text=True, env=env)
        if r.returncode:
            sys.exit(f"The app couldn't be built:\n{r.stderr}")
        app_icon().save(art / "Butterfly.icns")
        path = os.pathsep.join(dict.fromkeys([str(Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg").parent), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]))
        from . import __version__
        (new / "Contents" / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleName": "Butterfly", "CFBundleDisplayName": "Butterfly", "CFBundleExecutable": "Butterfly", "CFBundleIdentifier": "local.butterfly.app",
            "CFBundlePackageType": "APPL", "CFBundleIconFile": "Butterfly", "CFBundleShortVersionString": __version__, "CFBundleVersion": __version__,
            "LSMinimumSystemVersion": "14.0", "LSApplicationCategoryType": "public.app-category.video", "NSHighResolutionCapable": True,
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
            "CFBundleDocumentTypes": [{"CFBundleTypeName": "Folder of clips", "CFBundleTypeRole": "Viewer", "LSHandlerRank": "Alternate", "LSItemContentTypes": ["public.folder"]}],
            "ButterflyPython": sys.executable, "ButterflySource": str(Path(__file__).resolve().parents[1]), "ButterflyPath": path}))
        subprocess.run(["codesign", "--force", "--sign", "-", str(new)], check=True, capture_output=True)
        app.parent.mkdir(parents=True, exist_ok=True)
        if app.exists():
            shutil.rmtree(app)
        shutil.move(new, app)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="butterfly-app", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--port", type=int, default=0, help="default: any free port")
    ap.add_argument("--no-open", action="store_true", help="print the address instead of opening it")
    ap.add_argument("--no-clip", action="store_true", help="skip the vision models (faster, less clever)")
    ap.add_argument("--install", action="store_true", help="build Butterfly.app into ~/Applications (macOS), then exit")
    ap.add_argument("--with-window", action="store_true", help=argparse.SUPPRESS)      # started by Butterfly.app: stop when its input closes
    ap.add_argument("--quit-when-closed", action="store_true", help="in a browser: stop a few minutes after its window is closed")
    args = ap.parse_args()
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found — install with `brew install ffmpeg`")
    if args.install:
        print(f"Installed {install_app()}")
        return
    st = Studio(args.no_clip)
    srv, url = serve(st, args.port)
    if args.folder:
        st.put("open", folder=str(args.folder))
    print(f"Butterfly is running at {url}\nCtrl+C stops it.", flush=True)
    if not args.no_open:
        threading.Timer(.3, webbrowser.open, (url,)).start()
    if args.with_window:
        def watch():
            sys.stdin.buffer.read()                      # held open by the app for as long as it runs
            st.cancel.set()
            srv.shutdown()
        threading.Thread(target=watch, daemon=True).start()
    if args.quit_when_closed:
        def idle():                                      # an open window asks for news at least once a minute
            while time.monotonic() - st.seen < 300 or st.job["kind"]:
                time.sleep(20)
            srv.shutdown()
        threading.Thread(target=idle, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    atexit.register(st.proxies.stop)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        st.cancel.set()                                  # Python waits for its helpers, and they stop at this


if __name__ == "__main__":
    main()
