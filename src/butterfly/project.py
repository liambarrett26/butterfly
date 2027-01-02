"""The edit itself: a list of cuts plus style, music and format, saved as plain JSON.

The director writes a Project, the engine renders it, and the app edits it. Nothing in it is a
copy of your footage: a cut is a file name, a start time and how to show it.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

FPS = 30
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5)}
TRANSITIONS = ("cut", "fade", "dip", "flash", "whip", "whip_up", "zoom", "slide", "leak")
RAMPS = ("none", "in", "out", "punch")
LOOKS = ("natural", "sunny", "cinematic", "vivid", "film", "mono")

# A style sets everything at once. Weights: how often each transition is used on section starts
# and on ordinary cuts; pace: cut length multiplier; punch: zoom kick on strong beats.
STYLES = {
    "sunny": {"label": "Sunny", "about": "Bright, warm and bouncy", "look": "sunny", "vibe": "sunny", "font": "Poppins-SemiBold.ttf",
              "big": ("zoom", "leak"), "small": ("cut", "cut", "cut", "whip", "slide"), "pace": 1.0, "punch": .035, "ramps": .25},
    "action": {"label": "Action", "about": "Fast cuts, whips and speed ramps", "look": "vivid", "vibe": "drive", "font": "BebasNeue-Regular.ttf",
               "big": ("flash", "zoom"), "small": ("cut", "cut", "whip", "zoom", "whip_up"), "pace": .8, "punch": .06, "ramps": .5},
    "cinematic": {"label": "Cinematic", "about": "Slow builds and film colours", "look": "cinematic", "vibe": "epic", "font": "DMSerifDisplay-Regular.ttf",
                  "big": ("dip", "flash"), "small": ("cut", "cut", "cut", "fade"), "pace": 1.25, "punch": 0.0, "ramps": .1},
    "chill": {"label": "Chill", "about": "Easygoing, soft and nostalgic", "look": "film", "vibe": "chill", "font": "Poppins-SemiBold.ttf",
              "big": ("leak", "fade"), "small": ("cut", "cut", "fade", "slide"), "pace": 1.2, "punch": 0.0, "ramps": 0.0},
    "calm": {"label": "Calm", "about": "Gentle fades over piano", "look": "natural", "vibe": "calm", "font": "DMSerifDisplay-Regular.ttf",
             "big": ("dip", "fade"), "small": ("fade", "fade", "cut"), "pace": 1.3, "punch": 0.0, "ramps": 0.0},
    "clean": {"label": "Clean", "about": "Straight cuts, true colours", "look": "natural", "vibe": "sunny", "font": "Poppins-SemiBold.ttf",
              "big": ("cut",), "small": ("cut",), "pace": 1.0, "punch": 0.0, "ramps": 0.0},
}
LETTERING = {"auto": "", "modern": "Poppins-SemiBold.ttf", "bold": "BebasNeue-Regular.ttf", "elegant": "DMSerifDisplay-Regular.ttf", "glass": "Poppins-SemiBold.ttf"}


def new_id() -> str:
    return uuid.uuid4().hex[:8]


@dataclass
class Cut:
    source: str                         # file name inside the project's folder
    start: float = 0.0                  # s in the source where the cut begins
    dur: float = 2.0                    # s on screen
    kind: str = "video"                 # video | photo
    speed: float = 1.0                  # playback speed of the source (0.5 = slow motion)
    ramp: str = "none"                  # speed ramp: in = rush in, out = rush out, punch = both
    transition: str = "cut"             # how this cut comes in (ignored on the first)
    tdur: float = 0.0                   # s of that transition, centred on the boundary
    fit: str = "auto"                   # auto | fill (crop, following the subject) | fit (blurred surround)
    focus: list = field(default_factory=list)   # [[s from cut start, x, y]] subject position, 0..1
    room: float = 1.0                   # below 1 a crop steps back to fit everyone in, over a blurred surround
    move: str = "none"                  # none | in | out | left | right: slow camera move
    roll: float = 0.0                   # degrees to turn the picture, to level the horizon
    sway: list = field(default_factory=list)    # [[s from cut start, degrees added to roll]]: horizon lock while the camera tilts
    turn: int = 0                       # quarter turns (0-3), for clips filmed the wrong way up
    grade: dict = field(default_factory=dict)   # automatic colour correction (looks.measure)
    mark: list = field(default_factory=list)    # [x, y] 0..1 where the closing logo sits, clear of people ([] = middle)
    head: float = .5                    # height of the title over this cut, 0..1, clear of people
    volume: float = 1.0                 # of the clip's own sound
    text: str = ""                      # caption on this cut
    score: float = 0.0
    why: str = ""
    locked: bool = False                # the director keeps it when remaking the edit
    id: str = field(default_factory=new_id)


@dataclass
class Project:
    folder: str
    cuts: list[Cut] = field(default_factory=list)
    title: str = ""
    subtitle: str = ""
    style: str = "sunny"
    look: str = "sunny"
    look_amount: float = 1.0
    auto_colour: bool = True
    aspect: str = "16:9"
    length: float = 30.0
    asked: float = 0.0                  # the length asked for, when there were fewer good moments than that
    music: dict = field(default_factory=lambda: {"mode": "original", "vibe": "sunny", "seed": 0, "path": "", "start": 0.0, "volume": 1.0, "bpm": 0.0})
    clip_audio: float = 0.35            # level of the clips' own sound under music
    ending: bool = True                 # fade out at the end
    logo: bool = True                   # the glass butterfly over the closing shot
    gauge: str = "off"                  # off | speed | full: read from the camera's GPS
    units: str = "metric"               # metric | imperial
    lettering: str = "auto"             # title font: auto = the style's
    punch: float = 0.0                  # zoom kick on strong beats (0 = none)
    version: int = 1

    @property
    def total(self) -> float:
        return sum(c.dur for c in self.cuts)

    def size(self, res: int) -> tuple[int, int]:
        """(w, h) where res is the short side (1080, 2160, 540 …)."""
        a, b = ASPECTS[self.aspect]
        k = res / min(a, b)
        return round(a * k / 2) * 2, round(b * k / 2) * 2

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(path)
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "Project":
        """Validate untrusted JSON: unknown keys are dropped, numbers are bounded, names are checked."""
        p = cls(folder=str(d.get("folder", "")))
        for f in fields(cls):
            if f.name in d and f.name not in ("cuts", "folder", "music", "version"):
                setattr(p, f.name, _coerce(d[f.name], getattr(p, f.name), f.name))
        m = d.get("music") or {}
        p.music.update({k: _coerce(m[k], p.music[k], k) for k in p.music if k in m})
        if p.music["mode"] not in ("original", "file", "none"):
            raise ValueError(f"unknown music mode {p.music['mode']!r}")
        for name, allowed in (("style", STYLES), ("look", LOOKS), ("aspect", ASPECTS), ("gauge", ("off", "speed", "full")), ("units", ("metric", "imperial")),
                              ("lettering", LETTERING)):
            if getattr(p, name) not in allowed:
                raise ValueError(f"unknown {name} {getattr(p, name)!r}")
        p.length = min(max(p.length, 3.0), 600.0)
        p.look_amount, p.clip_audio = min(max(p.look_amount, 0), 1.5), min(max(p.clip_audio, 0), 2)
        p.punch = min(max(p.punch, 0), .2)
        for c in d.get("cuts") or []:
            p.cuts.append(_cut(c))
        return p

    @classmethod
    def load(cls, path: Path) -> "Project":
        return cls.from_dict(json.loads(Path(path).read_text()))


VERSIONS = 30                           # earlier edits kept per folder


def set_aside(work: Path, p: Project | None = None) -> None:
    """Keep an edit (by default the one saved in this work folder) among its earlier versions, before another replaces it."""
    saved, place = work / "project.json", work / "versions"
    try:
        if p is None and not saved.exists():
            return
        place.mkdir(parents=True, exist_ok=True)
        f = place / f"{int(time.time() * 1000)}.json"
        f.write_bytes(saved.read_bytes()) if p is None else p.save(f)
        for old in sorted(place.glob("*.json"))[:-VERSIONS]:
            old.unlink()
    except OSError:
        pass


def _coerce(v, like, name: str):
    if isinstance(like, bool):
        return bool(v)
    if isinstance(like, int):
        return int(v)
    if isinstance(like, float):
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number")
        return v
    if isinstance(like, str):
        return str(v)[:500]
    return v


def _cut(d: dict) -> Cut:
    src = str(d.get("source", ""))
    if not src or src != Path(src).name or src.startswith("."):
        raise ValueError(f"bad source file name {src!r}")          # never outside the folder
    c = Cut(source=src)
    for f in fields(Cut):
        if f.name in d and f.name not in ("source", "focus", "sway", "grade", "mark"):
            setattr(c, f.name, _coerce(d[f.name], getattr(c, f.name), f.name))
    for name, allowed in (("transition", TRANSITIONS), ("ramp", RAMPS), ("fit", ("auto", "fill", "fit")),
                          ("kind", ("video", "photo")), ("move", ("none", "in", "out", "left", "right"))):
        if getattr(c, name) not in allowed:
            raise ValueError(f"unknown {name} {getattr(c, name)!r}")
    c.start, c.dur, c.speed = max(c.start, 0.0), min(max(c.dur, .2), 60.0), min(max(c.speed, .1), 8.0)
    c.tdur, c.roll, c.turn = min(max(c.tdur, 0.0), 2.0), min(max(c.roll, -45.0), 45.0), c.turn % 4
    c.head, c.room = min(max(c.head, .1), .9), min(max(c.room, .2), 1.0)
    c.volume = min(max(c.volume, 0.0), 4.0)
    c.focus = [[float(x) for x in p[:3]] for p in (d.get("focus") or []) if len(p) >= 3][:400]
    c.sway = [[float(x[0]), min(max(float(x[1]), -45.0), 45.0)] for x in (d.get("sway") or []) if len(x) >= 2][:400]
    c.mark = [min(max(float(x), .1), .9) for x in d.get("mark") or []][:2]
    c.mark = c.mark if len(c.mark) == 2 else []
    c.grade = {str(k): [float(x) for x in v] if isinstance(v, (list, tuple)) else float(v)
               for k, v in (d.get("grade") or {}).items() if isinstance(v, (int, float, list, tuple))}
    return c
