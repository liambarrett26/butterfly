"""Original soundtracks, composed and synthesised on the spot, and beat analysis for your own songs.

Each vibe is a small recipe: tempo, harmony, drums and instruments. A track is written to fit the
reel's exact length, with real sections (intro, build, main, break, final, outro), so the editor
knows every beat in advance instead of guessing it. Nothing is downloaded and nothing needs a
licence. `--music FILE` uses your own song, analysed with librosa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

SR = 48000

# bpm, root notes (MIDI), chord progressions as (semitones from root, quality)
VIBES = {
    "sunny": {"bpm": 112, "label": "Sunny", "about": "bright plucks and a bouncing beat", "roots": (57, 60, 62),
              "prog": [[(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")], [(5, "maj"), (0, "maj"), (7, "maj"), (9, "min")]]},
    "drive": {"bpm": 124, "label": "Drive", "about": "punchy bass for action", "roots": (52, 54, 57),
              "prog": [[(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")], [(0, "min"), (5, "min"), (8, "maj"), (10, "maj")]]},
    "epic": {"bpm": 96, "label": "Epic", "about": "big drums and rising strings", "roots": (50, 52, 55),
             "prog": [[(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")], [(8, "maj"), (10, "maj"), (0, "min"), (3, "maj")]]},
    "chill": {"bpm": 84, "label": "Chill", "about": "warm keys and lazy drums", "roots": (53, 55, 58),
              "prog": [[(0, "maj7"), (9, "min7"), (2, "min7"), (7, "dom7")], [(5, "maj7"), (4, "min7"), (2, "min7"), (0, "maj7")]]},
    "calm": {"bpm": 72, "label": "Calm", "about": "soft piano over slow pads", "roots": (55, 57, 60),
             "prog": [[(0, "maj"), (4, "min"), (5, "maj"), (0, "maj")], [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")]]},
}
CHORDS = {"maj": (0, 4, 7), "min": (0, 3, 7), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "dom7": (0, 4, 7, 10)}


@dataclass
class Music:
    """What the editor needs to know about a track. Times are seconds from the start of the reel."""
    beats: list[float]
    sections: list[dict]                       # {'name', 'start', 'end', 'energy' 0..1}
    bpm: float
    audio: np.ndarray | None = field(default=None, repr=False)     # [N, 2] float32 at SR
    downbeat: int = 0                          # index of the first bar line in beats

    def energy(self, t: float) -> float:
        return next((s["energy"] for s in self.sections if s["start"] <= t < s["end"]), 0.5)

    def section(self, t: float) -> str:
        return next((s["name"] for s in self.sections if s["start"] <= t < s["end"]), "main")


# ------------------------------------------------------------------ synthesis

def _hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def _t(d: float) -> np.ndarray:
    return np.arange(int(d * SR)) / SR


def _env(n: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """ADSR over n samples; a, d, r in seconds, s a level."""
    a, d, r = (max(int(x * SR), 1) for x in (a, d, r))
    e = np.full(n, s, float)
    e[:a] = np.linspace(0, 1, a)[:n]
    k = min(d, max(n - a, 0))
    if k:
        e[a:a + k] = np.linspace(1, s, d)[:k]
    r = min(r, n)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _filt(x: np.ndarray, f, kind: str, order: int = 2) -> np.ndarray:
    return sosfilt(butter(order, np.clip(f, 20, SR / 2 - 100), kind, fs=SR, output="sos"), x, axis=0)


def _saw(f: float, t: np.ndarray, rng, voices: int = 1, spread: float = 0.0) -> np.ndarray:
    """Band-limited (additive) saw, optionally detuned voices."""
    out = np.zeros(len(t))
    for v in range(voices):
        fv = f * 2 ** (spread * ((v / max(voices - 1, 1)) - 0.5) / 12)
        ph = rng.random()
        for h in range(1, min(int(9000 / fv), 28) + 1):
            out += np.sin(2 * np.pi * h * (fv * t + ph)) / h
    return out / voices * 0.6


def _pluck(m, d, rng):
    t = _t(d)
    f = _hz(m)
    x = sum(np.sin(2 * np.pi * f * h * t) * np.exp(-t * (5 + 3.5 * h)) / h ** 1.1 for h in range(1, 9))
    return x * _env(len(t), .002, .05, .9, .03) * .5


def _keys(m, d, rng):
    """Electric piano: FM with a fast bell attack."""
    t = _t(d)
    f = _hz(m)
    mod = np.sin(2 * np.pi * f * t) * 1.1 * np.exp(-3 * t) + .25 * np.sin(2 * np.pi * 14 * f * t) * np.exp(-22 * t)
    return np.sin(2 * np.pi * f * t + mod) * np.exp(-1.3 * t) * _env(len(t), .004, .1, .9, .12) * .5


def _piano(m, d, rng):
    t = _t(d)
    f = _hz(m)
    x = sum(np.sin(2 * np.pi * f * h * math.sqrt(1 + .0004 * h * h) * t) * np.exp(-t * (.8 + .55 * h)) * .75 ** h
            for h in range(1, 11))
    return x * _env(len(t), .003, .1, 1, .2) * .55


def _pad(m, d, rng):
    t = _t(d)
    x = _saw(_hz(m), t, rng, 3, .22)
    return _filt(x, 1400, "low") * _env(len(t), min(.5, d / 3), .2, .85, min(.6, d / 3)) * .5


def _strings(m, d, rng):
    t = _t(d)
    x = _saw(_hz(m), t, rng, 3, .18) * (1 + .12 * np.sin(2 * np.pi * 5.2 * t))
    return _filt(x, 3200, "low") * _env(len(t), .03, .1, .7, .05) * .5


def _bass(m, d, rng, bite=500):
    t = _t(d)
    f = _hz(m)
    x = np.sin(2 * np.pi * f * t) + .35 * _filt(_saw(f, t, rng), bite, "low")
    return np.tanh(1.3 * x) * _env(len(t), .005, .08, .8, .03) * .7


def _kick(deep=1.0):
    t = _t(.38)
    f = 46 + 130 * np.exp(-t * 34)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 8.5 / deep) + .25 * np.exp(-t * 400)) * .95


def _clap(rng):
    t = _t(.24)
    n = _filt(rng.standard_normal(len(t)), (900, 5200), "band")
    e = sum(np.exp(-np.clip(t - o, 0, None) * 90) * (t >= o) for o in (0, .011, .022)) * .4 + np.exp(-t * 19) * .6
    return n * e * .55


def _snare(rng):
    t = _t(.22)
    return (_filt(rng.standard_normal(len(t)), 1400, "high") * np.exp(-t * 20) * .42
            + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 26) * .5)


def _hat(rng, open_=False):
    t = _t(.26 if open_ else .06)
    return _filt(rng.standard_normal(len(t)), 7500, "high", 4) * np.exp(-t * (14 if open_ else 75)) * .6


def _tom(m=38):
    t = _t(.9)
    f = _hz(m) * (1 + .6 * np.exp(-t * 18))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5)
    return np.tanh(1.6 * x) * .7


def _riser(d, rng):
    t = _t(d)
    n = rng.standard_normal(len(t))
    lo, hi = _filt(n, (400, 1800), "band"), _filt(n, (2500, 9000), "band")
    x = t / d
    return (lo * (1 - x) + hi * x) * x ** 2.2 * .32


def _impact(rng):
    t = _t(2.2)
    return (np.sin(2 * np.pi * 38 * t) * np.exp(-t * 2.4) * .9
            + _filt(rng.standard_normal(len(t)), (200, 6000), "band") * np.exp(-t * 3.4) * .28)


def whoosh(d: float = 0.5, seed: int = 0) -> np.ndarray:
    """A soft air sweep peaking in the middle, for fast transitions. Mono at SR."""
    rng = np.random.default_rng(seed)
    t = _t(d)
    n = _filt(rng.standard_normal(len(t)), (350, 3800), "band")
    return (n * np.sin(np.pi * t / d) ** 3 * .5).astype(np.float32)


class _Mix:
    """Stereo buses: drums stay dry and punchy; music ducks under the kick and gets reverb."""

    def __init__(self, n: int):
        self.n = n
        self.drums, self.music, self.wet, self.low = (np.zeros((n, 2)) for _ in range(4))
        self.kicks: list[float] = []

    def add(self, bus, x, at, gain=1.0, pan=0.0):
        i = int(at * SR)
        if i >= self.n or i < 0:
            return
        x = x[: self.n - i]
        lr = np.array([math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)]) * math.sqrt(2)
        bus[i:i + len(x)] += x[:, None] * lr * gain

    def duck(self, depth: float, rel: float = .22) -> np.ndarray:
        g = np.ones(self.n)
        m = int(rel * 2.2 * SR)
        shape = 1 - depth * np.exp(-np.arange(m) / (rel * SR * .6))
        for k in self.kicks:
            i = int(k * SR)
            g[i:i + m] = np.minimum(g[i:i + m], shape[: max(self.n - i, 0)][: len(g[i:i + m])])
        return g[:, None]


def _sections(bars: int) -> list[tuple[str, int, float]]:
    """(name, bars, energy) filling a track of `bars`, shaped like a short trailer."""
    if bars <= 3:
        return [("main", bars, .8)]
    if bars <= 7:
        return [("intro", 1, .35), ("main", bars - 2, .85), ("outro", 1, .3)]
    intro, outro = (2, 1) if bars < 16 else (4, 2)
    rest = bars - intro - outro
    build = 2 if rest >= 8 else 1
    brk = 2 if rest >= 9 else (1 if rest >= 6 else 0)
    main = math.ceil((rest - build - brk) * .55) if brk else rest - build
    final = rest - build - brk - main
    out = [("intro", intro, .3), ("build", build, .55), ("main", main, .85)]
    if brk:
        out += [("break", brk, .35), ("final", final, 1.0)]
    return out + [("outro", outro, .25)]


def plan(vibe: str, length: float, bpm: float = 0.0) -> tuple[float, int, list[dict], list[float]]:
    """-> (bpm nudged so a whole number of bars fills `length`, bars, sections, beat times).

    bpm: keep this tempo instead (a reel edited by hand: its other cuts stay on the beat they were on)."""
    base = VIBES[vibe]["bpm"]
    bars = max(1, round(length * base / 240))
    if bpm and .88 <= bpm / base <= 1.12:
        bars = max(1, math.floor(length * bpm / 240 + .65))
    else:
        bpm = bars * 240 / length
    if not .88 <= bpm / base <= 1.12:             # very short reels: keep the tempo, let the tail ring
        bars, bpm = max(1, math.ceil(length * base / 240)), base
    bar = 240 / bpm
    secs, at = [], 0.0
    for name, n, energy in _sections(bars):
        secs.append({"name": name, "start": round(at, 4), "end": round(at + n * bar, 4), "energy": energy})
        at += n * bar
    beats = [i * bar / 4 for i in range(bars * 4 + 4) if i * bar / 4 <= length + 1e-6]
    return bpm, bars, secs, beats


def _inside(secs: list[dict], length: float) -> list[dict]:
    """Sections as heard: a short reel can end before the tune's last bars."""
    out = [{**s, "end": min(s["end"], length)} for s in secs if s["start"] < length - .05]
    out[-1]["end"] = length
    return out


def grid(vibe: str, length: float, bpm: float = 0.0) -> Music:
    """Beats and sections only, without synthesising (instant: the editor's planning step)."""
    bpm, _, secs, beats = plan(vibe, length, bpm)
    return Music(beats, _inside(secs, length), bpm)


def compose(vibe: str, length: float, seed: int = 0, bpm: float = 0.0) -> Music:
    """Write and synthesise an original track of exactly `length` seconds."""
    if vibe not in VIBES:
        raise ValueError(f"unknown vibe {vibe!r}: choose from {', '.join(VIBES)}")
    v = VIBES[vibe]
    rng = np.random.default_rng([seed, sorted(VIBES).index(vibe)])
    bpm, bars, secs, beats = plan(vibe, length, bpm)
    beat = 60 / bpm
    root = int(rng.choice(v["roots"]))
    prog = v["prog"][int(rng.integers(len(v["prog"])))]
    tail = 2.0
    mx = _Mix(int((length + tail) * SR))
    kick, kick_deep, clap, snare = _kick(), _kick(1.5), _clap(rng), _snare(rng)
    hats, ohat, tom, tom_hi = [_hat(rng) for _ in range(4)], _hat(rng, True), _tom(), _tom(45)
    scale = [0, 2, 4, 7, 9] if prog[0][1].startswith("maj") else [0, 3, 5, 7, 10]
    motif = [(int(rng.integers(5)), float(rng.random())) for _ in range(16)]     # one tune, repeated = memorable
    swing = .16 * beat / 2 if vibe == "chill" else 0.0

    for b in range(bars):
        t0 = b * 4 * beat
        sec = next(s for s in secs if s["start"] - 1e-3 <= t0 < s["end"] - 1e-3)
        name, e = sec["name"], sec["energy"]
        last_bar = t0 + 4 * beat >= sec["end"] - 1e-3
        off, quality = prog[b % len(prog)]
        if b == bars - 1:
            off, quality = prog[0] if prog[0][0] == 0 else (0, prog[-1][1])      # come home at the end
        notes = [root + off + c for c in CHORDS[quality]]
        notes = [n - 12 if n > root + 14 else n for n in notes]
        full, drums = name in ("main", "final"), name in ("main", "final", "build")
        at = lambda s16: t0 + s16 * beat / 4 + (swing if s16 % 4 == 2 else 0)    # sixteenth -> seconds

        # ---- harmony
        if vibe in ("sunny", "drive", "epic", "calm"):
            for i, n in enumerate(notes):
                mx.add(mx.wet, _pad(n, 4 * beat + .3, rng), t0, .10 + .07 * e, (-.5, .5, 0, .2)[i])
        if vibe == "sunny":
            for s in ((0, 3, 6, 8, 11, 14) if name != "intro" else (0, 6, 12)):
                for i, n in enumerate(notes):
                    mx.add(mx.music, _pluck(n + 12, .5, rng), at(s), .24 * (.6 + .4 * e), (-.35, .0, .35, .1)[i])
        elif vibe == "chill":
            for s, l in ((0, 2.6), (10, 1.2)):
                for i, n in enumerate(notes):
                    mx.add(mx.wet, _keys(n, l * beat, rng), at(s) + i * .012, .30, (-.3, -.1, .1, .3)[i])
        elif vibe == "epic" and name != "intro":
            for s in range(0, 16, 1 if name == "final" else 2):
                n = notes[(s // 2) % len(notes)] + (12 if s % 8 >= 4 else 0)
                mx.add(mx.wet, _strings(n, beat / 4 if name == "final" else beat / 2, rng), at(s),
                       .22 * e * (1.25 if s % 4 == 0 else .85), (-.45, .45)[s // 2 % 2])
        elif vibe == "calm":
            for k, s in enumerate((0, 3, 6, 8, 11, 14)):
                mx.add(mx.wet, _piano(notes[k % len(notes)] + (12 if k > 2 else 0), 2.2 * beat, rng), at(s),
                       .30 * (.7 + .5 * e), (-.25, .1, .3)[k % 3])

        # ---- melody: the motif, from the build on
        if name in ("main", "final", "break") or (name == "outro" and vibe in ("calm", "chill")):
            for s in range(0, 16, 2):
                deg, p = motif[s // 2 + (8 if b % 4 == 3 else 0)]
                if p < (.62 if full else .35):
                    m = root + 12 + scale[deg] + (12 if vibe in ("sunny", "calm") else 0)
                    voice = {"sunny": _pluck, "chill": _keys, "calm": _piano, "epic": _strings, "drive": _pluck}[vibe]
                    mx.add(mx.wet, voice(m, beat * 1.1, rng), at(s), .22 if vibe != "epic" else .15, .15)

        # ---- bass
        low = root + off - (24 if root + off > 55 else 12)
        if vibe == "drive" and drums:
            for s in range(16):
                if s % 4:
                    mx.add(mx.low, _bass(low, beat / 4, rng, 900), at(s), .30)
        elif vibe == "sunny" and full:
            for s, l in ((0, .7), (3, .5), (6, .7), (10, .5), (12, .9)):
                mx.add(mx.low, _bass(low, l * beat, rng), at(s), .40)
        elif name != "intro" or vibe == "epic":
            mx.add(mx.low, _bass(low, 3.6 * beat, rng, 260), t0, .30 * (.6 + .5 * e))
            if vibe == "chill" and full:
                mx.add(mx.low, _bass(low + 7, .8 * beat, rng, 260), at(14), .22)

        # ---- drums
        def hit(x, s, g, pan=0.0, is_kick=False):
            mx.add(mx.drums, x, at(s), g, pan)
            if is_kick:
                mx.kicks.append(at(s))
        if vibe in ("sunny", "drive"):
            if full:
                for s in (0, 4, 8, 12):
                    hit(kick, s, .62, is_kick=True)
                for s in (4, 12):
                    hit(clap, s, .50)
                for s in range(2, 16, 4):
                    hit(ohat, s, .19, .15)
                for s in range(16):
                    hit(hats[s % 4], s, .11 + .07 * (s % 2), .3)
            elif name == "build":
                for s in range(0, 16, 2 if last_bar else 4):
                    hit(clap if last_bar else kick, s, .28 + .02 * s, is_kick=not last_bar)
        elif vibe == "chill" and (full or name in ("build", "break")):
            for s in (0, 7, 10) if b % 2 else (0, 10):
                hit(kick_deep, s, .62, is_kick=True)
            for s in (4, 12):
                hit(snare, s, .42)
            for s in range(0, 16, 2):
                hit(hats[s // 2 % 4], s, .20 if s % 4 else .30, .25)
        elif vibe == "epic" and drums:
            for s in (0, 6, 8, 14) if full else (0, 8):
                hit(tom, s, .62 if s % 8 == 0 else .40, -.15, is_kick=s == 0)
            if full:
                for s in (3, 11, 12, 13):
                    hit(tom_hi, s, .26, .25)
                for s in (4, 12):
                    hit(snare, s, .24)
        elif vibe == "calm" and full:
            for s in (0, 10):
                hit(kick_deep, s, .30, is_kick=True)
            for s in range(2, 16, 4):
                hit(hats[s // 4], s, .12, .2)

        # ---- seams: risers into the big sections, an impact as they land
        if last_bar and name in ("build", "break") and vibe != "calm":
            d = 4 * beat if vibe != "chill" else 2 * beat
            mx.add(mx.wet, _riser(d, rng), t0 + 4 * beat - d, .30 if vibe != "chill" else .12)
        if abs(t0 - sec["start"]) < 1e-3 and full and vibe in ("epic", "drive", "sunny"):
            mx.add(mx.wet, _impact(rng), t0, .42 if vibe == "epic" else .22)

    # final chord rings out on the last downbeat of the outro
    k = int(1.5 * SR)
    ir = np.stack([np.random.default_rng(c).standard_normal(k) for c in (1, 2)], 1)
    ir *= np.exp(-np.arange(k) / (SR * .38))[:, None]
    ir = _filt(ir, (250, 6500), "band")
    ir /= np.sqrt((ir ** 2).sum(0))
    rev = np.stack([fftconvolve(mx.wet[:, c] + .25 * mx.music[:, c], ir[:, c])[: mx.n] for c in (0, 1)], 1)
    duck = mx.duck({"sunny": .55, "drive": .75, "chill": .35}.get(vibe, .2))
    out = (mx.music + mx.wet + .42 * rev) * duck * 1.7 + mx.low * duck ** 1.3 * .62 + mx.drums
    out = out + .9 * _filt(out, 2500, "high", 1)                    # air: synthesis is dull without it
    if vibe == "chill":
        out = _filt(out, 9000, "low", 1)
    out = _filt(out, 28, "high")
    out = out / (np.percentile(np.abs(out), 99.7) + 1e-9) * .72
    out = np.tanh(out * 1.15) / math.tanh(1.15) * .85
    out = out[: int(length * SR)]
    f = min(int(1.6 * SR), len(out) // 4)
    out[-f:] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None] ** 1.5
    out = np.clip(out, -.98, .98)
    return Music(beats, _inside(secs, length), bpm, out.astype(np.float32))


# ------------------------------------------------------------------ mastering

def loudness(x: np.ndarray) -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770-4: K-weighting, 400 ms blocks, both gates). [N, 2] at 48 kHz."""
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0)
    y = lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], y, axis=0)
    block, hop = int(.4 * SR), int(.1 * SR)
    if len(y) < block:
        return -99.0
    e = np.concatenate([[0], np.cumsum((y ** 2).sum(1))])
    p = np.array([(e[i + block] - e[i]) / block for i in range(0, len(y) - block + 1, hop)])
    db = lambda v: -.691 + 10 * np.log10(v + 1e-12)
    p = p[db(p) > -70]
    if not len(p):
        return -99.0
    p = p[db(p) > db(p.mean()) - 10]
    return float(db(p.mean()))


def master(x: np.ndarray, target: float = -14.0, ceiling: float = -2.5) -> np.ndarray:
    """Bring a mix to streaming loudness with a true-peak limiter (4x oversampled, looks 5 ms ahead), so nothing
    clips. ceiling is in dBTP, with room for what AAC adds. Quiet recordings are raised by 12 dB at most."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly
    if len(x) < SR // 2 or not np.abs(x).max() > 1e-4:
        return x.astype(np.float32)
    top, out, gain = 10 ** (ceiling / 20), x, 1.0
    for _ in range(3):                                           # limiting costs a little loudness: aim again
        gain = min(gain * 10 ** ((target - loudness(out)) / 20), 4.0)
        y = x * gain
        peak = np.abs(resample_poly(y, 4, 1, axis=0)).max(1)[: 4 * len(y)].reshape(-1, 4).max(1)
        n = int(.005 * SR) | 1
        need = maximum_filter1d(np.maximum(peak / top, 1.0), 2 * n + 1, mode="nearest")
        # release over ~80 ms, attack within the look-ahead
        rel = math.exp(-1 / (.08 * SR))
        db = np.log(need)
        held = np.maximum(db, _decay(db, rel))
        out = y * np.exp(-uniform_filter1d(held, n, mode="nearest"))[:, None]
        if abs(loudness(out) - target) < .3:
            break
    return out.astype(np.float32)


def true_peak(x: np.ndarray) -> float:
    """The highest level between samples too, as a player's converter would reach."""
    from scipy.signal import resample_poly
    return float(np.abs(resample_poly(x, 4, 1, axis=0)).max()) if len(x) else 0.0


def soften(x: np.ndarray, top: float) -> np.ndarray:
    """Turn down only the moments that go above `top`, smoothly."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    n = int(.01 * SR) | 1
    need = maximum_filter1d(np.maximum(np.abs(x).max(1) / max(top * .97, 1e-6), 1.0), 2 * n + 1, mode="nearest")
    return (x / uniform_filter1d(need, n, mode="nearest")[:, None]).astype(np.float32)


def _decay(x: np.ndarray, k: float, block: int = 64) -> np.ndarray:
    """Running maximum that falls away exponentially (k per sample), worked out in blocks."""
    n = -(-len(x) // block)
    m = np.pad(x, (0, n * block - len(x))).reshape(n, block).max(1)
    kb, v, out = k ** block, 0.0, np.empty(n)
    for i, a in enumerate(m):
        v = max(a, v * kb)
        out[i] = v
    return np.repeat(out, block)[: len(x)]


# ------------------------------------------------------------------ your own song

def load_audio(path: Path, start: float = 0.0, length: float | None = None) -> np.ndarray:
    """Any audio (or video) file as [N, 2] float32 at SR."""
    import subprocess
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(start, 0):.4f}"] + (["-t", f"{length:.4f}"] if length else [])
    r = subprocess.run(cmd + ["-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"can't read audio from {Path(path).name}: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).copy()


def track_beats(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Beat times and tempo of mono audio at SR. librosa when installed, else a small numpy tracker."""
    try:
        import librosa
        y = librosa.resample(x, orig_sr=SR, target_sr=22050)
        tempo, beats = librosa.beat.beat_track(y=y, sr=22050, units="time")
        if len(beats) >= 4:
            return np.asarray(beats, float), float(np.atleast_1d(tempo)[0])
    except ImportError:
        pass
    hop = 480                                                   # 10 ms
    n = len(x) // hop
    if n < 400:
        return np.zeros(0), 0.0
    k = 2048
    pad = np.pad(x, (k // 2, k))
    spec = np.abs(np.fft.rfft(np.stack([pad[i * hop:i * hop + k] for i in range(n)]) * np.hanning(k), axis=1))[:, :400]
    flux = np.clip(np.diff(np.log1p(20 * spec), axis=0, prepend=0), 0, None).sum(1)
    flux = np.clip(flux - np.convolve(flux, np.ones(50) / 50, "same"), 0, None)
    ac = np.correlate(flux, flux, "full")[n - 1:]
    lags = np.arange(33, 100)                                   # 60–180 bpm
    prior = np.exp(-.5 * (np.log2(6000 / lags / 115) / .7) ** 2)
    lag = int(lags[np.argmax(ac[lags] * prior)])
    score, back = flux.copy(), np.full(n, -1)                   # dynamic programming (Ellis 2007)
    w = np.arange(-2 * lag, -lag // 2)
    cost = -100 * np.log(-w / lag) ** 2 * flux.std()
    for i in range(2 * lag, n):
        c = score[i + w] + cost
        j = int(np.argmax(c))
        score[i] += c[j]
        back[i] = i + w[j]
    i = n - lag + int(np.argmax(score[-lag:]))
    out = []
    while i >= 0:
        out.append(i * hop / SR)
        i = back[i]
    return np.array(out[::-1]), 6000 / lag


def _looped(x: np.ndarray, n: int) -> np.ndarray:
    """A song shorter than the reel goes round again, from a downbeat to a downbeat, so the join can't be heard as a stumble."""
    loud = np.flatnonzero(np.abs(x).max(1) > .02 * float(np.abs(x).max()))
    x = x[: loud[-1] + 1] if len(loud) else x
    beats, _ = track_beats(x.mean(1))
    k = (len(beats) - 1) // 4 * 4
    a, b = (int(beats[0] * SR), int(beats[k] * SR)) if k >= 4 else (0, len(x))
    f = min(int(.02 * SR), (b - a) // 4)
    ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
    out, body = [x[:b].copy()], x[a:b]
    have = b
    while have < n:
        out[-1][-f:] *= 1 - ramp
        again = body.copy()
        again[:f] *= ramp
        out.append(again)
        have += len(body)
    return np.concatenate(out)[:n]


def analyse_song(path: Path, start: float, length: float) -> Music:
    """Beats, bar phase and loud/quiet sections of a stretch of your own song."""
    x = load_audio(path, start, length)
    if len(x) < SR:
        raise ValueError(f"{Path(path).name} has no audio at {start:.0f} s")
    if len(x) < (length - .3) * SR:
        x = _looped(x, int(length * SR))
    mono = x.mean(1)
    beats, bpm = track_beats(mono)
    if len(beats) < 8:                                          # no clear pulse: an even, calm grid
        beats, bpm = np.arange(0, length, .6), 100.0
    period = float(np.median(np.diff(beats)))
    head = np.arange(beats[0] - period, -period / 2, -period)[::-1]
    beats = np.concatenate([head[head >= 0], beats, np.arange(beats[-1] + period, length, period)])
    env = np.array([np.sqrt((mono[int(b * SR):int((b + .12) * SR)] ** 2).mean()) if b < len(mono) / SR - .12 else 0
                    for b in beats])
    low = _filt(mono, 150, "low")
    kick = np.array([np.sqrt((low[int(b * SR):int((b + .1) * SR)] ** 2).mean()) if b < len(mono) / SR - .1 else 0
                     for b in beats])
    phase = int(np.argmax([(env + 2 * kick)[p::4].mean() for p in range(4)]))
    bars = list(range(phase, len(beats), 4))
    edges = [0.0] + [float(beats[i]) for i in bars[1:]] + [length]
    rms = np.array([np.sqrt((mono[int(a * SR):max(int(b * SR), int(a * SR) + 1)] ** 2).mean() + 1e-12)
                    for a, b in zip(edges, edges[1:])])
    lo, hi = np.percentile(rms, [5, 95])
    e = np.clip((rms - lo) / (hi - lo + 1e-9), 0, 1) if hi > lo * 1.15 else np.full(len(rms), .75)
    secs: list[dict] = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        en = float(.25 + .75 * e[i])
        name = "main" if en > .6 else "break"
        if secs and secs[-1]["name"] == name:
            s = secs[-1]
            s["energy"] = (s["energy"] * (s["end"] - s["start"]) + en * (b - a)) / (b - s["start"])
            s["end"] = b
        else:
            secs.append({"name": name, "start": a, "end": b, "energy": en})
    if secs[0]["name"] == "break":
        secs[0]["name"] = "intro"
    x = x[: int(length * SR)]
    f = min(int(1.6 * SR), len(x) // 4)
    x[-f:] *= np.linspace(1, 0, f)[:, None] ** 1.5
    x *= .9 / max(float(np.abs(x).max()), 1e-6)
    return Music([float(b) for b in beats if b <= length + 1e-6], secs, bpm, x, phase)
