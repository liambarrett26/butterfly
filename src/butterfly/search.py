"""Find moments by describing them: "someone jumping in", "the chairlift", "sunset".

Uses the picture descriptions CLIP already made during the analysis, so a search takes a fraction of a second
and nothing is sent anywhere.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import config as C

PHRASES = ("{}", "a photo of {}", "a video frame of {}")
PLAIN = ("a photo", "a video frame", "a picture of something")
WINDOW_S = 2.5                       # a result is this long…
CLOSE = .012                         # cosine above "any picture at all" where words really fit (made-up words and absent things stay below)
APART_S = 4.0                        # …and this far from the next one in the same clip


def find(clips: list, scorer, text: str = "", like: tuple[str, float] | None = None, top: int = 24) -> list[dict]:
    """Moments that fit the words, or that look like another moment (source, time), best first. Each has match 0..1."""
    clips = [c for c in clips if c.emb is not None and len(c.emb)]
    if not clips:
        return []
    if like is not None:
        c = next((c for c in clips if c.path.name == like[0]), None)
        if c is None:
            return []
        want = c.emb[int(np.argmin(np.abs(c.emb_t - like[1])))].astype(np.float32)[None]
        plain = np.concatenate([c.emb for c in clips]).astype(np.float32).mean(0, keepdims=True)
    else:
        words = text.strip()[:200]
        if not words:
            return []
        want = scorer.encode([p.format(words) for p in PHRASES])
        plain = scorer.encode(list(PLAIN))
    unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
    want, plain = unit(want.mean(0)), unit(plain.mean(0))
    hits, every = [], []
    for c in clips:
        e = c.emb.astype(np.float32)
        s = e @ want - (1.0 if like is None else .5) * (e @ plain)                                 # what the words add over "any picture at all"
        every.append(s)
        if c.kind == "photo":
            hits.append((float(s[0]), c, 0.0))
            continue
        step = float(np.median(np.diff(c.emb_t))) if len(c.emb_t) > 1 else 1.0
        s = uniform_filter1d(s, max(int(round(1.5 / max(step, .05))), 1), mode="nearest")
        left = s.copy()
        for _ in range(6):
            i = int(left.argmax())
            if left[i] == -np.inf:
                break
            hits.append((float(s[i]), c, float(c.emb_t[i])))
            left[np.abs(c.emb_t - c.emb_t[i]) < APART_S] = -np.inf
    every = np.concatenate(every)
    mid, spread = float(np.median(every)), max(float(np.percentile(every, 84) - np.median(every)), 1e-3)
    hits.sort(key=lambda h: -h[0])
    out = []
    close = like is not None or hits[0][0] > CLOSE
    for s, c, t in hits[:top if close else 4]:
        z = (s - mid) / spread
        if out and z < .8:                                              # no better than the rest of the folder
            break
        start = min(max(t - WINDOW_S / 2, 0), max(c.duration - WINDOW_S, 0)) if c.kind == "video" else 0.0
        k = int(t / C.DT)
        q = float(c.q[min(k, len(c.q) - 1)]) if c.q is not None and len(c.q) else 1.0
        out.append({"source": c.path.name, "start": round(start, 2), "dur": WINDOW_S if c.kind == "photo" else round(min(WINDOW_S, c.duration), 2),
                    "kind": c.kind, "score": round(float(c.score[min(k, len(c.score) - 1)]), 3) if c.score is not None and len(c.score) else 0.0,
                    "why": "", "length": round(c.duration, 2), "match": round(float(np.clip(z / 4, 0, 1)), 3), "rough": q < .35, "close": close})
    return out
