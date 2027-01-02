"""The best photographs hiding in the videos: sharp, well composed, all different."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import config as C
from .score import _ramp


def best(clips: list, top: int = 16) -> list[dict]:
    """-> [{source, t, kind, score}], best first. A photograph wants beauty and sharpness, not action or sound."""
    pool = []
    videos = [c for c in clips if c.kind == "video" and c.q is not None and "sharpness" in c.feats]
    if not videos:
        return []
    rank = lambda k: np.sort(np.concatenate([c.feats[k] for c in videos if k in c.feats] or [np.zeros(1)]))
    sharp, lovely, colour = rank("sharpness"), rank("aesthetic"), rank("colour")
    place = lambda v, ordered: np.searchsorted(ordered, v) / max(len(ordered), 1)      # 0..1 within this folder
    for c in videos:
        f, n = c.feats, len(c.q)
        s = .30 * place(f["sharpness"][:n], sharp) + .15 * (place(f["colour"][:n], colour) if "colour" in f else .5)
        s = s + .40 * (place(f["aesthetic"][:n], lovely) if "aesthetic" in f else .5)
        if "beauty" in f:                                                # Apple's own rating, -1..1
            s = s + .35 * f["beauty"][:n]
        if "n_people" in f:
            s = s + .12 * np.clip(f["n_people"][:n], 0, 1)
        if "camera_shake" in f:
            s = s * (1 - .5 * _ramp(f["camera_shake"][:n], .02, .12))
        s = s * np.clip(c.q, 0, 1)
        peak = (s == maximum_filter1d(s, max(int(3 / C.DT), 1))) & (s > 0)
        for i in np.flatnonzero(peak):
            e = None
            if c.emb is not None and len(c.emb):
                e = c.emb[int(np.argmin(np.abs(c.emb_t - i * C.DT)))].astype(np.float32)
            pool.append([float(s[i]), c, float(i * C.DT), e])
    out = []
    while pool and len(out) < top:
        def value(x):                                                    # a picture much like one already chosen is worth less
            same = max([float(x[3] @ y[3]) for y in out if x[3] is not None and y[3] is not None]
                       + [.9 if x[1] is y[1] and abs(x[2] - y[2]) < 6 else 0 for y in out], default=0)
            return x[0] - 1.1 * max(same - .72, 0) - .04 * sum(y[1] is x[1] for y in out)
        pool.sort(key=value)
        k = pool.pop()
        if out and value(k) < .3 * out[0][0]:
            break
        out.append(k)
    return [{"source": c.path.name, "t": round(min(t, max(c.duration - .1, 0)), 2), "kind": "video", "score": round(s, 3)} for s, c, t, _ in out]


def sharpest(path: Path, t: float, reach: float = .25) -> float:
    """The crispest moment within `reach` seconds of t: one frame of a moving camera can be far sharper than the next."""
    import cv2
    from .director import sample
    ts = [x for x in np.linspace(t - reach, t + reach, 9) if x >= 0]
    fr = sample(path, ts, 640)
    if len(fr) != len(ts):
        return t
    s = [cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() * (1 - .15 * abs(x - t) / reach) for f, x in zip(fr, ts)]
    return float(ts[int(np.argmax(s))])
