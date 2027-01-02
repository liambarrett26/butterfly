"""Per-clip analysis (telemetry + audio + vision) with an on-disk cache."""

from __future__ import annotations

import json
import threading
import zipfile
import zlib
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config as C
from .gpmf import load_telemetry
from .signals import audio_features, telemetry_features, upside_down
from .vision import analyse_vision


@dataclass
class Clip:
    path: Path
    duration: float
    created: datetime
    has_audio: bool
    fps: float
    feats: dict = field(default_factory=dict)      # name -> array on the DT grid
    emb_t: np.ndarray | None = None                 # frame times for embeddings
    emb: np.ndarray | None = None                   # [N, D] float16 CLIP embeddings
    events: dict = field(default_factory=dict)      # drops, water_entries
    notes: list = field(default_factory=list)
    kind: str = "video"                             # "video" or "photo" (a photo is one frame, duration 0)
    size: tuple | None = None                       # display (width, height) when known (photos)
    info: dict = field(default_factory=dict)        # device; photos: capture-time details, burst_of
    sig: np.ndarray | None = None                   # photos: 32×24 grey signature (zero-mean, unit-norm)
    # filled by score.py
    q: np.ndarray | None = None
    interest: np.ndarray | None = None
    score: np.ndarray | None = None
    parts: dict = field(default_factory=dict)       # interest components (weighted)
    raw: dict = field(default_factory=dict)         # the same components before weighting (ranker features)
    gates: dict = field(default_factory=dict)       # quality multipliers per gate

    @property
    def n(self) -> int:
        return max(int(np.ceil(self.duration / C.DT)), 1)


def device_of(format_tags: dict, streams: list) -> str:
    """Camera or phone a video came from: QuickTime model tags (phones), GoPro handler names, else 'unknown'."""
    t = {k.lower(): v for k, v in format_tags.items()}
    for key in ("com.apple.quicktime.model", "model", "com.android.model"):
        if t.get(key):
            return str(t[key]).strip()
    if any("gopro" in str(s.get("tags", {}).get("handler_name", "")).lower() for s in streams):
        return "GoPro"
    return "unknown"


def probe(path: Path) -> tuple[float, datetime, bool, float, str]:
    """-> (duration s, creation time as naive UTC, has audio, fps, device)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration:format_tags:stream=codec_type,avg_frame_rate:stream_tags=handler_name",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    dur = float(info["format"].get("duration", 0))
    ct = info["format"].get("tags", {}).get("creation_time")
    try:
        created = datetime.fromisoformat(ct.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        created = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).replace(tzinfo=None)
    streams = info.get("streams", [])
    if not any(s.get("codec_type") == "video" for s in streams):
        raise ValueError(f"{path.name} has no picture")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    fps = 0.0
    for s in streams:
        if s.get("codec_type") == "video":
            num, _, den = s.get("avg_frame_rate", "0/1").partition("/")
            fps = float(num) / float(den or 1) if float(den or 1) else 0.0
            break
    return dur, created, has_audio, fps, device_of(info["format"].get("tags", {}), streams)


def location_of(path: Path) -> tuple[float, float] | None:
    """(lat, lon) from an ISO 6709 'location' tag (GoPro, phones), if the file has one."""
    import re
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)],
                         capture_output=True, text=True).stdout
    tags = {k.lower(): v for k, v in json.loads(out or "{}").get("format", {}).get("tags", {}).items()}
    loc = tags.get("location") or tags.get("com.apple.quicktime.location.iso6709") or ""
    m = re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", loc)
    return (float(m.group(1)), float(m.group(2))) if m else None


def cache_path(path: Path, cache_dir: Path, tag: str) -> Path:
    """Full file name (so IMG_1.HEIC and IMG_1.MOV don't collide) + size + mtime + version + model tag."""
    st = path.stat()
    return cache_dir / f"{path.name}_{st.st_size}_{int(st.st_mtime)}_v{C.CACHE_VERSION}_{tag}.npz"


def read_cache(path: Path) -> dict | None:
    """Everything in a cache file, or None if there is none or it was cut short (a full disk, a crash)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile, zlib.error):
        return None


def write_cache(path: Path, **arrays) -> None:
    """Written beside and then moved into place, so there is never half a file. No room to keep it is no reason to stop."""
    tmp = path.with_name(f"{path.stem}.{threading.get_ident()}.tmp.npz")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    except OSError:
        tmp.unlink(missing_ok=True)


def analyse_clip(path: Path, scorer, cache_dir: Path, tag: str, refresh: bool = False,
                 vision: bool = True, tagger=None, people=None, tell=None) -> Clip:
    """tell: called with the share of the clip that has been heard and watched, 0..1."""
    dur, created, has_audio, fps, device = probe(path)
    clip = Clip(path, dur, created, has_audio, fps, info={"device": device})
    cache = cache_path(path, cache_dir, tag)

    z = None if refresh else read_cache(cache)
    if z is not None and "__meta__" in z:
        meta = json.loads(str(z["__meta__"]))
        clip.feats = {k[2:]: z[k] for k in z if k.startswith("f_")}
        if "emb" in z:
            clip.emb_t, clip.emb = z["emb_t"], z["emb"]
        clip.events, clip.notes = meta["events"], meta["notes"] + ["cached"]
        return clip

    n = clip.n
    try:
        tel = load_telemetry(path)
    except Exception:                                    # noqa: BLE001 - odd telemetry is no reason to lose the clip
        tel = {}
    if not tel:
        clip.notes.append("no GPMF telemetry")
    feats, events = telemetry_features(tel, n)
    if has_audio:
        feats.update(audio_features(path, n))
        if tagger is not None:
            feats.update(tagger.tag(path, n, tell and (lambda s: tell(C.HEARING_SHARE * s))))

    vis = analyse_vision(path, scorer, people, upside_down(feats), tell and (lambda s: tell(C.HEARING_SHARE + (1 - C.HEARING_SHARE) * min(s / max(dur, .1), 1.0)))) if vision else {}
    if vis:
        grid = np.arange(n) * C.DT
        for k, v in vis.items():
            if k in ("t", "flow_t", "embedding", "source"):
                continue
            t = vis["flow_t"] if k in ("camera_shake", "subject_motion") else vis["t"]
            feats[k] = np.interp(grid, t, v)
        if "embedding" in vis:
            clip.emb_t, clip.emb = vis["t"], vis["embedding"]
        if str(vis["source"]) != path.name:
            clip.notes.append(f"vision from proxy {vis['source']}")
    clip.feats, clip.events = feats, events

    arrays = {f"f_{k}": v for k, v in feats.items()}
    if clip.emb is not None:
        arrays["emb_t"], arrays["emb"] = clip.emb_t, clip.emb
    meta = json.dumps({"events": events, "notes": clip.notes})
    write_cache(cache, __meta__=np.array(meta), **arrays)
    return clip
