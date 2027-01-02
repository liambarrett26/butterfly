"""GoPro telemetry (GPMF): motion, gravity, GPS and the wet-microphone flag, from the video file's own data track.

The format: https://github.com/gopro/gpmf-parser. Each second or so of video carries one payload of nested
key/type/size/repeat boxes. Cameras differ in what they record, so a stream that's missing or odd is skipped.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np

TYPES = {"b": ">i1", "B": ">u1", "s": ">i2", "S": ">u2", "l": ">i4", "L": ">u4", "f": ">f4", "d": ">f8", "j": ">i8", "J": ">u8", "q": ">i4", "Q": ">i8"}
WANTED = ("ACCL", "GYRO", "GRAV", "IORI", "GPS9", "GPS5", "MWET")


def _boxes(b: bytes):
    """(key, type, struct size, repeat, data) for each box at this level."""
    at = 0
    while at + 8 <= len(b):
        key, kind, size, repeat = struct.unpack(">4sBBH", b[at:at + 8])
        n = size * repeat
        if not key.strip(b"\0") or at + 8 + n > len(b):
            return
        yield key.decode("latin1"), chr(kind) if kind else "", size, repeat, b[at + 8:at + 8 + n]
        at += 8 + (n + 3) // 4 * 4


def _numbers(kind: str, size: int, repeat: int, data: bytes, layout: str = "") -> np.ndarray | None:
    """A box's values as floats, [repeat, columns]."""
    if kind == "?" and layout:                           # a mix of types, spelled out by the TYPE box
        if any(k not in TYPES for k in layout):
            return None
        rec = np.dtype([(str(i), TYPES[k]) for i, k in enumerate(layout)])
        if rec.itemsize != size:
            return None
        x = np.frombuffer(data, rec, repeat)
        return np.stack([x[n].astype(float) for n in rec.names], 1)
    if kind not in TYPES or not size:
        return None
    t = np.dtype(TYPES[kind])
    if not repeat or size % t.itemsize:
        return None
    return np.frombuffer(data, t).astype(float).reshape(repeat, -1)


def parse(payload: bytes) -> dict[str, np.ndarray]:
    """One payload -> {stream: scaled values [N, columns]}. GPS5 gets two more columns: fix (3 = 3D) and precision."""
    out: dict[str, np.ndarray] = {}
    for key, kind, _, _, device in _boxes(payload):
        if key != "DEVC" or kind:
            continue
        for key, kind, _, _, stream in _boxes(device):
            if key != "STRM" or kind:
                continue
            scale, layout, note, found = None, "", {}, []
            for k, t, size, repeat, data in _boxes(stream):
                if k == "SCAL":
                    scale = _numbers(t, size, repeat, data)
                elif k == "TYPE":
                    layout = data.rstrip(b"\0").decode("latin1")
                elif k in ("GPSF", "GPSP"):
                    x = _numbers(t, size, repeat, data)
                    note[k] = float(x[0, 0]) if x is not None and x.size else 0.0
                elif k in WANTED:
                    found.append((k, _numbers(t, size, repeat, data, layout)))
            for k, x in found:
                if x is None or not len(x):
                    continue
                if scale is not None and scale.size in (1, x.shape[1]):
                    x = x / np.where(scale.ravel() == 0, 1, scale.ravel())
                if k == "GPS5":
                    x = np.hstack([x, np.tile([note.get("GPSF", 3.0), note.get("GPSP", 0.0)], (len(x), 1))])
                if k not in out:                         # cameras with two of a kind: the first is the main one
                    out[k] = x
    return out


def _extract(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{stream: (seconds on the video's timeline, values [N, columns])}, {} without a telemetry track."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "d", "-show_entries", "stream=index,codec_tag_string", "-of", "json", str(path)],
                       capture_output=True, text=True)
    tracks = [s["index"] for s in json.loads(r.stdout or "{}").get("streams", []) if s.get("codec_tag_string") == "gpmd"]
    if r.returncode or not tracks:
        return {}
    i = f"0:{tracks[0]}"
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", i[2:], "-show_entries", "packet=pts_time,duration_time,size", "-of", "json", str(path)],
                          capture_output=True, text=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", i, "-c", "copy", "-f", "data", "-"], capture_output=True).stdout
    packets = json.loads(info.stdout or "{}").get("packets", [])
    if not packets or sum(int(p["size"]) for p in packets) != len(raw):
        return {}
    start = [float(p.get("pts_time") or 0) for p in packets]
    length = [b - a for a, b in zip(start, start[1:])] + [float(packets[-1].get("duration_time") or 0)]
    if len(start) > 1 and not .2 * length[-2] < length[-1] < 2 * length[-2]:
        length[-1] = length[-2]
    parts: dict[str, list] = {}
    at = 0
    for p, t0, d in zip(packets, start, length):
        n = int(p["size"])
        for k, x in parse(raw[at:at + n]).items():
            parts.setdefault(k, []).append((t0 + np.arange(len(x)) * d / len(x), x))
        at += n
    out = {}
    for k, ps in parts.items():
        ps = [q for q in ps if q[1].shape[1] == ps[0][1].shape[1]]
        out[k] = (np.concatenate([t for t, _ in ps]), np.concatenate([x for _, x in ps]))
    return out


def _gps(streams: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """-> (times, [[latitude, longitude, height m, speed m/s]]) where the camera had a 3D fix, glitches dropped."""
    if "GPS9" in streams and streams["GPS9"][1].shape[1] >= 9:       # …, days, seconds, precision, fix
        t, x = streams["GPS9"]
        ok = x[:, 8] >= 3
    elif "GPS5" in streams and streams["GPS5"][1].shape[1] >= 7:     # …, fix, precision × 100
        t, x = streams["GPS5"]
        ok = (x[:, 5] >= 3) & (x[:, 6] < 1000)
    else:
        return None
    ok &= (x[:, 3] < 70) & (np.abs(x[:, 0]) + np.abs(x[:, 1]) > 1e-6)
    return (t[ok], x[ok][:, :4]) if ok.sum() >= 2 else None


def load_gps(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Just the position track of a clip (see _gps)."""
    return _gps(_extract(path))


def load_telemetry(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {name: (t_seconds, values)} with values as float arrays.

    Names: accel (N,3) m/s², gyro (N,3) rad/s, grav (N,3) unit, steady (N,4) quaternion: how far
    HyperSmooth turned the picture away from the camera body, speed (N,) m/s, wet (N,)
    """
    streams = _extract(path)
    out = {name: streams[key] for key, name, cols in (("ACCL", "accel", 3), ("GYRO", "gyro", 3), ("GRAV", "grav", 3), ("IORI", "steady", 4))
           if key in streams and streams[key][1].shape[1] == cols}
    gps = _gps(streams)
    if gps is not None:
        out["speed"] = (gps[0], gps[1][:, 3])
    if "MWET" in streams:
        t, x = streams["MWET"]
        out["wet"] = (t, (x[:, 0] > 0).astype(float))
    return out
