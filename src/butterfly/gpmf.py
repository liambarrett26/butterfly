"""GoPro GPMF telemetry: stream loading and GPS decoding."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

STREAMS = ["ACCL", "GYRO", "GRAV", "IORI", "GPS9", "GPS5", "MWET"]
# telemetrik 0.1.0 divides every GPS5 column by the first column's scale (1e7): height and speed need 1e3
GPS5_FIX = np.array([1, 1, 1e4, 1e4])
GPS9_SCALES = np.array([1e7, 1e7, 1e3, 1e3, 1e2, 1, 1e3, 1e2, 1])


def _times(s) -> np.ndarray:
    """Video-timeline seconds if available (pts_data), else the GPMF clock."""
    if s.pts_data:
        return np.array([t for t, _ in s.pts_data], dtype=float)
    return np.array([t for t, _ in s.data], dtype=float) / 1000.0


def _values(s) -> list:
    return [v for _, v in (s.pts_data or s.data)]


def _extract(path: Path) -> dict:
    from telemetrik import extract_all_telemetry
    try:
        return extract_all_telemetry(str(path), streams=STREAMS)
    except ValueError:
        return {}  # no GPMF track
    except Exception:
        out = {}
        for k in STREAMS:  # a single odd stream can break bulk parsing
            try:
                out.update(extract_all_telemetry(str(path), streams=[k]))
            except Exception:
                pass
        return out


def _gps(streams: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """-> (times, [[latitude, longitude, height m, speed m/s]]) where the camera had a 3D fix, glitches dropped."""
    t, v = [], []
    if "GPS9" in streams:
        s = streams["GPS9"]
        for at, raw in zip(_times(s), _values(s)):
            if isinstance(raw, (bytes, bytearray)):
                for off in range(0, len(raw) - 31, 32):
                    rec = np.array(struct.unpack(">7i2H", bytes(raw[off:off + 32])), float) / GPS9_SCALES
                    if rec[8] >= 3:
                        t.append(at)
                        v.append(rec[:4])
    elif "GPS5" in streams:
        s = streams["GPS5"]
        for at, raw in zip(_times(s), _values(s)):
            if len(raw) >= 7 and raw[5] >= 3:
                t.append(at)
                v.append(np.array(raw[:4], float) * GPS5_FIX)
    if len(t) < 2:
        return None
    t, v = np.array(t), np.array(v)
    ok = v[:, 3] < 70
    return (t[ok], v[ok]) if ok.sum() >= 2 else None


def load_gps(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Just the position track of a clip (see _gps)."""
    from telemetrik import extract_all_telemetry
    for key in ("GPS9", "GPS5"):
        try:
            d = extract_all_telemetry(str(path), streams=[key])
        except Exception:                                # noqa: BLE001 - no such stream
            continue
        if key in d:
            return _gps(d)
    return None


def load_telemetry(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {name: (t_seconds, values)} with values as float arrays.

    Names: accel (N,3) m/s², gyro (N,3) rad/s, grav (N,3) unit, steady (N,4) quaternion: how far
    HyperSmooth turned the picture away from the camera body, speed (N,) m/s, wet (N,)
    """
    streams = _extract(path)
    out = {}
    for key, name in (("ACCL", "accel"), ("GYRO", "gyro"), ("GRAV", "grav"), ("IORI", "steady")):
        if key in streams:
            s = streams[key]
            try:
                out[name] = (_times(s), np.array(_values(s), dtype=float).reshape(len(s.data), -1))
            except (ValueError, TypeError):
                pass

    gps = _gps(streams)
    if gps is not None:
        out["speed"] = (gps[0], gps[1][:, 3])

    if "MWET" in streams:
        s = streams["MWET"]
        vals = [v[0] if isinstance(v, (list, tuple)) else v for v in _values(s)]
        try:
            out["wet"] = (_times(s), (np.array(vals, dtype=float) > 0).astype(float))
        except (ValueError, TypeError):
            pass
    return out

