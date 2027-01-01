"""Bring every source to one colour format (BT.709, limited range, 8-bit) before cutting.

Segments are joined without re-encoding, so the whole reel plays with one set of colour tags.
Sources that differ (GoPro full range, HDR phone video, photos) have to be converted first.

HDR (HLG or PQ) goes through a 3D LUT made here with numpy, because ffmpeg's own route
(`zscale` + `tonemap`) needs a library that many builds, Homebrew's included, may not have.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from . import config as C

HDR_TRANSFERS = ("arib-std-b67", "smpte2084")   # HLG (iPhone, GoPro), PQ (HDR10)
TAGS = "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
EXACT = "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"   # swscale's fast path darkens shadows by 2-3 levels
ENCODER_TAGS = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
# linear BT.2020 -> linear BT.709 (ITU-R BT.2087)
_2020_TO_709 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])


def probe_colour(path: Path) -> dict:
    """-> {'transfer', 'matrix', 'height'} of the first video stream ('' where the file doesn't say)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=color_transfer,color_space,height", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    known = lambda k: "" if s.get(k) in (None, "unknown", "unspecified") else s[k]
    return {"transfer": known("color_transfer"), "matrix": known("color_space"), "height": int(s["height"])}


def hdr_to_sdr(rgb: np.ndarray, transfer: str) -> np.ndarray:
    """BT.2020 HDR signal [..., 3] in 0..1 -> BT.709 SDR signal in 0..1.

    Follows the curve Macs and iPhones use when they show HDR video as SDR (C.HDR_CURVE, measured on real iPhone
    clips), so HDR shots sit next to ordinary ones the way people know them from Photos.
    """
    x = np.clip(np.asarray(rgb, float), 0, 1)
    if transfer == "smpte2084":
        m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
        p = x ** (1 / m2)
        nits = 10000 * (np.clip(p - c1, 0, None) / (c2 - c3 * p)) ** (1 / m1)
    else:                                                     # HLG, shown on a 1000-nit display
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        scene = np.where(x <= 0.5, x ** 2 / 3, (np.exp((x - c) / a) + b) / 12)
        luma = scene @ np.array([0.2627, 0.6780, 0.0593])
        nits = 1000 * scene * luma[..., None] ** 0.2
    luma = np.maximum(nits @ np.array([0.2627, 0.6780, 0.0593]), 1e-6)[..., None]
    at, to = np.array(C.HDR_CURVE).T
    want = np.where(luma < at[0], to[0] * luma / at[0], np.exp(np.interp(np.log(luma), np.log(at), np.log(to))))
    light = want + ((nits * want / luma) @ _2020_TO_709.T - want) * 1.1    # and a touch more colour, as there
    peak = light.max(axis=-1, keepdims=True)                  # a colour too bright for SDR gives up some colour, not its hue
    light = np.where(peak > 1, want + (light - want) * np.clip((1 - want) / np.maximum(peak - want, 1e-9), 0, 1), light)
    return np.clip(light, 0, 1) ** (1 / 2.4)


def write_lut(path: Path, transfer: str, size: int = 65) -> Path:
    """hdr_to_sdr as a .cube file for ffmpeg's lut3d (red varies fastest)."""
    g = np.linspace(0, 1, size)
    b, gr, r = np.meshgrid(g, g, g, indexing="ij")
    out = hdr_to_sdr(np.stack([r, gr, b], axis=-1).reshape(-1, 3), transfer)
    path.write_text(f"LUT_3D_SIZE {size}\n" + "".join("%.6f %.6f %.6f\n" % tuple(v) for v in out))
    return path


def to_reel(info: dict | None, w: int, h: int, luts: dict[str, Path]) -> str:
    """Filters turning a source into tagged BT.709 limited-range yuv420p. info=None: an RGB still.

    luts: {transfer: .cube path} for the HDR transfers. HDR is scaled to fit w×h first, so the LUT
    never runs on full 4K frames for a 1080p reel.
    """
    to709 = f"scale=out_color_matrix=bt709:out_range=tv:{EXACT},format=yuv420p,{TAGS}"
    if info is None:
        return to709
    if info["transfer"] in HDR_TRANSFERS:
        return (f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2:in_color_matrix=bt2020,"
                f"format=gbrp10le,lut3d=file='{luts[info['transfer']]}':interp=tetrahedral,{to709}")
    if not info["matrix"]:                                    # untagged: assume what players assume
        return f"setparams=colorspace={'bt709' if info['height'] >= 720 else 'smpte170m'},{to709}"
    return to709


def photo_to_srgb(im):
    """Photo with its embedded colour profile (iPhones use Display P3) converted to sRGB."""
    icc = im.info.get("icc_profile")
    if not icc:
        return im
    import io
    from PIL import ImageCms
    try:
        return ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"))
    except (ImageCms.PyCMSError, OSError):
        return im                                             # broken or non-RGB profile: leave as is
