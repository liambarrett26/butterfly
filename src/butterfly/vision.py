"""Vision analysis: frame sampling, classic CV quality metrics, CLIP scoring."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import laplace, uniform_filter1d

from . import config as C
from .weights import GPU


# ------------------------------------------------------------------ frames

def proxy_for(path: Path) -> Path | None:
    """GoPro low-res proxy (GL01xxxx.LRV) next to GX01xxxx.MP4 / GH01xxxx.MP4, if present."""
    stem = path.stem
    if len(stem) < 3 or stem[:2].upper() not in ("GX", "GH"):
        return None
    for ext in (".LRV", ".lrv"):
        cand = path.with_name("GL" + stem[2:] + ext)
        if cand.exists():
            return cand
    return None


def display_size(path: Path) -> tuple[int, int]:
    """Display (width, height): the stored size, swapped when the video is rotated by ±90°.

    ffmpeg auto-rotates when decoding, so frames come out at the display size.
    """
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
                          "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = next((sd["rotation"] for sd in s.get("side_data_list", []) if "rotation" in sd),
               s.get("tags", {}).get("rotate", 0))       # side data (ffmpeg ≥ 5), or legacy tag
    return (h, w) if round(float(rot)) % 180 == 90 else (w, h)


def iter_frames(path: Path, fps: float, width: int, batch: int):
    """Yield (times, frames uint8 [B,H,W,3]) batches, decoding with VideoToolbox on macOS."""
    w0, h0 = display_size(path)
    h = max(2, int(round(width * h0 / w0 / 2)) * 2)
    cmd = ["ffmpeg", "-v", "error"]
    if platform.system() == "Darwin" and w0 * h0 > 1920 * 1088:      # up to 1080p the processor cores are quicker
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-i", str(path), "-map", "0:v:0", "-vf", f"fps={fps},scale={width}:{h}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    fsize = width * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(fsize * batch)
            k = len(buf) // fsize
            if k == 0:
                break
            frames = np.frombuffer(buf[:k * fsize], np.uint8).reshape(k, h, width, 3)
            yield (np.arange(idx, idx + k) / fps), frames
            idx += k
    finally:
        proc.stdout.close()
        proc.wait()


def classic_metrics(frames: np.ndarray, prev_gray: np.ndarray | None):
    """Per-frame sharpness, luma, blown-out fraction, colourfulness, frame change."""
    f = frames.astype(np.float32)
    gray = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    sharp = np.array([laplace(g).var() for g in gray])
    luma = gray.mean(axis=(1, 2))
    blown = (gray > 250).mean(axis=(1, 2))
    rg = f[..., 0] - f[..., 1]
    yb = 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    colour = (np.sqrt(rg.std(axis=(1, 2)) ** 2 + yb.std(axis=(1, 2)) ** 2)
              + 0.3 * np.sqrt(rg.mean(axis=(1, 2)) ** 2 + yb.mean(axis=(1, 2)) ** 2))
    prevs = np.concatenate([gray[:1] if prev_gray is None else prev_gray[None], gray[:-1]])
    change = np.abs(gray - prevs).mean(axis=(1, 2))
    return {"sharpness": sharp, "luma": luma, "blown": blown, "colour": colour,
            "change": change}, gray[-1]


def covered(frames: np.ndarray) -> np.ndarray:
    """0..1 per frame: how much of it is black and blurry while the rest is well lit: a door frame, a sleeve or a bag in front of the lens."""
    import cv2
    out = []
    for f in frames:
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (160, max(2, round(160 * f.shape[0] / f.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)
        smooth = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 2)), (0, 0), 2) < 2
        black = (g < 38) & smooth
        rest = g[~black]
        out.append(float(black.mean()) if rest.size > .05 * g.size and np.percentile(rest, 60) > 60 else 0.0)
    return np.array(out, np.float32)


def water_colour(frames: np.ndarray) -> np.ndarray:
    """0..1 per frame: does the light look filtered by water? Red is the weakest colour almost everywhere, and
    nothing bright is neutral (above water there is nearly always a cloud, glare or something white)."""
    f = frames[:, ::2, ::2].reshape(len(frames), -1, 3).astype(np.float32) / 255
    spread = f.max(2) - f.min(2)
    no_red = ((f[..., 0] <= f[..., 1]) & (f[..., 0] <= f[..., 2] + .03) & (spread > .06)).mean(1)
    neutral = ((spread < .10) & (f.max(2) > .5)).mean(1)
    return np.clip((no_red - .5) / .2, 0, 1) * np.clip((.10 - neutral) / .05, 0, 1)


# ------------------------------------------------------------------ optical flow

def flow_pairs(frames: np.ndarray, prev: np.ndarray | None):
    """Optical flow from each frame's predecessor -> ([B, 3] camera dx, dy, subject; px/frame), last grey.

    Camera motion is the median flow vector; subject motion is the 95th percentile of what
    remains after subtracting it. The clip's first frame has no predecessor and gets zeros.
    """
    import cv2

    h = max(2, int(round(C.FLOW_WIDTH * frames.shape[1] / frames.shape[2])))
    out = np.zeros((len(frames), 3), np.float32)
    for i, f in enumerate(frames):
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (C.FLOW_WIDTH, h), interpolation=cv2.INTER_AREA)
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            cam = np.median(fl.reshape(-1, 2), axis=0)
            out[i] = (cam[0], cam[1], np.percentile(np.linalg.norm(fl - cam, axis=2), 95))
        prev = g
    return out, prev


def motion_features(flow: np.ndarray, fps: float) -> dict:
    """Per-frame flow -> camera_shake and subject_motion, both in frame-widths per second.

    Shake is the jittery part of camera motion: the camera velocity minus its own
    FLOW_PAN_S moving average, so smooth pans and rides don't count (like the gyro high-pass).
    """
    v = flow[:, :2] * fps / C.FLOW_WIDTH
    pan = uniform_filter1d(v, size=max(int(C.FLOW_PAN_S * fps), 1), axis=0, mode="nearest")
    jitter2 = ((v - pan) ** 2).sum(axis=1)
    shake = np.sqrt(np.clip(uniform_filter1d(jitter2, size=max(int(0.5 * fps), 1), mode="nearest"), 0, None))
    return {"camera_shake": shake, "subject_motion": flow[:, 2] * fps / C.FLOW_WIDTH}


# ------------------------------------------------------------------ CLIP

class ClipScorer:
    def __init__(self, model_name: str = C.CLIP_MODEL, pretrained: str | None = C.CLIP_PRETRAINED):
        import torch
        import open_clip

        self.torch = torch
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        from .weights import local_first
        self.model = local_first(lambda: open_clip.create_model(model_name, pretrained=pretrained)).to(self.device).eval()
        cfg = getattr(self.model.visual, "preprocess_cfg", {}) or {}
        size = cfg.get("size", 224)
        self.size = size[0] if isinstance(size, (tuple, list)) else size
        self.mean = torch.tensor(cfg.get("mean", (0.48145466, 0.4578275, 0.40821073)),
                                 device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.get("std", (0.26862954, 0.26130258, 0.27577711)),
                                device=self.device).view(1, 3, 1, 1)
        tok = self.tokenise = open_clip.get_tokenizer(model_name)

        with torch.no_grad():
            def enc(texts):
                e = self.model.encode_text(tok(texts).to(self.device)).float()
                return e / e.norm(dim=-1, keepdim=True)
            self.pos = enc(C.POSITIVE_PROMPTS)
            self.neg = enc(C.NEGATIVE_PROMPTS)
            self.ordinary = enc(C.ORDINARY_PROMPTS)
            self.aes = enc([C.AESTHETIC_POS, C.AESTHETIC_NEG])
            self.water = enc(C.UNDERWATER_PROMPTS + C.ABOVE_WATER_PROMPTS)
            self.eventful, self.dull = enc(C.EVENTFUL_PROMPTS), enc(C.DULL_PROMPTS)
            self.body, self.clear = enc(C.BODY_PROMPTS), enc(C.CLEAR_PROMPTS)
        self.scale = float(self.model.logit_scale.exp().item()) if hasattr(self.model, "logit_scale") else 100.0
        print(f"  CLIP {model_name} ({pretrained or 'random'}) on {self.device}", file=sys.stderr)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Words -> [N, D] unit vectors that can be compared with the frames' embeddings."""
        with GPU, self.torch.no_grad():
            e = self.model.encode_text(self.tokenise(texts).to(self.device)).float()
            return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()

    def _prep(self, frames: np.ndarray):
        torch = self.torch
        x = torch.from_numpy(np.array(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        h, w = x.shape[-2:]
        s = self.size / min(h, w)
        x = torch.nn.functional.interpolate(x, size=(max(self.size, round(h * s)), max(self.size, round(w * s))),
                                            mode="bilinear", antialias=True, align_corners=False)
        h, w = x.shape[-2:]
        top, left = (h - self.size) // 2, (w - self.size) // 2
        x = x[..., top:top + self.size, left:left + self.size]
        return (x - self.mean) / self.std

    def score(self, frames: np.ndarray) -> dict:
        torch = self.torch
        with GPU, torch.no_grad():
            e = self.model.encode_image(self._prep(frames)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            sp, sn, sa = e @ self.pos.T, e @ self.neg.T, e @ self.aes.T
            k = min(3, sp.shape[1])
            semantic = sp.topk(k, dim=1).values.mean(dim=1)
            probs = torch.softmax(self.scale * torch.cat([sn, sp, e @ self.ordinary.T], dim=1), dim=1)
            bad = probs[:, :sn.shape[1]].sum(dim=1)
            aesthetic = sa[:, 0] - sa[:, 1]
            under = torch.softmax(self.scale * e @ self.water.T, dim=1)[:, :len(C.UNDERWATER_PROMPTS)].sum(dim=1)
            body = (e @ self.body.T).max(dim=1).values - (e @ self.clear.T).max(dim=1).values
            lively = (e @ self.eventful.T).topk(2, dim=1).values.mean(dim=1) - (e @ self.dull.T).topk(2, dim=1).values.mean(dim=1)
            return {"semantic": semantic.cpu().numpy(), "eventful": lively.cpu().numpy(), "body": body.cpu().numpy(), "clip_bad": bad.cpu().numpy(),
                    "aesthetic": aesthetic.cpu().numpy(), "underwater": under.cpu().numpy(),
                    "embedding": e.half().cpu().numpy()}


# ------------------------------------------------------------------ per clip

def analyse_vision(path: Path, scorer: ClipScorer | None, people=None, flipped: np.ndarray | None = None, tell=None) -> dict:
    """One decode at FLOW_FPS: optical flow on every frame, metrics and CLIP on every k-th (VISION_FPS).

    flipped: per DT step, whether the camera was upside down; those frames are judged the right way up.
    tell: called with how many seconds of the clip have been watched.
    -> {'t': times, metric: array, 'embedding': [N, D], 'flow_t': times, 'camera_shake', 'subject_motion'}
    """
    src = proxy_for(path) or path
    k = max(int(round(C.FLOW_FPS / C.VISION_FPS)), 1)
    parts, flows, flow_t, prev, prev_small, idx = [], [], [], None, None, 0
    for times, frames in iter_frames(src, C.VISION_FPS * k, C.VISION_WIDTH, C.CLIP_BATCH * k):
        if flipped is not None and len(flipped):
            over = flipped[np.minimum((times / C.DT).astype(int), len(flipped) - 1)]
            if over.any():
                frames = np.where(over[:, None, None, None], frames[:, ::-1, ::-1], frames)
        fl, prev_small = flow_pairs(frames, prev_small)
        flows.append(fl)
        flow_t.append(times)
        keep = (np.arange(idx, idx + len(frames)) % k) == 0
        idx += len(frames)
        m, prev = classic_metrics(frames[keep], prev)
        m["t"] = times[keep]
        if scorer is not None:
            m.update(scorer.score(frames[keep]))
        m["covered"] = covered(frames[keep])
        m["underwater"] = water_colour(frames[keep]) * np.clip((m.get("underwater", 1.0) - .4) / .4, 0, 1)
        if people is not None:
            m.update(people.detect(frames[keep]))
        parts.append(m)
        if tell:
            tell(float(times[-1]))
    if not parts:
        return {}
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    out["flow_t"] = np.concatenate(flow_t)
    out.update(motion_features(np.concatenate(flows), C.VISION_FPS * k))
    out["source"] = np.array(src.name)
    return out
