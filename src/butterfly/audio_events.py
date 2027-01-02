"""Audio event tagging: laughter, cheering, splash, wind and speech, on the DT grid.

Uses an AudioSet classifier (AST, via Hugging Face transformers) on-device. It's optional
(the `audio` extra): without it, Butterfly skips these features. Weights download from
Hugging Face on first use, like CLIP's, and audio never leaves the machine.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from . import config as C
from .weights import GPU, local_first

SR = 16000  # AST's sample rate


class AudioTagger:
    def __init__(self, model_name: str = C.AUDIO_TAG_MODEL):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.fe = local_first(lambda: ASTFeatureExtractor.from_pretrained(model_name))
        self.model = local_first(lambda: ASTForAudioClassification.from_pretrained(model_name)).to(self.device).eval()
        self._trim(torch)
        ids = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.groups = {g: [ids[c] for c in classes if c in ids] for g, classes in C.AUDIO_EVENTS.items()}
        print(f"  audio events: {model_name.split('/')[-1]} on {self.device}", file=sys.stderr)

    def _trim(self, torch) -> None:
        """Let the model read just a window's own sound. As it comes it expects 10 s, so a 2 s window would be four
        fifths silence: five times the work, and real wind noise missed. Keeps the position marks of the first 2 s."""
        cfg, emb = self.model.config, self.model.audio_spectrogram_transformer.embeddings
        frames = int(C.AUDIO_TAG_WIN_S * 100) + 4
        rows = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
        cols = (frames - cfg.patch_size) // cfg.time_stride + 1
        at = emb.position_embeddings.data
        have = (at.shape[1] - 2) // rows                         # two marks come first that aren't places in the sound
        if cols >= have:
            return
        grid = at[:, 2:].reshape(1, rows, have, -1)[:, :, :cols]
        emb.position_embeddings = torch.nn.Parameter(torch.cat([at[:, :2], grid.reshape(1, rows * cols, -1)], 1), requires_grad=False)
        self.fe.max_length = frames

    def probabilities(self, x: np.ndarray, tell=None) -> tuple[np.ndarray, dict]:
        """Mono float32 audio at SR -> (window centre times, {group: max class probability per window}).
        tell: called with the share that has been heard, 0..1."""
        win, hop = int(C.AUDIO_TAG_WIN_S * SR), int(C.AUDIO_TAG_HOP_S * SR)
        starts = list(range(0, max(len(x) - win, 0) + 1, hop))
        probs = []
        for i in range(0, len(starts), 16):
            batch = [x[s:s + win] for s in starts[i:i + 16]]
            inp = self.fe(batch, sampling_rate=SR, return_tensors="pt")
            with GPU, self.torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in inp.items()}).logits
                probs.append(self.torch.sigmoid(logits).cpu().numpy())
            if tell:
                tell(min((i + 16) / len(starts), 1.0))
        p = np.concatenate(probs) if probs else np.zeros((0, 1))
        t = (np.array(starts) + win / 2) / SR
        return t, {g: (p[:, ids].max(axis=1) if len(p) and ids else np.zeros(len(t))) for g, ids in self.groups.items()}

    def tag(self, path: Path, n: int, tell=None) -> dict:
        """-> {group: probability array on the DT grid} for the clip's audio ({} if it can't be read)."""
        try:
            pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                                  "-f", "f32le", "-"], capture_output=True, check=True).stdout
        except subprocess.CalledProcessError:
            return {}
        x = np.frombuffer(pcm, np.float32)
        if len(x) < SR // 2:
            return {}
        t, groups = self.probabilities(x, tell)
        grid = np.arange(n) * C.DT
        return {f"ev_{g}": np.interp(grid, t, v) for g, v in groups.items()}


def load_tagger(enabled: bool):
    """-> (AudioTagger or None, cache-tag suffix). Quietly None when the audio extra isn't installed."""
    if not enabled:
        return None, ""
    try:
        return AudioTagger(), "+ast"
    except ImportError:
        return None, ""
    except Exception as e:  # weights unavailable offline, etc.
        print(f"  audio events unavailable ({type(e).__name__}: {e})")
        return None, ""
