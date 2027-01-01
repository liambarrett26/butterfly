"""Model weights: from this computer if they're here, downloaded only the first time."""

from __future__ import annotations

import threading


def local_first(load):
    """load() without touching the network; only if that fails, load() again with downloads allowed."""
    try:
        from huggingface_hub import constants
    except ImportError:
        return load()
    before = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = True
    try:
        return load()
    except Exception:                                    # noqa: BLE001 - not downloaded yet (each library says so differently)
        if before:                                       # the user asked for offline
            raise
    finally:
        constants.HF_HUB_OFFLINE = before
    return load()


# Clips are analysed side by side, but Apple's GPU driver can crash when two threads use torch at once, even
# on different models: whoever runs a model, or copies its answer back, holds this.
GPU = threading.Lock()
