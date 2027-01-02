"""Small copies of big clips, made in the background, so previews of 4K footage stay quick.

They live in <folder>/.butterfly/proxies and are only used for previews and measuring: exports
always read the original. Work pauses whenever the app is busy with something you're waiting for.
"""

from __future__ import annotations

import os
import platform
import signal
import subprocess
import threading
import time
from pathlib import Path

from . import config as C
from .colour import HDR_TRANSFERS
from .engine import LIGHT, info_of

SHORT = 720              # px, short side
BIG = 1920 * 1088        # px per frame: anything smaller is quick enough to read directly


def _command(src: Path, out: Path) -> list[str] | None:
    i = info_of(src)
    mac = platform.system() == "Darwin"
    k = SHORT / min(i["w"], i["h"])
    w, h = round(i["w"] * k / 2) * 2, round(i["h"] * k / 2) * 2
    if i["colour"]["transfer"] in HDR_TRANSFERS:                   # keep its 10 bits: previews convert it like the original
        if not mac:
            return None
        how = ["-c:v", "hevc_videotoolbox", "-profile:v", "main10", "-pix_fmt", "p010le", "-b:v", "8M", "-tag:v", "hvc1"]
    else:
        how = ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-allow_sw", "1"] if mac else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"]
        how += ["-pix_fmt", "yuv420p"]
    return ["ffmpeg", "-y", "-v", "error", *(["-hwaccel", "videotoolbox"] if mac else []), "-i", str(src), "-map", "0:v:0", "-an",
            "-vf", f"scale={w}:{h}:out_range=tv", "-fps_mode", "passthrough", "-video_track_timescale", "90000", "-g", "15", "-bf", "0", *how, str(out)]


class Proxies:
    """Makes them one at a time. busy() says when to stand aside."""

    def __init__(self, busy):
        self.busy, self.run, self.proc = busy, 0, None

    def start(self, folder: Path, files: list[Path]) -> None:
        self.run += 1                                              # a new folder replaces the old queue
        LIGHT.clear()
        where = folder / C.OUTPUT_DIR / "proxies"
        todo = []
        for f in files:
            i = info_of(f)
            if i["w"] * i["h"] <= BIG:
                continue
            small = where / f"{f.name}_{int(f.stat().st_mtime)}.mp4"
            if small.is_file():
                LIGHT[str(f)] = small
            else:
                todo.append((f, small))
        if todo:
            threading.Thread(target=self._make, args=(self.run, todo), daemon=True).start()

    def _make(self, run: int, todo: list[tuple[Path, Path]]) -> None:
        for src, small in todo:
            part = small.with_suffix(".part.mp4")
            cmd = _command(src, part)
            if cmd is None:
                continue
            while self.busy():
                time.sleep(.3)
            if run != self.run:
                return
            small.parent.mkdir(parents=True, exist_ok=True)
            p = self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            paused = False
            while p.poll() is None:
                if run != self.run:
                    p.kill()
                    p.wait()
                    break
                if self.busy() != paused:
                    paused = not paused
                    os.kill(p.pid, signal.SIGSTOP if paused else signal.SIGCONT)
                time.sleep(.1)
            # a copy that isn't the same length would show the wrong moment: then do without
            if run == self.run and p.returncode == 0 and abs(info_of(part)["dur"] - info_of(src)["dur"]) < .2:
                part.replace(small)
                LIGHT[str(src)] = small
            else:
                part.unlink(missing_ok=True)

    def stop(self) -> None:
        """On the way out: a paused ffmpeg would otherwise stay behind."""
        self.run += 1
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
