"""
butterfly-app — make and edit a reel in a window of your browser.

  butterfly-app                    # choose a folder in the app
  butterfly-app ~/Movies/GoPro     # start with this one

Runs a small server on 127.0.0.1, reachable only from this computer and only with the key in
the address it opens. Your footage is read in place and never leaves the machine. The edit is
saved as you go in <folder>/.butterfly/project.json. Ctrl+C stops it.
"""

from __future__ import annotations

import argparse
import atexit
import hmac
import json
import mimetypes
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import config as C
from . import director
from .engine import Cancelled, FrameCache, info_of, light, music_for, render_project, source_span
from .proxies import Proxies
from .project import ASPECTS, LOOKS, RAMPS, STYLES, TRANSITIONS, Project
from .soundtrack import VIBES

WEB = Path(__file__).parent / "web"
DRAFT_RES = 480
RECENT = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "butterfly" / "recent.json"


class Studio:
    """Everything behind the window. One worker thread does the heavy work, newest request first."""

    def __init__(self, no_clip: bool = False):
        self.no_clip = no_clip
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.folder: Path | None = None
        self.clips: list = []
        self.moments: list = []
        self.project: Project | None = None
        self.rev = 0                                     # goes up with every change to the project
        self.draft_rev = -1                              # the revision the draft video shows
        self.job = {"kind": "", "share": 0.0, "msg": ""}
        self.error = ""
        self.exported = ""
        self.queue: list[tuple[str, dict]] = []
        self.cancel = threading.Event()
        self.models = None
        self.cache = FrameCache()
        self.make_opts: dict = {}
        self.stale: dict[str, bool] = {}                 # cuts to measure again: id -> from scratch?
        self.thumb_slots = threading.Semaphore(4)
        self.proxies = Proxies(lambda: bool(self.job["kind"] or self.queue))
        self.seen = time.monotonic()                     # when the window last asked for anything
        threading.Thread(target=self._work, daemon=True).start()

    # ---------------------------------------------------------------- jobs

    def put(self, kind: str, **args) -> None:
        with self.lock:
            if kind in ("open", "make", "draft"):        # these make earlier drafts pointless
                self.queue = [q for q in self.queue if q[0] != "draft" and q[0] != kind]
                if self.job["kind"] == "draft" or kind == "open":
                    self.cancel.set()
            self.queue.append((kind, args))
            self.wake.notify()

    def _work(self) -> None:
        while True:
            with self.lock:
                while not self.queue:
                    self.job = {"kind": "", "share": 0.0, "msg": ""}
                    self.wake.wait()
                kind, args = self.queue.pop(0)
                self.cancel.clear()
                self.job = {"kind": kind, "share": 0.0, "msg": ""}
                if kind != "draft":
                    self.error = ""
            try:
                getattr(self, "_do_" + kind)(**args)
            except Cancelled:
                pass
            except Exception as e:                       # noqa: BLE001 - shown in the window
                traceback.print_exc()
                with self.lock:
                    self.error = str(e) or type(e).__name__

    def tell(self, share: float, msg: str) -> None:
        if self.cancel.is_set():
            raise Cancelled
        self.job = {"kind": self.job["kind"], "share": float(share), "msg": msg}

    def _load_models(self) -> None:
        if self.models is None:
            from .audio_events import load_tagger
            from .cli import load_scorer
            from .people import load_people
            self.tell(0, "Waking up the vision models")
            scorer, tag = load_scorer(False, self.no_clip, C.CLIP_MODEL, C.CLIP_PRETRAINED)
            tagger, a = load_tagger(not self.no_clip)
            people, b = load_people(not self.no_clip)
            self.models = (scorer, tag + a + b, tagger, people)

    def _do_open(self, folder: str) -> None:
        from .cli import analyse_folder, find_videos, score_folder
        from .photos import find_photos
        from .ranker import load_weights
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"{path} isn't a folder")
        files, photos = find_videos(path), find_photos(path)
        if not files and not photos:
            raise ValueError(f"No videos or photos in “{path.name}”. Butterfly looks in the folder itself, not in folders inside it.")
        with self.lock:
            self.folder, self.clips, self.moments, self.project, self.draft_rev, self.exported = path, [], [], None, -1, ""
        self._load_models()
        scorer, tag, tagger, people = self.models
        clips = analyse_folder(path, files, scorer, tag, False, True, photos, tagger, people, progress=self.tell)
        if not clips:
            raise ValueError("Nothing usable: every clip is shorter than a second")
        score_folder(clips, weights=load_weights("auto", path)[0])
        saved = path / C.OUTPUT_DIR / "project.json"
        project = None
        if saved.exists():
            try:
                project = Project.load(saved)
                project.folder = str(path)
                project.cuts = [c for c in project.cuts if (path / c.source).is_file()]
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                project = None
        with self.lock:
            self.clips, self.moments = clips, director.moments(clips)
            if project and project.cuts:
                self.project, self.rev = project, self.rev + 1
        remember(path)
        self.proxies.start(path, [c.path for c in clips if c.kind == "video"])
        if project and project.cuts:
            self.put("draft")
        else:
            self.put("make", opts={})

    def _do_make(self, opts: dict) -> None:
        if not self.clips:
            return
        now = {"style": self.project.style, "aspect": self.project.aspect, "length": self.project.length} if self.project else {}
        o = {**now, **self.make_opts, **opts}
        keep = o.pop("keep", False) and self.project or None
        music = dict(o.pop("music", {}) or {})
        allowed = {k: o[k] for k in ("length", "style", "aspect", "photos", "title", "seed") if o.get(k) is not None}
        self.make_opts = {k: v for k, v in allowed.items() if k != "title"}
        p = director.make(self.clips, self.folder, music=music, keep=keep, people=self.models[3], progress=self.tell, **allowed)
        if not p.cuts:
            raise ValueError("Nothing here is good enough to use: every moment is too dark, blurred or shaky")
        p = Project.from_dict(p.to_dict())               # same checks as edits from the window
        with self.lock:
            self.project, self.rev = p, self.rev + 1
            p.save(self.folder / C.OUTPUT_DIR / "project.json")
        self.put("draft")

    def edit(self, d: dict, snap: bool) -> int:
        """Take an edited project from the window; re-measure what changed, in the background."""
        with self.lock:
            if self.project is None:
                raise ValueError("no project open")
            p = Project.from_dict({**d, "folder": str(self.folder)})
            for c in p.cuts:
                if not (self.folder / c.source).is_file():
                    raise ValueError(f"no file {c.source}")
                if c.kind == "video":                    # stay inside the clip
                    limit = info_of(self.folder / c.source)["dur"] - .05
                    span = source_span(c)
                    if span > limit:
                        c.speed, c.ramp = max(c.speed * limit / span, .1), "none"
                        span = source_span(c)
                    c.start = min(c.start, max(limit - span, 0))
            old = {c.id: c for c in self.project.cuts}
            if snap:
                director.snap(p)
            for c in p.cuts:
                o = old.get(c.id)
                if o and o.source == c.source and o.grade:
                    c.grade, c.focus = o.grade, o.focus  # measured here; the window's copy may be older
                if (o and o.source != c.source) or not c.grade:
                    self.stale[c.id] = True
                elif o is None or abs(o.start - c.start) > .3 or o.fit != c.fit or p.aspect != self.project.aspect or abs(o.dur - c.dur) > .3:
                    self.stale.setdefault(c.id, False)
            self.project, self.rev = p, self.rev + 1
            self.make_opts = {}                          # the edit itself now says which format and style
            p.save(self.folder / C.OUTPUT_DIR / "project.json")
            self.put("draft")
            return self.rev

    def _do_draft(self) -> None:
        with self.lock:
            p, rev, folder, todo = self.project, self.rev, self.folder, dict(self.stale)
        if p is None or not p.cuts:
            return
        by_name = {c.path.name: c for c in self.clips}
        for c in p.cuts:
            if c.id in todo or not c.grade:
                roll, turn, vol, auto = c.roll, c.turn, c.volume, bool(c.sway)
                director.finish(c, by_name.get(c.source), p, self.models[3] if self.models else None)
                if c.id in todo and not todo[c.id]:      # a trim keeps hand-set levels
                    c.volume = vol
                    if not auto:
                        c.roll, c.turn, c.sway = roll, turn, []
                with self.lock:
                    if p is self.project:            # else a newer edit still needs it
                        self.stale.pop(c.id, None)
                self.tell(0, "Grading and framing")
        with self.lock:
            p.save(folder / C.OUTPUT_DIR / "project.json")
        out = folder / C.OUTPUT_DIR / "draft.mp4"
        render_project(p, out, DRAFT_RES, self.tell, draft=True, cache=self.cache, cancel=self.cancel)
        with self.lock:
            if rev == self.rev:
                self.draft_rev = rev

    def _do_export(self, res: int) -> None:
        with self.lock:
            p = Project.from_dict(self.project.to_dict())
        name = re.sub(r"[^\w\- ]+", "", p.title).strip() or "highlights"
        suffix = "" if p.aspect == "16:9" else "_" + p.aspect.replace(":", "x")
        out = self.folder / f"highlights_{name.replace(' ', '_')}{suffix}{'_4K' if res >= 2160 else ''}.mp4"
        n = 2
        while out.exists():                              # never replace an export you may have liked
            out = out.with_stem(re.sub(r"~\d+$", "", out.stem) + f"~{n}")
            n += 1
        render_project(p, out, res, self.tell, cancel=self.cancel)
        with self.lock:
            self.exported = str(out)

    # ---------------------------------------------------------------- what the window shows

    def state(self) -> dict:
        self.seen = time.monotonic()
        with self.lock:
            p = self.project
            d = {"folder": str(self.folder) if self.folder else "", "job": self.job, "queued": [q[0] for q in self.queue], "error": self.error,
                 "rev": self.rev, "draft": self.draft_rev, "exported": self.exported, "moments": len(self.moments),
                 "project": p.to_dict() if p else None}
        if p and p.cuts:
            try:
                m = music_for(p, synth=False)
                d["beats"], d["sections"] = (m.beats, m.sections) if m else ([], [])
            except Exception as e:                       # noqa: BLE001 - an unreadable song shouldn't stop editing
                d["beats"], d["sections"], d["error"] = [], [], d["error"] or str(e)
            d["spans"] = [round(source_span(c), 3) for c in p.cuts]
        return d

    def thumb(self, source: str, t: float, w: int) -> Path:
        path = self._source(source)
        w = min(max(w, 80), 960)
        out = self.folder / C.OUTPUT_DIR / "thumbs" / f"{source}_{int(path.stat().st_mtime)}_{t:.1f}_{w}.jpg"
        if out.exists():
            return out
        from PIL import Image
        with self.thumb_slots:
            out.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix.lower() in C.PHOTO_EXTS:
                im = Image.fromarray(director.photo_sample(path, w)[0])
            else:
                fr = director.sample(path, [t], w)
                im = Image.fromarray(fr[0]) if len(fr) else Image.new("RGB", (w, w * 9 // 16), (30, 30, 34))
            tmp = out.with_suffix(f".{threading.get_ident()}.tmp")
            im.save(tmp, "JPEG", quality=82)
            tmp.replace(out)
        return out

    def preview(self, source: str, start: float, dur: float) -> Path:
        """A tiny silent loop of one moment, made the first time you hover over it."""
        path = self._source(source)
        dur = min(max(dur, .5), 6)
        out = self.folder / C.OUTPUT_DIR / "thumbs" / f"{source}_{int(path.stat().st_mtime)}_{start:.2f}_{dur:.2f}.mp4"
        if out.exists():
            return out
        with self.thumb_slots:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".{threading.get_ident()}.mp4")
            hw = ["-hwaccel", "videotoolbox"] if platform.system() == "Darwin" else []
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", *hw, "-ss", f"{max(start, 0):.3f}", "-t", f"{dur:.3f}", "-i", str(light(path)), "-an",
                                "-vf", "fps=24,scale=400:-2,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27",
                                "-movflags", "+faststart", str(tmp)], capture_output=True)
            if r.returncode:
                tmp.unlink(missing_ok=True)
                raise ValueError("can't preview this moment")
            tmp.replace(out)
        return out

    def _source(self, name: str) -> Path:
        if not self.folder or not name or name != Path(name).name or name.startswith("."):
            raise ValueError("bad file name")
        path = self.folder / name
        if path.suffix.lower() not in C.VIDEO_EXTS + C.PHOTO_EXTS or not path.is_file():
            raise ValueError("no such clip")
        return path


def remember(path: Path) -> None:
    items = [str(path)] + [p for p in recents() if p != str(path)]
    try:
        RECENT.parent.mkdir(parents=True, exist_ok=True)
        RECENT.write_text(json.dumps(items[:8]))
    except OSError:
        pass


def recents() -> list[str]:
    try:
        return [p for p in json.loads(RECENT.read_text()) if isinstance(p, str) and Path(p).is_dir()]
    except (OSError, ValueError):
        return []


def choose(what: str) -> str:
    """The system's own file dialog (macOS). '' when cancelled."""
    if platform.system() != "Darwin":
        raise ValueError("type the path instead: the file dialog needs macOS")
    script = ('POSIX path of (choose folder with prompt "Choose a folder of videos and photos")' if what == "folder" else
              'POSIX path of (choose file with prompt "Choose a song" of type {"public.audio"})')
    r = subprocess.run(["osascript", "-e", 'tell application "System Events" to activate', "-e",
                        f'tell application "System Events" to {script}'], capture_output=True, text=True)
    return r.stdout.strip().rstrip("/") if r.returncode == 0 else ""


OPTIONS = {
    "styles": {k: {"label": v["label"], "about": v["about"], "look": v["look"], "vibe": v["vibe"]} for k, v in STYLES.items()},
    "looks": list(LOOKS), "aspects": list(ASPECTS), "transitions": list(TRANSITIONS), "ramps": list(RAMPS),
    "vibes": {k: {"label": v["label"], "about": v["about"]} for k, v in VIBES.items()},
}


class Handler(BaseHTTPRequestHandler):
    studio: Studio
    key: str
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                     "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
                     "Referrer-Policy": "no-referrer", **(extra or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _allowed(self) -> bool:
        """Only this computer's own window: right address (no DNS tricks) and the right key."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)
        if host[0] not in ("127.0.0.1", "localhost") or host[-1] != str(self.server.server_address[1]):
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://{h}:{host[-1]}" for h in ("127.0.0.1", "localhost")):
            return False
        cookie = re.search(r"(?:^|;\s*)butterfly=([\w-]+)", self.headers.get("Cookie") or "")
        return bool(cookie) and hmac.compare_digest(cookie.group(1), self.key)

    def _file(self, path: Path, ctype: str | None = None, cache: bool = False) -> None:
        """Serve a file, with byte ranges so video can seek."""
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            a, b, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if m and (m[1] or m[2]):
                a = int(m[1]) if m[1] else max(size - int(m[2]), 0)
                b = min(int(m[2]), size - 1) if m[1] and m[2] else size - 1
                if a > b or a >= size:
                    return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(b - a + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "private, max-age=86400" if cache else "no-store")
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0:
                    chunk = f.read(min(left, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):       # the player moved on
                self.close_connection = True

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        st = self.studio
        if u.path == "/" and "k" in q and hmac.compare_digest(q["k"].encode(), self.key.encode()):
            return self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": f"butterfly={self.key}; HttpOnly; SameSite=Strict; Path=/"})
        if not self._allowed():
            return self._send(403, "Open Butterfly with the address it printed in the terminal.".encode(), "text/plain; charset=utf-8")
        try:
            if u.path == "/":
                return self._file(WEB / "app.html", "text/html; charset=utf-8")
            if u.path in ("/app.js", "/app.css"):
                return self._file(WEB / u.path[1:])
            if u.path == "/api/state":
                return self._json(st.state())
            if u.path == "/api/options":
                return self._json({**OPTIONS, "recent": recents(), "dialog": platform.system() == "Darwin"})
            if u.path == "/api/moments":
                return self._json(st.moments)
            if u.path == "/thumb":
                return self._file(st.thumb(q.get("source", ""), float(q.get("t", 0)), int(q.get("w", 320))), "image/jpeg", True)
            if u.path == "/preview":
                return self._file(st.preview(q.get("source", ""), float(q.get("start", 0)), float(q.get("dur", 2.5))), "video/mp4", True)
            if u.path == "/draft.mp4" and st.folder:
                return self._file(st.folder / C.OUTPUT_DIR / "draft.mp4", "video/mp4")
            self._json({"error": "not found"}, 404)
        except FileNotFoundError:
            self._json({"error": "not found"}, 404)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n < 5_000_000 else b""
        if not self._allowed() or not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json({"error": "not allowed"}, 403)
        st = self.studio
        try:
            d = json.loads(body or b"{}")
            if self.path == "/api/choose":
                return self._json({"path": choose("song" if d.get("what") == "song" else "folder")})
            if self.path == "/api/open":
                if not str(d.get("folder", "")).strip():
                    raise ValueError("choose a folder first")
                st.put("open", folder=str(d["folder"]).strip())
            elif self.path == "/api/make":
                if d.get("style") not in (None, "auto", *STYLES) or d.get("aspect") not in (None, *ASPECTS):
                    raise ValueError("unknown style or format")
                if d.get("length") is not None:
                    d["length"] = min(max(float(d["length"]), 5.0), 300.0)
                st.put("make", opts=d)
            elif self.path == "/api/project":
                return self._json({"rev": st.edit(d["project"], bool(d.get("snap")))})
            elif self.path == "/api/export":
                st.put("export", res=2160 if int(d.get("res", 1080)) >= 2160 else 1080)
            elif self.path == "/api/cancel":
                st.cancel.set()
            elif self.path == "/api/reveal":
                if st.exported and platform.system() == "Darwin":
                    subprocess.run(["open", "-R", st.exported], check=False)
            elif self.path == "/api/label":
                from .review import upsert_label
                st._source(d.get("clip", ""))
                upsert_label(st.folder / C.OUTPUT_DIR / "labels.json", d)
            else:
                return self._json({"error": "not found"}, 404)
            self._json({"ok": True})
        except (ValueError, KeyError, TypeError) as e:
            self._json({"error": str(e) or "bad request"}, 400)


def serve(studio: Studio, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """-> (server, the address that opens the window). Loopback only."""
    key = secrets.token_urlsafe(24)
    srv = ThreadingHTTPServer(("127.0.0.1", port), type("AppHandler", (Handler,), {"studio": studio, "key": key}))
    srv.daemon_threads = True
    srv.handle_error = lambda *a: None                   # a browser dropping a connection is normal
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/?k={key}"


def install_launcher() -> Path:
    """A double-clickable Butterfly.app in ~/Applications that runs this installation."""
    if platform.system() != "Darwin":
        sys.exit("The launcher needs macOS")
    import plistlib
    import shlex
    app = Path.home() / "Applications" / "Butterfly.app"
    mac = app / "Contents" / "MacOS"
    mac.mkdir(parents=True, exist_ok=True)
    path = os.pathsep.join(dict.fromkeys([str(Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg").parent), "/usr/bin", "/bin"]))
    run = mac / "Butterfly"
    run.write_text(f"#!/bin/sh\nexport PATH={shlex.quote(path)}\nexec {shlex.quote(sys.executable)} -m butterfly.app --quit-when-closed\n")
    run.chmod(0o755)
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleName": "Butterfly", "CFBundleExecutable": "Butterfly", "CFBundleIdentifier": "local.butterfly.app",
        "CFBundlePackageType": "APPL", "CFBundleShortVersionString": "1.0"}))
    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="butterfly-app", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--port", type=int, default=0, help="default: any free port")
    ap.add_argument("--no-open", action="store_true", help="print the address instead of opening it")
    ap.add_argument("--no-clip", action="store_true", help="skip the vision models (faster, less clever)")
    ap.add_argument("--install", action="store_true", help="add Butterfly to ~/Applications (macOS), then exit")
    ap.add_argument("--quit-when-closed", action="store_true", help="stop a few minutes after the window is closed")
    args = ap.parse_args()
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found — install with `brew install ffmpeg`")
    if args.install:
        print(f"Installed {install_launcher()}")
        return
    st = Studio(args.no_clip)
    srv, url = serve(st, args.port)
    if args.folder:
        st.put("open", folder=str(args.folder))
    print(f"Butterfly is running at {url}\nCtrl+C stops it.", flush=True)
    if not args.no_open:
        threading.Timer(.3, webbrowser.open, (url,)).start()
    if args.quit_when_closed:
        def watch():                                     # an open window asks for news at least once a minute
            while time.monotonic() - st.seen < 300 or st.job["kind"]:
                time.sleep(20)
            srv.shutdown()
        threading.Thread(target=watch, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    atexit.register(st.proxies.stop)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        st.cancel.set()
        print("\nStopped.")


if __name__ == "__main__":
    main()
