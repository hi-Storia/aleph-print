"""Local web interface: options, progress and a 3D preview of the STL tiles. Serves on 127.0.0.1 only."""
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import asdict, fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import Params, build, closed, phases

PAGE, VIEWER = Path(__file__).with_name("ui.html"), Path(__file__).with_name("viewer.js")
# What the build says it is doing -> what the page says.
STAGES = {"Reading the 3D mesh": "Leggo la mesh 3D", "Mapping terrain and vegetation": "Analizzo terreno e vegetazione",
          "Measuring bridges and aqueducts": "Misuro ponti e acquedotti",
          "Rebuilding the buildings": "Ricostruisco gli edifici",
          "Rebuilding what OSM does not have": "Ricostruisco ciò che OSM non ha",
          "Rebuilding low roofs and terraces": "Ricostruisco tetti bassi e terrazze",
          "Adding roads and trees": "Preparo strade e alberi", "Building the solids": "Costruisco i solidi",
          "Fusing and checking the pieces": "Costruisco e verifico i pezzi"}


def child(capture, params, pipe):
    """The build, in a process of its own so that stopping it is immediate: sends "log" and "stage", then "done" or "error"."""
    try:
        folder, _ = build(capture, params, log=lambda *words: pipe.send(("log", " ".join(map(str, words)))),
                          progress=lambda phase, done=0, total=None: pipe.send(("stage", phase, done, total)))
        pipe.send(("done", folder.name))
    except BaseException as error:  # shown in the page, whatever it is
        pipe.send(("error", str(error) or type(error).__name__))


def pick_folder(start=None):
    """Native folder dialog; prints the choice. Runs as its own process (--pick-folder): Tk wants the main thread."""
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    sys.stdout.reconfigure(encoding="utf-8")
    print(filedialog.askdirectory(title="Cartella della cattura Aleph", mustexist=True, initialdir=start))


class Studio:
    """One capture, one build at a time."""

    def __init__(self, capture=None):
        self.capture = None
        self.log, self.running, self.error, self.last = [], False, None, None
        self.cancel = self.cancelled = False
        self.stage, self.fraction, self.started, self.ended, self.expected = "", None, 0.0, 0.0, 0.0
        self.process, self.params = None, Params()
        self.lock = threading.Lock()
        if capture:
            self.open(capture)

    def open(self, path):
        capture = Path(str(path).strip().strip('"')).resolve()
        missing = [name for name in ("mesh.glb", "map.osm") if not (capture / name).exists()]
        if missing:
            raise ValueError(f"{capture} non è una cattura Aleph con mesh 3D: manca {' e '.join(missing)}")
        if self.running:
            raise ValueError("un modello è in costruzione")
        self.capture, self.log, self.error, self.last, self.cancelled = capture, [], None, None, False

    def browse(self):
        if self.running:
            raise ValueError("un modello è in costruzione")
        command = [sys.executable] + ([] if getattr(sys, "frozen", False) else ["-m", "alephprint"])
        start = self.capture.parent if self.capture else Path.home()
        path = subprocess.run(command + ["--pick-folder", str(start)], capture_output=True, encoding="utf-8").stdout.strip()
        if path:
            self.open(path)

    def runs(self):
        """Finished print folders, newest first."""
        if not self.capture or not (self.capture / "print").is_dir():
            return []
        found = [d for d in (self.capture / "print").glob("print_*") if (d / "build.json").exists() and (d / "plan.json").exists()]
        return [d.name for d in sorted(found, key=lambda d: (d / "build.json").stat().st_mtime, reverse=True)]

    def folder(self, name):
        if not self.capture or Path(name).name != name or not name.startswith("print_"):
            raise ValueError("modello sconosciuto")
        return self.capture / "print" / name

    def run(self, name):
        folder = self.folder(name)
        plan = json.loads((folder / "plan.json").read_text())
        report = json.loads((folder / "build.json").read_text())
        k, (ex0, ey0) = plan["summary"]["mm_per_m"], plan["extent"][:2]
        checks = {t["name"]: t for t in report["tiles"]}
        tiles = [dict(checks[t["name"]], closed=closed(checks[t["name"]]), offset=[(t["x"][0] - ex0) * k, (t["y"][0] - ey0) * k]) for t in plan["tiles"] if t["name"] in checks]
        return dict(name=name, folder=str(folder), summary=plan["summary"], tiles=tiles, material=report.get("material"), issues=report["issues"])

    def start(self, body):
        with self.lock:
            if not self.capture:
                raise ValueError("apri prima una cattura")
            if self.running:
                raise ValueError("un modello è già in costruzione")
            params = Params(**{f.name: f.type(body[f.name]) for f in fields(Params) if f.name in body})
            self.expected = sum(phases(self.capture, self.capture / "print").values())
            self.running, self.error, self.log, self.last, self.params = True, None, [], None, params
            self.cancel = self.cancelled = False
            self.process = None
            self.stage, self.fraction, self.started = "Avvio", None, time.time()
        threading.Thread(target=self.work, args=(params,), daemon=True).start()

    def work(self, params):
        receive, send = multiprocessing.Pipe(duplex=False)
        self.process = multiprocessing.Process(target=child, args=(self.capture, params, send), daemon=True)
        self.process.start()
        send.close()
        if self.cancel:  # stopped before the process existed
            self.process.terminate()
        result = None
        try:
            while True:
                kind, *rest = receive.recv()
                if kind == "log":
                    self.log.append(rest[0])
                elif kind == "stage":
                    phase, done, total = rest
                    self.stage = STAGES.get(phase, phase) + (f": {min(done + 1, total)} di {total}" if total else "")
                    self.fraction = done / total if total else None
                else:
                    result = kind, rest[0]
        except (EOFError, OSError):  # the process ended, or was killed
            pass
        self.process.join()
        if self.cancel:
            self.cancelled = True
        elif result and result[0] == "done":
            self.last = result[1]
        else:
            self.error = result[1] if result else "il calcolo si è chiuso senza spiegazioni"
        self.ended, self.running = time.time(), False

    def stop(self):
        """Kill the build. Nothing half-written counts: caches and plans are renamed into place, build.json comes last."""
        if self.running:
            self.cancel = True
            if self.process and self.process.is_alive():
                self.process.terminate()

    def state(self):
        return dict(capture=str(self.capture) if self.capture else None, defaults=asdict(Params()), params=asdict(self.params), running=self.running, error=self.error,
                    last=self.last, log=self.log[-200:], runs=self.runs(), stage=self.stage, fraction=self.fraction,
                    seconds=int((time.time() if self.running else self.ended) - self.started), expected=self.expected, cancelling=self.running and self.cancel, cancelled=self.cancelled)


def handler(studio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, status=200, kind="application/json"):
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            """Only this machine's own page may talk to the server (no other site, no rebinding)."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            return host in ("127.0.0.1", "localhost") and (not origin or urlsplit(origin).netloc == self.headers.get("Host"))

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if not self.local():
                    return self.reply(dict(error="forbidden"), 403)
                if url.path == "/":
                    return self.reply(PAGE.read_bytes(), kind="text/html; charset=utf-8")
                if url.path == "/viewer.js":
                    return self.reply(VIEWER.read_bytes(), kind="text/javascript; charset=utf-8")
                if url.path == "/api/state":
                    return self.reply(studio.state())
                if url.path == "/api/run":
                    return self.reply(studio.run(parse_qs(url.query)["name"][0]))
                parts = unquote(url.path).split("/")
                if len(parts) == 4 and parts[1] == "stl" and parts[3].endswith(".stl") and Path(parts[3]).name == parts[3]:
                    path = studio.folder(parts[2]) / parts[3]
                    self.send_response(200)
                    self.send_header("Content-Type", "model/stl")
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with open(path, "rb") as f:
                        return shutil.copyfileobj(f, self.wfile)
                self.reply(dict(error="not found"), 404)
            except (ValueError, KeyError, OSError) as error:
                self.reply(dict(error=str(error)), 400)

        def do_POST(self):
            try:
                if not self.local():
                    return self.reply(dict(error="forbidden"), 403)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/api/build":
                    studio.start(body)
                elif self.path == "/api/cancel":
                    studio.stop()
                elif self.path == "/api/capture":
                    studio.open(body["path"])
                elif self.path == "/api/browse":
                    studio.browse()
                elif self.path == "/api/open":
                    folder = studio.folder(body["name"])
                    os.startfile(folder) if hasattr(os, "startfile") else webbrowser.open(folder.as_uri())
                else:
                    return self.reply(dict(error="not found"), 404)
                self.reply(studio.state())
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.reply(dict(error=str(error)), 400)

    return Handler


def serve(capture=None, port=8765, open_browser=True):
    studio = Studio(capture)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(studio))
    except OSError:  # port taken: any free one
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(studio))
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Aleph Print: {address}\nLascia aperta questa finestra mentre lavori; chiudila per uscire.", flush=True)
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
