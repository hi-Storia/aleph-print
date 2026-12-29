"""3D-printable model (STL) of an Aleph capture."""
import json
import sys
import time
from pathlib import Path

from .params import Params

RULES = "7"  # to change whenever a cache would come out different: those made by other rules are made again
# Seconds of each phase of a build, for each MB of the 3D mesh and besides, on a fast computer of 2026.
PHASES = {
    "Reading the 3D mesh": (.035, 0),
    "Mapping terrain and vegetation": (.25, 0),
    "Measuring bridges and aqueducts": (.05, 0),
    "Rebuilding the buildings": (.55, 0),
    "Rebuilding what OSM does not have": (.1, 0),
    "Rebuilding low roofs and terraces": (.025, 0),
    "Adding roads and trees": (.01, 0),
    "Building the solids": (.015, 0),
    "Fusing and checking the pieces": (.04, 17),
}


def build(capture, params=None, out=None, log=print, progress=None):
    """Capture folder (mesh.glb + map.osm) -> STL tiles. Returns (print folder, report); works in capture/print by default.

    log gets the words of each detail line; progress gets (what is being done, done, total), or goes to log if not given.
    Raising from either one stops the build, and what is on disk stays valid.
    """
    # Imported here because they load the numeric libraries, which reading the options does not need.
    from .fuse import fuse
    from .plan import make_plan
    from .scene import prepare
    capture = Path(capture).resolve()
    missing = [name for name in ("mesh.glb", "map.osm") if not (capture / name).exists()]
    if missing:
        raise FileNotFoundError(f"{capture} is not an Aleph capture with a 3D mesh: {' and '.join(missing)} not found")
    out = Path(out) if out else capture / "print"
    out.mkdir(parents=True, exist_ok=True)
    full_speed()
    progress, took = timed(progress or logged(log))
    prepare(capture, out, log, progress)
    folder = make_plan(capture, out, params or Params(), log, progress)
    report = fuse(folder, log, progress)
    (out / "times.tmp").write_text(json.dumps(times(out) | {name: (took[name], seconds) for name, seconds in usual(capture).items() if name in took}))
    (out / "times.tmp").replace(out / "times.json")
    return folder, report


def full_speed():
    """Keep Windows from slowing down a program that has no window in view, as it does to save power: a build would take twice as long."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_uint32 * 3)(1, 1, 0)  # ProcessPowerThrottling: version 1, control the execution speed, do not throttle it
        kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, state, ctypes.sizeof(state))


def phases(capture, out):
    """Seconds that each phase of a build may take, by name, in order; those whose results are already in out are left out.

    As long as in the last build of this capture; before the first one, as the size of its mesh says, at the pace that this
    computer kept in the captures beside it.
    """
    capture, out = Path(capture), Path(out)
    took = foreseen = 100  # as if one build had kept the usual pace: a short one alone counts little
    for file in capture.parent.glob(f"*/{out.name}/times.json"):
        seconds, expected = map(sum, zip(*times(file.parent).values()))
        took, foreseen = took + seconds, foreseen + expected
    rules, last = out / "rules.txt", times(out)
    kept = rules.exists() and rules.read_text() == RULES and (out / "structures.npz").exists()
    return {name: last[name][0] if name in last else seconds * took / foreseen
            for name, seconds in list(usual(capture).items())[3 if kept else 0:]}


def usual(capture):
    """Seconds of each phase for the size of the mesh of a capture."""
    size = (capture / "mesh.glb").stat().st_size / 1e6
    return {name: each * size + besides for name, (each, besides) in PHASES.items()}


def times(out):
    """What times.json tells of each phase: the seconds it took in the last build that did it, and those of usual()."""
    file = out / "times.json"
    return json.loads(file.read_text()) if file.exists() else {}


def timed(progress):
    """The same progress function, and the seconds that each phase takes, filled in as it is called."""
    took, now, since = {}, None, 0

    def wrapped(phase, done=0, total=None):
        nonlocal now, since
        clock = time.monotonic()
        if now:
            took[now] = took.get(now, 0) + clock - since
        now, since = phase, clock
        progress(phase, done, total)
    return wrapped, took


def logged(log):
    """A progress function that writes to log: one line when a phase starts, then one for each tenth of its work."""
    last = None

    def progress(phase, done=0, total=None):
        nonlocal last
        step = phase, total and done * 10 // total
        if step != last:
            last = step
            log(phase, f"{done}/{total}" if total else "...")
    return progress


def closed(tile):
    """Whether a tile of the report is a closed solid, as read back from its STL file."""
    return not (tile["open_edges"] or tile["overshared_edges"] or tile["misoriented_edges"]) and tile["valid_solid_after_weld"]
