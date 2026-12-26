"""3D-printable model (STL) of an Aleph capture."""
from pathlib import Path

from .params import Params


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
    progress = progress or logged(log)
    prepare(capture, out, log, progress)
    folder = make_plan(capture, out, params or Params(), log, progress)
    return folder, fuse(folder, log, progress)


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
