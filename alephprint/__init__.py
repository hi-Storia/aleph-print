"""3D-printable model (STL) of an Aleph capture."""
from pathlib import Path

from .params import Params

RULES = "7"  # to change whenever a cache would come out different: those made by other rules are made again
# Seconds of each phase of a build, for each MB of the 3D mesh and besides, on a desktop computer of 2026.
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
    progress = progress or logged(log)
    prepare(capture, out, log, progress)
    folder = make_plan(capture, out, params or Params(), log, progress)
    return folder, fuse(folder, log, progress)


def phases(capture, out):
    """Seconds that each phase of a build may take, by name, in order; those whose results are already in out are left out."""
    size, rules = (Path(capture) / "mesh.glb").stat().st_size / 1e6, Path(out) / "rules.txt"
    kept = rules.exists() and rules.read_text() == RULES and (Path(out) / "structures.npz").exists()
    return {name: each * size + besides for name, (each, besides) in list(PHASES.items())[3 if kept else 0:]}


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
