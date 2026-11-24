"""3D-printable model (STL) of an Aleph capture."""
from pathlib import Path

from .fuse import fuse
from .plan import Params, make_plan
from .scene import prepare


def build(capture, params=None, out=None, log=print):
    """Capture folder (mesh.glb + map.osm) -> STL tiles. Returns (print folder, report); works in capture/print by default."""
    capture = Path(capture).resolve()
    missing = [name for name in ("mesh.glb", "map.osm") if not (capture / name).exists()]
    if missing:
        raise SystemExit(f"{capture} is not an Aleph capture with a 3D mesh: {' and '.join(missing)} not found")
    out =Path(out) if out else capture / "print"
    out.mkdir(parents=True, exist_ok=True)
    prepare(capture, out, log)
    folder = make_plan(capture, out, params or Params(), log)
    return folder, fuse(folder, log)
