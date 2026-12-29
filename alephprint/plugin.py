"""alephprint as a plugin of Aleph: the "alephgeo print" command and the 3D print form of the dashboard.

Found through the alephgeo.plugins entry point in pyproject.toml. The rest of the package does not need Aleph.
"""
import base64
import json
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
from alephgeo.plugins import Plugin, Result

from . import Params, build, closed, phases
from .params import Options


def run(capture, output, options, progress):
    folder, report = build(capture, Params(**asdict(options)), output, lambda *words: None, progress)
    plan = json.loads((folder / "plan.json").read_text())
    write_preview(folder, plan)
    tiles, summary = report["tiles"], plan["summary"]
    width, depth = summary["model_mm"]
    buildings, bad = summary["buildings"], [tile["name"] for tile in tiles if not closed(tile)]
    made, left = buildings["roof"] + buildings["block"], buildings["skipped"]
    spans = summary["supports_mm"]
    # Plain ASCII: the command prints these too, and some terminals cannot show more.
    return Result([folder / "preview.html", *(folder / f"{tile['name']}.stl" for tile in tiles)], {
        "Scale": f"1:{summary['scale']:.0f}",
        "Model": f"{width:.0f} x {depth:.0f} x {max(tile['size_mm'][2] for tile in tiles):.0f} mm",
        "Pieces": str(len(tiles)),
        "Smallest detail": f"{summary['min_feature_m'] * summary['mm_per_m']:.1f} mm = {summary['min_feature_m']:.2f} m",
        "Buildings": f"{made} of OSM ({left} left out), {buildings['unmapped']} more in the mesh",
        **({"Warning": "the mesh is flat where OSM has most of the buildings: Google does not have them in 3D here"} if left > made else {}),
        "Solid volume": f"{report['material']['total_cm3']:.0f} cm3",
        **({"Supports": f"needed under {len(spans)} bridge span{'s'[:len(spans) > 1]}, up to {max(spans):.0f} mm long"} if spans else {}),
        "STL check": f"NOT CLOSED: {', '.join(bad)}" if bad else "closed solids",
    })


def write_preview(folder, plan):
    """One page showing the pieces as read back from their STL files. It needs nothing else, so it can be sent to someone."""
    from .fuse import read_stl  # not above: it loads the libraries that only a run needs
    k, (x0, y0) = plan["summary"]["mm_per_m"], plan["extent"][:2]
    pieces = []
    for tile in plan["tiles"]:
        corners = read_stl(folder / f"{tile['name']}.stl")
        size = corners.max((0, 1))
        packed = zlib.compress(np.round(corners / size * 65535).astype("<u2").tobytes())  # steps of 5 microns in 320 mm
        pieces.append(dict(name=tile["name"], offset=[(tile["x"][0] - x0) * k, (tile["y"][0] - y0) * k], size=size.tolist(), data=base64.b64encode(packed).decode()))
    page, viewer = (Path(__file__).with_name(name).read_text(encoding="utf-8") for name in ("preview.html", "viewer.js"))
    page = page.replace("/* viewer.js */", viewer).replace("/* pieces */", json.dumps(pieces))
    (folder / "preview.html").write_text(page, encoding="utf-8")


plugin = Plugin("3D print", "Make STL files to print the area in 3D, from its 3D mesh and OSM map", run, Options, needs=("mesh", "osm"), phases=phases)
