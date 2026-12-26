"""alephprint CAPTURE --width-mm 640 --nozzle 0.4 builds the STL; alephprint [CAPTURE --ui] opens the local web interface."""
import argparse
import functools
import multiprocessing
import sys
from dataclasses import fields

from . import Params, build, closed


def main():
    multiprocessing.freeze_support()  # the interface builds in a child process, also when frozen into an executable
    if sys.argv[1:2] == ["--pick-folder"]:  # helper process of the interface
        from .ui import pick_folder
        return pick_folder(*sys.argv[2:3])
    ap = argparse.ArgumentParser(prog="alephprint", description="3D-printable model (STL) of an Aleph capture.")
    ap.add_argument("capture", nargs="?", help="Aleph capture folder with mesh.glb and map.osm")
    ap.add_argument("--ui", action="store_true", help="open the local web interface instead of building")
    ap.add_argument("--out", help="working folder (default: CAPTURE/print)")
    for f in fields(Params):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            ap.add_argument(flag, action="store_true", help=f.metadata["help"])
        else:
            ap.add_argument(flag, type=f.type, default=f.default, choices=f.metadata["choices"] or None, help=f.metadata["help"])
    args = vars(ap.parse_args())
    capture, out, ui = args.pop("capture"), args.pop("out"), args.pop("ui")
    if ui or not capture:  # no capture: started by double click
        from .ui import serve
        return serve(capture)
    try:
        params = Params(**args)
    except ValueError as error:
        ap.error(str(error))
    try:
        folder, report = build(capture, params, out, functools.partial(print, flush=True))
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    bad = [t["name"] for t in report["tiles"] if not closed(t)]
    print(f"{len(report['tiles'])} STL in {folder}" + (f"; NOT printable as they are: {', '.join(bad)}" if bad else "; all closed solids"))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
