"""Does one see through the arches of the printed pieces? python check_openings.py CAPTURE ...

An opening of a wall or of a bridge can be read well in the mesh and still be filled in the model, by a building of OSM drawn over it or by
anything else. So it looks at the STL files: some points in every opening, above the ground, must be outside of the solid.
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely

from alephprint import structures
from alephprint.fuse import read_stl
from alephprint.plan import MAX_SPAN
from alephprint.scene import Scene


def points(one, hole):
    """Points in an opening: 7 x 7 in its elevation, at three places of its depth."""
    x0, z0, x1, z1 = hole.bounds
    at = np.stack(np.meshgrid(np.linspace(x0, x1, 9)[1:-1], np.linspace(z0, z1, 9)[1:-1]), axis=-1).reshape(-1, 2)
    x, z = at[shapely.contains_xy(hole.buffer(-.15), *at.T)].T
    left, right = (np.stack([np.interp(x / structures.CELL, np.arange(len(side)), side[:, axis]) for axis in (0, 1)], axis=1) for side in one["sides"])
    return np.concatenate([np.column_stack((left + share * (right - left), z)) for share in (.2, .5, .8)])


def filled(folder, plan, xyz):
    """Which points are inside the solid of a piece: those with an odd number of faces above them. NaN if there is no piece there."""
    k, corner, found = plan["summary"]["mm_per_m"], np.array(plan["extent"][:2]), np.full(len(xyz), np.nan)
    xyz = xyz + np.random.default_rng(0).uniform(-.004, .004, xyz.shape)  # never right on an edge
    for tile in plan["tiles"]:
        (x0, x1), (y0, y1) = tile["x"], tile["y"]
        here = np.flatnonzero((xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1))
        if not len(here):
            continue
        faces = read_stl(folder / f"{tile['name']}.stl").astype(float) / k + (x0, y0, plan["base_bottom"])
        low, high = faces[..., :2].min(axis=1), faces[..., :2].max(axis=1)
        face, point = shapely.STRtree(shapely.points(xyz[here, :2])).query(shapely.box(*low.T, *high.T))
        a, b, c = faces[face].transpose(1, 0, 2)
        x, y, z = xyz[here][point].T
        side = [(q[:, 0] - p[:, 0]) * (y - p[:, 1]) - (q[:, 1] - p[:, 1]) * (x - p[:, 0]) for p, q in ((b, c), (c, a), (a, b))]
        across = (np.min(side, axis=0) > 0) | (np.max(side, axis=0) < 0)
        total = np.where(across, sum(side), 1)
        above = across & ((side[0] * a[:, 2] + side[1] * b[:, 2] + side[2] * c[:, 2]) / total > z)
        found[here] = np.bincount(point[above], minlength=len(here)) % 2
    return found


def look(folder):
    """Print how many openings of a print folder are open."""
    plan, scene = json.loads((folder / "plan.json").read_text()), Scene(folder.parent)
    k = plan["summary"]["mm_per_m"]
    measured, _, _ = structures.surveyed(folder.parent)
    for kind, of_kind in (("walls and aqueducts", lambda one: one["z"] is None), ("bridges", lambda one: one["z"] is not None)):
        places, shares = [], []
        for one in filter(of_kind, measured):
            for hole in structures.printable(one, plan["summary"]["min_feature_m"], MAX_SPAN / k):
                xyz = points(one, hole)
                xyz = xyz[xyz[:, 2] > scene.terrain[scene.cells(xyz[:, :2])] + .7]
                if len(xyz):
                    places.append(xyz)
        if places:
            state = np.split(filled(folder, plan, np.concatenate(places)), np.cumsum([len(xyz) for xyz in places])[:-1])
            shares = np.array([np.nanmean(one) if np.isfinite(one).any() else 0 for one in state])
            print(f"  {kind}: {len(shares)} openings, {(shares < .2).sum()} open, {((shares >= .2) & (shares < .8)).sum()} in part, {(shares >= .8).sum()} filled")
            for j in np.flatnonzero(shares >= .8):
                print(f"      filled at x {places[j][:, 0].mean():.0f}, y {places[j][:, 1].mean():.0f}")


if __name__ == "__main__":
    for capture in map(Path, sys.argv[1:]):
        for build in sorted(capture.glob("print/print_*/build.json")):
            print(f"{capture.name}  {build.parent.name}")
            look(build.parent)
