"""Aqueducts and bridges as solids: their elevation as the mesh shows it (elevation.py), between their two sides.

survey() measures them once per capture (structures.npz); build() turns one into closed solids for the print parameters: what is
thinner than the printable minimum is widened to it, and openings narrower or lower than that are left out.
"""
import json
from functools import partial

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from . import aqueduct, bridges, elevation
from .capture import Map, osm_buildings, outline
from .unroll import CELL, Mesh, lefts, runs, smooth

STRAIGHT = .05  # metres that a side may be off the straight line between two of its corners


def survey(capture, out, grid, terrain, log, progress):
    """Measure the aqueducts and the bridges of OSM in the mesh: out/structures.npz, empty if there are none."""
    extras = json.loads((out / "extras.json").read_text())
    osm, found = Map(extras, capture / "map.osm"), {}
    area, border = shapely.box(*(grid.lo + 1), *(grid.lo + np.array(grid.heights.shape) * grid.cell - 2)), outline(capture, extras)
    if border is not None:
        area = area.intersection(shapely.Polygon(border).buffer(-1))
    progress("Measuring bridges and aqueducts")
    walls = aqueduct.courses(osm, area)
    houses = [(shapely.Polygon(one["ring"], one["holes"]).buffer(0), one["tags"]) for one in osm_buildings(osm)]
    decks, ways = bridges.measure(osm, houses, area, grid, terrain)
    # Only where a deck is high does it look like a wall: beside its low end there may be a true one.
    high = [deck["sides"][:, first:last] for deck in decks for first, last in runs(deck["z"] - terrain[grid.cells(deck["xy"])] > aqueduct.HIGH - bridges.TALL) if last - first > 1]
    known = [house for house, _ in houses] + [bridges.footprint(sides).buffer(aqueduct.ASIDE) for sides in high] + [line.buffer(2 * aqueduct.ASIDE) for line in walls]
    mapped, walls = len(walls), [smooth(line) for line in walls + aqueduct.unmapped(grid, known, area)]
    feet = [way.xy.mean(axis=0) for way in osm.ways.values() if "bridge:support" in way.tags] + [xy for _, tags, xy in osm.places if "bridge:support" in tags]
    feet = [xy for xy in feet if shapely.dwithin(shapely.Point(xy), ways, 40)]
    if walls or decks:
        limit = np.full(grid.heights.shape, -np.inf)
        around = [(shapely.LineString(xy).buffer(aqueduct.ASIDE + elevation.FRONT + 1), np.inf) for xy in walls] + [(shapely.Point(xy).buffer(15), np.inf) for xy in feet]
        for polygon, top in around + [(bridges.footprint(deck["sides"]).buffer(elevation.FRONT + 1), deck["z"].max() + 3) for deck in decks]:
            window, inside = grid.window(polygon)
            limit[window] = np.maximum(limit[window], np.where(inside, top, -np.inf))
        mesh = Mesh(capture, grid, limit, partial(progress, "Measuring bridges and aqueducts"))
        arcades = []
        for n, xy in enumerate(walls):
            sides = aqueduct.wall(xy, mesh)
            if sides is not None:
                arcades.append(dict(xy=xy, high=sides[0], low=sides[1], sides=np.stack([xy + side[:, None] * lefts(xy) for side in sides]), z=None, ramp=np.zeros(len(xy), bool), mapped=n < mapped))
        # The paths on top of an aqueduct are part of it.
        over = shapely.union_all([bridges.footprint(one["sides"]) for one in arcades]).buffer(1)
        k = 0
        for one in [deck for deck in decks if shapely.contains_xy(over, *deck["sides"].mean(axis=0).T).mean() < .5] + arcades:
            progress("Measuring bridges and aqueducts")
            ground = np.min([terrain[grid.cells(line)] for line in (one["xy"], *one["sides"])], axis=0)
            under = np.full(len(ground), -np.inf) if one["z"] is None else bridges.under(one, decks)
            ground = np.maximum(ground, under)
            beside = [grid.heights[grid.cells(one["xy"] + (side + 2 * out)[:, None] * lefts(one["xy"]))] for side, out in ((one["high"], 1), (one["low"], -1))]
            seen = elevation.read(one["xy"], one["high"], one["low"], one["z"], beside, ground, mesh)
            if seen is None or not seen[0].any():
                continue
            solid, base, foot, both = seen
            if one["z"] is None and not one["mapped"] and not aqueduct.stands(solid, both, base, foot):
                continue
            solid[:, one["ramp"]] = True
            if one["z"] is not None:
                highest = np.max([grid.heights[grid.cells(one["xy"] + d[:, None] * lefts(one["xy"]))] for d in np.linspace(one["low"], one["high"], 9)], axis=0)
                bare = ndimage.binary_opening(highest < one["z"] - 1.5, np.ones(int(5 / CELL)))
                if bare.any():  # nothing there is as high as the deck: it has none, only what stands below, and ends where nothing does
                    solid[:, bare] &= (base + (np.arange(len(solid))[:, None] + .5) * CELL < one["z"] - elevation.DECK)[:, bare]
                    there = np.flatnonzero(solid.any(axis=0))
                    if not len(there):
                        continue
                    kept = slice(there[0], there[-1] + 1)
                    one = dict({name: one[name][kept] for name in ("xy", "z")}, sides=one["sides"][:, kept])
                    solid, foot, ground, under = solid[:, kept], foot[kept], ground[kept], under[kept]
            shape, openings, level = elevation.draw(solid, base, foot, one["z"], ground)
            for first, last in runs(np.isfinite(under)):  # it ends on the deck that it stands on
                along = np.arange(first, last) * CELL
                shape = shape.difference(shapely.Polygon([(along[0], -1e4), *zip(along, under[first:last] - elevation.DECK / 2), (along[-1], -1e4)]) if last - first > 1 else shapely.Polygon())
            log(f"{'aqueduct' if one['z'] is None else 'bridge'} {k}: {len(ground) * CELL:.0f} m from {one['xy'][0].round().tolist()}, {len(openings)} openings")
            found.update({f"{k}/sides": one["sides"], f"{k}/z": np.zeros(0) if one["z"] is None else one["z"], f"{k}/ground": ground, f"{k}/level": np.array(level, bool),
                          f"{k}/shape": np.frombuffer(shapely.to_wkb(shape), np.uint8), f"{k}/openings": np.frombuffer(shapely.to_wkb(shapely.geometrycollections(openings)), np.uint8)})
            k += 1
        pylons = [bridges.pylon(xy, mesh.places, grid, terrain, decks) for xy in feet]
        found.update({f"pylon/{k}": pylon for k, pylon in enumerate(pylons) if pylon is not None}, ways=np.frombuffer(shapely.to_wkb(ways), np.uint8))
    np.savez_compressed(out / "structures.tmp.npz", **found)
    (out / "structures.tmp.npz").replace(out / "structures.npz")


def surveyed(out):
    """The structures measured in the mesh (z is None for a wall or an aqueduct, top is the height along each), the pylons, and the lines of OSM
    that are on a bridge."""
    with np.load(out / "structures.npz") as saved:
        found = {name: saved[name] for name in saved.files}
    number = sorted({int(name.split("/")[0]) for name in found if name[0].isdigit()})
    structures = [{name: found[f"{k}/{name}"] for name in ("sides", "z", "ground", "level", "shape", "openings")} for k in number]
    for one in structures:
        one.update(z=one["z"] if len(one["z"]) else None, shape=shapely.from_wkb(one["shape"].tobytes()), openings=shapely.get_parts(shapely.from_wkb(one["openings"].tobytes())))
        at = (np.arange(one["sides"].shape[1]) + .5) * CELL
        lines = shapely.linestrings(np.stack((np.repeat(at[:, None], 2, axis=1), np.tile([-1e4, 1e4], (len(at), 1))), axis=2))
        one["top"] = np.nan_to_num(shapely.bounds(shapely.intersection(lines, one["shape"]))[:, 3], nan=-np.inf) if one["z"] is None else one["z"]
    return structures, [value for name, value in found.items() if name.startswith("pylon")], shapely.from_wkb(found["ways"].tobytes()) if "ways" in found else shapely.LineString()


def above(one, grid, place):
    """The cells of a place, the height of a structure there, and how much higher than that the mesh is."""
    window, inside = grid.window(place)
    xy = grid.xy(window)[inside]
    top = one["top"][cKDTree(one["sides"].mean(axis=0)).query(xy)[1]]
    return xy, top, grid.heights[window][inside] - top


def beside(structures, outlines, grid, lowest):
    """The outlines of the houses without the walls that are modelled here, whose arches they would fill, and without the strips that are left
    along them, wider ones too where the mesh shows nothing that high. A house that rises above the wall stays whole."""
    outlines, tree = outlines.copy(), shapely.STRtree(outlines)
    for one in structures:
        foot = bridges.footprint(one["sides"]).simplify(STRAIGHT)
        for k in tree.query(foot, predicate="intersects") if one["z"] is None else ():
            *_, risen = above(one, grid, outlines[k].intersection(foot))
            if len(risen) and np.median(risen) > bridges.TALL:
                continue
            rest = outlines[k].difference(foot.buffer(2))
            for strip in shapely.get_parts(rest.difference(rest.buffer(-1).buffer(1.1))):
                window, inside = grid.window(strip)
                if not inside.any() or np.median((grid.heights[window] - grid.terrain[window])[inside]) < lowest:
                    rest = rest.difference(strip)
            outlines[k] = rest.buffer(3, join_style="mitre", mitre_limit=2).intersection(outlines[k]).difference(foot.buffer(-.5))
    return outlines


def carried(structures, outlines, grid, lowest):
    """The outlines of the houses, by index, that are on a bridge and rise at least so much above its deck, a quarter of them or more (two
    towers may be drawn with the deck between them), with what tells how high it is in a place, and its steps."""
    found, tree = {}, shapely.STRtree(outlines)
    for one in structures:
        foot = bridges.footprint(one["sides"]).buffer(2)
        for k in tree.query(foot, predicate="intersects") if one["z"] is not None else ():
            if outlines[k].intersection(foot).area > outlines[k].area / 2:
                *_, risen = above(one, grid, outlines[k])
                if len(risen) and np.mean(risen > lowest) > .25:
                    found[k] = partial(above, one, grid), steps(one)
    return found


def steps(one):
    """Lines across a bridge, one wherever its deck has climbed or fallen by half a metre."""
    middle, wide, places = one["sides"].mean(axis=0), np.linalg.norm(one["sides"][0] - one["sides"][1], axis=1), [0]
    for k, height in enumerate(one["top"]):
        if abs(height - one["top"][places[-1]]) > .5:
            places.append(k)
    out = lefts(middle) * (wide / 2 + 3)[:, None]
    return shapely.multilinestrings(np.stack((middle - out, middle + out), axis=1)[places[1:]])


def hidden(structures, outlines, grid):
    """The ground below the bridges, where the mesh shows only the deck: not in the houses beside that rise above it, where its edge enters
    them."""
    decks = [(bridges.footprint(one["sides"]), one) for one in structures if one["z"] is not None]
    whole, tree, found = shapely.union_all([foot for foot, _ in decks]), shapely.STRtree(outlines), []
    for foot, one in decks:
        risen = []
        for k in tree.query(foot, predicate="intersects"):
            *_, over = above(one, grid, outlines[k].intersection(foot))
            if len(over) and np.median(over) > bridges.TALL and outlines[k].intersection(whole).area < outlines[k].area / 2:
                risen.append(outlines[k])
        found.append(foot.difference(shapely.union_all(risen)))
    return shapely.union_all(found)


def build(one, least, reach):
    """A structure as closed solids (verts, faces), the ground that they cover, and its openings (first and last place).

    An opening under a flat deck no longer than reach has a level top: a printer lays it from one pier to the other. A longer one needs
    supports."""
    sides = one["sides"]
    middle, across = sides.mean(axis=0), sides[0] - sides[1]
    wide = np.linalg.norm(across, axis=1)[:, None]
    half = across / np.maximum(wide, 1e-9) * np.maximum(wide, least) / 2
    sides = np.stack((middle + half, middle - half))
    openings = printable(one, least, reach)
    region = one["shape"].difference(shapely.union_all(openings)).buffer(-.01, join_style="mitre").buffer(.01, join_style="mitre")
    parts = [part for part in shapely.get_parts(region) if part.area > least ** 2]
    corners = bends(np.concatenate(sides, axis=1))
    drawn, cuts = stretches(sides[:, corners])
    spans = [(int(x0 / CELL), min(int(np.ceil(x1 / CELL)), len(middle) - 1)) for x0, _, x1, _ in (opening.bounds for opening in openings)]
    covered = [bridges.footprint(sides[:, int(x0 / CELL):int(np.ceil(x1 / CELL)) + 1]) for x0, _, x1, _ in (part.bounds for part in parts)]
    return [solid for part in parts for solid in extrude(part, corners * CELL, drawn, cuts)], shapely.union_all(covered), spans


def printable(one, least, reach):
    """The openings as they can be printed: with enough above them and between one and the next."""
    x0, y0, x1, y1 = one["shape"].bounds
    below = shapely.transform(one["shape"].union(shapely.box(x0, y0 - 2 * least, x1, y0)), lambda at: at - (0, least))
    openings, found = [opening.intersection(below) for opening in one["openings"]], []
    tree = shapely.STRtree(openings)
    for k, (opening, level) in enumerate(zip(openings, one["level"])):
        for other in tree.query(opening, predicate="dwithin", distance=least):
            if other != k:
                opening = opening.difference(openings[other].buffer((least + openings[k].distance(openings[other])) / 2, join_style="mitre"))
        for part in shapely.get_parts(opening.buffer(-least / 2, join_style="mitre").buffer(least / 2, join_style="mitre")):
            x0, _, x1, y1 = part.bounds
            if level and x1 - x0 <= reach:
                x = np.linspace(x0, x1, 22)[1:-1]
                top = shapely.bounds(shapely.intersection(shapely.linestrings([[(at, -1e4), (at, 1e4)] for at in x]), part))[:, 3].min()
                part = part.intersection(shapely.box(x0, -1e4, x1, top))
            found += [piece for piece in shapely.get_parts(part) if piece.area > least ** 2]
    return found


def bends(line):
    """The places of a line (n x any) that are enough to draw it straight from one to the next."""
    kept, parts = {0, len(line) - 1}, [(0, len(line) - 1)]
    while parts:
        first, last = parts.pop()
        share = np.linspace(0, 1, last - first + 1)[:, None]
        off = np.linalg.norm(line[first:last + 1] - (line[first] + share * (line[last] - line[first])), axis=1)
        k = first + int(off.argmax())
        if off.max() > STRAIGHT:
            kept.add(k)
            parts += [(first, k), (k, last)]
    return np.array(sorted(kept))


def stretches(sides):
    """The two sides at the corners of a structure, and the corners where it has to be cut so that no part of it is over another: a ramp
    may turn back or go round. Where they would cross in a bend, the inner side goes on a little instead of back."""
    sides, cuts, start = sides.copy(), [], 0
    for k in range(1, sides.shape[1]):
        step = sides[:, k] - sides[:, k - 1]
        if not shapely.Polygon((*sides[0, k - 1:k + 1], *sides[1, k - 1:k + 1][::-1])).is_valid:
            inner = np.linalg.norm(step, axis=1).argmin()
            sides[inner, k] = sides[inner, k - 1] + .05 * step[1 - inner]
    quads = shapely.polygons(np.stack((sides[0, :-1], sides[0, 1:], sides[1, 1:], sides[1, :-1]), axis=1))
    for k in range(1, len(quads)):
        if shapely.area(shapely.intersection(quads[start:k], quads[k])).max() > .01:
            start = k
            cuts.append(k)
    return sides, cuts


def extrude(region, places, sides, cuts):
    """The solids where a region of an elevation is full, from one side of the structure to the other: one for each stretch of it.
    places: how far along the line its corners are."""
    x0, y0, x1, y1 = region.bounds
    across = [[(x, y0 - 1), (x, y1 + 1)] for x in places if x0 < x < x1]
    lines = region.boundary.union(shapely.multilinestrings(across)) if across else region.boundary
    pieces = shapely.get_parts(shapely.polygonize([lines]))
    inside = shapely.point_on_surface(pieces)
    mine = shapely.contains_properly(region, inside)
    pieces, stretch = pieces[mine], np.searchsorted(places[cuts], shapely.get_x(inside[mine]))
    return [between(pieces[stretch == k], places, sides) for k in np.unique(stretch)]


def between(pieces, places, sides):
    """Parts of an elevation, each between two corners, as one solid from side to side."""
    triangles = shapely.get_coordinates(shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))).reshape(-1, 4, 2)[:, :3]
    points, index = np.unique(triangles.reshape(-1, 2), axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    edges = np.concatenate([index[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    _, first, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    a, b = edges[first[count == 1]].T
    n = len(points)
    verts = np.concatenate([np.column_stack((*(np.interp(points[:, 0], places, side[:, k]) for k in (0, 1)), points[:, 1])) for side in sides])
    return dict(verts=verts.tolist(), faces=np.concatenate((index, index + n)).tolist() + np.column_stack((a, b, b + n, a + n)).tolist())
