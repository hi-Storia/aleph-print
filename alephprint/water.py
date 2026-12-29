"""The bare ground of a capture, with the water of OSM made level.

The mesh shows water badly: where the surface has nothing to recognise it sinks or rises by metres, and a harbour stands higher than
the sea it opens to. So each body of water gets one height, measured on all of it, and the ground around is found without it: a quay
ends in a step, not in a slope. Its shores are the lines of OSM, but for the beaches and breakwaters that the mesh shows further out;
piers are land, as wide as OSM says and as high as the mesh shows them or, under a building, as the quay.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import shapely
from scipy import ndimage

from .capture import Map, osm_buildings, outline, width
from .terrain import bare, sheet, walked

RISE = .4    # metres above the water from which the mesh shows land
BASIN = 1e4  # square metres below which water is a pond or a fountain: level, and left out if it is not lower than the ground around it
SHORE = 2.0  # metres from the water within which a cell may show either
PIER = 2.5   # metres of width of a pier, where OSM does not say
TRIM = 2.0   # metres of the edge of a capture that are cut away, because the mesh is ragged there


def lines(osm, ids):
    return [shapely.LineString(osm.ways[i].xy) for i in ids if i in osm.ways and len(osm.ways[i].xy) > 1]


def tagged(osm, key, *values):
    return [i for i, way in osm.ways.items() if way.tags.get(key) in values]


def shapes(osm, ids):
    """Ways as polygons if they are closed, otherwise as lines."""
    return [shapely.Polygon(osm.ways[i].ring).buffer(0) if osm.ways[i].ring is not None else line for i in ids for line in lines(osm, [i])]


def bodies(osm, area):
    """The water of OSM in an area, as (polygon, whether it is the sea), divided at weirs and locks. The sea is on the right of the coastline."""
    found = [shape for shape in shapes(osm, tagged(osm, "natural", "water") + tagged(osm, "waterway", "riverbank")) if shape.geom_type != "LineString"]
    for _, tags, members in osm.relations:
        if tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
            with np.errstate(invalid="ignore"):  # GEOS may warn of lines that it closes well
                outer, inner = (shapely.union_all(shapely.get_parts(shapely.polygonize(lines(osm, members.get(role, []))))) for role in ("outer", "inner"))
            found.append(outer.difference(inner))
    coast, sea = lines(osm, tagged(osm, "natural", "coastline")), shapely.Polygon()
    if coast:
        ends = np.concatenate([np.stack((line.coords[:-1], line.coords[1:]), axis=1) for line in coast])
        step = ends[:, 1] - ends[:, 0]
        right = shapely.points(ends.mean(axis=1) + .05 * step[:, ::-1] * (1, -1) / np.maximum(np.hypot(*step.T), 1e-9)[:, None])
        faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all([area.boundary, *coast]))))
        sea = shapely.union_all([face for face in faces if shapely.contains_properly(face, right).any()])
    weirs = shapely.union_all([line.buffer(1) for line in lines(osm, tagged(osm, "waterway", "weir", "dam", "lock_gate", "sluice_gate"))])
    whole = shapely.union_all([*found, sea]).intersection(area).difference(weirs)
    return [(body, body.intersection(sea).area > 0) for body in shapely.get_parts(whole) if body.area > 0]


def level(xy, z, known, flat):
    """The height of water at its cells, from those that are known: the same for all if flat, otherwise the slope that most of them
    follow (a river)."""
    plane = np.array([np.median(z[known]), 0, 0])
    if not flat:
        A = np.column_stack((np.ones(len(z)), xy - xy[known].mean(axis=0)))  # einsum: with @ the last digit would depend on the number of threads
        for _ in range(30):  # least absolute deviations: what sinks or stands out does not bend it
            weight = known / np.maximum(np.abs(z - np.einsum("ij,j", A, plane)), .05)
            plane = np.linalg.solve(np.einsum("ij,i,ik", A, weight, A), np.einsum("ij,i,i", A, weight, z))
        return np.einsum("ij,j", A, plane)
    return np.full(len(z), plane[0])


def piers(osm):
    """The piers of OSM: where the mesh shows how high they are (along the middle), and their outline."""
    for i in tagged(osm, "man_made", "pier"):
        for shape in shapes(osm, [i]):
            yield (shape.buffer(.75), shape.buffer(width(osm.ways[i].tags, PIER) / 2, cap_style="flat")) if shape.geom_type == "LineString" else (shape, shape)


def smooth_spikes(surface, size):
    """A surface without single spikes: its median filter, computed in strips side by side because it is slow."""
    cuts, pad = np.linspace(0, len(surface), 9).astype(int), size // 2

    def one(first, last):
        low = max(first - pad, 0)
        return ndimage.median_filter(surface[low:last + pad], size=size)[first - low:last - low]
    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(one, cuts[:-1], cuts[1:])))


def ground(capture, out, grid, log, progress):
    """Write out/terrain.npz: the bare terrain, water included, how much of it is what stands there (raised), which cells are water, and its
    outline (shore)."""
    cell, size, tick = grid.cell, np.array(grid.heights.shape) * grid.cell, partial(progress, "Mapping terrain and vegetation")
    extras = json.loads((out / "extras.json").read_text())
    osm, border, known = Map(extras, capture / "map.osm"), outline(capture, extras), np.zeros(grid.heights.shape, bool)
    # The edge of the mesh is ragged, and beyond a drawn area there is none: there, the height of the nearest place inside.
    window, inside = grid.window((shapely.box(*grid.lo, *(grid.lo + size - cell)) if border is None else shapely.Polygon(border)).buffer(-TRIM, join_style="mitre"))
    known[window] = inside
    known |= not known.any()  # in an area narrower than that, all of it
    nearest = tuple(ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True))
    surface = grid.heights[nearest]
    water, height, shore = np.zeros(surface.shape, bool), np.zeros(surface.shape), []
    for body, sea in bodies(osm, shapely.box(*grid.lo, *(grid.lo + size))):
        tick()
        window, inside = grid.window(body)
        z, seen = surface[window][inside], known[window][inside]
        if not seen.any():
            continue
        plane = level(grid.xy(window)[inside], z, seen, sea or body.area < BASIN)
        close = float((np.abs(z - plane) < 1.5)[seen].mean())
        log(f"water: {body.area:.0f} m2 at {np.median(plane):.2f} m, {close:.0%} of the mesh within 1.5 m" + ("" if close > .5 else ": not water in the mesh, left as it is"))
        if close > .5:
            water[window] |= inside
            height[window][inside] = plane
            shore.append(body)
    tick()
    basins = [body for body in shore if body.area < BASIN]
    calm, shore, land = smooth_spikes(surface, 5), shapely.union_all(shore), np.zeros(surface.shape, bool)
    buildings = [(shapely.Polygon(one["ring"]).buffer(1), shapely.Polygon(one["ring"], one["holes"]).buffer(0)) for one in osm_buildings(osm)]
    built, roofs = np.zeros((2, *surface.shape), bool)  # the first with the courtyards and a metre around
    for pair in buildings:
        for cells, shape in zip((built, roofs), pair):
            window, inside = grid.window(shape)
            cells[window] |= inside
    if water.any():
        # The shore moves: what the mesh shows above the water and touches a beach or a breakwater of OSM is land.
        above = ndimage.binary_opening(water & (ndimage.uniform_filter(surface, 5) > height + RISE), np.ones((7, 7)))
        label, _ = ndimage.label(above)
        touched = set()
        solid = tagged(osm, "natural", "beach", "sand", "shingle") + tagged(osm, "man_made", "breakwater", "groyne")
        solid += [i for _, tags, members in osm.relations if tags.get("natural") in ("beach", "sand", "shingle") for i in members.get("outer", [])]
        for shape in shapes(osm, solid):
            window, inside = grid.window(shape.buffer(SHORE))
            touched |= set(label[window][inside])
        land = ndimage.binary_closing(np.isin(label, list(touched - {0})), np.ones((13, 13)))
        soft = ndimage.gaussian_filter((land | ~water).astype(np.float32), SHORE / cell) > .5  # a natural shore has no square corners
        land = ndimage.binary_dilation(land, np.ones((5, 5))) & soft & water
        water &= ~land
        tick()
        # To the filter that finds the ground, the water is as high as the lowest land seen along it, buildings apart. Where the edge of the
        # capture leaves only a strip of the other bank, what is beyond the edge counts as well, or it would be as high as a bank far away.
        away, near = ndimage.distance_transform_edt(~water, return_indices=True)
        away *= cell
        tick()
        shown = known | ~ndimage.binary_propagation(known & (away > SHORE), mask=~water)
        bank = np.nonzero((away > SHORE) & (away <= 10))
        low = np.full(surface.shape, np.inf)
        low[bank] = np.where(built[bank] | ~shown[bank], np.inf, calm[bank])
        low = ndimage.minimum_filter(low, size=int(20 / cell) | 1)
        low = low[tuple(ndimage.distance_transform_edt(np.isinf(low), return_distances=False, return_indices=True))] if np.isfinite(low).any() else height[tuple(near)]
        tick()
        lowest, terrain = bare(*(np.where(away > SHORE, heights, low) for heights in (surface, calm)), known, nearest, cell, tick)
        shore = shore.difference(grid.outline(np.argwhere(land)))
    else:
        lowest, terrain = bare(surface, calm, known, nearest, cell, tick)
    tick()
    # A block of houses may be wider than that filter: the ground under them is like that beside them.
    terrain = sheet(terrain, ~ndimage.binary_dilation(roofs, iterations=round(2 / cell)))
    terrain, raised = walked(osm, grid, calm, lowest, terrain, water | ~known, built, [shape for _, shape in buildings], tick)
    tick()
    # Beaches and breakwaters are not for that filter: a small one takes away what stands on them.
    if land.any():
        size = int(5 / cell)
        terrain = np.where(land, np.maximum(terrain, ndimage.gaussian_filter(ndimage.grey_opening(surface, size=(size, size)), sigma=1 / cell)), terrain)
    if water.any():
        for body in basins:  # raised over the square around it, as a fountain
            (window, inside), (wider, around) = grid.window(body), grid.window(body.buffer(SHORE))
            if np.median(height[window][inside]) > np.median(terrain[wider][around & ~water[wider]]):
                water[window] &= ~inside
                height[window][inside], shore = -np.inf, shore.difference(body)
        # An excavation below the water does not begin at its edge: there is a bank between them.
        close = (away > 0) & (away < 20)
        slope = np.maximum(ndimage.gaussian_filter(away, 2 / cell)[close] - 3, 0) / 2
        terrain[close] = np.maximum(terrain[close], height[tuple(near)][close] + .05 - slope)
        terrain[water] = height[water]
        for middle, pier in piers(osm):
            window, inside = grid.window(middle)
            inside &= water[window] & known[window]
            if inside.any() and np.median((surface - height)[window][inside]) > RISE:
                free = inside & ~built[window]
                z = np.median(surface[window][free] if free.sum() > inside.sum() / 2 else low[window][inside])
                window, inside = grid.window(pier)
                inside &= water[window]
                terrain[window][inside], water[window][inside] = z, False
                shore = shore.difference(pier)
    tick()
    raised = np.where(land | water | (raised < .01), 0, raised).astype(np.float32)
    np.savez_compressed(out / "terrain.tmp.npz", terrain=terrain, raised=raised, water=water, shore=np.frombuffer(shapely.to_wkb(shore), np.uint8))
    (out / "terrain.tmp.npz").replace(out / "terrain.npz")
    log("terrain z range", terrain.min().round(2), terrain.max().round(2), "ndsm p99", np.percentile(surface - terrain, 99).round(1))
