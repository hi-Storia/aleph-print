"""The buildings, as prisms under flat or sloping planes.

Those of OSM keep its outlines, moved all together onto the mesh, and get the roof (roof.py), the depth of the courtyards and the
balconies (facade.py) that the mesh shows. The structures that OSM does not have are taken from the raw relief, where they prove
to be buildings.
"""
from copy import copy
from functools import cache, partial
from itertools import compress, product

import numpy as np
import shapely
from scipy import ndimage

from . import towers
from .facade import balconies
from .roof import directions, roof, sides, spread
from .terrain import LOWEST, standing

MARGIN = 1.5  # metres around an outline where the mesh still shows the walls of the building


def onto_mesh(outlines, scene):
    """The outlines moved all together, by the shift of at most 5 m that best puts them on what is built in the mesh."""
    mask = np.zeros(scene.heights.shape, bool)
    for outline in outlines:  # one at a time: all together they would be sought in every cell
        window, inside = scene.window(outline)
        mask[window] |= inside
    if not mask.any():
        return outlines
    n = round(5 / scene.cell)
    built = np.pad(np.clip((scene.heights - scene.terrain) / LOWEST - .5, 0, 1) * (scene.green <= .3), n, mode="edge")

    @cache
    def score(i, j):  # of equal ones, the smallest shift
        return built[i:i + len(mask), j:j + len(mask[0])][mask].mean() - 1e-6 * ((i - n) ** 2 + (j - n) ** 2)

    best, last = (n, n), None
    while best != last:  # uphill, a cell at a time
        last = best
        best = max(product(*(range(max(k - 1, 0), min(k + 1, 2 * n) + 1) for k in last)), key=lambda at: score(*at))
    if best == (n, n):
        return outlines
    shift = np.array(best) - n + 0.
    for axis, step in enumerate(np.eye(2, dtype=int)):  # finer than a cell: the top of a parabola
        if 0 < best[axis] < 2 * n:
            before, here, after = (score(*(best + s * step)) for s in (-1, 0, 1))
            shift[axis] += (before - after) / (2 * (before - 2 * here + after))
    return shapely.transform(outlines, lambda xy: xy + shift * scene.cell)


def prism(polygon, plane, bottom):
    """A solid of the plan: over a polygon, from a flat bottom up to the plane z = c + gx x + gy y."""
    return dict(rings=[np.array(ring.coords)[:-1].tolist() for ring in (polygon.exterior, *polygon.interiors)], plane=plane, bottom=bottom)


def height_at(parts, xy, elsewhere):
    """Height of a roof at the points, and the value given where it has no part."""
    z = np.full(xy.shape[:-1], elsewhere, float)
    for part in parts:
        inside = shapely.contains_xy(part["polygon"], xy[..., 0], xy[..., 1])
        z[inside] = part["plane"][0] + xy[inside] @ part["plane"][1:]
    return z


def fit_of(parts):
    """Share of a roof within half a metre of the mesh."""
    return float(np.average([part["fit"] for part in parts], weights=[part["polygon"].area for part in parts]))


def flat(shape, scene, ground):
    """Level parts at the median height of the mesh, for what has no planes."""
    height = standing(scene, shape, scene.terrain)
    return [dict(polygon=polygon, plane=[ground + height, 0, 0], fit=0) for polygon in shapely.get_parts(shape)]


def without(scene, bodies):
    """The scene with the heights under some bodies (towers.py), and those around that lean on them, no higher than beside them."""
    bare, under = copy(scene), np.zeros(scene.top.shape, bool)
    bare.heights, bare.top = scene.heights.copy(), scene.top.copy()
    shapes = [towers.outline(stages) for stages, _ in bodies]
    for (stages, _), shape in zip(bodies, shapes):
        window, inside = scene.window(shape)
        under[window] |= inside
        window, near = scene.window(shape.buffer(MARGIN))
        under[window] |= near & (scene.heights[window] > stages[0]["rows"][0, 0] + towers.HIGHER)
    for shape in shapes:
        window, _ = scene.window(shape.buffer(2 * MARGIN))
        for heights in (bare.heights, bare.top):
            heights[window] = np.minimum(heights[window], spread(heights[window], ~under[window]))
    return bare


def risen(parts, planes, whole, scene, ground, axes, min_feature):
    """The parts of a roof again, with the domes, spires and towers that rise from it, and these bodies."""
    found = towers.find(whole, lambda xy: height_at(parts, xy, ground), scene, ground, axes, min_feature)
    if found:
        feet, rest = towers.apart(whole, found)
        parts, bare = feet, without(scene, found)
        if rest.area:
            parts = (planes(bare, rest) or flat(rest, bare, ground)) + feet
    return parts, found


def planned(name, kind, parts, bottom, bodies, boxes=()):
    """A building of the plan: its parts, the balconies and the stages of the towers."""
    return dict(id=name, kind=kind, parts=[prism(part["polygon"], part["plane"], bottom) for part in parts],
                balconies=[prism(foot, [high, 0, 0], low) for foot, low, high in boxes],
                towers=[towers.solid(stage) for stages, _ in bodies for stage in stages])


def mapped(outlines, scene, area, min_feature, progress, decks={}):
    """Solids of the buildings of OSM (outlines by id), what became of each one, and the cells that they cover.

    decks: the bridge under a building that stands on it, by its id (structures.carried).
    """
    covered = np.zeros(scene.top.shape, bool)
    built = shapely.union_all(list(outlines.values()))

    def cover(polygon):
        window, near = scene.window(polygon.buffer(MARGIN))
        covered[window] |= near

    def rebuilt(name, scene):
        """What becomes of a building, its solid if it has one, and the bodies that rise from it."""
        outline = outlines[name]
        yards = shapely.union_all([shapely.Polygon(ring) for polygon in shapely.get_parts(outline) for ring in polygon.interiors])
        filled = outline.union(yards.difference(built))  # not with the buildings that stand in them
        inside, whole = outline.intersection(area), filled.intersection(area)
        window, mask = scene.window(inside)
        entry = dict(id=name, area=outline.area, mode="skipped")
        if mask.sum() < 4:
            return entry | dict(reason="too small inside the area"), None, []
        ground = float(np.median(scene.terrain[window][mask]))
        entry["height"] = standing(scene, inside, scene.terrain)
        if entry["height"] < LOWEST:  # not built yet, or no more: what else the mesh shows there is not covered
            return entry | dict(absent=True, reason=f"no relief in the mesh (under {LOWEST} m)"), None, []
        cover(inside)
        if inside.buffer(-min_feature / 2).is_empty or entry["height"] < min_feature:
            return entry | dict(reason="smaller than the printable feature"), None, []
        block = flat(inside, scene, ground)
        window, mask = scene.window(whole)
        bottom = float(scene.terrain[window][mask].min()) - 1
        axes, parts, bodies = directions(*sides(outline)), [], []

        def planes(scene, rest=None):
            return roof(whole, whole.difference(outline), scene.sample, axes, filled.boundary, min_feature, rest)
        try:
            parts = planes(scene)
            level = decks[name][0](outline)[1].min() if name in decks else ground
            parts, bodies = risen(parts or block, planes, whole, scene, level, axes, min_feature)
        except Exception as error:  # one odd building must not stop the others
            entry["reason"] = f"{type(error).__name__}: {error}"
        if parts and parts is not block:
            entry.update(mode="roof", parts=len(parts), fit=fit_of(parts))
            cover(shapely.union_all([part["polygon"] for part in parts]))
        else:
            parts = block
            entry.update(mode="block", reason=entry.get("reason", "no plane in the mesh"))
        boxes = balconies(whole, lambda xy: height_at(parts, xy, ground), scene.mesh(inside.buffer(3)), ground, min_feature)
        return entry | dict(balconies=len(boxes), towers=len(bodies)), planned(name, "building", parts, bottom, bodies, boxes), bodies

    done = {}
    for name in outlines:
        progress("Rebuilding the buildings", len(done), len(outlines))
        done[name] = rebuilt(name, scene)
    # OSM can be metres off: where the tower of a building stands also on the outline of the next one, that has a roof without it.
    beside, shapes = {}, np.array(list(outlines.values()))
    for name, (_, _, bodies) in done.items():
        for body in bodies:
            shared = shapely.area(shapely.intersection(shapes, towers.outline(body[0]))) > min_feature ** 2
            for other in compress(outlines, shared):
                if other != name and not any(towers.same(body[0], own) for own, _ in done[other][2]):
                    beside.setdefault(other, []).append(body)
    for name, bodies in beside.items():
        done[name] = rebuilt(name, without(scene, bodies))
    return [solid for _, solid, _ in done.values() if solid], [entry for entry, _, _ in done.values()], covered


def on_deck(parts, deck, hidden):
    """The parts of a house on a bridge: what rises above the deck stands on it, and all the rest on the ground beside what the bridge hides,
    also what rises there and does not just jut out. The base goes up with the deck (structures.carried), or it would close the arches."""
    above, steps = deck
    out = []
    for part in parts:
        shape, plane = shapely.Polygon(part["rings"][0], part["rings"][1:]), part["plane"]
        xy, height, _ = above(shape.buffer(1))
        rises = np.median(plane[0] + xy @ plane[1:] - height) > LOWEST
        beside = shape.difference(hidden)
        beside = towers.polygons(beside.buffer(-1).buffer(1.1).intersection(beside) if rises else beside)
        out += [prism(piece, plane, part["bottom"]) for piece in beside.geoms]
        if rises:
            for piece in towers.polygons(shape.difference(beside)).geoms:
                pieces = shapely.get_parts(shapely.polygonize([piece.boundary.union(steps)]))
                pieces = pieces[shapely.contains_properly(piece, shapely.point_on_surface(pieces))]  # not its holes
                out += [prism(step, plane, float(above(step.buffer(1))[1].min()) - .5) for step in pieces]
    return out


def unmapped(relief, outlines, scene, area, min_feature, progress):
    """The same for the structures that OSM does not have, from the cells of raw relief.

    Only what has a roof made of planes, and walls that drop to the ground on most free sides: banks, terraces and heaps are not
    buildings, and stay raw relief.
    """
    solids, report, covered = [], [], np.zeros(relief.shape, bool)
    known = shapely.STRtree(outlines)

    def sample(scene, xy):
        height, terrain, green = scene.sample(xy)
        return np.where(relief[scene.cells(xy)], height, terrain), terrain, green

    label, count = ndimage.label(ndimage.binary_dilation(relief, np.ones((3, 3)), iterations=round(2 / scene.cell)))
    regions = []
    for k, window in enumerate(ndimage.find_objects(label), 1):
        region = scene.outline(np.argwhere(label[window] == k) + [side.start for side in window]).intersection(area)
        near = shapely.union_all(known.geometries[known.query(region.buffer(3))])
        regions += [(piece, near) for piece in shapely.get_parts(region.difference(near)) if piece.area > 20]
    for done, (region, near) in enumerate(regions):
        progress("Rebuilding what OSM does not have", done, len(regions))
        a, b, c = scene.mesh(region).transpose(1, 0, 2)
        normal = np.cross(b - a, c - a) / 2
        size = np.linalg.norm(normal, axis=1)
        wall = (np.abs(normal[:, 2]) < .4 * size) & shapely.contains_xy(region, *((a + b + c) / 3).T[:2])
        if size[wall].sum() < 5:
            continue
        axes = directions(np.arctan2(normal[wall, 1], normal[wall, 0]), size[wall] / 3)  # as if the walls were 3 m high

        def planes(shape, scene, rest=None):
            return roof(shape, shapely.Polygon(), partial(sample, scene), axes, near.boundary, min_feature, rest)
        parts = planes(region, scene)
        for group in shapely.get_parts(shapely.union_all([part["polygon"] for part in parts])):
            mine = [part for part in parts if group.contains(part["polygon"].representative_point())]
            window, _ = scene.window(group.buffer(2))
            xy = scene.xy(window)
            height, terrain, green = scene.sample(xy)
            top = height_at(mine, xy, np.nan)
            if not np.isfinite(top).any():
                continue
            top = spread(top, np.isfinite(top))  # beyond the walls, the height of the nearest part
            free = group.buffer(2).intersection(area).difference(shapely.union_all([group.buffer(1), near.buffer(MARGIN)]))
            free = shapely.contains_xy(free, xy[..., 0], xy[..., 1]) & (green <= .3)
            drops = top - height > np.maximum(1.2, (top - terrain) / 2)
            if fit_of(mine) < .7 or (free.sum() > 8 and drops[free].mean() < .4):
                continue
            window, mask = scene.window(group)
            bottom, ground = float(scene.terrain[window][mask].min()) - 1, float(np.median(scene.terrain[window][mask]))
            mine, bodies = risen(mine, partial(planes, group), group, scene, ground, axes, min_feature)
            name = f"unmapped/{len(solids) + 1}"
            solids.append(planned(name, "unmapped", mine, bottom, bodies))
            report.append(dict(id=name, area=group.area, mode="unmapped", parts=len(mine), fit=fit_of(mine), towers=len(bodies)))
            around, mask = scene.window(group.buffer(MARGIN))
            covered[around] |= mask
    return solids, report, covered
