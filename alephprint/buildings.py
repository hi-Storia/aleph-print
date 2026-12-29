"""The buildings, as prisms under flat or sloping planes.

Those of OSM keep its outlines, moved all together onto the mesh, and get the roof (roof.py), the depth of the courtyards and the
balconies (facade.py) that the mesh shows. The structures that OSM does not have are sought where something rises from the ground,
and are told from trees.
"""
from copy import copy
from functools import cache, partial
from itertools import compress, product

import numpy as np
import shapely
from scipy import ndimage

from . import towers
from .facade import balconies
from .outline import directions, headings
from .roof import roof, sides, spread
from .terrain import LOWEST, standing

MARGIN = 1.5  # metres around an outline where the mesh still shows the walls of the building
EVEN = 30     # m2 on a plane that say as much as roofs all around: few crowns are so even
BLOCK = 1e4   # m2: what OSM does not have is divided if it is larger, because time and memory grow with the square of its area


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


def height_at(parts, xy, elsewhere, level=False):
    """Height of a roof at the points, and the value given where it has no part. level: as if the slopes that are not certain were level."""
    z = np.full(xy.shape[:-1], elsewhere, float)
    for part in parts:
        inside = shapely.contains_xy(part["polygon"], xy[..., 0], xy[..., 1])
        at = np.array(part["polygon"].centroid.coords[0]) if level and not part.get("sure", True) else xy[inside]
        z[inside] = part["plane"][0] + at @ part["plane"][1:]
    return z


def fit_of(parts):
    """Share of a roof within half a metre of the mesh."""
    return float(np.average([part["fit"] for part in parts], weights=[part["polygon"].area for part in parts]))


def flat(shape, scene, ground):
    """Level parts at the median height of the mesh, away from the walls, for what has no planes."""
    window, inside = scene.window(shape)
    inner = ndimage.binary_erosion(inside, iterations=2)
    height = np.median(scene.heights[window][inner if inner.sum() >= 8 else inside]) if inside.any() else ground
    return [dict(polygon=polygon, plane=[max(float(height), ground), 0, 0], fit=0) for polygon in shapely.get_parts(shape)]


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
    """The parts of a roof again, with the domes, spires and towers that rise from it, and these bodies. A small slope may be a side of one."""
    found = towers.find(whole, lambda xy: height_at(parts, xy, ground, True), scene, ground, axes, min_feature)
    if found:
        feet, rest = towers.apart(whole, found)
        parts, bare = feet, without(scene, found)
        if rest.area:
            parts = (planes(bare, rest) or flat(rest, bare, ground)) + feet
    return parts, found


def foot(scene, window, mask):
    """Where a solid over some cells starts: a metre under the ground, that can still go down by what is raised there (plan.py)."""
    return float((scene.terrain[window] - scene.raised[window])[mask].min()) - 1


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
        bottom = foot(scene, window, mask)
        faces, parts, bodies = sides(outline), [], []
        axes = directions(*faces[:2])

        def planes(scene, rest=None):
            return roof(whole, whole.difference(outline), scene.sample, faces, filled.boundary, min_feature, rest)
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


def blocks(region, scene):
    """The region cut in two, and so on until no part is larger than BLOCK, along the lowest path across the middle of its longer side:
    an alley, where there is one."""
    if region.area <= BLOCK:
        return [region]
    window, inside = scene.window(region)
    cost = np.where(inside, np.maximum(scene.top[window] - scene.terrain[window], 0) ** 2, 0)
    turned = cost.shape[0] > cost.shape[1]
    cost = cost.T if turned else cost
    first = cost.shape[1] // 3
    cost = cost[:, first:-first].copy()
    for before, row in zip(cost, cost[1:]):  # the path goes on by a row, and by at most a cell to either side
        row += ndimage.minimum_filter1d(before, 3)
    at = [cost[-1].argmin()]
    for row in cost[-2::-1]:
        low = max(at[-1] - 1, 0)
        at.append(low + row[low:at[-1] + 2].argmin())
    path = shapely.get_coordinates(shapely.simplify(shapely.LineString(np.stack((np.arange(len(at)), np.add(at[::-1], first)), 1)), 1))
    before, after = path[0, 0] - 9, path[-1, 0] + 9
    around = np.vstack(((before, path[0, 1]), path, (after, path[-1, 1]), (after, -9), (before, -9)))
    side = shapely.Polygon(scene.xy(window)[0, 0] + (around[:, ::-1] if turned else around) * scene.cell)
    return [block for part in (region.intersection(side), region.difference(side)) for block in blocks(towers.polygons(part), scene)]


def proved(parts, scene):
    """Which parts of a roof that OSM does not have are built, and not crowns: how much they look so (Scene.looks_built), the share of their edge
    along those that surely do, and how even they are, together."""
    shapes = np.array([part["polygon"] for part in parts])
    looks = np.array([scene.looks_built(shape) for shape in shapes])
    beside = shapely.length(shapely.intersection(shapely.boundary(shapes), shapely.union_all(shapes[looks > 0]))) / shapely.length(shapes)
    even = np.zeros(len(parts))
    for k, part in enumerate(parts):
        window, inside = scene.window(part["polygon"])
        near = np.abs(height_at([part], scene.xy(window), 0) - scene.top[window])[inside] < .25
        even[k] = max(3 * near.sum() - 2 * len(near), 0) * scene.cell ** 2  # those that are not on the plane count twice
    return looks + beside + even / EVEN > 0


def flush(shape, known, scene):
    """How much of what is around a shape, from 1.5 to 2.5 m from it, is as high as its edge, or as high over the ground: that is where a street
    or a field goes on. What is known does not count, nor what the mesh does not show."""
    window, near = scene.window(shape.buffer(2.5))
    xy = scene.xy(window)
    core, around = (shapely.contains_xy(shape.buffer(far), xy[..., 0], xy[..., 1]) for far in (-1, 1.5))
    if not core.any():
        core = shapely.contains_xy(shape, xy[..., 0], xy[..., 1])
    edge = tuple(ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True))
    top = scene.heights[window]
    level = np.min([np.abs(one - one[edge]) for one in (top, top - scene.terrain[window])], axis=0) < .4
    free = scene.shown[window] & ~shapely.contains_xy(known.buffer(.5), xy[..., 0], xy[..., 1])
    return (level & free)[near & ~around].mean()


def unmapped(rises, outlines, scene, area, min_feature, progress, least=1.5, before=0):
    """The same for the structures that OSM does not have, sought in the cells where something rises that can be built; and the cells where that
    proves to be trees (Scene.looks_built): a part of a roof, or a body that rises from it. least: how high they are at least. before: how many
    there are already."""
    solids, report, covered, leafy = [], [], *np.zeros((2, *rises.shape), bool)
    known = shapely.STRtree(outlines)

    def sample(scene, xy):
        height, terrain, green = scene.sample(xy)
        return np.where(rises[scene.cells(xy)], height, terrain), terrain, green

    grown = ndimage.binary_dilation(rises, np.ones((3, 3)), iterations=round(2 / scene.cell))
    label = np.where(grown, spread(ndimage.label(rises, np.ones((3, 3)))[0], rises), 0)  # what is apart is another building
    regions = []
    for k, window in enumerate(ndimage.find_objects(label), 1):
        region = scene.outline(np.argwhere(label[window] == k) + [side.start for side in window]).intersection(area)
        for block in blocks(region, scene):
            near = shapely.union_all(known.geometries[known.query(block.buffer(3))])
            regions += [(piece, near, region.difference(block)) for piece in shapely.get_parts(block.difference(near)) if piece.area > 20]
    for done, (region, near, beside) in enumerate(regions):
        progress(done, len(regions))
        a, b, c = scene.mesh(region).transpose(1, 0, 2)
        normal = np.cross(b - a, c - a) / 2
        size = np.linalg.norm(normal, axis=1)
        middle = ((a + b + c) / 3)[:, :2]
        wall = (np.abs(normal[:, 2]) < .4 * size) & shapely.contains_xy(region, *middle.T)
        faces = np.arctan2(normal[wall, 1], normal[wall, 0]), size[wall] / 3, middle[wall]  # as if the walls were 3 m high
        if size[wall].sum() < 5:  # the roof of a yard has only those around it
            faces = sides(near)
        if not len(faces[0]):
            continue
        axes = headings(*faces)

        def planes(shape, scene, rest=None, fixed=None):
            return roof(shape, shapely.Polygon(), partial(sample, scene), faces, near.boundary, min_feature, rest, fixed, least)
        parts = planes(region, scene, fixed=shapely.union_all([near.boundary, beside.boundary, area.boundary]))
        built = proved(parts, scene)
        for part in compress(parts, ~built):
            window, inside = scene.window(part["polygon"])
            leafy[window] |= inside
        parts = [*compress(parts, built)]
        for group in shapely.get_parts(shapely.union_all([part["polygon"] for part in parts])):
            window, mask = scene.window(group)
            if not mask.any():
                continue
            bottom, ground = foot(scene, window, mask), float(np.median(scene.terrain[window][mask]))
            mine, again = [part for part in parts if group.contains(part["polygon"].representative_point())], partial(planes, group)
            mine, bodies = risen(mine, again, group, scene, ground, axes, min_feature)
            crowns = [body for body in bodies if scene.looks_built(towers.outline(body[0])) < 0]
            if crowns:
                bare = without(scene, crowns)
                mine, bodies = risen(again(bare), again, group, bare, ground, axes, min_feature)
            if mine:
                name = f"unmapped/{before + len(solids) + 1}"
                solids.append(planned(name, "unmapped", mine, bottom, bodies))
                report.append(dict(id=name, area=group.area, mode="unmapped", parts=len(mine), fit=fit_of(mine), towers=len(bodies)))
                window, inside = scene.window(group.buffer(MARGIN))
                covered[window] |= inside
            for stages, _ in crowns:
                window, inside = scene.window(towers.outline(stages).buffer(MARGIN))
                leafy[window] |= inside
                covered[window] &= ~inside
    return solids, report, covered, leafy
