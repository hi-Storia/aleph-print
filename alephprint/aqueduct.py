"""Aqueducts, and other walls and arcades that stand on the ground: their lines, those of OSM and those that only the mesh shows, and
where the two sides of the wall are in the mesh."""
import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .unroll import CELL, by_place, carried, green, lefts, rolling, unfolded

ASIDE = 5  # metres that a line of OSM may be off the side of the wall
WIDE = 5   # metres: what is not wider than this,
HIGH = 5   # stands out so much from what is on both its sides
LONG = 50  # and goes on for so long is a wall, whether OSM has it or not


def courses(osm, area):
    """The lines of the aqueducts of OSM, joined end to end: channels and ruins, members of an aqueduct, and the middle of long outlines."""
    members = {i for _, tags, roles in osm.relations if "aqueduct" in tags.values() for ids in roles.values() for i in ids}
    lines, rings = [], []
    for i, way in osm.ways.items():
        named = "aqueduct" in way.tags.values() or "waterway" in way.tags and way.tags.get("bridge", "no") != "no"
        if len(way.xy) < 2 or buried(way.tags) or not (named or i in members):
            continue
        if way.ring is None:
            if not {"highway", "railway"} & way.tags.keys():
                lines.append(shapely.LineString(way.xy))
        elif named or {"building", "man_made"} & way.tags.keys():
            rings.append(way.ring)
    lines = list(shapely.get_parts(shapely.line_merge(shapely.union_all(lines)))) if lines else []
    for ring in rings:
        line, outline = middle(ring), shapely.Polygon(ring)
        if line.length > 4 * outline.area / line.length and sum(other.intersection(outline.buffer(2)).length for other in lines) < line.length / 2:
            lines.append(line)
    return sorted((part for line in lines for part in shapely.get_parts(line.intersection(area)) if part.length > ASIDE), key=lambda line: -line.length)


def unmapped(grid, known, area):
    """The lines of the walls that OSM does not have, from their shape. known: the polygons of what it has."""
    cells = grid.heights - ndimage.grey_opening(grid.heights, size=int(WIDE / grid.cell) | 1) > HIGH
    for polygon in known:
        window, inside = grid.window(polygon)
        cells[window] &= ~inside
    label, _ = ndimage.label(ndimage.binary_closing(cells, np.ones((3, 3))), np.ones((3, 3)))
    lines = []
    for k, window in enumerate(ndimage.find_objects(label), 1):
        if np.hypot(*(side.stop - side.start for side in window)) * grid.cell < LONG / 2:
            continue
        # The longest of the shortest ways from one cell to another.
        at = np.argwhere(label[window] == k) + [side.start for side in window]
        steps = cKDTree(at).query_pairs(1.5, output_type="ndarray")
        graph = coo_matrix((np.linalg.norm(at[steps[:, 0]] - at[steps[:, 1]], axis=1), steps.T), (len(at),) * 2)
        end = int(dijkstra(graph, directed=False, indices=0).argmax())
        away, before = dijkstra(graph, directed=False, indices=end, return_predecessors=True)
        way = [int(away.argmax())]
        while way[-1] != end:
            way.append(int(before[way[-1]]))
        length = away.max() * grid.cell
        if length > LONG / 2 and len(at) * grid.cell ** 2 < WIDE * length and grid.green[tuple(at[way].T)].mean() < .5:
            lines.append(shapely.LineString(grid.lo + (at[way] + .5) * grid.cell).simplify(1))
    return [part for line in joined(lines) for part in shapely.get_parts(line.intersection(area)) if part.length > LONG]


def joined(lines):
    """Lines with those that go straight on from them: trees may hide a part of a wall, or a gate interrupt it."""
    ends = [(k, np.array(line.coords[at]), np.array(line.coords[at]) - line.interpolate(inside).coords[0]) for k, line in enumerate(lines) for at, inside in ((0, 10), (-1, max(line.length - 10, 0)))]
    links = []
    for n, (k, a, onward) in enumerate(ends):
        for other, b, back in ends[:n]:
            gap = b - a
            if k != other and np.linalg.norm(gap) < LONG and min(gap @ onward / np.linalg.norm(onward), -gap @ back / np.linalg.norm(back)) > .95 * np.linalg.norm(gap):
                links.append(shapely.LineString((a, b)))
    return shapely.get_parts(shapely.line_merge(shapely.union_all([*lines, *links]))) if lines else []


def stands(solid, base, ground):
    """Whether a wall that OSM does not have comes down to the ground at places far apart, each time in one long piece from the top: a crane
    does only at its mast, whatever is below its jib or at the ends of it."""
    label, at = ndimage.label(solid)[0], np.arange(solid.shape[1])
    low, high = solid.argmax(axis=0), len(solid) - 1 - solid[::-1].argmax(axis=0)
    long = np.array([False] + [(columns.stop - columns.start) * CELL > LONG / 2 for _, columns in ndimage.find_objects(label)])
    down = np.flatnonzero(long[label[low, at]] & (label[low, at] == label[high, at]) & (base + low * CELL < ground + 3))
    return len(down) > 0 and (down[-1] - down[0]) * CELL > LONG


def buried(tags):
    return tags.get("tunnel", "no") != "no" or tags.get("location") == "underground" or tags.get("layer", "0").startswith("-")


def middle(ring):
    """The line between the two farthest corners of a long outline, halfway from one side to the other."""
    ring = ring[:-1]
    a, b = sorted(np.unravel_index(np.linalg.norm(ring[:, None] - ring[None], axis=-1).argmax(), (len(ring), len(ring))))
    sides = [shapely.LineString(ring[a:b + 1]), shapely.LineString(np.concatenate((ring[b:], ring[:a + 1]))[::-1])]
    share = np.linspace(0, 1, int(sides[0].length / 5) + 2)
    return shapely.LineString(np.mean([shapely.get_coordinates(shapely.line_interpolate_point(side, share, normalized=True)) for side in sides], axis=0)).simplify(.5)


def wall(xy, mesh):
    """The left and the right side of the wall at the places of a line, in metres to its left; None if the mesh shows no wall."""
    found, i, d = mesh.near(xy, ASIDE + 3)
    z, normals, n = mesh.places[found, 2].astype(float), mesh.normals[found], len(xy)
    across, flat = (normals[:, :2] * lefts(xy)[i]).sum(axis=1), normals[:, 2] > .9
    floor = carried(rolling(by_place(i[flat], z[flat], n, 10, 1), round(5 / CELL)))
    body = ~green(mesh.colours[found]) & (np.abs(normals[:, 2]) < .7) & (np.abs(d) < ASIDE) & (z > np.nan_to_num(floor)[i] + 1.5)
    high, low = (rolling(by_place(i[side], d[side], n, 50), round(6 / CELL)) for side in (body & (across > .5), body & (across < -.5)))
    wide = high - low
    if np.isnan(wide).all():
        return None
    # Much thinner than usual it is a parapet, or the inner faces of two: there the wall goes straight on.
    high, low = (carried(np.where(wide > max(np.nanmedian(wide) / 2, .5), side, np.nan)) for side in (high, low))
    if np.isnan(high).any():
        return None
    centre, half = (high + low) / 2, np.clip(high - low, .8, 8) / 2
    return unfolded(xy, *(ndimage.gaussian_filter1d(side, 1 / CELL, mode="nearest") for side in (centre + half, centre - half)))
