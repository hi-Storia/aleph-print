"""Bridges: their decks along the lines of OSM, as wide and as high as the mesh shows them, and their pylons.

Along each line (roads, paths and railways tagged bridge, and the ramps that go on from them) the mesh is measured every half metre:
  deck   = within 8 m of the line, which OSM often draws beside it: flat across, high above the ground, steady along the line
  edges  = where the surface leaves the height of the deck, or another line is nearer
  pylons = the supports of OSM that the mesh shows rising above the deck
Where a line passes under another one (layer of OSM) the mesh does not show it: there it goes straight on. Decks side by side are one
bridge. What is below them is in elevation.py.
"""
import re

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from .terrain import LOW
from .unroll import CELL, lefts, runs, smooth, unfolded
from .water import smooth_spikes

STEP = .5      # metres between the places measured along a line, and across it
REACH = 15.0   # metres on either side of the line where the edges of the deck are sought
ASIDE = 8.0    # metres that a line of OSM may be off the deck
ONWARD = 150   # metres that a ramp is followed beyond a bridge
GAP = 2.0      # metres between two decks that are still one bridge
ROUGH = .1     # metres of unevenness across the line, and
EVEN = .07     # along it, from which something partly green is not a deck but the trees over it
STEEP = .12    # the steepest that a deck or a ramp goes
STAIRS = .7    # and where people walk on a bridge, if not on the pavement of a road, or up to it by stairs
BURIED = .9    # share of a bridge hidden under another one from which it is left out: what shows are the poles of that above
HIDDEN = 10.0  # metres beyond which a climb that the mesh does not show is no steeper than a ramp
TALL = 2.5     # metres above the middle of a deck that its parapets and cars reach, also where it leans in a bend
SMOOTH = 2 * int(5 / STEP) + 1
ACROSS = np.arange(-REACH, REACH + STEP / 2, STEP)


def network(osm, houses, area, rise, grid):
    """The ways on the bridges, and those that go on from them while they are above the ground: (line, layer, whether it is a bridge, the
    steepest that it may be). What never leaves a house wider than a bridge is one of its floors."""
    ways = {i: way for i, way in osm.ways.items() if {"highway", "railway"} & way.tags.keys() and way.tags.get("tunnel", "no") == "no" and way.tags.get("area") != "yes" and len(way.xy) > 1}
    wide = shapely.STRtree([house for house, tags in houses if tags.get("bridge", "no") == "no" and "bridge" not in tags.values() and not house.buffer(-ASIDE).is_empty])
    ways = {i: way for i, way in ways.items() if not len(wide.query(shapely.LineString(way.xy), predicate="within"))}
    found = bridges = {i for i, way in ways.items() if way.tags.get("bridge", "no") != "no"}
    last = bridges
    while last:
        ends = {ways[i].nodes[k] for i in last for k in (0, -1) if rise[grid.cells(ways[i].xy[k])] > LOW}
        last = {i for i, way in ways.items() if i not in found and {way.nodes[0], way.nodes[-1]} & ends}
        found = found | last
    around = shapely.union_all([shapely.LineString(ways[i].xy) for i in bridges]).buffer(ONWARD).intersection(area)
    parts = [(shapely.get_parts(shapely.LineString(ways[i].xy).intersection(around)), ways[i].tags, i in bridges) for i in sorted(found)]

    def steepest(tags, bridge):
        on_foot = bridge and tags.get("highway") in ("footway", "path", "pedestrian") and tags.get("footway") != "sidewalk"
        return STAIRS if on_foot or tags.get("highway") == "steps" else STEEP
    return [(part, int((re.match(r"-?\d", tags.get("layer", "")) or [int(bridge)])[0]), bridge, steepest(tags, bridge)) for lines, tags, bridge in parts for part in lines if part.length > 0]


def strokes(lines):
    """Lines joined end to end; at a fork, the two that go on most nearly straight."""
    lines = list(shapely.get_parts(shapely.line_merge(shapely.MultiLineString(lines))))
    nodes, group = {}, list(range(len(lines)))
    for k, line in enumerate(lines):
        for end, inside in ((0, min(5, line.length)), (-1, max(line.length - 5, 0))):
            node = np.array(line.coords[end])
            away = np.array(line.interpolate(inside).coords[0]) - node
            nodes.setdefault(tuple(node.round(2)), []).append((k, away / max(np.linalg.norm(away), 1e-9)))
    for ends in nodes.values():
        turns = sorted((float(u @ v), a, b) for a, (_, u) in enumerate(ends) for b, (_, v) in enumerate(ends[:a]))
        used = set()
        for turn, a, b in turns:
            if turn < -.8 and not {a, b} & used:
                used |= {a, b}
                one, other = group[ends[a][0]], group[ends[b][0]]
                group = [one if g == other else g for g in group]
    joined = [shapely.line_merge(shapely.MultiLineString([line for line, g in zip(lines, group) if g == name])) for name in sorted(set(group))]
    return [part for whole in joined for part in shapely.get_parts(whole)]


def roofs(outlines, lines, grid, top):
    """Where the mesh shows the roof of a building that a line goes through, not the line: beside it the building is as high, or the surface
    steps up to it. And where it shows no line at all: there, and on the other buildings."""
    found, beside, tree = np.zeros(top.shape, bool), np.zeros(top.shape, bool), shapely.STRtree(lines)
    for outline in outlines:
        crossing = shapely.union_all([lines[k] for k in tree.query(outline, predicate="intersects")])
        window, inside = grid.window(outline)
        if crossing.is_empty:
            beside[window] |= inside
            continue
        near = inside & shapely.dwithin(shapely.points(grid.xy(window)), crossing.intersection(outline), ASIDE / 2)
        if near.any() and near.sum() < inside.sum() / 2:  # or else it is on the bridge, or it is the bridge
            before = shapely.get_coordinates(shapely.segmentize(crossing.intersection(outline.buffer(ASIDE)).difference(outline), STEP))
            height = np.median(top[window][near])
            if np.median(top[window][inside & ~near]) > height - LOW or len(before) and height > np.median(top[grid.cells(before)]) + TALL:
                found[window] |= inside
    return [ndimage.binary_closing(cells, np.ones((int(ASIDE / 2 / grid.cell),) * 2)) for cells in (found, found | beside)]  # nor does it show what is between two that nearly touch


def measure(osm, houses, area, grid, terrain):
    """The bridges of OSM as the mesh shows them, each as dict(xy, high, low, z, ramp), and the lines of OSM that are on them.
    houses: the outlines of the buildings and their tags."""
    top = smooth_spikes(grid.heights, 3)
    ways = network(osm, houses, area, top - terrain, grid)
    if not ways:
        return [], shapely.LineString()
    lines = [line for line, *_ in ways]
    roads = decks(strokes(lines), ways, grid, top, terrain, *roofs([house for house, _ in houses], lines, grid, top))
    for road in roads:
        limits(road)
    kept = standing(roads)
    for road in roads:
        road["built"] = np.zeros(len(road["z"]), bool)
    for road, first, last in kept:
        road["built"][first:last] = True
    for road in roads:
        widen(road)
    roads = [landed(road, first, last, [part[1:] for part in kept if part[0] is road]) for road, first, last in kept]
    return joined(roads, outlines(osm), grid, top), shapely.MultiLineString([road["xy"] for road in roads])


def decks(lines, ways, grid, top, terrain, roof, houses):
    """Where the deck of each line is, at every station: its middle and height, and which places belong to the lines beside it."""
    roads, tree = [], shapely.STRtree([line for line, *_ in ways])
    for line in lines:
        s = np.linspace(0, line.length, max(round(line.length / STEP), 2) + 1)
        xy, onward, back = (shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(s + d, 0, line.length))) for d in (0, 2, -2))
        ahead = (onward - back) / np.linalg.norm(onward - back, axis=1)[:, None]
        left, way = ahead[:, ::-1] * (-1, 1), tree.query_nearest(shapely.points(xy), all_matches=False)[1]
        inside = ndimage.binary_opening(roof[grid.cells(xy)], np.ones(int(2 * ASIDE / STEP)))
        layer, bridge, steep = (np.array([ways[i][k] for i in way]) for k in (1, 2, 3))
        roads.append(dict(xy=xy, ahead=ahead, left=left, layer=layer, bridge=bridge, steep=steep, inside=inside, places=xy[:, None] + ACROSS[:, None] * left[:, None]))
    cover = np.full(top.shape, -99)  # the layer of the deck that the surface shows
    roads.sort(key=lambda road: -road["layer"].max())
    for road in roads:
        cells = grid.cells(road["places"])
        road["height"], road["green"], road["seen"] = top[cells], grid.green[cells], (cover[cells] <= road["layer"][:, None]) & ~roof[cells]
        on = grid.cells(road["xy"])  # where another deck is above the line, what the mesh shows lower beside that deck is not the line's own
        road["seen"] &= ((cover[on] <= road["layer"]) | (top[on] < road["height"].T + TALL)).T
        track(road, terrain[on], houses[cells])
        road["buried"] = road["bridge"] & ~road["shown"] & (cover[on] > road["layer"])
        if road["shown"].any():
            a, b = (road["xy"] + edge[:, None] * road["left"] for edge in edges(road, road["seen"]))
            quads = np.stack((a[:-1], a[1:], b[1:], b[:-1]), axis=1)
            for layer in np.unique(road["layer"]):
                window, inside = grid.window(shapely.union_all(shapely.make_valid(shapely.polygons(quads[(road["layer"][:-1] == layer) & road["shown"][:-1] & road["shown"][1:]]))))
                cover[window] = np.where(inside, np.maximum(cover[window], layer), cover[window])
    roads = [road for road in roads if road["shown"].any() and road["buried"].sum() <= BURIED * road["bridge"].sum()]
    for road in roads:
        road["centre"] = road["xy"] + road["middle"][:, None] * road["left"]
        road["tree"], road["ground"] = cKDTree(road["centre"]), terrain[grid.cells(road["centre"])]
        road["others"], road["built"], road["level"] = [], np.ones(len(road["z"]), bool), ndimage.gaussian_filter1d(road["z"], 2 / STEP, mode="nearest")
    tree = shapely.STRtree([shapely.LineString(road["centre"]) for road in roads])
    for road, line in zip(roads, tree.geometries):
        # A place belongs to the nearest line at that height: decks side by side do not overlap. Two lines that stay so near that they
        # cross are drawn on the same deck, and each has all of it; at a fork they soon part.
        rows, columns = np.nonzero(road["seen"] & (np.abs(road["height"] - road["z"][:, None]) < TALL))
        for other in (roads[k] for k in tree.query(line, predicate="dwithin", distance=2 * REACH)):
            if other is not road:
                away, i = beside(road["places"][rows, columns], other)
                together = ndimage.binary_opening(beside(road["centre"], other)[0] <= 2, np.ones(int(20 / STEP)))
                its = ~together[rows] & (away < np.abs(ACROSS[columns] - road["middle"][rows])) & (np.abs(road["z"][rows] - other["z"][i]) < 2)
                road["others"].append((other, i[its], rows[its], columns[its]))
    return roads


def beside(places, road):
    """How far a line is from each place, and its station there; infinity beyond the ends of the line."""
    away, i = road["tree"].query(places, distance_upper_bound=REACH)
    i = np.minimum(i, len(road["z"]) - 1)
    beyond = ((i == 0) | (i == len(road["z"]) - 1)) & (np.abs(((places - road["centre"][i]) * road["ahead"][i]).sum(axis=-1)) > STEP)
    return np.where(beyond, np.inf, away), i


def track(road, ground, house):
    """The middle of a deck and its height along a line: the course that costs least, not on the houses beside the line. The ground beside a
    bridge is worse than its deck, but not where the deck itself comes down to it, beside another deck, a terrace or trees. It does where a
    course that does not mind the ground keeps nearer to the line, and no less of the bridge is shown."""
    offset = ACROSS[np.abs(ACROSS) <= ASIDE]
    at = np.searchsorted(ACROSS, offset)
    near = np.stack([road["height"][:, at + d] for d in range(-2, 3)])  # the two metres around each offset
    z = np.median(near, axis=0)
    seen, rough = (road["seen"] & ~house)[:, at], np.abs(near - z).mean(axis=0)
    cost = np.minimum(rough, 1) + 3 * ~seen + .01 * np.abs(offset)
    rows, bridge = np.arange(len(z)), road["bridge"]

    def course(path):
        green = road["green"][rows, at[path]]
        return offset[path], *shown_course(z[rows, path], rough[rows, path], seen[rows, path], green, road["steep"].copy(), bridge, ground)
    path, free = (cheapest(z, cost + worse * ((z - ground[:, None] < LOW) & bridge[:, None])) for worse in (1.5, 0))
    aside, surface, shown, steep = course(path)
    for first, last in runs(path != free):
        other = path.copy()
        other[first:last] = free[first:last]
        if np.abs(offset[other]).sum() < np.abs(aside).sum():
            found = course(other)
            rise = np.where(found[2] & bridge, found[1] - ground, np.nan)
            if (rise > 2 * LOW).any() and (rise[first:last] < LOW).any() and np.isfinite(rise).sum() >= (shown & bridge).sum():
                path, (aside, surface, shown, steep) = other, found
    road.update(surface=surface, shown=shown, steep=steep)
    if shown.any():
        road["middle"] = ndimage.median_filter(carry_on(aside, shown, 0), SMOOTH, mode="nearest")
        road["z"] = ndimage.median_filter(carry_on(surface, shown, .1), SMOOTH, mode="nearest")


def cheapest(z, cost):
    """The way along a line that costs least: of its places across, the one at each station. From one to the next it moves aside by half a
    metre at most."""
    total, back = cost[0], []
    for i in range(1, len(z)):
        moves = np.stack([np.pad(total, 1, constant_values=np.inf)[1 + d:len(total) + 1 + d] + .2 * abs(d) + .5 * np.minimum(np.abs(np.pad(z[i - 1], 1, mode="edge")[1 + d:len(total) + 1 + d] - z[i]), 4) for d in (-1, 0, 1)])
        back.append(moves.argmin(axis=0) - 1)
        total = moves.min(axis=0) + cost[i]
    path = [int(total.argmin())]
    for step in reversed(back):
        path.append(path[-1] + int(step[path[-1]]))
    return np.array(path[::-1])


def shown_course(surface, rough, seen, green, steep, bridge, ground):
    """Of the heights along a way, where the mesh shows those of one road. Under another deck or under trees it goes straight on."""
    metres, d = np.lib.stride_tricks.sliding_window_view(np.pad(surface, 2, mode="edge"), 5), np.arange(-2, 3)
    along = np.abs(metres - metres.mean(axis=1)[:, None] - np.outer(metres @ d / 10, d)).mean(axis=1)  # off the slope
    across, along, green = (ndimage.median_filter(values, SMOOTH, mode="nearest") for values in (rough, along, green))
    clear = seen & ((across < ROUGH) | (along < EVEN) | (green < .05))
    shown = one_course(surface, clear, steep, bridge)
    level = carry_on(surface, shown, .1) if shown.any() else ground
    for first, last in runs(bridge):  # stairs that come down to the ground and go up again are not of a bridge, but other things below the line
        z = level[first:last]
        dip = np.minimum(np.maximum.accumulate(z), np.maximum.accumulate(z[::-1])[::-1]) - z
        if ((dip > TALL) & (z - ground[first:last] < LOW)).any():
            steep[first:last] = STEEP
            shown = one_course(surface, clear, steep, bridge)
    return surface, shown, steep


def one_course(z, shown, steep, bridge):
    """The largest set of the shown heights that one road can join without being steeper than it may be, those of the bridge before all:
    not a crown over it, nor the ground that the line starts from below it."""
    rows, climb, length, before = np.flatnonzero(shown), np.cumsum(steep) * STEP, np.where(bridge, 1, .1), np.full(len(z), -1)
    for n, i in enumerate(rows):
        away = (i - rows[:n]) * STEP
        joined = rows[:n][np.abs(z[rows[:n]] - z[i]) <= np.where(away < HIDDEN, climb[i] - climb[rows[:n]], away * STEEP) + .3]
        if len(joined):
            before[i] = joined[length[joined].argmax()]
            length[i] += length[before[i]]
    course, i = np.zeros(len(z), bool), rows[length[rows].argmax()] if len(rows) else -1
    while i >= 0:
        course[i], i = True, before[i]
    return course


def carry_on(values, known, steepest):
    """Values along a line, straight between those that are known, and beyond the ends as they were going, but no steeper than that."""
    rows, k = np.arange(len(values)), np.flatnonzero(known)
    values = np.interp(rows, k, values[k])
    for end, side, beyond in ((k[0], 1, rows < k[0]), (k[-1], -1, rows > k[-1])):
        inner = int(np.clip(end + side * 2 * SMOOTH, k[0], k[-1]))
        slope = (values[inner] - values[end]) / ((inner - end) * STEP) if inner != end else 0
        values[beyond] = values[end] + np.clip(slope, -steepest, steepest) * (rows[beyond] - end) * STEP
    return values


def edges(road, mine):
    """From the middle to either side, as far as the surface stays at the height of the deck: parapets and cars included."""
    z, rows = road["z"][:, None], np.arange(len(road["z"]))
    same, found = mine & (road["height"] > z - 1) & (road["height"] < z + TALL), []
    for side in (-1, 1):
        at, going = np.searchsorted(ACROSS, road["middle"]), np.ones(len(rows), bool)
        for _ in ACROSS:
            onward = np.clip(at + side, 0, len(ACROSS) - 1)
            going &= (onward != at) & same[rows, onward]
            at = np.where(going, onward, at)
        found.append(ACROSS[at] + side * STEP / 2)
    return found


def limits(road):
    """The edges of a deck along a line, where the mesh shows each of them, and where the deck stands out on both sides."""
    road["measured"], road["known"], road["stands"] = measured(road)
    road["edges"] = [road["middle"] + carry_on(edge - road["middle"], known, 0) if known.any() else edge for edge, known in zip(road["measured"], road["known"])]


def widen(road):
    """What is not built leaves its part of a deck to the line beside it, where the mesh shows the edge that it has then."""
    wider, known, _ = measured(road)
    edges = np.where(known & (wider != road["measured"]), wider, road["edges"])
    low, high = (ndimage.gaussian_filter1d(ndimage.percentile_filter(edge, 50 + 15 * side, SMOOTH, mode="nearest"), 2 / STEP, mode="nearest") for side, edge in zip((-1, 1), edges))
    road["sides"] = np.stack([road["xy"] + edge[:, None] * road["left"] for edge in (high, low)])


def measured(road):
    """The two edges of a deck as far as the lines beside it leave it free, where they are seen, and where it stands out on both sides."""
    z, rows, stands, taken = road["z"], np.arange(len(road["z"])), np.ones(len(road["z"]), bool), np.zeros(road["seen"].shape, bool)
    for other, i, at, aside in road["others"]:
        taken[at, aside] |= other["built"][i]
    found, seen = np.array(edges(road, road["seen"] & ~taken)), []
    for side, edge in zip((-1, 1), found):
        at, wide = np.searchsorted(ACROSS, edge), np.abs(edge - road["middle"])
        beyond, next_to = (np.clip(at + d, 0, len(ACROSS) - 1) for d in (4 * side, min(side, 0)))
        drop = z - road["height"][rows, beyond]
        free = road["shown"] & (drop > np.maximum((z - road["ground"]) / 2, LOW))
        there = free & road["bridge"] if (free & road["bridge"]).any() else free
        usual = np.median(wide[there]) if free.any() else np.inf
        # Where the land beside is as high as the deck there is no edge to see, nor under a tree: there it goes on from the last one seen.
        known = road["shown"] & ((wide <= usual) | (drop > LOW) & (wide < 1.5 * usual) | free & (z - road["ground"] > 3 * LOW) | taken[rows, next_to])
        stands &= known
        seen.append(known & (road["bridge"] | (z - road["ground"] > LOW)) & (road["height"][rows, next_to] < z + TALL))  # a road on the ground has no edges
    return found, np.array(seen), ndimage.binary_closing(np.pad(stands, SMOOTH, mode="edge"), np.ones(SMOOTH))[SMOOTH:-SMOOTH]


def standing(roads):
    """The stretches of the lines that are bridges or go on from one above the ground: (line, first station, the one after the last)."""
    kept, waiting = [], []
    for road in roads:
        rise, steady = road["level"] - road["ground"], np.abs(np.gradient(road["level"], STEP)) < 2.5 * road["steep"]
        is_bridge = road["bridge"] & (road["shown"] | (rise > LOW))
        for first, last in runs(road["bridge"]):  # most of what is shown of it must stand out: on the ground it is a street, or not built yet
            high, shown = rise[first:last], road["shown"][first:last]
            is_bridge[first:last] &= np.median(high[shown] if shown.any() else high) > LOW
        for first, last in runs((is_bridge | (rise > LOW) & steady & road["stands"]) & ~road["inside"]):
            # What is very short for its height is a slit between two towers, where the mesh does not show the ground. What is low and never
            # shown, as under trees, may be the ground itself.
            if (last - first) * STEP > (max(2, rise[first:last].max() / 5) if is_bridge[first:last].any() else 10) and (road["shown"][first:last].any() or rise[first:last].max() > 2 * LOW):
                (kept if is_bridge[first:last].any() else waiting).append((road, first, last))
    for road, first, last in kept:  # it grows while it is read
        line = cKDTree(road["xy"][first:last])
        near = [line.query(other["xy"][[a, b - 1]])[0].min() < 3 for other, a, b in waiting]
        kept += [part for part, joined in zip(waiting, near) if joined]
        waiting = [part for part, joined in zip(waiting, near) if not joined]
    return kept


def landed(road, first, last, others):
    """A stretch of a line on its own. The ground of the model may be lower than the land that the mesh shows at its ends: from there it
    goes down along the road and below what the mesh shows, until it meets the ground, a building or another stretch. It is as steep as a
    ramp can be, or as the bridge itself (a footbridge has stairs) where the mesh does not show the road."""
    z, ramp, busy = road["level"].copy(), np.zeros(len(road["z"]), bool), np.pad(road["inside"], 1, constant_values=True)
    for a, b in others:
        busy[a + 1:b + 1] = True
    for at, side in ((first, -1), (last - 1, 1)):
        steep = road["steep"][at]
        while z[at] - road["ground"][at] > LOW / 3 and not busy[at + side + 1]:
            at += side
            z[at], ramp[at] = min(road["surface"][at], z[at], z[at - side] - (STEEP if road["shown"][at] else steep) * STEP), True
        first, last = min(first, at), max(last, at + 1)
    return dict(xy=road["xy"][first:last], sides=road["sides"][:, first:last], z=z[first:last], ramp=ramp[first:last])


def outlines(osm):
    """The outlines of whole bridges that OSM has."""
    whole = [(way.tags, [way.ring]) for way in osm.ways.values() if way.ring is not None] + [(tags, osm.rings(members.get("outer", []))) for _, tags, members in osm.relations]
    return [shapely.Polygon(ring).buffer(0) for tags, rings in whole if "bridge" in (tags.get("man_made"), tags.get("building")) for ring in rings]


def joined(roads, outlines, grid, top):
    """The bridges, from the lines on them. Decks side by side at one height are one bridge: the longest line has all of it, the others only
    what goes on from it. The houses that stand on a bridge hide its edges: there the outline that OSM has of it tells."""
    found = []
    while roads:
        road, *others = sorted(roads, key=lambda road: -len(road["z"]))
        line, parts, same = cKDTree(road["xy"]), [footprint(road["sides"])], []
        for other in others:
            away, i = line.query(other["xy"], distance_upper_bound=2 * REACH)
            same.append(np.isfinite(away) & (np.abs(other["z"] - road["z"][np.minimum(i, len(road["z"]) - 1)]) < 1))
            parts += [footprint(other["sides"][:, first:last]) for first, last in runs(same[-1]) if last - first > 1]
        for outline in outlines:
            if shapely.contains_xy(outline, *road["xy"].T).sum() * STEP > outline.length / 4:
                window, inside = grid.window(outline)
                if (top[window] - road["z"][line.query(grid.xy(window))[1]] > TALL)[inside].mean() > .2:
                    parts.append(outline)
        deck = shapely.union_all(parts).buffer(GAP / 2, join_style="mitre").buffer(-GAP / 2, join_style="mitre")
        found.append(across(road, deck))
        whole, roads = footprint(found[-1]["sides"]).buffer(.5), []
        for other, near in zip(others, same):
            rest = ~(near & shapely.contains_xy(whole, *other["sides"].mean(axis=0).T))
            for first, last in runs(ndimage.binary_dilation(rest, iterations=2)):
                if (last - first) * STEP > 5:
                    roads.append(dict(xy=other["xy"][first:last], sides=other["sides"][:, first:last], z=other["z"][first:last], ramp=other["ramp"][first:last]))
    return found


def across(road, deck):
    """A deck at the places of its middle line, CELL apart: its two sides, its height, and where it only goes down to the ground."""
    middle = road["sides"].mean(axis=0)
    xy = smooth(shapely.LineString(middle))
    left, near = lefts(xy), cKDTree(middle).query(xy)[1]
    parts, i = shapely.get_parts(shapely.intersection(shapely.linestrings(np.stack((xy - 2 * REACH * left, xy + 2 * REACH * left), axis=1)), deck), return_index=True)
    line = shapely.length(parts) > 0
    parts, i = parts[line], i[line]
    ends = np.sort([((shapely.get_coordinates(shapely.get_point(parts, k)) - xy[i]) * left[i]).sum(axis=1) for k in (0, -1)], axis=0)
    mine = (ends[0] < .5) & (ends[1] > -.5)
    high, low = unfolded(xy, *(np.interp(np.arange(len(xy)), i[mine], values[mine]) for values in ends[::-1]))
    return dict(sides=np.stack((xy + high[:, None] * left, xy + low[:, None] * left)), xy=xy, high=high, low=low, z=ndimage.gaussian_filter1d(road["z"][near], 1 / CELL, mode="nearest"), ramp=road["ramp"][near])


def under(one, decks):
    """The height of the deck that a structure stands on, at each of its places: one that is lower and goes on beyond both its sides, like
    that of the road below a railway or below the paths on its arches. -inf where there is none."""
    found = np.full(len(one["xy"]), -np.inf)
    for other in decks:
        within = shapely.contains_xy(footprint(other["sides"]).buffer(-1), *np.moveaxis(one["sides"], -1, 0)).all(axis=0)
        z = other["z"][cKDTree(other["xy"]).query(one["xy"])[1]]
        found = np.where(within & (z < one["z"] - TALL), np.maximum(found, z), found)
    return found


def pylon(foot, points, grid, terrain, decks):
    """Foot, top and radius of a support that rises above the decks near it; None for the others. It may lean."""
    ground, at, course = float(terrain[grid.cells(foot)]), foot, []
    points = points[np.abs(points[:, :2] - foot).max(axis=1) < 15]
    for z in np.arange(ground + 2, ground + 300, 2):
        slab = points[np.abs(points[:, 2] - z) < 1]
        slab = slab[np.linalg.norm(slab[:, :2] - at, axis=1) < 3]
        if len(slab) < 5:
            break
        at = np.median(slab[:, :2], axis=0)
        course.append((z, *at, np.median(np.linalg.norm(slab[:, :2] - at, axis=1))))
    deck = max(one["z"][np.linalg.norm(one["xy"] - foot, axis=1) < 40].max(initial=-np.inf) for one in decks)
    if len(course) < 10 or z - 1 < deck + 5:
        return None
    course = np.array(course)
    lean = np.polyfit(course[:, 0], course[:, 1:3], 1)
    ends = np.array([ground, course[-1, 0] + 1])
    return np.column_stack((ends[:, None] * lean[0] + lean[1], ends, np.full(2, np.median(course[:, 3]))))


def footprint(sides):
    """The ground below a deck."""
    quads = np.stack((sides[0][:-1], sides[0][1:], sides[1][1:], sides[1][:-1]), axis=1)
    return shapely.union_all(shapely.make_valid(shapely.polygons(quads)))


def cone(pylon, least, tip, bury=1.5):
    """A pylon as a closed solid: from its foot to its top, no thinner than a radius at either end."""
    (x0, y0, z0, r0), (x1, y1, z1, r1) = pylon
    turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.column_stack((np.cos(turn), np.sin(turn)))
    foot = np.array([x0, y0]) - (np.array([x1, y1]) - (x0, y0)) * bury / (z1 - z0)
    verts = np.concatenate([np.column_stack((at + r * ring, np.full(16, z))) for at, r, z in ((foot, max(r0, least), z0 - bury), ((x1, y1), max(min(r1, least), tip), z1))])
    faces = [list(range(15, -1, -1)), list(range(16, 32))] + [[k, (k + 1) % 16, 16 + (k + 1) % 16, 16 + k] for k in range(16)]
    return dict(verts=verts.tolist(), faces=faces)
