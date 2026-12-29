"""The bare ground: where the mesh shows it and, under the rest, what joins it.

A square wider than the buildings, moved about under the surface, touches the ground only at its lowest places (bare): on a slope, a
terrace or a quay what it leaves is metres too low. So from those places and from the streets of OSM one walks on the mesh wherever
there is no wall to climb. What is reached is ground, as high as the mesh shows it, and so are the gardens on a hill that nothing reaches;
under buildings and trees a sheet is stretched from one piece to the other.
"""
import numpy as np
import shapely
from scipy import ndimage, sparse
from scipy.sparse import csgraph

LOWEST = 2.0  # metres of height under which the mesh shows no building
LOW = 1.0     # metres above the ground from which a road is a deck or a ramp
ROOM = 2.5    # metres between a roof and the ground under it: a little more than that, or it would be taken for a yard
NARROW = 5.0  # metres of width under which what stands on the ground is not part of it: cars, stalls, tombs, bushes
CLIMB = .35   # metres from a cell to the next one that make a wall
ROUGH = .25   # metres of unevenness of a surface that is not smooth: a crown, a heap
STREET, STEEP, STAIRS = .1, .25, .8  # slope at which a street may climb, that of the steepest ones and that of steps
TRUCK = 40    # square metres that no vehicle covers
LEAVES = .15, .9  # shares of leaves, in a place and in the 4 m around it, between which it can be a garden: a roof has fewer, a crown more
HILL = 150    # metres around a garden within which the ground tells how hilly the place is
DECK = 15     # metres beside the line of a bridge, and beyond its ends, within which one does not walk on what is as high: it can be the deck
FAR = 80      # metres from the streets beyond which one starts from the lowest places
BESIDE = 3    # metres from a wall within which the mesh shows the ground at its foot
YARD = 10     # square metres from which a place without streets is ground, if it is lower than a building
SLACK = .2    # metres within which the smooth ground stays as it is: the unevenness of the mesh would print as spots, a layer high
SMOOTH = 2.0  # metres over which the ground of the mesh is smoothed


def bare(surface, calm, inside, nearest, cell, tick):
    """What is left of the surface under a square wider than most buildings, moved about in the capture: where all of it is inside; and where
    its middle is, smoothed. calm: the surface without spikes. nearest: for each cell the nearest one inside. tick: to be called often."""
    def under(beyond):
        size = (int(80 / cell),) * 2
        low = ndimage.grey_erosion(np.where(inside, calm, beyond), size=size, mode="constant", cval=beyond)
        tick()
        return ndimage.grey_dilation(np.where(inside, low, -np.inf), size=size, mode="constant", cval=-np.inf)[nearest]
    lowest = under(-np.inf)
    tick()
    smooth = ndimage.gaussian_filter(under(np.inf), sigma=8 / cell)
    return lowest, ndimage.gaussian_filter(np.minimum(smooth, ndimage.gaussian_filter(surface, sigma=2)), sigma=3 / cell)


def planes(surface, cell):
    """Where a surface is made of planes: the cells of the squares of 2.5 m that are within 8 cm of one, whatever its slope."""
    size = round(2.5 / cell)
    steps = np.arange(size) - size // 2
    slopes = [ndimage.correlate1d(ndimage.uniform_filter1d(surface, size, axis=1 - axis), steps / size, axis=axis) for axis in (0, 1)]
    off = ndimage.uniform_filter(surface ** 2, size) - ndimage.uniform_filter(surface, size) ** 2 - sum(slope ** 2 for slope in slopes) / (steps ** 2).mean()
    return ndimage.minimum_filter(off, size) <= .08 ** 2


def around(field):
    """The sum of the four neighbours of each cell, zero beyond the edge."""
    near = np.pad(field, 1)
    return near[:-2, 1:-1] + near[2:, 1:-1] + near[1:-1, :-2] + near[1:-1, 2:]


def sheet(z, known, rounds=12):
    """The heights where they are known and, between them, those of a sheet stretched over them: solved on ever finer grids."""
    if known.all() or min(z.shape) < 4:
        return np.where(known, z, z[known].mean() if known.any() else 0)
    even = [side + side % 2 for side in z.shape]
    pad = [(0, side - size) for side, size in zip(even, z.shape)]

    def halved(field):
        return np.pad(field, pad).reshape(even[0] // 2, 2, even[1] // 2, 2).sum(axis=(1, 3))
    count = halved(known.astype(np.float32))
    coarse = sheet(halved(np.where(known, z, 0)) / np.maximum(count, 1), count > 0, rounds)
    out = np.where(known, z, ndimage.uniform_filter(coarse.repeat(2, 0).repeat(2, 1), 3, mode="nearest")[:z.shape[0], :z.shape[1]])
    count = around(np.ones(z.shape, np.float32))
    for _ in range(rounds):
        out = np.where(known, z, around(out) / count)
    return out


def on_ground(tags):
    """Whether a way of OSM runs on the ground, if only through a building."""
    return tags.get("bridge", "no") == "no" and tags.get("tunnel", "no") in ("no", "building_passage") and tags.get("layer", "0") == tags.get("level", "0") == "0"


def indoor(tags):
    """Whether something is over a way of OSM."""
    return any(tags.get(key, "no") != "no" for key in ("tunnel", "covered", "indoor"))


def streets(osm, grid, low, lowest):
    """The cells on the ways of OSM: all, and those where one can get along them from lower ones, at the slope of most streets and at that of
    the steepest. What is higher stands over them: a crown, a roof, a bridge."""
    points, links, count = [], [], 0
    for way in osm.ways.values():
        tags = way.tags
        if (tags.get("highway", "construction") not in ("construction", "proposed", "elevator", "corridor") or tags.get("railway") in ("rail", "light_rail", "tram", "narrow_gauge")) \
                and on_ground(tags) and len(way.xy) > 1:
            xy = shapely.get_coordinates(shapely.segmentize(shapely.LineString(way.xy), 1))
            inside = ((xy >= grid.lo) & (xy < grid.lo + np.array(low.shape) * grid.cell)).all(axis=1)
            shown = inside & (not indoor(tags))  # what is indoor only joins the others
            points.append(np.column_stack((xy, shown)))
            climbs = (STAIRS,) * 2 if tags.get("highway") == "steps" else (STREET, STEEP)
            links.append(np.column_stack((np.arange(count, count + len(xy) - 1), np.outer(np.hypot(*np.diff(xy, axis=0).T), climbs))))
            count += len(xy)
    found = np.zeros((3, *low.shape), bool)
    if not points:
        return found
    points, links = np.concatenate(points), np.concatenate(links)
    places, node = np.unique(points[:, :2].round(3), axis=0, return_inverse=True)
    node, first = node.ravel(), links[:, 0].astype(int)
    at, shown = grid.cells(places), np.bincount(node, points[:, 2]) > 0
    # How low one can be at each place: the shortest path from a node that is linked to all the others by their own height.
    start, z, source = np.flatnonzero(shown), low[at], len(places)
    base = z[shown].min(initial=0) - 1
    found[0][at[0][shown], at[1][shown]] = True
    for climb, cells in zip(links[:, 1:].T, found[1:]):
        graph = sparse.coo_matrix((np.concatenate((climb + 1e-6, z[start] - base)), (np.append(node[first], start), np.append(node[first + 1], np.full(len(start), source)))), shape=(source + 1,) * 2)
        clear = shown & ((z < lowest[at] + .3) | (z < csgraph.dijkstra(graph.tocsr(), directed=False, indices=source)[:-1] + base + 1))
        cells[at[0][clear], at[1][clear]] = True
    return found


def on_bridges(osm, grid, low, wide=DECK, ends="square"):
    """The cells near the bridges of OSM that are as high as they are: those of the deck, and of the banks at its ends."""
    found = np.zeros(low.shape, bool)
    for way in osm.ways.values():
        if {"highway", "railway"} & way.tags.keys() and way.tags.get("bridge", "no") != "no" and len(way.xy) > 1:
            line = shapely.LineString(way.xy)
            window, inside = grid.window(line.buffer(wide, cap_style=ends))
            at = grid.cells(shapely.get_coordinates(shapely.line_interpolate_point(line, shapely.line_locate_point(line, shapely.points(grid.xy(window)[inside])))))
            found[window][inside] |= low[window][inside] > low[at] - 2.5
    return found


def standing(grid, shape, terrain):
    """How high the mesh stands over the terrain in the middle of a shape. If that is less than a building, a quarter of it that is more and
    not green is enough: on a slope, a roof may begin at the height of the street above it. Or, if all of the roof is as high as that street,
    a fifth of its edge from which the mesh drops: the walls that show downhill, not those of a higher house beside it."""
    window, _ = grid.window(shape.buffer(BESIDE))
    surface, plain, xy = grid.heights[window], grid.green[window] <= .3, grid.xy(window)
    high, inside = surface - terrain[window], shapely.contains_xy(shape, xy[..., 0], xy[..., 1])
    inner = ndimage.binary_erosion(inside, iterations=2)
    cells = inner if inner.sum() >= 8 else inside
    if not cells.any():
        return 0.
    if np.median(high[cells]) < LOWEST:
        stands = cells & plain & (high >= LOWEST)
        if stands.sum() >= cells.sum() / 4:
            return float(np.median(high[stands]))
        edge = inside & ~ndimage.binary_erosion(inside, iterations=round(BESIDE / 2 / grid.cell))
        drops = surface - ndimage.minimum_filter(np.where(inside, np.inf, surface), size=int(2 * BESIDE / grid.cell) | 1)
        walls = edge & plain & (drops > LOWEST) & (surface < np.median(surface[cells]) + LOWEST)
        if walls.sum() >= edge.sum() / 5:
            return float(np.median(drops[walls]))
    return float(np.median(high[cells]))


def gardens(free, high, seen, z, falls, rises, grid):
    """Which of the open places that no street reaches are ground, though they are high over what joins the streets: the gardens, yards and
    clearings of a hill. Around them more rises than drops, unlike around most roofs. In them or beside them there are leaves, unlike among
    roofs of several heights; but not only leaves, and a third of them is even, unlike a crown. And the ground seen around varies by more than
    they are high: in a flat town that is a lawn over a ground floor."""
    label, count = ndimage.label(ndimage.binary_opening(free, np.ones((3, 3))))
    inside, side = label > 0, int(HILL / grid.cell)
    edge = inside & ~ndimage.binary_erosion(inside)

    def of(field, cells):
        return np.bincount(label[cells], field[cells], count + 1) / np.maximum(np.bincount(label[cells], minlength=count + 1), 1)
    leaves = of(ndimage.uniform_filter((grid.green > .3).astype(np.float32), int(8 / grid.cell) | 1), inside)
    found = (leaves > LEAVES[0]) & (leaves < LEAVES[1]) & (of(rises, edge) > of(falls, edge)) & (of(planes(grid.heights, grid.cell), inside) > 1 / 3)
    found &= np.bincount(label.ravel(), minlength=count + 1) * grid.cell ** 2 > TRUCK
    for k in np.flatnonzero(found):
        i, j = np.nonzero(label == k)
        near = slice(max(i.min() - side, 0), i.max() + side), slice(max(j.min() - side, 0), j.max() + side)
        found[k] = seen[near].any() and np.ptp(np.percentile(z[near][seen[near]], (5, 95))) > np.median(high[i, j])
    return found[label]


def joined(terrain, seen, z, firm):
    """The smooth ground, moved to where it is seen; elsewhere as much as the firm part of that tells."""
    wrong = np.where(seen, z - terrain, 0)
    wrong = np.sign(wrong) * np.maximum(np.abs(wrong) - SLACK, 0)
    # At the foot of a wall and in a pit it may be many metres too high, but only there.
    return terrain + np.where(seen, wrong, sheet(np.maximum(wrong, -LOWEST), firm))


def walked(osm, grid, calm, lowest, terrain, apart, built, buildings, tick):
    """The ground that one can walk on, and what joins its pieces; and how much of its height is what stands on it, too low for a building.
    lowest, terrain: from bare. apart: the cells where there is none to see, as water. built: those of the buildings and of their yards."""
    cell, size = grid.cell, int(NARROW / grid.cell)
    low, cross = ndimage.grey_opening(calm, size=(size, size)), ndimage.generate_binary_structure(2, 1)
    tick()
    step = np.maximum(ndimage.maximum_filter(low, footprint=cross) - low, low - ndimage.minimum_filter(low, footprint=cross))
    smooth = (step < CLIMB) & (ndimage.uniform_filter(np.abs(low - ndimage.gaussian_filter(low, 2)), size=5) < ROUGH) & ~apart
    clear = smooth & ~on_bridges(osm, grid, low)
    tick()
    every, gentle, steep = streets(osm, grid, low, lowest) & (grid.green < .3)
    ways = ndimage.binary_dilation(gentle & (ndimage.maximum_filter(grid.green, size=7) < .3), np.ones((3, 3)))
    falls, rises = (np.abs(low - side(low, size=int(4 / cell) | 1)) > 1.5 for side in (ndimage.minimum_filter, ndimage.maximum_filter))
    tick()
    z = np.where(smooth, low, calm)

    def walk(start, free):
        tick()
        free = ndimage.binary_opening(free, np.ones((3, 3)))
        return ndimage.binary_propagation(start & free, mask=free)

    def reached(start, free):
        label, count = ndimage.label(walk(start | steep, free))
        edge = (label > 0) & ~ndimage.binary_erosion(label > 0)

        def of(cells):
            return np.bincount(label[cells], minlength=count + 1)
        size, street, drops = of(label > 0) * cell ** 2, of(steep), of(edge & falls)
        # A stretch of street that trees, walls or the edge of the capture cut off from the others, unlike a crown or a roof over a street:
        # most of it can be steeper than usual but not too much, and around it more rises than drops.
        alone = (street >= 5) & (street > of(every) / 2) & (size > TRUCK) & (size < 100 * street) & (of(edge & rises) >= drops)
        # Without a street, what ends in a drop on most sides is a roof.
        return ((of(ways) > 0) | alone | (of(start) > 0) & (drops < of(edge) / 2))[label] & (label > 0)

    def pieces(cells):
        label, count = ndimage.label(cells, np.ones((3, 3)))
        return (np.bincount(label.ravel(), minlength=count + 1) * cell ** 2 > YARD)[label] & (label > 0)
    start = ways | (low - lowest < .3) & (ndimage.distance_transform_edt(~ways) * cell > FAR if ways.any() else True)
    seen = reached(start, clear & ~built)
    tick()
    ground = joined(terrain, seen, z, seen)
    # What is lower is ground too, though no street reaches it: a yard, a trench. Before the rest is judged, or a deck over a trench seems low.
    lower = pieces((z - ground < -.5) & ~apart & ~seen)
    tick()
    ground = joined(terrain, seen | lower, z, seen | lower)
    # Again, also from the places that no street reaches and that are lower than a building: yards, terraces, the foot of a wall, the banks
    # at the ends of a bridge. And on the buildings that the mesh does not show.
    closed = np.zeros(built.shape, bool)
    for shape in buildings:
        tick()
        if standing(grid, shape, ground) >= LOWEST:
            window, inside = grid.window(shape.buffer(1))
            closed[window] |= inside
    firm = reached(start | seen, clear & ~closed)
    high = z - ground
    found = gardens(clear & ~closed & ~firm & ~seen & (high >= LOWEST), high, seen, z, falls, rises, grid)
    tick()
    if found.any():
        seen, firm = seen | found, firm | found
        high = z - joined(terrain, seen | lower, z, seen | lower)
    decks = on_bridges(osm, grid, low, NARROW, "flat")
    yards = lower | pieces(((high < -.5) | smooth & (high < np.where(decks, LOW, LOWEST)) & ~closed) & ~apart & ~seen)
    # What is a little higher can also be a shed or a car port: it stays as high as it is, but tells nothing of the ground around it.
    seen, firm = firm | yards, firm | yards & (high < .5)
    # What the sheet passes over now is ground too: on a slope, joining what has just been found may bury a yard.
    lower = pieces((z - joined(terrain, seen, z, firm) < -.5) & ~apart & ~seen)
    seen, firm = seen | lower, firm | lower
    tick()
    # Smoothed, but not across a wall, and not to more than half a metre above the mesh: the foot of a wall and a pit stay as low as they are.
    shown, z, count = z, np.where(seen, z, 0), 1 + around(seen.astype(np.float32))
    for _ in range(int(2 * (SMOOTH / cell) ** 2)):
        tick()
        z = np.where(seen, (z + around(z)) / count, 0)
    tick()
    ground, under = (joined(terrain, cells, np.minimum(z, shown + .5), firm) for cells in (seen, firm))
    # A roof at the foot of a slope can be as low as what joins the streets around it. From a roof one walks only on roofs.
    roofs = walk(closed & (low - ground > LOWEST), clear & closed)
    ground, raised = np.where(roofs, np.clip(low - ROOM, ground.min(), ground), ground), np.maximum(ground - under, 0) * ~roofs
    return [ndimage.gaussian_filter(one, sigma=.5 / cell) for one in (ground, raised)]  # or the walls that run across the grid would have teeth
