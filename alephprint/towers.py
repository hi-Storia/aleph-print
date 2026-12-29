"""Domes, spires and towers: bodies that rise around a vertical axis, which the planes of a roof cannot follow.

  1. tops      the points from which the mesh falls to all sides, the highest ones around in the places where the planes are wrong, and
               that of an outline that is round itself
  2. sections  from a top down, the mesh is cut at every half metre. A point is inside where the surfaces above it that face up are
               more than those that face down: so a section is the true one under what overhangs too
  3. figures   a section becomes the circle, square, hexagon or octagon, maybe stretched, that covers it best
  4. body      the sections under a top that have such a figure around the same axis, until they widen into what it stands on
  5. profile   the half widths of the figures along the height, by straight lines

A body takes the place of the planes only where it explains the mesh much better than they do, from its top down to where it does so best.
Where OSM has a tower only as a point, its body gives the outline too.
"""
import numpy as np
import shapely
from scipy import ndimage

from .capture import TALL

STEP = 0.5       # metres between two sections
CELL = 0.25      # metres, side of the cells of a section; more if it is wider than 24 m
FIGURES = {0: np.pi, 4: 4.0, 6: 6 * np.tan(np.pi / 6), 8: 8 * np.tan(np.pi / 8)}  # corners (0: circle) and area at half width 1
SQUARE = list(FIGURES).index(4)
TURNS = np.radians(np.arange(0, 90, 5))
STRETCH = 1.75   # an oval or a polygon longer than this is a rectangle
MISFIT = 0.12    # share of a section that its figure may leave out; half of those of a body leave out less than a third of it
SHIFT = 0.5      # metres that the centre of a section may be off the axis; half of the smallest detail, if it is smaller than that
GAP = 6.0        # metres of sections without a figure that a body can go across
LONG = 12.0      # metres of straight walls, or as many as they are wide: what is under has the same outline
SAME = 1.2       # times the area of the section above: one that is no wider is under it
AT_ONCE = 6.0    # metres of height cut together
HIGHER = 1.5     # metres over the planes from which something is missing; beyond this error a height is simply wrong
OFF = 0.5        # metres off the mesh from which the planes do not explain a height
WIDER = 3.0      # times the area where the planes are wrong: a section wider than that is of the roof, unless it is round
LEAST = 0.1      # metres of error that a square body removes on average from where it stands. A round one may add as many: planes
                 # as near as it is to the mesh still make facets of it, with steps around
WORSE = 0.5      # share of the error of the planes that a body with a square part may leave
AROUND = 3.0     # metres around a top, from which it falls, or where nothing is higher
WIDE = 9.0       # the same for a wide dome, which is almost flat at the top
FALLS = 0.8      # how much it does to all sides: 1 for a cone, 0.64 for a ridge
ROUND = 0.94     # share of the area of a circle as long as it is, from which an outline is round: an octagon has 0.948
COMPACT = 0.72   # and from which, if it is taller than wide, it is that of a tower: a rectangle as long as STRETCH has 0.727
ASIDE = 5.0      # metres that a point of OSM may be off the tower that it stands for
MOST = 3         # figures that a tower has from its foot to its top: what changes more often is a block with balconies
PERFECT = 0.012  # misfit up to which a body is no crown, though partly green as slate and old copper are, if it covers
BROAD = 40.0     # so many square metres: leaves never draw such figures. On less they may, and there it is no crown if it is green by less
LEAFY = 0.4      # than this share, and twice as tall as the least body
CORNERS = 32     # of a circle
GRID = 1e-3      # metres: the outlines are rounded to this
STRIP = 2.0      # metres: narrower than this, what is left beside a body has no roof of its own


def inside(triangles, n, levels):
    """Which cells of a square window, n x n, are inside the mesh at every level (from the highest down, STEP apart).

    triangles: their corners, in cells from the corner of the window and in metres of height.
    """
    x, y, z = triangles.transpose(2, 1, 0)
    kept = np.flatnonzero(np.maximum(np.maximum(z[0], z[1]), z[2]) > levels[-1])  # the others are under them all
    x, y, z = x[:, kept] - .5, y[:, kept] - .5, z[:, kept]
    area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0])
    first, size = [], []
    for q in (x, y):
        first.append(np.clip(np.ceil(np.minimum(np.minimum(q[0], q[1]), q[2])), 0, n).astype(int))
        size.append(np.clip(np.floor(np.maximum(np.maximum(q[0], q[1]), q[2])) + 1, first[-1], n).astype(int) - first[-1])
    many = np.where(np.abs(area) > 1e-9, size[0] * size[1], 0)
    k = np.repeat(np.arange(len(kept)), many)
    m = np.arange(len(k)) - np.repeat(np.cumsum(many) - many, many)
    across = size[1][k]
    i, j = first[0][k] + m // across, first[1][k] + m % across
    dx, dy = x[:, k] - i, y[:, k] - j
    turn = np.sign(area)[k]
    u, v, w = ((dx[p] * dy[q] - dx[q] * dy[p]) * turn for p, q in ((1, 2), (2, 0), (0, 1)))  # of each corner, times the area
    hit = np.flatnonzero((u >= 0) & (v >= 0) & (w >= 0))
    k, i, j = k[hit], i[hit], j[hit]
    height = (u[hit] * z[0, k] + v[hit] * z[1, k] + w[hit] * z[2, k]) / np.abs(area)[k]
    under = np.clip(np.ceil((levels[0] - height) / STEP).astype(int), 0, len(levels))  # the first level under the surface
    count = np.bincount((i * n + j) * (len(levels) + 1) + under, turn[hit], n * n * (len(levels) + 1)).reshape(n, n, -1)
    return count.cumsum(-1)[..., :-1] > .5


def hangs(scene, window, base, part, air):
    """Which cells of a window hang over a base, a height for each of them: what the mesh shows fills no more than a third of the height over it,
    or of the upper part of that, and leaves some metres of air there. So do cables, the arm of a crane, a lamp, an eave.

    Where the mesh is open, as at the edge of a capture, nothing is filled and nothing hangs.
    """
    top, corner = scene.heights[window], scene.lo + (np.array([side.start for side in window]) - 1) * scene.cell
    low, n = top - part * (top - base), max(top.shape) + 2
    if top.max() - low.min() < air:
        return np.zeros(top.shape, bool)
    levels = np.arange(top.max() - STEP / 2, low.min(), -STEP)
    triangles = (scene.mesh(shapely.box(*corner, *(corner + n * scene.cell)).buffer(3)) - [*corner, 0]) / [scene.cell, scene.cell, 1]
    solid = ndimage.uniform_filter(inside(triangles, n, levels).astype(float), (3, 3, 1))[1:1 + top.shape[0], 1:1 + top.shape[1]] > .3  # a third of the cells around
    high = (levels < top[..., None]) & (levels > low[..., None])
    filled, height = (solid & high).sum(-1), high.sum(-1)
    return (height - filled >= air / STEP) & (0 < filled) & (filled <= height / 3)


def hanging(scene, cells, base, air):
    """The same for some cells of the whole scene, square by square: a net of cables can be as wide as the town."""
    found = np.zeros(cells.shape, bool)
    for i in range(0, len(cells), 100):
        for j in range(0, len(cells.T), 100):
            for a, b in ndimage.find_objects(cells[i:i + 100, j:j + 100].astype(int)):
                window = slice(i + a.start, i + a.stop), slice(j + b.start, j + b.stop)
                found[window] = cells[window] & hangs(scene, window, base[window], 1, air)
    return found


def let_down(scene, wide, outlines):
    """Take from the heights of a scene what is narrow and hangs over all that is around it, be it cables or the arm of a crane: in print it would be a wall.

    Not a building of OSM (outlines) that hangs by itself: that is a gangway, or a canopy.
    """
    heights, side = scene.heights, int(wide / scene.cell)
    ring = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])  # a hole of one cell is a pinhole of the mesh: it does not make a roof narrow
    around = ndimage.grey_opening(np.maximum(heights, ndimage.minimum_filter(heights, footprint=ring)), size=side)
    rest = heights - around <= 4  # and what goes on at the same height as something wide, as the rim of a roof does: it belongs to it
    beside = [(axis, step, np.abs(heights - np.roll(heights, step, axis)) < 1) for axis in (0, 1) for step in (1, -1)]
    for _ in range(side):
        for axis, step, level in beside:
            rest |= np.roll(rest, step, axis) & level
    label = ndimage.label(~rest & (scene.green <= .5), np.ones((3, 3)))[0]
    narrow = (label > 0) & (np.bincount(label.ravel())[label] * scene.cell ** 2 >= 20)
    most, part = (ndimage.uniform_filter(cells.astype(float), round(2.5 / scene.cell)) for cells in (hanging(scene, narrow, around, 3.5), narrow))
    most = narrow & (most > part / 2)
    for outline in outlines:
        window, inside = scene.window(outline)
        if np.count_nonzero(most[window] & inside) > .3 * np.count_nonzero(inside):
            most[window] &= ~inside
    for each in (scene.heights, scene.top):
        each[most] = around[most]


def sections(scene, x, y, low):
    """The sections under a top, from there down to a height, that touch one another: (height, centres of the cells, area of a cell,
    whether the window cuts it: then the same one comes again from a window twice as wide)."""
    half, above, high = 6.0, np.array([[x, y]]), float(scene.heights[scene.cells(np.array([x, y]))]) - STEP / 2
    while high > low:
        cell, corner = max(CELL, half / 48), np.array([x, y]) - half
        n, wide = round(2 * half / cell), False
        triangles = scene.mesh(shapely.box(*corner, *(corner + 2 * half)).buffer(3))
        triangles = (triangles - [*corner, 0]) / [cell, cell, 1]
        while high > low and not wide:
            levels = np.arange(high, max(low, high - AT_ONCE), -STEP)
            solid = inside(triangles, n, levels)
            for k, high in enumerate(levels):
                label, count = ndimage.label(solid[..., k])
                i, j = ((above - corner) / cell).astype(int).T
                touched = np.zeros(count + 1, bool)
                touched[label[i, j] if len(above) > 1 else label[n // 2 - 4:n // 2 + 4, n // 2 - 4:n // 2 + 4]] = True
                touched[0] = False
                section = ndimage.binary_fill_holes(touched[label])  # no camera saw the floor under a roof
                if section.any():
                    wide = section[0].any() or section[-1].any() or section[:, 0].any() or section[:, -1].any()
                    xy = corner + (np.argwhere(section) + .5) * cell
                    yield high, xy, cell ** 2, wide
                    if wide:
                        break
                    above = xy
            else:
                high -= STEP
        half *= 2


def fit(p, cell, turns):
    """Of every figure (rows) at every turn (columns) over the cells p around their centre: share left out, half widths."""
    many, p = len(p), p[::len(p) // 300 + 1]
    c, s = np.cos(turns), np.sin(turns)
    u, v = p @ np.stack((c, s)), p @ np.stack((-s, c))
    ratio = np.sqrt(((v ** 2).mean(0) + cell / 12) / ((u ** 2).mean(0) + cell / 12))
    out = np.empty((len(FIGURES), 3, len(turns)))
    for row, (n, area) in enumerate(FIGURES.items()):
        width = np.sqrt(many * cell / (area * ratio))
        if n:
            turn = 2 * np.pi * np.arange(n // 2) / n
            gauge = np.abs(u[..., None] * np.cos(turn) + (v / ratio)[..., None] * np.sin(turn)).max(-1)
        else:
            gauge = np.hypot(u, v / ratio)
        out[row] = (gauge > width + cell ** .5 / 4).mean(0), width, width * ratio
        if n != 4:
            out[row, 0, np.abs(np.log(ratio)) > np.log(STRETCH)] = 1
    return out


def hull(xy, cell):
    """The cells of the convex hull of some cells."""
    low, side = xy.min(0), cell ** .5
    i, j = np.indices(np.rint((xy.max(0) - low) / side).astype(int) + 1).reshape(2, -1) * side
    shape = shapely.multipoints(xy).convex_hull.buffer(side / 10)
    return (low + np.column_stack((i, j)))[shapely.contains_xy(shape, low[0] + i, low[1] + j)]


def body(found, turns, amiss, wide, min_feature):
    """The sections that have a figure around one axis, from the top down: (height, centre, area, fit, misfit); None if there are too few.

    amiss(xy) -> whether the planes are wrong at the points: a section where they mostly are not is of what the body stands on.
    wide: whether the top looks like that of a wide dome, with sections that are uneven at first.
    """
    group, seen, last, curved = [], [], None, wide
    straight = 0, 0  # height and area from which the walls are straight

    def enough():
        return group and group[-1][2] >= 2 * min_feature ** 2 and group[0][0] - group[-1][0] >= HIGHER
    for z, xy, cell, cut in found:
        last, area, centre = z if last is None else last, len(xy) * cell, xy.mean(0)
        if abs(area - straight[1]) > .05 * area:
            straight = z, area
        roof = area > WIDER * amiss(xy).mean() * area + 16 * min_feature ** 2
        if last - z > GAP or straight[0] - z > max(LONG, area ** .5) or cut and roof and not curved:
            break
        if not group and area < min_feature ** 2 / 4:  # thinner than a nozzle: a mast, the tip of a spire
            last = z
            continue
        if cut:
            continue
        seen.append((z, centre, area))
        fits = fit(xy - centre, cell, turns)
        if group and fits[:, 0].min() > MISFIT / 6:  # an open belfry is as wide as its pillars stand, under the roof that they carry
            around = hull(xy, cell)
            if len(around) * cell < SAME * group[-1][2]:
                xy, area, centre = around, len(around) * cell, around.mean(0)
                fits = fit(xy - centre, cell, turns)
        left = fits[:, 0].min(1)
        curved = left.min() < min(MISFIT / 3, left[SQUARE] / 2) or wide and not group  # really round: planes never do it well
        if roof and not curved:
            break
        if left.min() > MISFIT + .5 / len(xy) ** .5:
            continue
        off = np.hypot(*(centre - np.average([s[1] for s in group], axis=0, weights=[s[2] for s in group]))) if group else 0
        if off > max(SHIFT, min_feature / 2 if area < min_feature ** 2 else 0):
            if area < SAME * group[-1][2]:  # a piece of it
                continue
            if enough():
                break
            group = []
        group.append((z, centre, area, fits))
        last = z
    while group and group[-1][3][:, 0].min() > MISFIT / 3:  # it stands on a figure, not on what only looks like one
        group.pop()
    if not enough() or np.median([s[3][:, 0].min() for s in group]) > MISFIT / 3:
        return None
    top, middle, foot, fits = group[0]  # an uneven section over the first one has the same figure, as large as it is
    over = [(z, (area / foot) ** .5) for z, centre, area in seen if z > top and area < foot and np.hypot(*(centre - middle)) < foot ** .5 / 8]
    return [(z, middle, foot * part ** 2, fits * np.array([1, part, part])[:, None], 1.) for z, part in over] + [(*s, s[3][:, 0].min()) for s in group]


def simplified(rows, tolerance):
    """The rows (height, half widths) that straight lines between them need to stay within a tolerance of all."""
    keep = {0, len(rows) - 1}
    stack = [(0, len(rows) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a > 1:
            t = (rows[a:b + 1, 0] - rows[a, 0]) / (rows[b, 0] - rows[a, 0])
            off = np.abs(rows[a:b + 1, 1:] - rows[a, 1:] - t[:, None] * (rows[b, 1:] - rows[a, 1:])).max(1)
            k = a + int(off.argmax())
            if off.max() > tolerance:
                keep.add(k)
                stack += [(a, k), (k, b)]
    return rows[sorted(keep)]


def shaped(group, turns, walls, min_feature):
    """A body as stages from the bottom up: dicts with the axis, the corners and the turn of the figure, and rows (height, half widths).

    walls: how many of the turns, the first ones, are the directions of the walls of the building.
    """
    z, area, fits = np.array([s[0] for s in group]), np.array([s[2] for s in group]), np.stack([s[3] for s in group])
    axis = np.average([s[1] for s in group], axis=0, weights=area)
    left = fits[:, :, 0] * area[:, None, None] * STEP         # cubic metres, by level, figure and turn
    score = np.minimum(left, left[:, :1]).sum(0)              # of each figure, on the levels where it is better than a circle
    turn = score.argmin(1)
    along = score[:, :walls].argmin(1)                        # nearly along the walls is along the walls
    turn = np.where(score[np.arange(len(FIGURES)), along] < score.min(1) + .02 * area.sum() * STEP, along, turn)
    cost = left[:, np.arange(len(FIGURES)), turn]
    price = 4 * min_feature ** 2                               # of changing figure along the height
    total, back = cost[0].copy(), []
    for row in cost[1:]:
        back.append(np.where(total <= total.min() + price, np.arange(len(total)), total.argmin()))
        total = np.minimum(total, total.min() + price) + row
    pick = [int(total.argmin())]
    for row in reversed(back):
        pick.append(int(row[pick[-1]]))
    pick = np.array(pick[::-1])
    width = np.stack([fits[k, f, 1:, turn[f]] for k, f in enumerate(pick)])
    stages, corners = [], list(FIGURES)
    for part in np.split(np.arange(len(z)), np.flatnonzero(np.diff(pick)) + 1):
        if stages:  # it stands on the next one down
            stages[-1]["rows"] = np.concatenate((stages[-1]["rows"], [[z[part[0]], *stages[-1]["rows"][-1, 1:]]]))
        a, b = width[part].T
        if abs(np.average(np.log(b / a), weights=area[part])) < .1:  # not stretched
            a = b = (a * b) ** .5
        stages.append(dict(axis=axis, corners=corners[pick[part[0]]], turn=float(turns[turn[pick[part[0]]]]), rows=np.column_stack((z[part], a, b))))
    for stage in stages:
        rows = stage["rows"][::-1]
        for k in range(len(rows) - 2, -1, -1):  # what overhangs is printed in the air: no more than 45 degrees
            rows[k, 1:] = np.maximum(rows[k, 1:], rows[k + 1, 1:] - (rows[k + 1, 0] - rows[k, 0]))
        rows[:, 1:] = np.maximum(rows[:, 1:], min_feature / 4)
        stage["rows"] = simplified(rows, max(.1, min_feature / 5))
    return stages[::-1]


def gauge(stage, xy, stretch):
    """How far the points are from the axis, in the half widths of the figure."""
    c, s = np.cos(stage["turn"]), np.sin(stage["turn"])
    d = xy - stage["axis"]
    u, v = d[..., 0] * c + d[..., 1] * s, (d[..., 1] * c - d[..., 0] * s) / stretch
    n = stage["corners"]
    return np.hypot(u, v) if not n else np.max([np.abs(u * np.cos(t) + v * np.sin(t)) for t in 2 * np.pi * np.arange(n // 2) / n], axis=0)


def height(stages, xy):
    """Height of a body at the points; -inf where it is not."""
    out = np.full(xy.shape[:-1], -np.inf)
    widest = max(np.hypot(*stage["rows"][:, 1:].T).max() for stage in stages)
    near = (np.abs(xy - stages[0]["axis"]) < widest * 1.1).all(-1)
    xy, best = xy[near], out[near]
    for stage in stages:
        for low, high in zip(stage["rows"][:-1], stage["rows"][1:]):
            for t in np.linspace(0, 1, 2 + int(np.abs(high - low)[1:].max() / .1)):
                z, a, b = low + t * (high - low)
                best[(gauge(stage, xy, b / a) <= a) & (best < z)] = z
    out[near] = best
    return out


def ring(stage, a, b):
    """The corners of the figure of a stage with these half widths."""
    n = stage["corners"] or CORNERS
    turn = 2 * np.pi * (np.arange(n) + .5) / n
    r = 1 / np.cos(np.pi / n) if stage["corners"] else (2 * np.pi / n / np.sin(2 * np.pi / n)) ** .5  # as large as the circle
    c, s = np.cos(stage["turn"]), np.sin(stage["turn"])
    u, v = a * r * np.cos(turn), b * r * np.sin(turn)
    return stage["axis"] + np.column_stack((u * c - v * s, u * s + v * c))


def solid(stage):
    """A stage as a closed solid, for fuse.from_polygons."""
    rows = np.concatenate(([stage["rows"][0] - [STEP, 0, 0]], stage["rows"]))  # it goes on a little into what it stands on
    rings = [np.column_stack((ring(stage, a, b), np.full(stage["corners"] or CORNERS, z))) for z, a, b in rows]
    n = len(rings[0])
    faces = [list(range(n - 1, -1, -1)), list(range((len(rings) - 1) * n, len(rings) * n))]
    faces += [[k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i] for k in range(len(rings) - 1) for i in range(n)]
    return dict(verts=np.concatenate(rings).tolist(), faces=faces)


def outline(stages):
    """All that a body covers, seen from above."""
    return shapely.union_all([shapely.Polygon(ring(stage, a, b)) for stage in stages for _, a, b in stage["rows"]])


def polygons(shape):
    """The polygons of a shape rounded to the grid, without the lines and the points that rounding can leave."""
    return shapely.MultiPolygon([part for part in shapely.get_parts(shapely.set_precision(shape, GRID)) if part.geom_type == "Polygon"])


def apart(whole, found):
    """The feet of the bodies as flat parts, and what is left of the outline for the planes. Strips around a foot too narrow to have a
    roof of their own belong to it: where the outline is that of the tower, it keeps its walls."""
    whole = polygons(whole)
    rest = polygons(whole.difference(shapely.union_all([foot for _, foot in found])))
    wide = polygons(rest.buffer(-STRIP / 2).buffer(STRIP / 2).intersection(rest))
    strips, feet = shapely.get_parts(polygons(rest.difference(wide))), []
    for stages, foot in found:
        shape = polygons(shapely.union_all([foot.intersection(whole), *strips[shapely.dwithin(strips, foot, 2 * GRID)]]))
        feet += [dict(polygon=polygon, plane=[float(stages[0]["rows"][0, 0]), 0, 0], fit=1.0) for polygon in shape.geoms]
    # The planes go on a little under the feet, so that they fuse.
    return feet, polygons(whole.difference(shapely.union_all([part["polygon"].buffer(-.3) for part in feet]))) if wide.area else wide


def error(mesh, model):
    """How far a height is from those of the model in the cells around it: where it is steep, a step aside is not an error."""
    model = np.where(np.isfinite(model), model, mesh)
    return np.clip(np.maximum(mesh - ndimage.maximum_filter(model, 3), ndimage.minimum_filter(model, 3) - mesh), 0, HIGHER)


def peaks(mesh, cell, around):
    """The cells from where the mesh falls to all sides: the tops of domes, cones and pyramids."""
    n = round(around / cell)
    i, j = np.mgrid[-n:n + 1, -n:n + 1]
    r = np.hypot(i, j)
    ring = np.where((r > n / 2) & (r <= n), 1 / np.maximum(r, 1), 0) / ((r > n / 2) & (r <= n)).sum()
    dx, dy = np.gradient(ndimage.gaussian_filter(mesh, 1), cell)
    slope = np.maximum(np.hypot(dx, dy), .1)
    falls = -ndimage.correlate(dx / slope, i * ring) - ndimage.correlate(dy / slope, j * ring)
    return np.argwhere((falls > FALLS) & (falls == ndimage.maximum_filter(falls, 2 * n + 1)))


def find(whole, roof, scene, ground, axes, min_feature):
    """The bodies that the mesh shows over an outline where its roof is wrong: (stages, figure at the foot), the best one first.

    roof(xy) -> height at the points, ground where there is no roof. axes: directions of the walls.
    """
    window, _ = scene.window(whole.buffer(2))
    xy, mesh, green, cell = scene.xy(window), scene.heights[window], scene.leaves[window], scene.cell ** 2
    within = shapely.contains_xy(whole, xy[..., 0], xy[..., 1])
    built = within & (mesh > ground + 2 * HIGHER)  # not the courtyards, nor what the mesh leaves out along the walls
    turns = np.concatenate((axes, TURNS))
    model, held, risen, found, known = roof(xy), np.zeros(mesh.shape, bool), np.zeros(mesh.shape, bool), [], {}
    roofed, compact = model[within & (model > ground)], 4 * np.pi * whole.area / whole.length ** 2
    level = np.median(roofed) if len(roofed) else ground
    # What is taller than wide, chimneys apart, is a tower: its walls too may be what the planes do not show.
    tower = compact > COMPACT and len(roofed) > 0 and np.percentile(roofed, 98) - ground > whole.area ** .5
    wrong = np.pad(within & (tower | (np.abs(mesh - model) > OFF)), 1)  # as in the original roof, and nowhere beyond the window

    def amiss(points):
        i, j = np.clip(((points - xy[0, 0]) / scene.cell + 1.5).astype(int), 0, np.array(wrong.shape) - 1).T
        return wrong[i, j]

    def highest(region):
        return np.unravel_index(np.where(region & within, mesh, -np.inf).argmax(), mesh.shape)

    def under(top, wide):
        """The body under a cell: (stages, their height on the window, the misfit at every level, how green its top is). If its axis
        rises higher, as a dome between the pinnacles of a terrace does, it is the one under that."""
        if top not in known:
            known[top] = None
            group = body(sections(scene, *xy[top], ground + 1), turns, amiss, wide, min_feature)
            if group:
                middle = np.hypot(*np.moveaxis(xy - group[0][1], -1, 0)) < max(group[0][2] ** .5 / 4, scene.cell)
                peak = np.unravel_index(np.where(middle, mesh, -np.inf).argmax(), mesh.shape)
                known[top] = under(peak, wide) if middle.any() and mesh[peak] > group[0][0] + 2 * STEP else None
                if not known[top]:
                    stages = shaped(group, turns, len(axes), min_feature)
                    known[top] = stages, height(stages, xy), np.array([(s[0], s[4]) for s in group]), green[top]
        return known[top]

    def best(stages, tall, misfits, crest):
        """How far down a body explains most: what is above that height, its figure there, the roof with it, the cells of the figure
        and of the body, and the error removed; None if it explains too little."""
        if not np.isfinite(tall).any():
            return None
        near = tuple(slice(max(q.min() - 1, 0), q.max() + 2) for q in np.nonzero(np.isfinite(tall)))
        tall, m, free, plain, inner, at, cuts = tall[near], model[near], ~held[near], ~risen[near], within[near], xy[near], []
        old, circle, air = error(mesh[near], m), 0, 0
        for n, z, a, b in [(n, *row) for n, stage in enumerate(stages) for row in stage["rows"][:-1]][::-1]:
            far = gauge(stages[n], at, b / a) - a
            on, foot = tall >= z, far <= 0
            new = np.where(on, np.where(foot & free, tall, np.maximum(m, tall)), m)
            air = np.maximum(air, np.clip(np.minimum(far, m - z), 0, HIGHER) * (on & plain))  # under what overhangs, where the roof fills it
            removed = ((old - error(mesh[near], new)) * inner).sum() * cell
            if stages[n]["corners"] != 4:
                circle = max(circle, (foot & free & inner).sum() * cell)
            filled = (air * inner).sum() * cell
            gain, least = removed + filled + LEAST * circle, 0
            if 4 in [stage["corners"] for stage in stages[n:]]:
                least = max((1 - WORSE) * ((old * (on & inner)).sum() * cell + filled), 0 if circle else LEAST * foot.sum() * cell, min_feature ** 2)
            if gain > least:
                cuts.append((gain, n, z, new, foot, on, removed))
        if not cuts:
            return None
        gain, n, z, new, foot, on, removed = [cut for cut in cuts if cut[0] > .95 * max(cut[0] for cut in cuts)][-1]
        stages = [dict(stage, rows=stage["rows"][stage["rows"][:, 0] >= z]) for stage in stages[n:]]
        shape = shapely.set_precision(shapely.Polygon(ring(stages[0], *stages[0]["rows"][0, 1:])), GRID)
        if z < (ground + level) / 2 and (on & inner & (m > ground)).sum() <= on.sum() / 2:  # it stands on the ground of a courtyard
            return None
        leaves, misfit = green[near][on].mean(), np.median(misfits[misfits[:, 0] >= z, 1])
        slight = shape.area < BROAD and (leaves >= LEAFY or stages[-1]["rows"][-1, 0] - z < 2 * HIGHER)
        if (crest > .3 or leaves >= .15) and (misfit > PERFECT or slight):  # a crown
            return None
        if misfit > MISFIT / 3 and removed <= 0:  # what only looks like a figure must at least be nearer to the mesh, whatever hangs over
            return None
        if len(stages) > MOST or shape.intersection(whole).area < shape.area / 2 or any(same(stages, other) for other, _ in found):
            return None
        return gain, stages, shape, near, new, foot, on

    summits = [(highest(np.hypot(*(np.indices(mesh.shape) - top[:, None, None])) <= around / scene.cell), around == WIDE)
               for around in (WIDE, AROUND) for top in peaks(mesh, scene.cell, around) if built[tuple(top)]]
    if (compact > ROUND or tower) and within.any():
        summits.append((highest(within), compact > ROUND))
    side = 2 * round(AROUND / scene.cell) + 1
    while True:
        off = np.where(built, np.abs(mesh - model), 0)
        label, count = ndimage.label(off > HIGHER)
        volume = ndimage.sum_labels(off, label, np.arange(1, count + 1)) * cell
        high = [np.where(ndimage.binary_dilation(label == k) & within, mesh, -np.inf) for k in np.flatnonzero(volume >= (2 * min_feature) ** 3) + 1]
        bodies = [*filter(None, (under(*top) for top in summits + [(np.unravel_index(one.argmax(), one.shape), False) for one in high]))]
        for one in high:
            for top in map(tuple, np.argwhere(np.isfinite(one) & (one == ndimage.maximum_filter(one, side)))):
                if all(mesh[top] > some[1][top] + HIGHER for some in bodies) and under(top, False):  # a pinnacle beside a dome, not a part of it
                    bodies.append(under(top, False))
        bodies = {id(some): some for some in bodies}.values()  # tops may share one
        taken = max(filter(None, (best(*some) for some in bodies)), key=lambda one: one[0], default=None)
        if not taken:
            return found
        _, stages, shape, near, new, foot, on = taken
        found.append((stages, shape))
        model[near], held[near], risen[near] = new, held[near] | foot, risen[near] | on


def lone(places, outlines, scene, min_feature):
    """The outlines, by id, of the towers that OSM has only as a point, if it is not on a building: all that the body that the mesh shows there
    covers."""
    found = {}
    for name, tags, at in places:
        if tags.get("man_made") in TALL and not shapely.intersects_xy(outlines, *at).any():
            window, near = scene.window(shapely.Point(at).buffer(ASIDE))
            near &= scene.leaves[window] <= .3
            if near.any():
                top = np.where(near, scene.heights[window], -np.inf).argmax()
                x, y = scene.xy(window).reshape(-1, 2)[top]
                group = body(sections(scene, x, y, scene.terrain[window].flat[top] + 1), TURNS, lambda xy: np.ones(len(xy), bool), False, min_feature)
                if group:
                    found[f"node/{name}"] = outline(shaped(group, TURNS, 1, min_feature))
    return found


def same(stages, other):
    """Whether a body is another one again, from another top: around the same axis, and no lower."""
    return np.hypot(*(stages[0]["axis"] - other[0]["axis"])) < 2 * SHIFT and stages[0]["rows"][0, 0] > other[0]["rows"][0, 0] - HIGHER
