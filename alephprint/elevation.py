"""What stands on its own, an aqueduct or a bridge, seen from its two sides: where it is solid and where it is open.

The mesh around a line is unrolled to cells, distance along the line by height. In a cell each side shows a wall, maybe set back, or
something that hides it, or nothing at all. A cell is
  open   where a side shows nothing, or where less than a wall is left between the two;
  solid  where a side shows a wall and neither shows nothing;
  as the one above it where neither side can be seen (trees, things in front) and below the ground; under a deck, as an opening below it.
The mesh closes the openings that no camera saw through. Under a bridge they are darker than any wall in the shade, or the mesh leans out
from the ground to the edge of the deck; elsewhere they are drawn on the wall, dark or set back, symmetrical and standing on the ground.
Where the mesh does not close an arch it still rounds its vault, that leans out in the same way. The lattice of an iron bridge is as
solid as a wall, but for its large meshes. Trees that touch an aqueduct are told from it by their colour and because their surface is not
flat; where they hide it on both sides it goes on behind them.
Nothing here is of one place: light is compared with that of the walls in the shade of the same capture, and sizes are those of masonry.
"""
import numpy as np
import shapely
from scipy import ndimage

from .unroll import CELL, DENSITY, LEVEL, by_place, carried, green, lefts, light, rolling, runs

FRONT = 16   # metres before a side where something may stand out from it, and twice as many as where something may hide it
THIN = .6    # metres: less than this between the two sides, or than half of what is usual there, is not a wall
DARK = .57   # of the light on the walls in the shade: what is darker is an opening
LEAN = .35   # vertical part of the normal of a surface that leans out as no wall does
FLAT = .895  # how flat the wall of an aqueduct is, on average over 6 x 20 m, from 0 to 1: about .95; the crowns of trees are at .86
LEAST = 1.5  # metres: the smallest opening that the texture alone can show, and what is lower stands in an opening
DECK = 1.    # metres below the top of a deck that are solid in any case
MESHES = 6   # square metres: what is smaller, between the bars of a lattice, is no opening
AROUND = 80  # places on either side among which each side of a bridge shows a pier, if it can be seen at all
SLIT = 10    # an opening so many times as high as wide is none
DOWN = np.linspace(0, 2.5, 160) ** 2  # depths below the crown of an opening, in widths of it, where its shape is measured


def read(xy, high, low, deck, beside, ground, mesh):
    """Which cells of a structure are solid (height x distance), the height of the lowest ones, the ground that the mesh shows at its foot,
    and where both its sides show a wall; None if nothing stands there.

    xy: the places of a line, CELL apart; high, low: its left and right side, in metres to the left of the line; deck: its height, None
    where the mesh is to show it; beside: the height of the surface on its left and on its right; ground: that of the terrain.
    """
    found, i, d = mesh.near(xy, max(high.max(), -low.min()) + FRONT)
    z, base = mesh.places[found, 2].astype(float), np.floor(ground.min()) - 1
    top = np.full(len(xy), np.inf) if deck is None else deck
    keep = (z > base) & (z < top[i] + 3)
    found, i, d, z = found[keep], i[keep], d[keep], z[keep]
    if not len(z):
        return None
    shape = rows, n = int((max(z.max(), ground.max(), -np.inf if deck is None else deck.max()) - base) / CELL) + 2, len(xy)
    heights = base + (np.arange(rows)[:, None] + .5) * CELL
    normals, bright, tree = mesh.normals[found], light(mesh.colours[found]), green(mesh.colours[found])
    left = lefts(xy)[i]
    across, along = (normals[:, :2] * left).sum(axis=1), normals[:, 0] * left[:, 1] - normals[:, 1] * left[:, 0]
    sides = []
    for back, facing, next_to in ((high[i] - d, across, beside[0]), (d - low[i], -across, beside[1])):
        # The ground that the mesh shows at the foot of this side: that of the model may be lower or higher. There is nothing to see where
        # it shows none, or where what stands beside a deck is as high as it is: land or houses.
        foot = (normals[:, 2] > .9) & (np.abs(back) < 2) & (z < top[i] - 1.5)
        floor = rolling(by_place(i[foot], z[foot], n, 10, 1), 8)
        shut = np.isnan(floor) if deck is None else ndimage.median_filter(next_to, 9) > deck - 1.5
        sides.append(dict(side(back, i, z, facing, along, normals[:, 2], bright, tree, high - low, deck is not None, shape, base),
                          floor=np.where(shut, base + rows * CELL, np.where(np.isfinite(floor), floor, ground))))
    floor = np.minimum(sides[0]["floor"], sides[1]["floor"])
    looked = (heights > floor + .5) & (heights < top - DECK)
    share = [around((np.isfinite(one["back"]) & looked).sum(axis=0)) / np.maximum(around(looked.sum(axis=0)), .1) for one in sides]
    for one, mine, other in zip(sides, share, share[::-1]):
        # Between two decks side by side no camera saw anything: there only the other side tells.
        one["hidden"] |= (heights < one["floor"] + .5) | (mine < .05) & (other > .1)
        one["none"] = np.isinf(one["back"]) & ~one["hidden"]
    thick = high - low - sum(np.where(one["hidden"], 0, np.minimum(one["back"], 1e6)) for one in sides)
    nothing = (thick < np.minimum(THIN, (high - low) / 2)) & (thick > -1e5)
    closed, stands = np.zeros(shape, bool), np.zeros(n, bool)
    for one in sides:
        seen = np.isfinite(one["back"])
        one["void"] = seen & (one["light"] < DARK * mesh.shade)
        one["under"] = seen & (one["up"] < -LEAN)
        if deck is None:
            one["wall"] &= one["flat"] > FLAT
        else:
            one["floor"] = np.where(one["floor"] > floor + 8, floor, one["floor"])  # so much higher than on the other side, it is a ledge
            one["void"] |= one["under"] & (one["light"] < 1.1 * mesh.shade)
            stands |= piers(one, looked)
        nothing |= one["none"]
        closed |= drawn(one, looked, heights, mesh.shade, deck is not None)
    nothing |= closed & ~stands
    wall = sides[0]["wall"] | sides[1]["wall"]
    if deck is None:
        # The vault of an arch from below: it leans out, there is nothing under it, and a wall above it. A thin arch is round on all sides.
        under, tall = without_holes(sides[0]["under"] | sides[1]["under"]), int(LEAST / CELL)
        count = np.cumsum(np.pad(wall & ~nothing, ((1, tall), (0, 0))), axis=0)
        nothing |= under & from_above(nothing[::-1], ~under[::-1])[::-1] & from_above(count[tall:-1] - count[:-tall - 1] > .8 * tall, ~under)
    solid = wall & ~nothing
    known = looked & (solid | nothing)
    # What is low and has an opening above it stands in the opening.
    opening = known & ~solid
    lowest = np.where(opening.any(axis=0), opening.argmax(axis=0), 0)
    solid &= (np.arange(rows)[:, None] >= lowest) | ((known & solid & (np.arange(rows)[:, None] < lowest)).sum(axis=0) * CELL > LEAST)
    if deck is None:
        # Above the highest place where both sides show a wall there are only trees. Where they hide one of the two, it is as beside them.
        a, b = (one["wall"] & looked for one in sides)
        both, either = (np.where(cells.any(axis=0), rows - 1. - cells[::-1].argmax(axis=0), np.nan) for cells in (a & b, a | b))
        solid &= np.arange(rows)[:, None] <= np.fmax(both, carried(rolling(np.where(either - both < 4, both, np.nan), 8))) + 1
    else:
        solid, known = (cells | (heights >= deck - DECK) for cells in (solid, known))
    whole = from_above(solid, known)
    if deck is not None:
        whole &= known | from_above(solid[::-1], known[::-1])[::-1] | ~np.logical_or.accumulate(known, axis=0)
    solid = standing(ndimage.median_filter(whole, 5, mode="nearest"), looked, heights, sides, floor, deck)
    if deck is None:  # trees may hide a stretch of wall: there it goes on, unless one can see through
        wall = np.arange(rows)[:, None] < carried(np.where(solid.any(axis=0), rows - solid[::-1].argmax(axis=0), np.nan))
        for first, last in runs(~solid.any(axis=0)):
            if first and last < n and last - first < AROUND and (nothing & looked & wall)[:, first:last].sum() < .3 * (looked & wall)[:, first:last].sum():
                solid[:, first:last] = wall[:, first:last]
    return solid, base, np.maximum(floor, ground), sides[0]["wall"] & sides[1]["wall"]


def around(counts):
    return ndimage.uniform_filter1d(counts.astype(float), 2 * AROUND + 1)


def side(back, i, z, across, along, up, bright, tree, wide, iron, shape, base):
    """What one side of a structure shows in each cell: how far back its first surface is (inf where it has none), the light on it, how much
    it looks up, how flat what is around it is, whether it is a wall rather than a tree by its colour, and whether something in front hides
    the cell. back: how far each point is behind the side; across, along, up: where its surface faces."""
    (rows, n), level = shape, np.abs(up) > LEVEL
    cell, facing = ((z - base) / CELL).astype(int) * n + i, ~level & (across > .3)
    at = np.flatnonzero(facing & (back > -1) & (back < wide[i] + 1))
    first = np.full(rows * n, np.inf)
    np.minimum.at(first, cell[at], back[at])
    at = at[back[at] < first[cell[at]] + .4]
    count = np.maximum(np.bincount(cell[at], minlength=rows * n), 1)
    shine, leaves, upward = (np.bincount(cell[at], values[at], rows * n) / count for values in (bright, tree, up))
    # Flat is where the directions that the surface faces within 2 m are the same: as long as their mean is. What is not steep does not count.
    steep = at[~tree[at] & (np.abs(up[at]) < .7)]
    *faces, there = (ndimage.uniform_filter(np.bincount(cell[steep], values[steep], rows * n).reshape(shape), 9) for values in (across, along, up, np.ones(len(z))))
    flat, there = (ndimage.uniform_filter(values, (25, 81)) + 1e-6 for values in (np.linalg.norm(faces, axis=0), there))
    # A cell is hidden by what is right in front of it, or if it is in a solid that stands out: a buttress, the cutwater of a pier. In one,
    # the first surface on the way out looks away, and so do those on the left and on the right.
    front, away = (back <= -1) & (back > -FRONT / 2), np.full((2, rows * n), np.inf)
    for one, mine in zip(away, (facing, ~level & (across < -.3))):
        mine = np.flatnonzero(mine & (back <= -1))
        np.minimum.at(one, cell[mine], -back[mine])
    near = ~level & (back > -1) & (back < 2) & (np.abs(along) > .7)
    flank = np.sign(np.bincount(cell[near], along[near], rows * n)).reshape(shape)
    before, after = (np.maximum.accumulate(np.where(cells != 0, np.arange(n), 0), axis=1) for cells in (flank, flank[:, ::-1]))
    between = (np.take_along_axis(flank, before, axis=1) < 0) & (np.take_along_axis(flank[:, ::-1], after, axis=1)[:, ::-1] > 0)
    hidden = (away[0] < FRONT / 2) | (away[0] < away[1]) | between.ravel()
    # The cameras look down at about 45 degrees: a thing in front also hides what is lower than itself by its distance, up to thrice that.
    seen = np.zeros(shape)
    for times, sign in ((1, 1), (3, -1)):
        sight = np.floor((z + times * back - base) / CELL).astype(int)
        at = np.flatnonzero(front & (sight >= 0))
        seen += sign * np.bincount(sight[at] * n + i[at], np.where(level[at], 10, 1), rows * n).reshape(shape)
    seen = np.cumsum(ndimage.uniform_filter1d(seen, 5, axis=1)[::-1], axis=0)[::-1] * 5
    first, shine, leaves, upward, hidden = (values.reshape(shape) for values in (first, shine, leaves, upward, hidden))
    # The points leave pin holes in a surface.
    empty = np.isinf(first)
    holes = empty & without_holes(~empty)
    if holes.any():
        nearest = tuple(ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True))
        first, shine, leaves, upward = (np.where(holes, values[nearest], values) for values in (first, shine, leaves, upward))
    if iron:
        bars = first < wide / 2
        solid = lattice(bars)
        if solid.any():
            nearest = tuple(ndimage.distance_transform_edt(~bars, return_distances=False, return_indices=True))
            first, leaves = (np.where(solid, values[nearest], values) for values in (first, leaves))
            shine, upward = np.where(solid, np.median(shine[bars]), shine), np.where(solid, 0, upward)
    return dict(back=first, light=shine, up=upward, flat=flat / there, wall=np.isfinite(first) & (leaves <= .5), hidden=without_holes(hidden) | (seen > DENSITY / 2))


def without_holes(cells):
    return ndimage.binary_closing(np.pad(cells, 2), np.ones((3, 3)))[2:-2, 2:-2]


def lattice(bars):
    """What else is solid on a side of a bridge that shows these cells: the meshes of a lattice, where one sees the inside of the other side
    or nothing, and what is right beside a thin bar that stands, or it would be lost."""
    label, _ = ndimage.label(ndimage.binary_opening(~bars, np.ones((3, 3))))
    area = np.bincount(label.ravel()) * CELL ** 2
    area[0] = 0
    small, large = (ndimage.binary_dilation(which[label], np.ones((5, 5))) for which in ((area > 0) & (area < MESHES), area >= MESHES))
    posts = ndimage.binary_opening(bars, np.ones((int(5 / CELL), 1))) & ~ndimage.binary_opening(bars, np.ones((1, 5)))
    return (small & ~large | ndimage.binary_dilation(posts, np.ones((1, 5)))) & ~bars


def piers(one, looked):
    """The places where one side of a bridge shows a pier between two voids: a strip, however thin, that is no void from the ground to the
    deck, and lighter than they are."""
    seen, void = np.isfinite(one["back"]) & looked, one["void"] & looked
    mean = (one["light"] * seen).sum(axis=0) / np.maximum(seen.sum(axis=0), 1)
    dim = around((one["light"] * void).sum(axis=0)) / np.maximum(around(void.sum(axis=0)), .1)
    dark, found = void.sum(axis=0) > .5 * looked.sum(axis=0), np.zeros(looked.shape[1], bool)
    for first, last in runs(((seen & ~void).sum(axis=0) > .7 * looked.sum(axis=0)) & (mean > 1.3 * dim)):
        if last - first < 12 and dark[max(first - 4, 0):first].any() and dark[last:last + 4].any():
            thin = last - first < 5
            found[max(first - 2 * thin, 0):last + 2 * thin] = True
    return found


def drawn(one, looked, heights, shade, bridge):
    """The openings that the mesh has closed, wholly or in part, as one side shows them."""
    seen, void, floor, found = np.isfinite(one["back"]), one["void"], one["floor"], np.zeros(looked.shape, bool)
    usual = one["light"][one["wall"] & (one["back"] < THIN) & looked]
    usual = np.median(usual) if len(usual) else 0
    hint = one["none"] | void | seen & (one["back"] > THIN) & (not bridge) | seen & (one["light"] < .6 * usual) & (usual > 1.5 * shade)
    for cells, certain in ((void, True), (hint, False))[not bridge:]:  # the arcades that a building keeps in its shadow are as dark as a void
        cells = ndimage.median_filter(cells, 5) & looked
        # In each column from the ground up, but for low things in front, or from the deck down; all of it if most of it is void.
        rising = np.logical_and.accumulate(cells | (heights <= floor + 2), axis=0)
        rising &= (rising & (heights > floor + 2 + CELL)).any(axis=0)
        hanging = certain & np.logical_and.accumulate((cells | ~looked & (heights > floor + .5))[::-1], axis=0)[::-1]
        mostly = certain & (cells.sum(axis=0) > .5 * looked.sum(axis=0))
        label, _ = ndimage.label(looked & (rising | hanging | mostly & from_above(np.ones(cells.shape, bool), cells)))
        shapes = []
        for k, window in enumerate(ndimage.find_objects(label), 1):
            shape = label[window] == k
            if min(shape.shape) * CELL < LEAST:
                continue
            if not certain:
                # A shadow is seldom symmetrical, and it falls on what is above an opening too.
                lit = (seen & ~cells)[window[0].stop:window[0].stop + round(1 / CELL), window[1]]
                if likeness(shape) < .7 or 2 * lit.sum() <= lit.size:
                    continue
            shapes.append((window, shape))
        for window, shape in shapes:
            alike = [other for other, _ in shapes if abs(other[0].stop - window[0].stop) * CELL <= 1.5 and .7 < (other[1].stop - other[1].start) / shape.shape[1] < 1.4]
            if certain or bridge or len(alike) > 1:
                found[window] |= shape
    return found


def likeness(shape):
    """How much a shape is its own mirror image, from 0 to 1."""
    return (shape & shape[:, ::-1]).sum() / (shape | shape[:, ::-1]).sum()


def from_above(values, known):
    """Cells as the nearest known one above them (or themselves); False where there is none."""
    rows = np.arange(len(values))[:, None]
    last = np.maximum.accumulate(np.where(known[::-1], rows, -1), axis=0)
    return (np.take_along_axis(values[::-1], np.maximum(last, 0), axis=0) & (last >= 0))[::-1]


def standing(solid, looked, heights, sides, floor, deck):
    """The solid cells without what is not of the structure, and with its piers whole: from the ground to what they carry."""
    label, _ = ndimage.label(solid)
    rows = np.arange(len(solid))[:, None]
    for k, window in enumerate(ndimage.find_objects(label), 1):
        cells = label[window] == k
        if deck is None:  # trees, hedges and walls
            mine = cells & looked[window]
            both, perhaps = (np.logical_and(*views)[window][mine].sum() > mine.sum() / 2 for views in ([one["wall"] for one in sides], [one["wall"] | one["hidden"] for one in sides]))
            if mine.sum() * CELL ** 2 < (15 if both else 60 if perhaps else np.inf) or mine.any(axis=1).sum() * CELL < 2.5:
                solid[window][cells] = False
        elif window[0].stop < len(solid):
            # A pier may be lost in the shade under the deck; cars, walls and trees are lower.
            high = np.where(cells, heights[window[0]], -np.inf).max(axis=0) - floor[window[1]] > .6 * (deck - floor)[window[1]]
            solid[window][cells & ~high] = False
            solid[:, window[1]] |= high & (rows >= window[0].start + cells.argmax(axis=0))
    # What does not go down to the ground hangs: a pier lost near the ground, if it is long, or else nothing. The rows are taken along the
    # deck, which may slope.
    down = np.zeros(solid.shape[1], int) if deck is None else np.round((deck.max() - deck) / CELL).astype(int)
    level = np.zeros((len(solid) + down.max(), solid.shape[1]), bool)
    np.put_along_axis(level, rows + down, solid, axis=0)
    carried = np.zeros(level.shape, bool)
    for r in range(len(level)):
        run = np.cumsum(np.diff(level[r], prepend=False)) * level[r]
        carried[r] = level[r] & np.isin(run, run[(carried[r - 1] | (down == r)) & level[r]])
    label, _ = ndimage.label(level & ~carried)
    for k, window in enumerate(ndimage.find_objects(label), 1):
        cells = label[window] == k
        length, foot = len(cells) * CELL, cells[:max(len(cells) // 3, 1)].mean(axis=0) > .5
        top = heights[0, 0] + (window[0].stop - 1 - down[window[1]].mean()) * CELL
        if length > .4 * (top - floor[window[1]].mean()) and foot.any():
            below = np.arange(window[0].start)[:, None]
            last = np.where(level[:window[0].start, window[1]], below, -1).max(axis=0, initial=-1)
            level[:window[0].start, window[1]] |= foot & (below > last)
        else:
            level[window][cells] = False
    return np.take_along_axis(level, rows + down, axis=0)


def draw(solid, base, foot, deck, ground):
    """The outline of a structure and its openings, as polygons (metres along the line, height), and which of these have a flat ceiling."""
    rows, n = solid.shape
    along, low = np.arange(n) * CELL, (ground - base) / CELL
    label, _ = ndimage.label(~solid)
    sky, flat, others, arches = np.unique(label[-1]), [], [], []
    for k, window in enumerate(ndimage.find_objects(label), 1):
        cells, sill = label[window] == k, max(int(low[window[1]].min()) - window[0].start, 0)
        ceiling = base + (window[0].stop - cells[::-1].argmax(axis=0)) * CELL
        if k in sky or np.median(ceiling - foot[window[1]]) < LEAST or cells.shape[1] < max(1 / CELL, len(cells) / SLIT):
            continue
        crown, at, seen = base + window[0].stop * CELL, window[1].start * CELL, contour(cells, base + window[0].start * CELL, window[1].start * CELL)
        first, last = cells.argmax(axis=1), cells.shape[1] - 1 - cells[:, ::-1].argmax(axis=1)
        wide = (last - first + 1.) * CELL
        thick = ceiling * np.nan if deck is None else deck[window[1]] - ceiling
        if (np.abs(thick - np.median(thick)) < np.clip(.04 * wide.max(), .2, .4)).mean() > .7:
            # Under a deck of one thickness what comes down from it stands: the opening goes from one pier to the other.
            under = np.maximum(deck - np.median(thick), base + CELL)
            clear = ndimage.binary_closing(np.pad(ceiling - ground[window[1]] > .6 * (under - ground)[window[1]], 2), np.ones(3))[2:-2]
            tall = clear & (np.arange(len(cells) + 12)[:, None] >= cells.argmax(axis=0))
            below = shapely.simplify(shapely.Polygon([*zip(along, under), (along[-1], base), (0, base)]), .03)
            flat += [part for part in shapely.get_parts(contour(tall, base + window[0].start * CELL, at).intersection(below)) if part.length > 0]
        elif cells.sum() > .9 * wide.sum() / CELL and likeness(cells) > .75 and likeness(cells[-len(cells) // 3:]) > .6:
            half = slice(sill, sill + max((len(cells) - sill) // 2, 1))
            width = np.median(wide[half])
            depth = (np.arange(len(cells))[::-1] + .5) * CELL / width
            arches.append(dict(centre=at + np.median(first[half] + last[half]) * CELL / 2, crown=crown, width=width, sill=base + window[0].start * CELL, seen=seen,
                               shape=np.interp(DOWN, np.r_[0, depth[sill:][::-1]], np.r_[wide[-1] / 2, wide[sill:][::-1]] / width)))
        else:
            others.append(seen)
    as_seen = flat + others + [one["seen"] for one in arches]
    for k, one in enumerate(arches, len(flat) + len(others)):  # none has the usual shape where it would reach another opening
        usual = arch(one, alike(one, arches))
        others.append(usual if (np.flatnonzero(shapely.intersects(usual, as_seen)) == k).all() else one["seen"])
    if deck is None:
        outline = contour(~np.isin(label, sky), base, 0).intersection(shapely.box(0, base, along[-1], 1e6))
    else:
        outline = shapely.simplify(shapely.Polygon([*zip(along, deck), (along[-1], base), (0, base)]), .03)
        if sky.any():  # where it has no deck
            outline = outline.difference(contour(np.isin(label, sky[sky > 0]), base, 0))
    return outline, flat + others, [True] * len(flat) + [False] * len(others)


def alike(one, arches):
    """The arches of the same arcade: as high and nearly as wide, the nearest four on either side."""
    row = [other for other in arches if abs(other["crown"] - one["crown"]) < 1.5 and .7 < other["width"] / one["width"] < 1.4]
    return sorted(row, key=lambda other: abs(other["centre"] - one["centre"]))[:9]


def arch(one, row):
    """An opening with the shape that is usual in its arcade: what differs from one to the next is what the mesh did not see well."""
    half = np.median([other["shape"] for other in row], axis=0) * one["width"] / 2
    z = one["crown"] - DOWN * one["width"]
    half, z = half[z > one["sill"]], z[z > one["sill"]]
    half, z = np.append(half, half[-1]), np.append(z, one["sill"])
    return shapely.simplify(shapely.Polygon(np.concatenate((np.column_stack((one["centre"] - half, z)), np.column_stack((one["centre"] + half, z))[::-1]))).buffer(0), .05)


def contour(cells, base, start):
    """The line around some cells, smooth; those of the lowest row go on below it."""
    field = ndimage.gaussian_filter(np.pad(np.concatenate((np.repeat(cells[:1], 5, axis=0), cells)).astype(float), ((0, 4), (4, 4))), 1.2) - .5
    field[0] = -.5
    r, c = np.meshgrid(*map(np.arange, field.shape), indexing="ij")
    nodes = np.stack((c, r), -1).astype(float)
    segments = []
    for corners in (((0, 0), (0, 1), (1, 0)), ((0, 1), (1, 0), (1, 1))):  # the two triangles of each square
        values, points = (np.stack([grid[a:grid.shape[0] - 1 + a, b:grid.shape[1] - 1 + b].reshape(-1, *grid.shape[2:]) for a, b in corners], 1) for grid in (field, nodes))
        cut = np.flatnonzero((values > 0).any(axis=1) & (values <= 0).any(axis=1))
        values, points, ends = values[cut], points[cut], []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            share = values[:, a] / np.where(values[:, a] == values[:, b], 1, values[:, a] - values[:, b])
            ends.append(np.where(((values[:, a] > 0) != (values[:, b] > 0))[:, None], points[:, a] + share[:, None] * (points[:, b] - points[:, a]), np.nan))
        ends = np.stack(ends, 1)
        segments.append(ends[np.isfinite(ends[..., 0])].reshape(-1, 2, 2))
    segments = np.concatenate(segments)
    segments = segments[(segments[:, 0] != segments[:, 1]).any(axis=1)]
    area = shapely.build_area(shapely.multilinestrings(segments))
    area = shapely.transform(area, lambda at: np.column_stack((start + (at[:, 0] - 4) * CELL, base + (at[:, 1] - 4.5) * CELL)))
    return shapely.set_precision(shapely.simplify(area, .08), 1e-6).intersection(shapely.box(-1e6, base, 1e6, 1e6))
