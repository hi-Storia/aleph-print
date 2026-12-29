"""The roof of a building: planes measured on the top surface of the mesh, each on its own part of the outline.

  1. planes  the flattest cell not taken yet seeds a plane, which takes the connected cells that it explains; and so on; then those on
             the same slope become one
  2. lines   between two planes: their intersection where they meet (ridge, hip, valley), else a straight wall (outline.py)
  3. parts   the lines divide the outline, and every piece takes the plane that explains its heights best; borders have a
             price, lower where the planes meet, so a part exists only if it removes more error than its border costs

What is smaller than the printable feature goes to its neighbours. The ground is one of the planes: a courtyard that OSM
does not draw stays open, one that it draws is as deep as the mesh says (many are terraces), and a structure that OSM does
not have gets its outline, of straight walls, where the ground ends; also where it has no plane that can be printed, as
terraces one above the other: then a single one goes through all of it.
"""
import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .outline import aligned, contour, corner, directions, headings, straightened, stretches, turns
from .terrain import LOWEST
from .towers import polygons

G = 0.5         # step of the grid on the outline, metres
TOL = 0.25      # a plane explains the cells this near to it
CLIP = 1.5      # beyond this error a height is simply wrong
STEEP = 1.7     # a steeper plane (60 degrees) is a wall, unless it is wide: then it is the roof of a nave or of a tower
WALL = 3.7      # a steeper one always is (75 degrees)
WIDE = 2.0      # metres of plan across it
SMALL = 25.0    # m2 under which the slope of a plane is not certain
ALIKE = 8, 20   # degrees between two planes that can be the same slope; the second if one is small
REACH = 2.0     # farther than this from the cells it was measured on, a plane must be right to be used
EDGE = 1.5      # so close to a wall the mesh leans, and OSM can be off by as much
TALL = 3.0      # what rises so much above all it touches can be a tree or the building next door
PRICE = 0.4     # a metre of border between two parts must remove this error (cubic metres, for a printable detail of a metre)
RIDGE = 0.3     # share of that price where the two planes meet: there is no wall
STRETCH = 0.6   # price of a stretch of wall (outline.py), for a printable detail of a metre: a jog a metre deep is followed if it is 5 m long
THIN = 1.0      # metres of width under which nothing is a part of a roof
BEYOND = 2.0    # metres of a line beyond the border that it follows: there it meets the next ones
SPAN = 40.0     # the same where it does not
GRID = 1e-3     # the lines are rounded to this, so that pieces side by side share the same edges


def edges(polygon):
    """The segments (n, 2, 2) of the border of a polygon."""
    xy, ring = shapely.get_coordinates(shapely.get_rings(shapely.get_parts(polygon)), return_index=True)
    return np.stack((xy[:-1], xy[1:]), 1)[ring[1:] == ring[:-1]]


def sides(polygon):
    """Angle, length and middle of the sides of a polygon, in pieces of 5 m."""
    a, b = edges(shapely.segmentize(polygon, 5)).transpose(1, 0, 2)
    d = b - a
    return np.arctan2(d[:, 1], d[:, 0]), np.linalg.norm(d, axis=1), (a + b) / 2


def local_fit(H, r):
    """Plane through the (2r+1)^2 cells around each cell: height, slopes, rms error."""
    d, n = np.arange(-r, r + 1) * G, 2 * r + 1
    s = (d ** 2).sum() * n
    mean = ndimage.uniform_filter(H, n)
    gu = ndimage.correlate1d(ndimage.uniform_filter1d(H, n, axis=1) * n, d, axis=0) / s
    gv = ndimage.correlate1d(ndimage.uniform_filter1d(H, n, axis=0) * n, d, axis=1) / s
    return mean, gu, gv, np.sqrt(np.maximum(ndimage.uniform_filter(H ** 2, n) - mean ** 2 - (gu ** 2 + gv ** 2) * s / n ** 2, 0))


def slopes_of(u, v, h):
    return np.linalg.lstsq(np.stack((u - u.mean(), v - v.mean()), 1), h - h.mean(), rcond=1e-3)[0]


def grow(H, free, UU, VV, seed, p):
    """(cells, window, plane) around the seed that the plane p = (c, gu, gv) explains, refitted while they increase; None if there are none."""
    best, half = None, 12
    while True:
        window = tuple(slice(max(s - half, 0), s + half + 1) for s in seed)
        at = tuple(s - w.start for s, w in zip(seed, window))
        h, f, u, v = H[window], free[window], UU[window], VV[window]
        count, region = 0, None
        for _ in range(8):
            reach = TOL * np.hypot(1, np.hypot(*p[1:])) if count * G * G > SMALL else TOL  # at right angles to it, once its slope is certain
            label = ndimage.label(f & (np.abs(p[0] + p[1] * u + p[2] * v - h) < reach))[0]
            if not label[at]:
                break
            grown = label == label[at]
            if np.count_nonzero(grown) <= count * 1.01:
                break
            region, count = grown, np.count_nonzero(grown)
            g = slopes_of(u[region], v[region], h[region])
            if np.hypot(*g) > WALL:
                return best
            p = np.array([h[region].mean() - g[0] * u[region].mean() - g[1] * v[region].mean(), *g])
        if region is None or np.hypot(*p[1:]) > STEEP and not ndimage.binary_erosion(region, np.ones((round(WIDE / G),) * 2)).any():
            return best
        best = region, window, p
        cut = [region.take(k, axis).any() for axis in (0, 1) for k, more in ((0, window[axis].start > 0), (-1, window[axis].stop < H.shape[axis])) if more]
        if not any(cut):
            return best
        half *= 2


def find_planes(H, free, UU, VV, min_cells, width):
    """Masks of the cells that lie on one plane, from the flattest areas on; none smaller than min_cells or thinner than width."""
    free, out = free.copy(), []
    for r, limit in ((2, .15), (1, .12)):  # wide areas first, then what is left between them
        seeds = free.copy()
        mean, gu, gv, rms = local_fit(H, r)
        slope = np.hypot(gu, gv)
        rms = np.where(slope < STEEP, rms / np.hypot(1, slope), rms)  # at right angles to the roof; what is steeper is a wall
        for i, j in zip(*np.unravel_index(np.argsort(np.where(seeds, rms, np.inf), axis=None, kind="stable"), H.shape)):
            if rms[i, j] > limit or not seeds[i, j]:
                if rms[i, j] > limit:
                    break
                continue
            tilted = np.array([mean[i, j] - gu[i, j] * UU[i, j] - gv[i, j] * VV[i, j], gu[i, j], gv[i, j]])
            found = [x for x in (grow(H, free, UU, VV, (i, j), p) for p in (np.array([mean[i, j], 0, 0]), tilted)) if x]
            seeds[i, j] = False
            if not found:
                continue
            # The better one has more cells with its slope too: all around a hip roof there is a level band, larger than a side of it.
            region, window, _ = max(found, key=lambda x: np.count_nonzero(x[0] & (np.hypot(gu[x[1]] - x[2][1], gv[x[1]] - x[2][2]) < .1)) + .01 * np.count_nonzero(x[0]))
            seeds[window][region] = False
            if np.count_nonzero(region) >= min_cells and ndimage.binary_erosion(region, np.ones((width, width))).any():
                mask = np.zeros(H.shape, bool)
                mask[window] = region
                out.append(mask)
                free &= ~mask
    return out


def beside(masks):
    """The mask of each cell, or -1, and the pairs of masks that are side by side if every cell goes to the nearest one."""
    label = np.full(masks[0].shape, -1)
    for k, m in enumerate(masks):
        label[m] = k
    near = spread(label, label >= 0)
    return label, {tuple(sorted(x)) for a, b in ((near[:-1], near[1:]), (near[:, :-1], near[:, 1:])) for x in np.unique(np.stack((a[a != b], b[a != b])), axis=1).T}


def joined(masks, H, UU, VV):
    """The masks, those side by side on the same slope as one.

    The mesh of a large roof sags, and planes that follow it leave steps where there are none. One is enough if they lean alike, are as high as
    each other with the same slope for both, and a plane through both explains nearly all the cells of each, only a little less well.
    """
    masks, cells = list(masks), [np.stack((UU[m], VV[m], H[m])) for m in masks]
    slopes = [slopes_of(*c) for c in cells]

    def far(a, b):
        """How far most cells of each are from one plane, as a share of the farthest allowed; infinite if they are not on the same slope."""
        one, other, small = slopes[a], slopes[b], min(cells[a].shape[1], cells[b].shape[1]) * G * G < SMALL
        tilts = np.hypot(1, np.hypot(*one)), np.hypot(1, np.hypot(*other))
        if min(tilts) < 1 / np.cos(np.radians(3)) or (1 + one @ other) / np.prod(tilts) < np.cos(np.radians(ALIKE[small])):
            return np.inf
        g = slopes_of(*np.concatenate([c - c.mean(1, keepdims=True) for c in (cells[a], cells[b])], 1))
        reach = 2 * TOL * np.hypot(1, np.hypot(*g))
        if abs((cells[a].mean(1) - cells[b].mean(1)) @ [*-g, 1]) > reach:
            return np.inf
        both = np.concatenate((cells[a], cells[b]), 1)
        off = both[2] - slopes_of(*both) @ both[:2]
        return max(np.quantile(part, .95) for part in np.split(np.abs(off - off.mean()) / reach, [cells[a].shape[1]]))
    apart = {pair: far(*pair) for pair in beside(masks)[1]}
    while apart and min(apart.values()) < 1:  # the closest pair first
        _, (a, b) = min((distance, pair) for pair, distance in apart.items())
        masks[a], cells[a], masks[b] = masks[a] | masks[b], np.concatenate((cells[a], cells[b]), 1), None
        slopes[a] = slopes_of(*cells[a])
        pairs = {tuple(sorted(a if k == b else k for k in pair)) for pair in apart} - {(a, a)}
        apart = {pair: far(*pair) if a in pair else apart[pair] for pair in pairs}
    return [m for m in masks if m is not None]


def regularise(masks, H, UU, VV, frames, step):
    """Planes (c, gu, gv) of the masks, the label of each cell, and which slopes are certain: not a small one that does not face a wall. Nearly
    flat is flat, slopes face the walls if they almost do or if their cells allow it, similar slopes are the same slope, and neighbours on the
    same plane but for a step too low to print become one."""
    tilt, sure, sizes = [], [], np.array([np.count_nonzero(m) for m in masks])
    walls = np.add.outer(frames, np.arange(4) * np.pi / 2).ravel()
    slopes = [slopes_of(UU[m], VV[m], H[m]) for m in masks]
    steep = np.arctan(np.linalg.norm(slopes, axis=1))
    least = 10 if sizes[steep > np.radians(10)].sum() * G * G > SMALL else 90  # degrees: a small slope is one if the roof has others, as a hip roof has
    for m, g, slope in zip(masks, slopes, steep):
        u, v, h = UU[m] - UU[m].mean(), VV[m] - VV[m].mean(), H[m] - H[m].mean()
        az, small = np.arctan2(g[1], g[0]), len(u) * G * G < SMALL
        flat = np.ptp(u * g[0] + v * g[1]) < (2 * step if slope < np.radians(least if small else 3) else step / 2)
        off = (walls - az + np.pi) % (2 * np.pi) - np.pi
        off = off[np.abs(off).argmin()]
        d = u * np.cos(az + off) + v * np.sin(az + off)
        error = h - d * (d @ h) / (d @ d)
        error = np.abs(error - np.median(error))
        even = np.mean(error < TOL) > .9
        sure.append(not small or even or abs(off) < np.radians(10))
        if even or abs(off) < np.radians(20 if small else 10) and (small or np.mean(error < 2 * TOL) > .9):
            slope, az = np.arctan((d @ h) / (d @ d)), az + off
        tilt.append([0 if flat else slope, az])
    order = [k for k in np.argsort(-sizes, kind="stable") if tilt[k][0]]
    while order:  # around the largest
        group = [k for k in order if abs(tilt[k][0] - tilt[order[0]][0]) < np.radians(2)]
        order, mean = [k for k in order if k not in group], np.average([tilt[k][0] for k in group], weights=sizes[group])
        for k in group:
            tilt[k][0] = mean
    g = np.array([np.tan(s) * np.array([np.cos(a), np.sin(a)]) for s, a in tilt])
    c = np.array([np.median(H[m] - g[k, 0] * UU[m] - g[k, 1] * VV[m]) for k, m in enumerate(masks)])
    label, pairs = beside(masks)
    alive = np.arange(len(masks))
    while True:  # the closest pair first
        pairs = {tuple(sorted((alive[a], alive[b]))) for a, b in pairs if alive[a] != alive[b]}
        same = [(abs(c[a] - c[b]), a, b) for a, b in pairs if np.hypot(*(g[a] - g[b])) < 1e-9 and abs(c[a] - c[b]) < step]
        if not same:
            break
        _, a, b = min(same)
        c[a] = np.average([c[a], c[b]], weights=[sizes[a], sizes[b]])
        sizes[a] += sizes[b]
        alive[alive == b] = a
    keep = np.unique(alive)
    label[label >= 0] = np.searchsorted(keep, alive[label[label >= 0]])
    return np.c_[c, g][keep], label, np.array(sure)[keep]


def spread(values, known):
    """The values where they are known, and elsewhere those of the nearest cell where they are."""
    return values[tuple(ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True))]


def whole(label, planes, H, terrain, UU, VV, min_feature):
    """The label of every cell: without the pieces too small or thin to be a part of the roof, that of the plane near it that passes closest to the
    heights around it. The last plane is the ground."""
    width = np.ones((round(max(min_feature, THIN) / G),) * 2)
    for _ in range(2):
        label = spread(label, label >= 0)  # a yard along a wall is as wide as it is, not as what is seen of it
        out, least = np.full(H.shape, -1), np.full(H.shape, np.inf)
        for k, (p, box) in enumerate(zip(planes, ndimage.find_objects(label + 1, len(planes)))):
            if box is None:
                continue
            window = tuple(slice(max(side.start - 8, 0), side.stop + 8) for side in box)
            pieces, count = ndimage.label(ndimage.binary_opening(label[window] == k, width))
            large = np.bincount(pieces.ravel(), minlength=count + 1) * G * G >= max(4 * min_feature ** 2, 4)
            large[0] = False
            if not large.any():
                continue
            away = ndimage.distance_transform_edt(~large[pieces]) * G
            height = terrain[window] if k == len(planes) - 1 else p[0] + p[1] * UU[window] + p[2] * VV[window]
            cost = ndimage.uniform_filter(np.minimum(np.abs(height - H[window]), 2 * CLIP), 3) + .1 * away
            better = (away < 2 * REACH) & (cost < least[window])
            out[window][better], least[window][better] = k, cost[better]
        if (out < 0).all():
            return label
        label = out
    return spread(label, label >= 0)


def dividing_lines(label, planes, UU, VV, faces, known, border, min_feature):
    """Segments (n, 2, 2) between the labelled cells: where two planes meet their intersection, elsewhere walls (outline.py), those around the
    largest parts first. Not where the known lines already are. border: the segments of the outline."""
    segments, borders, creases = [], [], []
    for axis in (0, 1):
        a, b = (label[:-1], label[1:]) if axis == 0 else (label[:, :-1], label[:, 1:])
        i, j = np.nonzero((a != b) & (a >= 0) & (b >= 0))
        k, l = np.minimum(a[i, j], b[i, j]), np.maximum(a[i, j], b[i, j])
        m = np.stack((UU[i, j] + G / 2 * (axis == 0), VV[i, j] + G / 2 * (axis == 1)), 1)
        d = planes[k] - planes[l]
        meet = (np.abs(d[:, 0] + (d[:, 1:] * m).sum(1)) < 2 * TOL) & (np.hypot(d[:, 1], d[:, 2]) > .08)
        creases.append(np.column_stack((k, l, m))[meet])
        borders.append(np.column_stack((k, l, m, np.tile(np.eye(2)[1 - axis] * G / 2, (len(m), 1))))[~meet])
    borders, creases = np.concatenate(borders), np.concatenate(creases)

    def add(at, way, t):
        segments.append(at + np.outer((t.min(), t.max()), way))
    for pair in np.unique(creases[:, :2], axis=0):
        at = creases[(creases[:, :2] == pair).all(1), 2:]
        if len(at) > 1:
            k, l = pair.astype(int)
            d = (planes[k] - planes[l]) / np.linalg.norm(planes[k, 1:] - planes[l, 1:])
            way = np.array([d[2], -d[1]])
            add(d[1:] * -d[0], way, at @ way)
    borders = borders[~shapely.dwithin(shapely.points(borders[:, 2:4]), known, .65)]
    chains = []
    for k in np.argsort(-np.bincount(label[label >= 0]), kind="stable"):
        mine = (borders[:, :2] == k).any(1)
        at, borders = borders[mine, 2:], borders[~mine]
        ends = shapely.linestrings(np.stack((at[:, :2] - at[:, 2:], at[:, :2] + at[:, 2:]), 1).round(6))
        chains += [contour(chain, G, chain.is_ring) for chain in shapely.get_parts(shapely.line_merge(shapely.multilinestrings(ends))) if chain.length > 1.5 * G]
    if chains:
        chains = list(zip(chains, stretches(chains, G, STRETCH * max(min_feature, 1), faces)))
        aligned(chains, border)
    corners, tips = [], []
    for points, lines in chains:
        for i, j, angle, at in lines:
            way = np.array([np.cos(angle), np.sin(angle)])
            add(at, way, (points[i:j] - at) @ way)
        ring = np.hypot(*(points[0] - points[-1])) <= G
        corners += turns(points, lines, ring)
        tips += [] if ring else [(points[0], lines[0]), (points[-1], lines[-1])]
    if tips:  # where three parts touch, two walls can end side by side: the short one across is half in each contour
        corners += [((tips[k][0] + tips[l][0]) / 2, tips[k][1], tips[l][1]) for k, l in sorted(cKDTree([at for at, _ in tips]).query_pairs(1.01 * G))]
    segments += [ends for ends in (corner(*turn) for turn in corners) if len(ends) > 1]
    return np.reshape(segments, (-1, 2, 2))


def longer(segments, by):
    """The segments, that go on at both ends."""
    way = np.diff(segments, axis=1)
    way = way / np.maximum(np.linalg.norm(way, axis=2, keepdims=True), 1e-9) * by
    return shapely.linestrings(np.concatenate((segments[:, :1] - way, segments[:, 1:] + way), 1))


def settle(pieces, cost, planes, price, min_feature):
    """Give a plane to each piece: least error, plus the price of every metre of border between different planes, lower where they meet, and no
    part too small to print. Returns (plane, polygon) of each part. cost: error of each piece with each plane."""
    rings, owner = shapely.get_rings(pieces, return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[:-1] == ring[1:]
    a, b, piece = xy[:-1][same], xy[1:][same], owner[ring[:-1][same]]
    ends = np.sort(np.round(np.stack((a, b), 1) / GRID).astype(np.int64) @ [1 << 32, 1], axis=1)
    order = np.lexsort(ends.T)
    twin = np.flatnonzero((ends[order[1:]] == ends[order[:-1]]).all(1))
    one, two = np.r_[order[twin], order[twin + 1]], np.r_[order[twin + 1], order[twin]]  # every side between two pieces, from each of them
    by = np.argsort(piece[one], kind="stable")
    one, two = one[by], two[by]
    of, to, middle, size = piece[one], piece[two], (a + b)[one] / 2, np.linalg.norm(a - b, axis=1)[one] * price

    def toll(side, here, there):
        """The price of some sides with a plane here and another one there."""
        d = planes[here] - planes[there]
        step = np.abs(d[..., 0] + (d[..., 1:] * middle[side]).sum(-1))
        return np.where(here == there, 0, size[side] * (RIDGE + (1 - RIDGE) * np.minimum(step / (2 * TOL), 1)))

    rows, sides, pick = np.arange(len(pieces)), np.arange(len(of)), cost.argmin(1)
    many = np.bincount(of, minlength=len(pieces))
    first = np.cumsum(many) - many
    each = np.repeat(sides, many[of])  # with each side, all those of the same piece
    with_it = np.arange(len(each)) - np.repeat(np.cumsum(many[of]) - many[of], many[of]) + first[of[each]]
    while len(of):  # each time, the pieces that gain more than all those around them take the plane of a neighbour
        theirs = pick[to]
        old = cost[rows, pick] + np.bincount(of, toll(sides, pick[of], theirs), len(rows))
        new = cost[of, theirs] + np.bincount(each, toll(with_it, theirs[each], theirs[with_it]), len(of))
        best = np.lexsort((theirs, new, of))[first[many > 0]]
        gain, rank, highest = np.zeros(len(rows)), np.empty(len(rows), int), np.full(len(rows), -1)
        gain[of[best]] = old[of[best]] - new[best]
        rank[np.lexsort((rows, gain))] = rows
        np.maximum.at(highest, of, rank[to])
        best = best[(gain[of[best]] > 1e-9) & (rank[of[best]] > highest[of[best]])]
        if not len(best):
            break
        pick[of[best]] = theirs[best]

    # Whole parts: first the too small ones, then those that cost more than they explain, take the plane of a neighbour.
    alike = pick[of] == pick[to]
    count, member = connected_components(coo_matrix((alike[alike], (of[alike], to[alike])), (len(pieces),) * 2), directed=False)
    plane = np.zeros(count, int)
    plane[member] = pick

    def by_part(what, part):
        return np.split(what[np.argsort(part, kind="stable")], np.cumsum(np.bincount(part, minlength=count))[:-1])
    parts, out = by_part(rows, member), by_part(sides[~alike], member[of[~alike]])  # the pieces of each, and the sides around it
    total = [cost[fs].sum(0) for fs in parts]
    areas = shapely.area(pieces)

    def is_small(r):
        return areas[parts[r]].sum() < 4 * min_feature ** 2 or shapely.coverage_union_all(pieces[parts[r]]).buffer(-min_feature / 2 + GRID).is_empty

    def verdict(r):
        """(small ones first, gain, part, plane it should take), or None to leave the part as it is."""
        if not len(out[r]):
            return None
        side, theirs = out[r][:, None], plane[member[to[out[r]]]][:, None]
        k = np.r_[plane[r], np.unique(theirs)]
        whole = total[r][k] + toll(side, k, theirs).sum(0)
        best = whole[1:].argmin() + 1
        gain = whole[best] - whole[0]
        return (not small[r], gain, r, k[best]) if small[r] or gain < -1e-9 else None

    small = [is_small(r) for r in range(count)]
    verdicts = {r: verdict(r) for r in range(count)}
    while any(verdicts.values()):
        _, _, r, k = min(v for v in verdicts.values() if v)
        near = np.unique(member[to[out[r]]])
        equal = near[plane[near] == k].tolist()
        plane[r], small[r] = k, small[r] and all(small[n] for n in equal)
        for n in equal:  # the part and its new equals become one
            member[parts[n]] = r
            parts[r], total[r], out[r] = np.r_[parts[r], parts[n]], total[r] + total[n], np.r_[out[r], out[n]]
            del verdicts[n]
        out[r] = out[r][member[to[out[r]]] != r]
        small[r] = small[r] and is_small(r)
        for n in (r, *np.unique(member[to[out[r]]]).tolist()):
            verdicts[n] = verdict(n)
    return [(int(plane[r]), shapely.coverage_union_all(pieces[parts[r]])) for r in sorted(verdicts)]


def strays(parts, planes, outside, H, green, UU, VV):
    """Cells of the parts that belong to something else: well above all they touch, and green, or as high outside, beyond the walls, and narrow:
    as much as OSM can be off, or a little more if they are uneven as crowns are."""
    ground, out = len(planes) - 1, np.zeros(H.shape, bool)
    for k, shape in parts:
        sides = [(l, shape.intersection(other)) for l, other in parts if k != l != ground]
        above = [(planes[k] - planes[l]) @ [1, *side.centroid.coords[0]] for l, side in sides if side.length > G]
        if k == ground or min(above, default=0) < TALL:
            continue
        cells, beyond = shapely.contains_xy(shape, UU, VV), outside & shapely.contains_xy(shape.buffer(2), UU, VV)
        on = cells & (np.abs(planes[k, 0] + planes[k, 1] * UU + planes[k, 2] * VV - H) < 2 * TOL)  # not what hangs over the roof
        goes_on = beyond.any() and np.mean(H[beyond] > planes[k] @ [1, *shape.centroid.coords[0]] - CLIP) > .7
        even = np.count_nonzero(on) > .5 * np.count_nonzero(cells)
        if green[on if on.any() else cells].mean() >= .15 or (goes_on and shape.buffer(-1.25 if even else -2).is_empty):
            out |= cells
    return out


def roof(outline, yards, sample, faces, walls, min_feature, rest=None, fixed=None, least=1.5):
    """Parts of the roof over a polygon: dicts with a polygon, a plane (c, gx, gy) and the share of its cells within 0.5 m of it.

    yards: the courtyards drawn in it. sample(xy) -> surface height, bare terrain, greenness. faces: angle, length and
    middle of its walls. walls: the lines near which the mesh cannot be trusted, or None. rest: what the parts have to cover, if not all of the
    polygon. fixed: if the polygon is not the outline of a building, but the place where to find one, the lines where that goes on beyond it: the
    outline is made of straight walls where the ground ends (outline.py). least: metres from which something rises. The list is empty if the mesh
    shows no roof.
    """
    angle, length, middle = faces
    main = directions(angle, length)[0]
    turn = np.array([[np.cos(main), np.sin(main)], [-np.sin(main), np.cos(main)]])
    origin = np.array(outline.centroid.coords[0])
    local, yards, rest = (shapely.set_precision(shapely.transform(shape, lambda xy: (xy - origin) @ turn.T), GRID) for shape in (outline, yards, rest or outline))
    u0, v0, u1, v1 = local.buffer(2).bounds
    UU, VV = np.meshgrid(np.arange(u0 + G / 2, u1, G), np.arange(v0 + G / 2, v1, G), indexing="ij")
    inside = shapely.contains_xy(local, UU, VV)
    world = origin + np.stack((UU, VV), -1) @ turn
    H, terrain, green = sample(world)
    rise = H - terrain
    if np.count_nonzero(inside & (rise > least)) < 12:
        return []

    # Which heights to trust. What rises less than that, or than half the building, is not part of it. Near the walls: neither what falls to
    # the ground nor a taller neighbour that leans in.
    high = rise > min(LOWEST, np.median(rise[inside & (rise > least)]) / 2)
    deep = ~shapely.dwithin(shapely.points(world), walls, EDGE)
    outside = shapely.dwithin(shapely.points(world), walls, 2) & ~shapely.contains_xy(local.buffer(G), UU, VV)  # the edge of the capture is no wall
    # What OSM draws as a courtyard has walls around it if the mesh shows the ground in a fifth of it. Else it is a terrace.
    court, rings = np.zeros(H.shape, bool), []
    for yard in shapely.get_parts(yards):
        cells = shapely.contains_xy(yard, UU, VV)
        if cells.any() and high[cells].mean() < .8:
            court |= cells
            rings.append(yard.boundary)
    deep &= ~shapely.dwithin(shapely.points(UU, VV), shapely.union_all(rings), EDGE)
    roofish = inside & high & (green <= .3)
    if (roofish & deep).sum() >= 8:
        step = H - spread(H, roofish & deep)
        roofish &= deep | ((step > -1) & (step < 3.5))
    ground = inside & ~high & (deep | court)
    masks = find_planes(H, roofish, UU, VV, int(max(4.0, (1.5 * min_feature) ** 2) / G ** 2), max(2, round(min_feature / G)))
    masks = [m for m in masks if green[m].mean() < .15 or m.sum() > .3 * roofish.sum()]  # small and partly green: a tree over the roof
    steps = not masks and fixed is not None and (roofish & deep).sum() >= 12
    if steps:  # terraces one above the other, or things all over: a plane through them
        masks = [roofish & deep]
    if not masks:
        return []
    middle = (middle - origin) @ turn.T
    frames = headings(angle - main, length, middle, [0.])
    faces = angle - main, length, middle, frames
    planes, label, sure = regularise(joined(masks, H, UU, VV), H, UU, VV, frames, max(.3, min_feature / 2))
    GROUND = len(planes)
    planes = np.vstack((planes, [terrain[inside].mean(), 0, 0]))
    label[ground] = GROUND
    far = [ndimage.distance_transform_edt(label != k) * G > REACH for k in range(len(planes))]
    trusted = roofish | ground
    nearest = whole(label, planes, np.where(deep & (fixed is not None), H, spread(H, trusted)), terrain, UU, VV, min_feature)
    if fixed is not None:
        built = ndimage.binary_opening(inside & (nearest != GROUND), np.ones((max(1, round(min_feature / G)),) * 2))
        low = np.stack((UU, VV), -1)[built] - G / 2
        if not len(low):
            return []
        cells, fixed = shapely.coverage_union_all(shapely.box(*low.T, *(low + G).T)), shapely.transform(fixed, lambda xy: (xy - origin) @ turn.T)
        rest = polygons(straightened(cells, G, STRETCH * max(min_feature, 1), 4 * min_feature ** 2, faces, local, fixed))
        if not rest.area:
            return []
        inside = shapely.contains_xy(rest, UU, VV)
        nearest = spread(nearest, nearest != GROUND)
        if steps and (inside & high).any():  # or a level one, if that is closer
            planes[0] = min(planes[0], [np.median(H[inside & high]), 0, 0], key=lambda p: np.abs(p[0] + p[1] * UU + p[2] * VV - H)[inside & high].sum())
    label = np.where(inside, nearest, -1)

    lines = dividing_lines(label, planes, UU, VV, faces, yards.boundary, edges(rest), min_feature)
    cuts = [rest.boundary, yards.boundary, *shapely.intersection(longer(lines, BEYOND), rest)]

    def divided():
        pieces = shapely.get_parts(shapely.polygonize([shapely.union_all(cuts, grid_size=GRID)]))
        points = shapely.get_coordinates(shapely.point_on_surface(pieces))
        within = shapely.contains_xy(rest, points)
        cell, piece = shapely.STRtree(pieces[within]).query(shapely.points(UU[inside], VV[inside]), predicate="within")
        return pieces[within], points[within], cell, piece
    pieces, points, cell, piece = divided()
    # Where the lines leave a gap, two parts of the roof are in one piece: there they go on.
    many = np.bincount(piece * len(planes) + label[inside][cell], minlength=len(pieces) * len(planes)).reshape(len(pieces), -1) * G * G
    mixed = np.sort(many, axis=1)[:, -2] > max(4 * min_feature ** 2, 4)
    if mixed.any():
        cuts += [*shapely.intersection(longer(lines, SPAN), shapely.union_all(pieces[mixed]).buffer(GRID))]  # beyond the border, or one can end just short of it
        pieces, points, cell, piece = divided()
    # A sliver between two lines can have no cells: it starts from the plane of the nearest one.
    start = nearest[tuple(((points - [u0, v0]) / G).astype(int).T)]
    while True:
        # Where the mesh cannot be trusted, the nearest height that can counts a little: it keeps the slopes from running away.
        u, v, z, weight, empty = (x[inside][cell] for x in (UU, VV, spread(H, trusted), np.where(trusted, 1, .2) * G * G, spread(label, trusted & (label >= 0)) == GROUND))
        cost = np.zeros((len(pieces), len(planes)))
        for k, p in enumerate(planes):
            error = np.where(empty, CLIP * (k != GROUND), CLIP if k == GROUND else np.minimum(np.abs(p[0] + p[1] * u + p[2] * v - z), CLIP))
            error[(far[k] & trusted)[inside][cell] & (error > 2 * TOL)] = CLIP
            cost[:, k] = np.bincount(piece, weights=error * weight, minlength=len(pieces)) + 1e-6 * (start != k)
        if fixed is not None:
            cost[:, GROUND] = 1e9
        settled = settle(pieces, cost, planes, PRICE * max(min_feature, .6), min_feature)
        foreign = trusted & strays(settled, planes, outside, H, green, UU, VV)
        if not foreign.any():
            break
        trusted &= ~foreign

    parts, settled = [], [(k, shape) for k, shape in settled if k != GROUND]
    # All together, so that parts side by side keep the same corners and fuse into one solid.
    for (k, _), shape in zip(settled, shapely.coverage_simplify([shape for _, shape in settled], .05)):
        p = planes[k]
        cells = roofish & shapely.contains_xy(shape, UU, VV)
        near = np.abs(p[0] + p[1] * UU[cells] + p[2] * VV[cells] - H[cells]) < .5
        g = p[1:] @ turn
        for polygon in shapely.get_parts(shapely.transform(shape, lambda xy: origin + xy[:, :1] * turn[0] + xy[:, 1:] * turn[1])):
            if polygon.area > min_feature ** 2:
                parts.append(dict(polygon=polygon, plane=[float(p[0] - g @ origin), *g.tolist()], sure=bool(sure[k]), fit=float(near.mean()) if len(near) else 0.0))
    return parts
