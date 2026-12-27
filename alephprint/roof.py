"""The roof of a building: planes measured on the top surface of the mesh, each on its own part of the outline.

  1. planes  the flattest cell not taken yet seeds a plane, which takes the connected cells that it explains; and so on
  2. lines   between two planes: their intersection where they meet (ridge, hip, valley), else a line parallel to a wall
  3. parts   the lines divide the outline, and every piece takes the plane that explains its heights best; borders have a
             price, so a part exists only if it removes more error than its border costs

What is smaller than the printable feature goes to its neighbours. The ground is one of the planes: a courtyard that OSM
does not draw stays open, one that it draws is as deep as the mesh says (many are terraces), and a structure that OSM does
not have gets its walls where the ground ends.
"""
from collections import Counter

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString

from .terrain import LOWEST

G = 0.5         # step of the grid on the outline, metres
TOL = 0.25      # a plane explains the cells within this height of it
CLIP = 1.5      # beyond this error a height is simply wrong
STEEP = 1.7     # a steeper plane (60 degrees) is a wall, unless it is wide: then it is the roof of a nave or of a tower
WALL = 3.7      # a steeper one always is (75 degrees)
WIDE = 2.0      # metres of plan across it
REACH = 2.0     # farther than this from the cells it was measured on, a plane must be right to be used
EDGE = 1.5      # so close to a wall the mesh leans, and OSM can be off by as much
TALL = 3.0      # what rises so much above all it touches can be a tree or the building next door
PRICE = 0.4     # a metre of border between two parts must remove this error (cubic metres, for a printable detail of a metre)
OBLIQUE = 1.25  # a line that does not follow the main axes must explain so much more
GRID = 1e-3     # the lines are rounded to this, so that pieces side by side share the same edges


def directions(angle, length):
    """Directions of the walls (radians, modulo 90 degrees), the main one first, from the angle and length of each."""
    degrees, left, found = np.degrees(angle) % 90, np.asarray(length, float), []
    while left.sum() >= 8 or not found:
        density = ndimage.gaussian_filter1d(np.bincount(degrees.astype(int), left, 90), 2, mode="wrap")
        off = (degrees - density.argmax() - .5 + 45) % 90 - 45
        near = np.abs(off) < 6
        if found and left[near].sum() < 8:
            break
        found.append(np.radians(density.argmax() + .5 + np.average(off[near], weights=np.maximum(left[near], 1e-9))))
        left = left * (np.abs(off) > 8)
    return found


def sides(polygon):
    """Angle and length of the sides of a polygon."""
    xy, ring = shapely.get_coordinates(shapely.get_rings(shapely.get_parts(polygon)), return_index=True)
    d = np.diff(xy, axis=0)[ring[1:] == ring[:-1]]
    return np.arctan2(d[:, 1], d[:, 0]), np.linalg.norm(d, axis=1)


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
    """(cells, window, plane) around the seed that the plane p = (c, gu, gv) explains, refitted while they increase; None if there are none.

    A steep plane may be as far aside from the mesh as one of 60 degrees."""
    best, half = None, 12
    while True:
        window = tuple(slice(max(s - half, 0), s + half + 1) for s in seed)
        at = tuple(s - w.start for s, w in zip(seed, window))
        h, f, u, v = H[window], free[window], UU[window], VV[window]
        count, region = 0, None
        for _ in range(8):
            label = ndimage.label(f & (np.abs(p[0] + p[1] * u + p[2] * v - h) < TOL * max(1, np.hypot(*p[1:]) / STEEP)))[0]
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
        rms = np.where(slope < WALL, rms / np.maximum(1, slope / STEEP), rms)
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


def regularise(masks, H, UU, VV, frames, step):
    """Planes (c, gu, gv) of the masks, and the label of each cell. Nearly flat is flat, slopes face the walls if their cells
    allow it, similar slopes are the same slope, and neighbours on the same plane but for a step too low to print become one."""
    tilt, sizes = [], np.array([np.count_nonzero(m) for m in masks])
    walls = np.add.outer(frames, np.arange(4) * np.pi / 2).ravel()
    for m in masks:
        u, v, h = UU[m] - UU[m].mean(), VV[m] - VV[m].mean(), H[m] - H[m].mean()
        g = slopes_of(u, v, h)
        slope, az, small = np.arctan(np.hypot(*g)), np.arctan2(g[1], g[0]), len(u) * G * G < 25
        flat = np.ptp(u * g[0] + v * g[1]) < (2 * step if slope < np.radians(3) or small else step / 2)
        off = (walls - az + np.pi) % (2 * np.pi) - np.pi
        off = off[np.abs(off).argmin()]
        d = u * np.cos(az + off) + v * np.sin(az + off)
        error = h - d * (d @ h) / (d @ d)
        if abs(off) < np.radians(10) or np.mean(np.abs(error - np.median(error)) < TOL) > .9:
            slope, az = np.arctan((d @ h) / (d @ d)), az + off
        elif small:
            flat = True
        tilt.append([0 if flat else slope, az])
    order, start = sorted((k for k, t in enumerate(tilt) if t[0]), key=lambda k: tilt[k][0]), 0
    for k in range(1, len(order) + 1):
        if k == len(order) or tilt[order[k]][0] - tilt[order[start]][0] > np.radians(4):
            group, start = order[start:k], k
            mean = np.average([tilt[x][0] for x in group], weights=sizes[group])
            for x in group:
                tilt[x][0] = mean
    g = np.array([np.tan(s) * np.array([np.cos(a), np.sin(a)]) for s, a in tilt])
    c = np.array([np.median(H[m] - g[k, 0] * UU[m] - g[k, 1] * VV[m]) for k, m in enumerate(masks)])
    label = np.full(H.shape, -1)
    for k, m in enumerate(masks):
        label[m] = k
    near = spread(label, label >= 0)
    pairs = {tuple(sorted(x)) for a, b in ((near[:-1], near[1:]), (near[:, :-1], near[:, 1:])) for x in np.unique(np.stack((a[a != b], b[a != b])), axis=1).T}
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
    return np.c_[c, g][keep], label


def spread(values, known):
    """The values where they are known, and elsewhere those of the nearest cell where they are."""
    return values[tuple(ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True))]


def dividing_lines(label, planes, UU, VV, frames, known, min_length, reach):
    """Straight lines between the labelled cells: where two planes meet their intersection, elsewhere parallel to the walls.
    Not where the known lines already are."""
    middle, normal, creases = [], [], Counter()
    for axis in (0, 1):
        a, b = (label[:-1], label[1:]) if axis == 0 else (label[:, :-1], label[:, 1:])
        i, j = np.nonzero((a != b) & (a >= 0) & (b >= 0))
        k, l = np.minimum(a[i, j], b[i, j]), np.maximum(a[i, j], b[i, j])
        m = np.stack((UU[i, j] + G / 2 * (axis == 0), VV[i, j] + G / 2 * (axis == 1)), 1)
        d = planes[k] - planes[l]
        meet = (np.abs(d[:, 0] + (d[:, 1:] * m).sum(1)) < 2 * TOL) & (np.hypot(d[:, 1], d[:, 2]) > .08)
        creases.update(zip(k[meet].tolist(), l[meet].tolist()))
        middle.append(m[~meet])
        normal.append(np.tile(np.eye(2)[axis], (len(m) - meet.sum(), 1)))
    lines = []
    for (k, l), count in sorted(creases.items()):
        if count * G >= min_length:
            d = planes[k] - planes[l]
            lines.append((d[1:] / np.linalg.norm(d[1:]), -d[0] / np.linalg.norm(d[1:])))
    middle, normal = np.concatenate(middle), np.concatenate(normal)
    new = ~shapely.dwithin(shapely.points(middle), known, .65)
    middle, normal = middle[new], normal[new]
    while len(middle):  # the line that follows the longest border, then the next one on what is left
        best = None
        for angle in (frame + quarter for frame in frames for quarter in (0, np.pi / 2)):
            n = np.array([-np.sin(angle), np.cos(angle)])
            s, w = middle @ n, np.abs(normal @ n) * G
            w[w < .3 * G] = 0  # a border that runs across is not followed
            first = s.min() - 1
            total = np.convolve(np.bincount(((s - first) / .25).astype(int), weights=w), np.ones(5), "same")
            if best is None or total.max() > best[0] * (OBLIQUE if angle not in (0, np.pi / 2) else 1) + 1e-9:
                best = total.max(), n, first + (total.argmax() + .5) * .25, s, w
        support, n, at, s, w = best
        if support < min_length:
            break
        near = np.abs(s - at) < .65
        at = np.average(s[near], weights=np.maximum(w[near], 1e-6))
        lines.append((n, at))
        left = ~(near | (np.abs(s - at) < .65)) | (w == 0)
        middle, normal = middle[left], normal[left]
    return [LineString([n * at + t * reach * np.array([-n[1], n[0]]) for t in (-1, 1)]) for n, at in lines]


def settle(pieces, cost, price, min_feature):
    """Give a plane to each piece: least error, plus the price of every metre of border between different planes, and no part
    too small to print. Returns (plane, polygon) of each part. cost: error of each piece with each plane."""
    rings, owner = shapely.get_rings(pieces, return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[:-1] == ring[1:]
    a, b, piece = xy[:-1][same], xy[1:][same], owner[ring[:-1][same]]
    ends = np.sort(np.round(np.stack((a, b), 1) / GRID).astype(np.int64) @ [1 << 32, 1], axis=1)
    order = np.lexsort(ends.T)
    twin = np.flatnonzero((ends[order[1:]] == ends[order[:-1]]).all(1))
    near = [Counter() for _ in pieces]
    for x, y, w in zip(piece[order[twin]].tolist(), piece[order[twin + 1]].tolist(), (np.linalg.norm(a - b, axis=1)[order[twin]] * price).tolist()):
        near[x][y] += w
        near[y][x] += w
    pick = cost.argmin(1).tolist()
    for _ in range(30):
        moved = False
        for f, around in enumerate(near):
            border = Counter()
            for n, w in around.items():
                border[pick[n]] += w
            k = min(border, key=lambda k: (cost[f, k] - border[k], k), default=pick[f])
            if cost[f, k] - border[k] < cost[f, pick[f]] - border[pick[f]] - 1e-9:
                pick[f], moved = k, True
        if not moved:
            break

    # Whole parts: first the too small ones, then those that cost more than they explain, take the plane of a neighbour.
    parts, member = {}, [None] * len(pieces)
    for f in range(len(pieces)):
        if member[f] is None:
            stack, member[f], parts[f] = [f], f, [f]
            while stack:
                for n in near[stack.pop()]:
                    if member[n] is None and pick[n] == pick[f]:
                        member[n] = f
                        parts[f].append(n)
                        stack.append(n)
    plane = {r: pick[r] for r in parts}
    total = {r: cost[fs].sum(0) for r, fs in parts.items()}
    around = {r: Counter() for r in parts}
    for x, neighbours in enumerate(near):
        for y, w in neighbours.items():
            if member[x] != member[y]:
                around[member[x]][member[y]] += w

    areas = shapely.area(pieces)

    def is_small(r):
        return areas[parts[r]].sum() < 4 * min_feature ** 2 or shapely.union_all(pieces[parts[r]]).buffer(-min_feature / 2 + GRID).is_empty

    def verdict(r):
        """(small ones first, gain, part, plane it should take), or None to leave the part as it is."""
        border = Counter()
        for n, w in around[r].items():
            border[plane[n]] += w
        if not border:
            return None
        gain, k = min((total[r][k] - total[r][plane[r]] - w, k) for k, w in border.items())
        return (not small[r], gain, r, k) if small[r] or gain < -1e-9 else None

    small = {r: is_small(r) for r in parts}
    verdicts = {r: verdict(r) for r in parts}
    while any(verdicts.values()):
        _, _, r, k = min(v for v in verdicts.values() if v)
        plane[r], small[r] = k, small[r] and all(small[n] for n in around[r] if plane[n] == k)
        for n in [n for n in around[r] if plane[n] == k]:  # the part and its new equals become one
            parts[r] += parts.pop(n)
            total[r] = total[r] + total.pop(n)
            for m, w in around.pop(n).items():
                around[m].pop(n, None)
                if m != r:
                    around[r][m] += w
                    around[m][r] += w
            around[r].pop(n, None)
            del plane[n], small[n], verdicts[n]
        small[r] = small[r] and is_small(r)
        for n in (r, *around[r]):
            verdicts[n] = verdict(n)
    return [(plane[r], shapely.union_all(pieces[parts[r]])) for r in sorted(parts)]


def strays(parts, planes, outside, H, green, UU, VV):
    """Cells of the parts that belong to something else: well above all they touch, and green, or narrow and as high outside, beyond the walls."""
    ground, out = len(planes) - 1, np.zeros(H.shape, bool)
    for k, shape in parts:
        sides = [(l, shape.intersection(other)) for l, other in parts if k != l != ground]
        above = [(planes[k] - planes[l]) @ [1, *side.centroid.coords[0]] for l, side in sides if side.length > G]
        if k == ground or min(above, default=0) < TALL:
            continue
        cells, beyond = shapely.contains_xy(shape, UU, VV), outside & shapely.contains_xy(shape.buffer(2), UU, VV)
        goes_on = beyond.any() and np.mean(H[beyond] > planes[k] @ [1, *shape.centroid.coords[0]] - CLIP) > .7
        if green[cells].mean() >= .15 or (goes_on and shape.buffer(-2).is_empty):
            out |= cells
    return out


def roof(outline, yards, sample, axes, walls, min_feature, rest=None):
    """Parts of the roof over a polygon: dicts with a polygon, a plane (c, gx, gy) and the share of its cells within 0.5 m of it.

    yards: the courtyards drawn in it. sample(xy) -> surface height, bare terrain, greenness. axes: main and other directions of
    the walls. walls: the lines near which the mesh cannot be trusted, or None. rest: what the parts have to cover, if not all of the
    polygon. The list is empty if the mesh shows no roof.
    """
    main = axes[0]
    turn = np.array([[np.cos(main), np.sin(main)], [-np.sin(main), np.cos(main)]])
    origin = np.array(outline.centroid.coords[0])
    local, yards, rest = (shapely.set_precision(shapely.transform(shape, lambda xy: (xy - origin) @ turn.T), GRID) for shape in (outline, yards, rest or outline))
    u0, v0, u1, v1 = local.buffer(2).bounds
    UU, VV = np.meshgrid(np.arange(u0 + G / 2, u1, G), np.arange(v0 + G / 2, v1, G), indexing="ij")
    inside = shapely.contains_xy(local, UU, VV)
    world = origin + np.stack((UU, VV), -1) @ turn
    H, terrain, green = sample(world)
    rise = H - terrain
    if np.count_nonzero(inside & (rise > 1.5)) < 12:
        return []

    # Which heights to trust. What rises less than that, or than half the building, is not part of it. Near the walls: neither what falls to
    # the ground nor a taller neighbour that leans in.
    high = rise > min(LOWEST, np.median(rise[inside & (rise > 1.5)]) / 2)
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
    if not masks:
        return []
    frames = np.subtract(axes, main)
    planes, label = regularise(masks, H, UU, VV, frames, max(.3, min_feature / 2))
    GROUND = len(planes)
    planes = np.vstack((planes, [terrain[inside].mean(), 0, 0]))
    label[ground] = GROUND
    far = [ndimage.distance_transform_edt(label != k) * G > REACH for k in range(len(planes))]
    nearest = spread(label, label >= 0)
    label = np.where(inside, nearest, -1)

    lines = dividing_lines(label, planes, UU, VV, frames, yards.boundary, max(1.5, 1.5 * min_feature), 2 * np.hypot(u1 - u0, v1 - v0))
    pieces = shapely.get_parts(shapely.polygonize([shapely.union_all([rest.boundary, yards.boundary, *(line.intersection(rest) for line in lines)], grid_size=GRID)]))
    points = shapely.point_on_surface(pieces)
    pieces, points = (x[shapely.contains(rest, points)] for x in (pieces, points))
    # A sliver between two lines can have no cells: it starts from the plane of the nearest one.
    start = nearest[tuple(((shapely.get_coordinates(points) - [u0, v0]) / G).astype(int).T)]
    trusted = roofish | ground
    cell, piece = shapely.STRtree(pieces).query(shapely.points(UU[inside], VV[inside]), predicate="within")
    while True:
        # Where the mesh cannot be trusted, the nearest height that can counts a little: it keeps the slopes from running away.
        u, v, z, weight, empty = (x[inside][cell] for x in (UU, VV, spread(H, trusted), np.where(trusted, 1, .2) * G * G, spread(label, trusted & (label >= 0)) == GROUND))
        cost = np.zeros((len(pieces), len(planes)))
        for k, p in enumerate(planes):
            error = np.where(empty, CLIP * (k != GROUND), CLIP if k == GROUND else np.minimum(np.abs(p[0] + p[1] * u + p[2] * v - z), CLIP))
            error[(far[k] & trusted)[inside][cell] & (error > 2 * TOL)] = CLIP
            cost[:, k] = np.bincount(piece, weights=error * weight, minlength=len(pieces)) + 1e-6 * (start != k)
        settled = settle(pieces, cost, PRICE * max(min_feature, .6), min_feature)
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
                parts.append(dict(polygon=polygon, plane=[float(p[0] - g @ origin), *g.tolist()], fit=float(near.mean()) if len(near) else 0.0))
    return parts
