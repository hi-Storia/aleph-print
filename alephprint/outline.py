"""Straight walls from the border of some cells, as a map draws them: they meet at sharp corners, and run along the walls beside them.

  1. contour   the border of the cells, as the middles of their sides
  2. stretches the contour divided, each part followed by a straight line: a stretch has a price, and so has a corner that is not right
  3. axes      the directions of the longest walls around each place, along which the others are put where they fit; then the contour is divided again
  4. corners   where two lines meet; between two parallel ones, a short wall across
"""
import numpy as np
import shapely
from scipy import ndimage

LONGEST = 200  # sides of cells in a stretch: a longer wall is more stretches on the same line
ODD = 2.0      # price of a corner that is neither right nor a step, in stretches; and so of a line along no axis
FEW = 2        # sides of cells that a stretch has at least
APART = 8      # degrees between two axes of the same walls
AROUND = 8     # metres within which walls count for the axes of a place
MAIN = .5      # share of the walls along the main axis of a place that those along another one have at least
OUT = .5       # metres by which the cells of the mesh show a building wider than it is on each side: walls lean, and a cell is as high as the highest place in it
SAME = .7      # metres from a line within which a wall is on it
BESIDE = 8     # metres beyond the ends of a wall within which another one can be on its line


def between(angle, other):
    """Degrees from a direction to another one, or to that across it: from -45 to 45."""
    return (np.degrees(np.subtract(angle, other)) + 45) % 90 - 45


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


def headings(angle, length, xy, found=()):
    """The same for the walls of a whole block of houses, that stand at xy: the main one of all, then that of each 10 m if it is another."""
    found, place = [*found] or directions(angle, length)[:1], np.unique(np.floor(xy / 10), axis=0, return_inverse=True)[1].ravel()
    total = np.bincount(place, length)
    for k in np.argsort(-total, kind="stable")[:np.count_nonzero(total >= 8)]:
        one = directions(angle[place == k], length[place == k])[0]
        if np.abs(between(one, found)).min() > 2.5:
            found.append(one)
    return found


def axes_at(places, axes, angle, length, xy):
    """Which axes are those of the walls around each place: of two that are almost the same, the one with more wall."""
    cell, of = np.unique(np.floor(places / 5), axis=0, return_inverse=True)
    near = np.exp(-((((cell + .5) * 5)[:, None] - xy) ** 2).sum(-1) / 2 / AROUND ** 2) * length
    wall = near @ (np.abs(between(np.asarray(angle)[:, None], axes)) < 5)
    alike = np.abs(between(np.array(axes)[:, None], axes)) < APART
    first = np.array([(wall >= wall[:, [k]] - 1e-9 * (np.arange(len(axes)) <= k)) & alike[k] for k in range(len(axes))])  # those that beat axis k
    return ((wall >= MAIN * wall.max(1, keepdims=True)) & (first.sum(-1).T == 1))[of.ravel()]


def divided(points, step, axes, allowed, price):
    """The stretches of a contour (first and last point, angle of the line, a point of it) that cost least: half the squares of the distances, along it, and
    their prices. allowed: which axes each point can take."""
    n, middle = len(points), points.mean(0)
    x, y = (points - middle).T
    sums = np.vstack((np.zeros(5), np.cumsum((x, y, x * x, x * y, y * y), axis=1).T))
    angles, many = np.concatenate((axes, np.add(axes, np.pi / 2))), 2 * len(axes)
    never = np.vstack((np.zeros(many), np.cumsum(np.tile(~allowed, 2), axis=0))) if many else np.zeros((n + 1, 0))
    normal = np.stack((-np.sin(angles), np.cos(angles)), 1)
    corner = np.full((many + 1, many + 1), ODD * price)  # the last class is a line along no axis
    across = np.abs(np.cos(angles[:, None] - angles))
    corner[:many, :many] = np.where(across < 1e-6, 0, np.where(across > 1 - 1e-9, price, ODD * price))
    best, back = np.full((n + 1, many + 1), np.inf), np.zeros((n + 1, many + 1), int)
    ahead, came = np.full((n + 1, many + 1), np.inf), np.zeros((n + 1, many + 1), int)  # what it costs to go on from a point in a class
    ahead[0] = 0
    for j in range(FEW, n + 1):
        i = np.arange(max(j - LONGEST, 0), j - FEW + 1)
        size = j - i
        sx, sy, xx, xy, yy = (sums[j] - sums[i]).T
        xx, xy, yy = xx - sx * sx / size, xy - sx * sy / size, yy - sy * sy / size
        free = (xx + yy) / 2 - np.hypot((xx - yy) / 2, xy) + ODD * price * 2 / step
        along = xx[:, None] * normal[:, 0] ** 2 + 2 * xy[:, None] * normal[:, 0] * normal[:, 1] + yy[:, None] * normal[:, 1] ** 2 + 1e6 * (never[j] - never[i])
        cost = ahead[i] + step / 2 * np.column_stack((along, free)) + price
        k = cost.argmin(0)
        best[j], back[j] = cost[k, np.arange(many + 1)], i[k]
        turn = best[j][:, None] + corner
        came[j] = turn.argmin(0)
        ahead[j] = turn[came[j], np.arange(many + 1)]
    out, j, k = [], n, int(best[n].argmin())
    while j > 0:
        i = back[j, k]
        sx, sy, xx, xy, yy = sums[j] - sums[i]
        size = j - i
        angle = angles[k] if k < many else np.arctan2(2 * (xy - sx * sy / size), xx - sx * sx / size - yy + sy * sy / size) / 2
        out.append((i, j, angle, middle + np.array([sx, sy]) / size))
        j, k = i, came[i, k]
    return out[::-1]


def stretches(contours, step, price, faces):
    """The stretches of each contour. faces: angle, length and middle of the walls around them, and the axes of all these."""
    angle, length, xy, axes = faces
    return [divided(points, step, axes, axes_at(points, axes, angle, length, xy), price) for points in contours]


def turns(points, lines, closed):
    """For corner(): where each stretch of a contour ends, that stretch and the next one."""
    return [((points[line[1] % len(points)] + points[line[1] - 1]) / 2, line, after) for line, after in zip(lines, lines[1:] + lines[:int(closed)])]


def corner(end, line, after):
    """Where the lines of two stretches meet, near the place where one gives way to the other: if they do not, the two ends of a wall across."""
    (_, _, angle, at), (_, _, other, there) = line, after
    a, b = np.array([np.cos(angle), np.sin(angle)]), np.array([np.cos(other), np.sin(other)])
    cross, d = a[0] * b[1] - a[1] * b[0], there - at
    meet = at + a * (d[0] * b[1] - d[1] * b[0]) / cross if abs(cross) > .4 else None
    return [meet] if meet is not None and np.hypot(*(meet - end)) < 4 else [at + a * ((end - at) @ a), there + b * ((end - there) @ b)]


def aligned(chains, sides):
    """The stretches of several contours, where a longer one or a side goes on along the same line, on that line. sides: segments, (n, 2, 2)."""
    size = np.hypot(*(sides[:, 1] - sides[:, 0]).T)
    sides, size = sides[size > SAME], size[size > SAME]
    n, more = len(sides), sum(len(lines) for _, lines in chains)
    there, along = np.pad(sides[:, 0], ((0, more), (0, 0))), np.pad((sides[:, 1] - sides[:, 0]) / size[:, None], ((0, more), (0, 0)))
    first, last = np.zeros(n + more), np.pad(size, (0, more))
    for _, c, k in sorted(((j - i), c, k) for c, (_, lines) in enumerate(chains) for k, (i, j, _, _) in enumerate(lines))[::-1]:
        points, lines = chains[c]
        i, j, angle, at = lines[k]
        way = np.array([np.cos(angle), np.sin(angle)])
        t = (points[i:j] - at) @ way
        d = (at + np.outer((t.min(), t.max()), way))[:, None] - there[:n]
        across, s = np.abs(d[..., 1] * along[:n, 0] - d[..., 0] * along[:n, 1]).max(0), np.sort((d * along[:n]).sum(-1), axis=0)
        across[(s[0] >= last[:n] + BESIDE) | (s[1] <= first[:n] - BESIDE)] = np.inf
        if n and across.min() < SAME:
            best = across.argmin()
            lines[k] = i, j, np.arctan2(*along[best, ::-1]), there[best]
        else:
            there[n], along[n], first[n], last[n] = at, way, t.min(), t.max()
            n += 1


def contour(border, step, closed=True):
    """The middles of the sides of the cells along a border; if it is closed, from a corner on."""
    points = shapely.get_coordinates(shapely.segmentize(border, step * 1.01))
    points = (points[1:] + points[:-1]) / 2
    return np.roll(points, -np.hypot(*(points - points.mean(0)).T).argmax(), 0) if closed else points


def straightened(shape, step, price, smallest, faces, place, fixed):
    """The polygon of a shape made of cells, with straight walls, moved in by as much as the mesh shows them out. smallest: area of the holes that
    are closed. faces: as in stretches. place: where the shape was sought; along the fixed lines of its border it goes on, or something else
    stands, and it reaches them."""
    rings, owner = shapely.get_rings(shapely.get_parts(shapely.orient_polygons(shape)), return_index=True)
    outer = np.r_[True, owner[1:] != owner[:-1]]
    keep = outer | (shapely.area(shapely.polygons(rings)) > smallest)
    contours, out = [contour(ring, step) for ring in rings[keep]], shapely.Polygon()
    for points, lines, whole, ring in zip(contours, stretches(contours, step, price, faces), outer[keep], rings[keep]):
        free = ~shapely.dwithin(shapely.points(points), fixed, 1)
        for k, (i, j, angle, at) in enumerate(lines):
            way = np.array([np.cos(angle), np.sin(angle)]) * np.sign((points[j - 1] - points[i]) @ [np.cos(angle), np.sin(angle)])
            lines[k] = i, j, angle, at + OUT * (1 if free[i:j].mean() > .5 else -2) * np.array([-way[1], way[0]])  # the shape is on the left
        found = [point for turn in turns(points, lines, True) for point in corner(*turn)]
        polygon = shapely.make_valid(shapely.Polygon(found)) if len(found) > 2 else shapely.oriented_envelope(ring)
        out = out.union(polygon) if whole else out.difference(polygon)
    return out.intersection(place)
