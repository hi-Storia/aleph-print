"""Balconies: what sticks out of a facade of the mesh, where it repeats in rows and columns."""
import numpy as np
import shapely
from scipy import ndimage

CELL = 0.25     # step of the relief of a facade, metres
DENSITY = 60    # samples per square metre of mesh
FROM = 2.5      # above the ground: lower down there are cars, hedges and shops


def samples(triangles):
    """Points spread on the triangles by area, and the direction each one faces."""
    r = np.random.default_rng(0)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normal = np.cross(b - a, c - a)
    area = .5 * np.linalg.norm(normal, axis=1)
    k = np.repeat(np.arange(len(area)), r.poisson(area * DENSITY))
    u, v = r.random(len(k)), r.random(len(k))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k]), normal[k] / np.maximum(2 * area[k], 1e-12)[:, None]


def aligned(low, high, tol):
    """Extents whose centres are closer than tol share the median one. Returns the extents and how many share each."""
    centre, order = (low + high) / 2, np.argsort(low + high)
    group = np.empty(len(low), int)
    group[order] = np.cumsum(np.diff(centre[order], prepend=-np.inf) >= tol)
    low, high = (np.array([np.median(x[group == g]) for g in group]) for x in (low, high))
    return low, high, np.array([np.sum(group == g) for g in group])


def balconies(outline, top, triangles, ground, min_feature):
    """Boxes (rectangle, bottom, top) on the walls of an outline. top(xy): height of the roof. triangles: the mesh around it."""
    triangles = triangles[triangles[..., 2].max(1) > ground + FROM]
    centres = triangles[..., :2].mean(1)
    out, corners = [], [np.array(polygon.exterior.coords) for polygon in shapely.get_parts(shapely.orient_polygons(shapely.simplify(outline, .2)))]
    for a, b in ((a, b) for ring in corners for a, b in zip(ring[:-1], ring[1:])):
        length = np.linalg.norm(b - a)
        if length < 3:
            continue
        along = (b - a) / length
        away = np.array([along[1], -along[0]])
        s, d = (centres - a) @ along, (centres - a) @ away
        points, facing = samples(triangles[(s > -3) & (s < length + 3) & (d > -2) & (d < 4)])
        s, d, z = (points[:, :2] - a) @ along, (points[:, :2] - a) @ away, points[:, 2] - ground
        near = (s > 0) & (s < length) & (z > FROM)
        s, d, z, wall = s[near], d[near], z[near], (facing[near, :2] @ away > .9) & (np.abs(d[near]) < 1.5)
        if wall.sum() < 25 * DENSITY:
            continue  # a common wall, or one hidden by trees
        # the plane of the wall and the roof above it change along the side: wings, steps
        column, columns = (s / CELL).astype(int), int(length / CELL) + 1
        count = np.histogram2d(d[wall], column[wall], (np.arange(-1.5, 1.55, .1), np.arange(columns + 1)))[0]
        d = d - (ndimage.uniform_filter(count, (3, round(6 / CELL)), mode="constant").argmax(0) * .1 - 1.45)[column]
        roof = top(a + along * np.minimum((np.arange(columns) + .5) * CELL, length - .1)[:, None] - away * .5) - ground
        m = (d > -1) & (d < 2.5) & (z < roof[column] - .3)
        if m.sum() < 100:
            continue
        depth = np.full((int((roof.max() - FROM) / CELL) + 1, columns), -np.inf)
        np.maximum.at(depth, (((z[m] - FROM) / CELL).astype(int), column[m]), d[m])
        label, _ = ndimage.label(depth > .45)
        found = []
        for k, (zz, ss) in enumerate(ndimage.find_objects(label), 1):
            values = depth[zz, ss][label[zz, ss] == k]
            if len(values) * CELL ** 2 >= .75 and zz.start and zz.stop - zz.start > 2 and np.percentile(values, 80) <= 2:
                found.append((ss.start * CELL, ss.stop * CELL, FROM + zz.start * CELL, FROM + zz.stop * CELL, np.percentile(values, 80)))
        if not found:
            continue
        s0, s1, z0, z1, deep = np.array(found).T
        (s0, s1, in_column), (z0, z1, in_row) = aligned(s0, s1, 1.2), aligned(z0, z1, 1.2)
        deep = float(np.median(deep))
        regular = (in_column >= 2) & (in_row >= 2) & (np.minimum(s1 - s0, z1 - z0) >= max(.75, min_feature)) & (deep >= min_feature)
        for q in np.flatnonzero(regular):
            if z1[q] > roof[int(s0[q] / CELL):int(np.ceil(s1[q] / CELL))].min():
                continue
            foot = [a + along * s0[q] - away * .05, a + along * s1[q] - away * .05, a + along * s1[q] + away * deep, a + along * s0[q] + away * deep]
            out.append((shapely.Polygon(foot), float(ground + z0[q]), float(ground + z1[q])))
    return out
