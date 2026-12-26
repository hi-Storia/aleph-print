"""Geometry helpers shared by the analysis and the reconstruction."""
import numpy as np


def face_data(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    return n / np.maximum(2 * area, 1e-12)[:, None], area, (a + b + c) / 3


def sample(P, T, density, seed=0):
    """Area-weighted surface samples: points, face index."""
    r = np.random.default_rng(seed)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = r.poisson(area * density)
    idx = np.repeat(np.arange(len(T)), n)
    u, v = r.random(len(idx)), r.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx]), idx


def dominant_azimuth(normals, area):
    """Angle in [0, 90) deg (counter-clockwise from east) of the wall-normal frame, area-weighted 4-fold mean."""
    phi = np.arctan2(normals[:, 1], normals[:, 0])
    z = (area * np.exp(4j * phi)).sum()
    return np.degrees(np.angle(z) / 4) % 90, abs(z) / area.sum()


def fit_plane(points, weights=None):
    """Least-squares plane: unit normal n, offset d (n.p = d), rms."""
    w = np.ones(len(points)) if weights is None else weights
    c = (points * w[:, None]).sum(0) / w.sum()
    q = (points - c) * np.sqrt(w)[:, None]
    n = np.linalg.svd(q, full_matrices=False)[2][-1]
    r = (points - c) @ n
    return n, float(n @ c), float(np.sqrt((w * r * r).sum() / w.sum()))


def ransac_planes(points, normals, rng, tol=0.2, angle=25, min_points=300, max_planes=12, iters=600):
    """Greedy RANSAC: planes as (n, d, inlier mask), using sample normals to reject cross-surface inliers."""
    left = np.ones(len(points), bool)
    cos = np.cos(np.radians(angle))
    out = []
    for _ in range(max_planes):
        idx = np.flatnonzero(left)
        if len(idx) < min_points:
            break
        # Score candidates on a subset (large roofs would otherwise dominate the run time), refine on everything.
        sub = idx if len(idx) <= 12000 else rng.choice(idx, 12000, replace=False)
        near, facing = points[sub], normals[sub]  # copied once: this loop is most of the time of a build
        best_count, seed = -1, None
        for i in rng.choice(sub, iters):
            n = normals[i]
            count = np.count_nonzero((np.abs(near @ n - n @ points[i]) < tol) & (facing @ n > cos))
            if count > best_count:
                best_count, seed = count, i
        n = normals[seed]
        best = (np.abs(points[idx] @ n - n @ points[seed]) < tol) & (normals[idx] @ n > cos)
        if best.sum() < min_points:
            break
        for _ in range(3):  # refine
            n, d, _ = fit_plane(points[idx][best])
            if n @ normals[idx][best].mean(0) < 0:
                n, d = -n, -d
            best = (np.abs(points[idx] @ n - d) < tol) & (normals[idx] @ n > cos)
            if best.sum() < min_points:
                break
        if best.sum() < min_points:
            break
        mask = np.zeros(len(points), bool)
        mask[idx[best]] = True
        out.append((n, d, mask))
        left &= ~mask
    return out
