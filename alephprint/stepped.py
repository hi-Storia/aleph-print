"""Regular roofs by parts, for buildings where the plane-based reconstruction is rejected.

Walls come from the OSM footprint. The roof heights measured in the mesh are split along the height jumps that run
parallel to the building axes; each part takes the simplest regular shape that explains its heights:
flat, single slope, gable or hip (the last two centred on the part, with one slope). Flat parts at nearly the same
height are merged. The share of the roof within 0.5 m of the model is returned so the caller can accept or reject it.
"""
from collections import Counter

import numpy as np
import shapely
from scipy import ndimage
from scipy.signal import find_peaks
from shapely.geometry import Polygon, box

from .reconstruct import prism

G = 0.5  # local grid step, metres


def axes_of(poly):
    """Building axes from the footprint edges (length-weighted, modulo 90 degrees)."""
    c = np.array(poly.exterior.coords)
    e = np.diff(c, axis=0)
    z = (np.linalg.norm(e, axis=1) * np.exp(4j * np.arctan2(e[:, 1], e[:, 0]))).sum()
    t = np.angle(z) / 4
    return np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])


def fit(z, columns):
    """Least squares z = columns . p, robust to clutter: returns p and the mean clipped absolute residual."""
    A = np.stack(columns, axis=1)
    keep = np.ones(len(z), bool)
    for _ in range(3):
        p = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = np.abs(A @ p - z)
        keep = r <= max(np.percentile(r, 80), .15)
    return p, float(np.minimum(r, 1.5).mean())


def stepped_roof(poly, sample, ground, bottom, height, min_feature=0.0):
    """sample(xy) -> (surface height, greenness) from the scene rasters. Returns volumes (world coords) and quality."""
    U, V = axes_of(poly)
    origin = np.array(poly.centroid.coords[0])

    def to_local(xy):
        d = np.asarray(xy) - origin
        return np.stack((d @ U, d @ V), axis=1)

    def to_world(verts):
        v = np.asarray(verts, float)
        xy = origin + v[:, :1] * U + v[:, 1:2] * V
        return np.c_[xy, v[:, 2]]

    local = Polygon(to_local(poly.exterior.coords), [to_local(r.coords) for r in poly.interiors]).buffer(0)
    if local.geom_type != "Polygon":
        return None
    u0, v0, u1, v1 = local.bounds
    nu, nv = max(int(np.ceil((u1 - u0) / G)), 1), max(int(np.ceil((v1 - v0) / G)), 1)
    UU, VV = np.meshgrid(u0 + (np.arange(nu) + .5) * G, v0 + (np.arange(nv) + .5) * G, indexing="ij")
    inside = shapely.contains_xy(local, UU, VV)
    if inside.sum() < 12:
        return None
    H, green = sample(origin + UU[..., None] * U + VV[..., None] * V)
    # Trust roof cells well inside the footprint (the mesh slopes to the ground near the walls) and extend them outwards.
    roofish = inside & (green <= .5) & (H - ground > max(2.5, .25 * height))
    clear = ndimage.binary_erosion(roofish, iterations=int(1.5 / G))
    clear = clear if clear.sum() >= 8 else roofish if roofish.sum() >= 8 else inside
    nearest = ndimage.distance_transform_edt(~clear, return_distances=False, return_indices=True)
    Hf = H[tuple(nearest)]

    # Height jumps parallel to the axes -> breaks.
    jump = max(1.0, min_feature)
    spacing = max(1.5, min_feature)

    def breaks(axis, lo_, hi_):
        a = np.moveaxis(Hf, axis, 0)
        m = np.moveaxis(inside, axis, 0)
        length = ((np.abs(a[2:] - a[:-2]) > jump) & m[2:] & m[:-2]).sum(1) * G
        peaks = find_peaks(length, height=3.0, distance=max(int(spacing / G), 1))[0]
        out = [lo_] + [lo_ + (p + 1.5) * G for p in peaks if spacing < (p + 1.5) * G < (hi_ - lo_) - spacing] + [hi_]
        return out

    ub, vb = breaks(0, u0, u1), breaks(1, v0, v1)
    parts = []
    for i in range(len(ub) - 1):
        for j in range(len(vb) - 1):
            rect = (ub[i], vb[j], ub[i + 1], vb[j + 1])
            region = box(*rect).intersection(local)
            m = inside & (UU >= rect[0]) & (UU < rect[2]) & (VV >= rect[1]) & (VV < rect[3])
            if region.is_empty or region.area < 1 or m.sum() < 2:
                continue
            z, u, v = Hf[m], UU[m], VV[m]
            du, dv = np.minimum(u - rect[0], rect[2] - u), np.minimum(v - rect[1], rect[3] - v)
            one = np.ones(len(z))
            flat_h = float(np.median(z))
            best = dict(kind="flat", err=float(np.minimum(np.abs(z - flat_h), 1.5).mean()), h=flat_h)
            w, l = rect[2] - rect[0], rect[3] - rect[1]
            if min(w, l) >= 4 and region.area >= 25 and len(z) >= 40:
                candidates = [("shed", (one, u, v), None), ("gable_u", (one, du), du), ("gable_v", (one, dv), dv), ("hip", (one, np.minimum(du, dv)), None)]
                for kind, cols, _ in candidates:
                    p, err = fit(z, cols)
                    slope = np.hypot(p[1], p[2]) if kind == "shed" else p[1]
                    if np.tan(np.radians(8)) <= slope <= np.tan(np.radians(50)) and err < best["err"] - .15 and err < .45:
                        best = dict(kind=kind, err=err, p=p.tolist())
            parts.append(dict(rect=rect, region=region, mask=m, i=i, j=j, **best))
    if not parts:
        return None

    # Merge neighbouring flat parts at nearly the same height.
    tol = max(0.6, min_feature / 2)
    parent = list(range(len(parts)))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a in range(len(parts)):
        for b in range(a + 1, len(parts)):
            pa, pb = parts[a], parts[b]
            if pa["kind"] == pb["kind"] == "flat" and abs(pa["i"] - pb["i"]) + abs(pa["j"] - pb["j"]) == 1 and abs(pa["h"] - pb["h"]) < tol \
                    and pa["region"].intersection(pb["region"]).length > .5:
                parent[find(a)] = find(b)
    volumes, model, kinds = [], np.full(Hf.shape, np.nan), Counter()

    def add(region, top, pieces=None):
        for geom in getattr(region, "geoms", [region]):
            if geom.geom_type != "Polygon" or geom.area < .5:
                continue
            sub = None
            if pieces:
                sub = [(piece.intersection(geom), fun) for piece, fun in pieces]
                sub = [(g, fun) for q, fun in sub for g in getattr(q, "geoms", [q]) if g.geom_type == "Polygon" and g.area > 1e-3]
            verts, faces = prism(geom, top, bottom, sub)
            volumes.append(dict(verts=to_world(verts).tolist(), faces=faces))

    for root in sorted({find(k) for k in range(len(parts))}):
        members = [p for k, p in enumerate(parts) if find(k) == root]
        first = members[0]
        if first["kind"] == "flat":
            area = np.array([p["region"].area for p in members])
            h = float((np.array([p["h"] for p in members]) * area).sum() / area.sum())
            add(shapely.unary_union([p["region"] for p in members]), lambda xy, h=h: np.full(len(xy), h))
            for p in members:
                model[p["mask"]] = h
            kinds["flat"] += 1
            continue
        a0, b0, a1, b1 = first["rect"]
        p, kind, m = first["p"], first["kind"], first["mask"]
        if kind == "shed":
            fun = lambda xy, p=p: p[0] + np.asarray(xy) @ np.array(p[1:])
            add(first["region"], fun)
        elif kind in ("gable_u", "gable_v"):
            ax = 0 if kind == "gable_u" else 1
            lo_, hi_ = (a0, a1) if ax == 0 else (b0, b1)
            mid = (lo_ + hi_) / 2
            fun = lambda xy, p=p, ax=ax, lo_=lo_, hi_=hi_: p[0] + p[1] * np.minimum(np.asarray(xy)[:, ax] - lo_, hi_ - np.asarray(xy)[:, ax])
            halves = [box(a0, b0, mid, b1), box(mid, b0, a1, b1)] if ax == 0 else [box(a0, b0, a1, mid), box(a0, mid, a1, b1)]
            add(first["region"], None, [(q, fun) for q in halves])
        else:  # hip: height grows with the distance to the nearest side of the part
            half = min(a1 - a0, b1 - b0) / 2
            fun = lambda xy, p=p, r=(a0, b0, a1, b1): p[0] + p[1] * np.minimum(np.minimum(np.asarray(xy)[:, 0] - r[0], r[2] - np.asarray(xy)[:, 0]),
                                                                              np.minimum(np.asarray(xy)[:, 1] - r[1], r[3] - np.asarray(xy)[:, 1]))
            quads = [[(a0, b0), (a0 + half, b0 + half), (a0 + half, b1 - half), (a0, b1)], [(a1, b0), (a1, b1), (a1 - half, b1 - half), (a1 - half, b0 + half)],
                     [(a0, b0), (a1, b0), (a1 - half, b0 + half), (a0 + half, b0 + half)], [(a0, b1), (a0 + half, b1 - half), (a1 - half, b1 - half), (a1, b1)]]
            add(first["region"], None, [(Polygon(q).buffer(0), fun) for q in quads])
        model[m] = fun(np.stack((UU[m], VV[m]), axis=1))
        kinds[kind] += 1
    if not volumes:
        return None
    ok = inside & np.isfinite(model)
    diff = np.abs(model[ok] - Hf[ok])
    return dict(volumes=volumes, quality=float((diff < .5).mean()), median_abs_m=float(np.median(diff)), parts=dict(kinds))
