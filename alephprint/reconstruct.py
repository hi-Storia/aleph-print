"""Hybrid reconstruction of one building from the photogrammetric mesh, as a reusable function.

Evidence used, in order of trust:
  1. mesh facade planes  -> rectilinear cell grid, footprint of each volume (OSM selects the area, fills missing
                            sides such as party walls, and validates)
  2. mesh roof planes    -> roof of each volume as the lower envelope of its regularised planes
  3. flat patches far from the envelope -> rectangular roof recesses / raised boxes   (flagged uncertain)
  4. facade relief blobs -> balcony boxes on a regularised row/column grid            (flagged uncertain)
Nothing is added without measured support. `min_feature` (metres) drops what cannot be printed at the chosen scale.
"""
import numpy as np
import shapely
from scipy import ndimage
from scipy.signal import find_peaks
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import split, unary_union

from .geom import dominant_azimuth, face_data, ransac_planes, sample

DENSITY, CELL = 60, 0.25
BOX_FACES = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def prism(shape, top, bottom, pieces=None):
    """Closed solid over a polygon (holes allowed): triangulated top z = top(xy), walls, flat bottom.

    `pieces` optionally partitions the polygon as [(polygon, top function)], for roofs made of several planes.
    """
    verts, faces, index = [], [], {}

    def vid(x, y, z):
        key = (round(x, 4), round(y, 4), round(z, 4))
        if key not in index:
            index[key] = len(verts)
            verts.append([float(x), float(y), float(z)])
        return index[key]

    boundary = shape.boundary
    for piece, fun in pieces or [(shape, top)]:
        if piece.area < 1e-4:
            continue
        for tri in shapely.constrained_delaunay_triangles(piece).geoms:
            xy = np.array(tri.exterior.coords)[:3]
            z = fun(xy)
            faces.append([vid(*p, zz) for p, zz in zip(xy, z)])
            faces.append([vid(*p, bottom) for p in xy[::-1]])
        for ring in [piece.exterior, *piece.interiors]:
            xy = np.array(ring.coords)[:-1]
            z = fun(xy)
            for a in range(len(xy)):
                b = (a + 1) % len(xy)
                if boundary.distance(Point((xy[a] + xy[b]) / 2)) < 1e-6:
                    faces.append([vid(*xy[a], bottom), vid(*xy[b], bottom), vid(*xy[b], z[b]), vid(*xy[a], z[a])])
    return verts, faces


def box_solid(u0, u1, v0, v1, z0, z1):
    return [[u, v, z] for z in (z0, z1) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))], BOX_FACES


def merge_breaks(items, tol):
    """Cluster (offset, support) pairs closer than tol; keep the best supported offset of each cluster."""
    out = []
    for offset, support in sorted(items):
        if out and offset - out[-1][0][0] < tol:
            out[-1].append((offset, support))
        else:
            out.append([(offset, support)])
    return [max(group, key=lambda x: x[1])[0] for group in out]


def clusters(values, tol):
    groups = []
    for k in np.argsort(values):
        if groups and values[k] - values[groups[-1][-1]] < tol:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


def build_plan(P, T, rng, ring, holes=(), ground=None, bottom=None, min_feature=0.0, name=""):
    """Return the reconstruction plan (solids in world coordinates, supports, residuals, quality)."""
    osm = Polygon(ring, holes)
    N, A, C = face_data(P, T)
    notes = []

    def within(points, buffer):
        return shapely.contains_xy(Polygon(osm.buffer(buffer, join_style=2).exterior), points[:, 0], points[:, 1])

    near = within(C, 3)
    if ground is None:
        ground = float(np.percentile(C[~within(C, 1.5) & (N[:, 2] > .8), 2], 20))
    bottom = ground if bottom is None else bottom
    wall = near & (np.abs(N[:, 2]) < .3) & (C[:, 2] > ground + 2.5)
    if A[wall].sum() < 30:
        raise ValueError("not enough wall surface in the mesh")
    theta, _ = dominant_azimuth(N[wall], A[wall])
    t = np.radians(theta)
    U, V = np.array([np.cos(t), np.sin(t), 0]), np.array([-np.sin(t), np.cos(t), 0])
    origin = np.r_[np.asarray(ring)[:-1].mean(0), 0]

    def local(X):
        return np.stack(((X - origin) @ U, (X - origin) @ V, X[:, 2]), axis=1)

    def world(X):
        X = np.asarray(X, float)
        return origin + X[:, :1] * U + X[:, 1:2] * V + np.c_[np.zeros((len(X), 2)), X[:, 2]]

    def local_ring(r):
        return local(np.c_[np.asarray(r), np.zeros(len(r))])[:, :2]

    osmL = Polygon(local_ring(ring), [local_ring(h) for h in holes])
    S, F = sample(P, T, DENSITY)
    SL, SN = local(S), np.stack((N[F] @ U, N[F] @ V, N[F, 2]), axis=1)
    snear = near[F]

    # ---- 1. facade planes -> breaks of a rectilinear grid ------------------------------------------
    found, facade_fits = {0: [], 1: []}, []
    for axis in (0, 1):
        for sign in (1, -1):
            m = snear & (sign * SN[:, axis] > np.cos(np.radians(25))) & (SL[:, 2] > ground + 2.5)
            if m.sum() < DENSITY * 10:
                continue
            off = SL[m, axis]
            hist, bins = np.histogram(off, bins=np.arange(off.min() - .5, off.max() + .5, .1))
            for p in find_peaks(hist, height=hist.max() * .15, distance=8)[0]:
                sel = m & (np.abs(SL[:, axis] - (bins[p] + .05)) < .6)
                if sel.sum() / DENSITY < 25:
                    continue
                offset = float(np.median(SL[sel, axis]))
                found[axis].append((offset, sel.sum() / DENSITY))
                facade_fits.append(dict(axis="uv"[axis], sign=sign, offset=offset, area=float(sel.sum() / DENSITY),
                                        rms=float(np.sqrt(np.mean((SL[sel, axis] - offset) ** 2)))))
    osm_sides = 0
    for axis in (0, 1):  # sides without a mesh facade (party walls, occlusions): take them from OSM
        for value in (osmL.bounds[axis], osmL.bounds[axis + 2]):
            if not any(abs(value - o) < 1.5 for o, _ in found[axis]):
                found[axis].append((float(value), 0.0))
                osm_sides += 1
    ub, vb = (merge_breaks(found[axis], max(min_feature, .6)) for axis in (0, 1))
    if len(ub) < 2 or len(vb) < 2:
        raise ValueError("no rectilinear grid")

    # Height raster in the local frame (max z per cell).
    lo = SL[snear, :2].min(0)
    ij = ((SL[snear, :2] - lo) / CELL).astype(int)
    H = np.full(ij.max(0) + 1, -np.inf)
    np.maximum.at(H, (ij[:, 0], ij[:, 1]), SL[snear, 2])
    inside_osm = within(S, 0) & snear
    top = np.percentile(SL[inside_osm & (SN[:, 2] > .5), 2], 90)
    threshold = ground + .4 * (top - ground)

    def window(x0, x1, y0, y1):
        i0, i1 = int(np.ceil((x0 - lo[0]) / CELL)), int((x1 - lo[0]) / CELL)
        j0, j1 = int(np.ceil((y0 - lo[1]) / CELL)), int((y1 - lo[1]) / CELL)
        return H[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)]

    # ---- 2. roof planes ----------------------------------------------------------------------------
    roofm = within(S, 1.0) & (SN[:, 2] > .5) & (SL[:, 2] > threshold)
    RP, RNn = SL[roofm], SN[roofm]
    planes = []
    for n, dd, mask in ransac_planes(RP, RNn, rng, tol=.2, min_points=DENSITY * 6):
        slope, az = np.degrees(np.arccos(n[2])), np.degrees(np.arctan2(n[1], n[0]))
        snapped = round(az / 90) * 90
        p = dict(raw_slope=float(slope), raw_azimuth=float(az), area=float(mask.sum() / DENSITY), mask=mask)
        if slope < 3:
            slope, snapped, p["snap"] = 0.0, 0.0, "flat"
        elif abs(az - snapped) < 6:
            p["snap"] = "azimuth to frame"
        else:
            snapped, p["snap"] = az, "none"
        p.update(slope=float(slope), azimuth=float(snapped))
        planes.append(p)
    for i, a in enumerate(planes):  # symmetrise gable pairs
        for b in planes[i + 1:]:
            if a["slope"] and b["slope"] and abs(abs(a["azimuth"] - b["azimuth"]) - 180) < 1 \
                    and abs(a["raw_slope"] - b["raw_slope"]) < 2 and "pair" not in a and "pair" not in b:
                a["slope"] = b["slope"] = float((a["raw_slope"] * a["area"] + b["raw_slope"] * b["area"]) / (a["area"] + b["area"]))
                a["pair"] = b["pair"] = True
    for p in planes:  # z = c - g . (u, v)
        s, az = np.tan(np.radians(p["slope"])), np.radians(p["azimuth"])
        p["g"] = np.array([s * np.cos(az), s * np.sin(az)])
        pts = RP[p["mask"]]
        p["c"] = float(np.median(pts[:, 2] + pts[:, :2] @ p["g"]))
        p["rms"] = float(np.sqrt(np.mean((pts[:, 2] - (p["c"] - pts[:, :2] @ p["g"])) ** 2)))
    label = np.full(len(RP), -1)
    for i, p in enumerate(planes):
        label[p["mask"]] = i
    major = [i for i, p in enumerate(planes) if p["area"] >= 20 and p["slope"] < 45]
    if not major:
        raise ValueError("no roof plane")

    # ---- 3. cells -> volumes -----------------------------------------------------------------------
    allowed = osmL.buffer(1.5, join_style=2)
    cells = []
    for i in range(len(ub) - 1):
        for j in range(len(vb) - 1):
            cell = box(ub[i], vb[j], ub[i + 1], vb[j + 1])
            w = window(ub[i], ub[i + 1], vb[j], vb[j + 1])
            if w.size == 0 or (w > threshold).mean() < .6 or cell.intersection(allowed).area < .5 * cell.area:
                continue
            m = (RP[:, 0] > ub[i]) & (RP[:, 0] < ub[i + 1]) & (RP[:, 1] > vb[j]) & (RP[:, 1] < vb[j + 1])
            share = {k: float((label[m] == k).mean()) for k in major} if m.any() else {}
            cells.append(dict(i=i, j=j, box=cell, planes={k for k, s in share.items() if s > .15}))
    group = list(range(len(cells)))

    def find(x):
        while group[x] != x:
            x = group[x]
        return x

    for a in range(len(cells)):
        for b in range(a + 1, len(cells)):
            if abs(cells[a]["i"] - cells[b]["i"]) + abs(cells[a]["j"] - cells[b]["j"]) == 1 and cells[a]["planes"] & cells[b]["planes"]:
                group[find(a)] = find(b)
    volumes = []
    for g in sorted({find(k) for k in range(len(cells))}):
        members = [c for k, c in enumerate(cells) if find(k) == g]
        shape = unary_union([c["box"] for c in members])
        ids = sorted(set().union(*(c["planes"] for c in members)))
        if not ids or shape.geom_type != "Polygon":
            notes.append("a cell group without a roof plane or with a split footprint was skipped")
            continue
        volumes.append(dict(shape=shape, planes=ids))
    if not volumes:
        raise ValueError("no volume")

    def envelope(vol, uv):
        return np.min([planes[k]["c"] - np.asarray(uv) @ planes[k]["g"] for k in vol["planes"]], axis=0)

    def solid(vol):
        pieces, ids = [vol["shape"]], vol["planes"]
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                dg, dc = planes[ids[a]]["g"] - planes[ids[b]]["g"], planes[ids[a]]["c"] - planes[ids[b]]["c"]
                if np.linalg.norm(dg) < 1e-6:
                    continue
                p0, direction = dg * dc / (dg @ dg), np.array([-dg[1], dg[0]]) / np.linalg.norm(dg)
                line = LineString([p0 - 500 * direction, p0 + 500 * direction])
                pieces = [q for piece in pieces for q in split(piece, line).geoms]
        parts = []
        for piece in pieces:
            rp = np.array(piece.representative_point().coords[0])
            k = min(ids, key=lambda k: planes[k]["c"] - rp @ planes[k]["g"])
            parts.append((piece, lambda xy, k=k: planes[k]["c"] - np.asarray(xy) @ planes[k]["g"]))
        return prism(vol["shape"], None, bottom, parts)

    plan = dict(building=name, ground_z=ground, frame=dict(origin=origin.tolist(), U=U.tolist(), V=V.tolist(), theta_deg=theta),
                volumes=[], cuts=[], additions=[], balconies=[], rejected_protrusions=[], dropped_for_scale=[])
    footprint = unary_union([v["shape"] for v in volumes])
    if footprint.geom_type != "Polygon":
        raise ValueError("footprint in several parts")
    ok_weight = total_weight = 0.0
    for k, vol in enumerate(volumes):
        verts, faces = solid(vol)
        pts = RP[::7]
        pts = pts[shapely.contains_xy(vol["shape"], pts[:, 0], pts[:, 1])]
        resid = pts[:, 2] - envelope(vol, pts[:, :2]) if len(pts) else np.zeros(1)
        ok_weight += float((np.abs(resid) < .3).sum())
        total_weight += len(resid)
        plan["volumes"].append(dict(
            name=f"volume{k}", verts=world(verts).tolist(), faces=faces,
            footprint_local=np.array(vol["shape"].exterior.coords).round(3).tolist(),
            roof=[dict(slope_deg=planes[i]["slope"], azimuth_local_deg=planes[i]["azimuth"], raw_slope_deg=planes[i]["raw_slope"],
                       raw_azimuth_deg=planes[i]["raw_azimuth"], support_m2=planes[i]["area"], rms=planes[i]["rms"],
                       snap=planes[i]["snap"], symmetrised="pair" in planes[i]) for i in vol["planes"]],
            eaves_above_ground=float(envelope(vol, np.array(vol["shape"].exterior.coords)).min() - ground),
            ridge_above_ground=float(np.max(np.array(verts)[:, 2]) - ground),
            roof_residual=dict(median=float(np.median(resid)), p10=float(np.percentile(resid, 10)), p90=float(np.percentile(resid, 90)),
                               within_30cm=float((np.abs(resid) < .3).mean())), confidence="high"))

    # ---- 4. flat patches far from the envelope: recesses / raised boxes (uncertain) -------------------
    for i, p in enumerate(planes):
        if i in major or p["slope"] > 3 or p["area"] < 8:
            continue
        pts = RP[p["mask"]]
        centre = np.median(pts[:, :2], axis=0)
        vol = next((v for v in volumes if v["shape"].contains(Point(centre))), None)
        if vol is None:
            continue
        u0, u1 = np.percentile(pts[:, 0], [5, 95])
        v0, v1 = np.percentile(pts[:, 1], [5, 95])
        fill = len(pts) / DENSITY / ((u1 - u0) * (v1 - v0))
        corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
        gap = float(p["c"] - envelope(vol, centre[None])[0])
        item = dict(rect_local=[u0, u1, v0, v1], z_above_ground=p["c"] - ground, gap_to_roof=gap, support_m2=p["area"], rms=p["rms"],
                    rect_fill=float(fill), confidence="low" if fill < .6 else "medium")
        if abs(gap) <= 1:
            notes.append(f"flat roof patch of {p['area']:.0f} m2 within {abs(gap):.1f} m of the roof envelope ignored (roof noise)")
        elif min(u1 - u0, v1 - v0) < 2 * min_feature or abs(gap) < min_feature:
            plan["dropped_for_scale"].append(dict(kind="roof feature", **item))
        elif gap < 0:
            verts, faces = box_solid(u0, u1, v0, v1, p["c"], float(envelope(vol, corners).max() + 1))
            plan["cuts"].append(dict(name=f"roof_recess{i}", verts=world(verts).tolist(), faces=faces, **item))
        else:
            verts, faces = box_solid(u0, u1, v0, v1, float(envelope(vol, corners).min() - .2), p["c"])
            plan["additions"].append(dict(name=f"roof_box{i}", verts=world(verts).tolist(), faces=faces, **item))

    # ---- 5. balconies from facade relief (uncertain) --------------------------------------------------
    coords = np.array(footprint.exterior.coords)
    if not footprint.exterior.is_ccw:
        coords = coords[::-1]
    blobs = []
    for e, (a, b) in enumerate(zip(coords[:-1], coords[1:])):
        length = np.linalg.norm(b - a)
        if length < 3:
            continue
        along_dir, out_dir = (b - a) / length, np.array([(b - a)[1], -(b - a)[0]]) / length
        mid = (a + b) / 2
        vol = next((v for v in volumes if v["shape"].buffer(1e-6).contains(Point(mid - out_dir * .05))), None)
        if vol is None or not osmL.buffer(1.5).contains(Point(mid)) or osmL.buffer(-1.5).contains(Point(mid)):
            continue  # party walls and sides taken from OSM carry no facade relief
        wall_top = float(envelope(vol, np.array([a, b]) - out_dir * .05).min())
        rel = SL[:, :2] - a
        s, dist = rel @ along_dir, rel @ out_dir
        m = (s > 0) & (s < length) & (dist > -1) & (dist < 2.5) & (SL[:, 2] > ground + 2.5) & (SL[:, 2] < wall_top - .3)
        if m.sum() < 100:
            continue
        ia, iz = (s[m] / CELL).astype(int), ((SL[m, 2] - ground - 2.5) / CELL).astype(int)
        depth = np.full((iz.max() + 1, ia.max() + 1), np.nan)
        np.fmax.at(depth, (iz, ia), dist[m])
        lab, count = ndimage.label(np.nan_to_num(depth, nan=0) > .45)
        for k in range(1, count + 1):
            zz, aa = np.nonzero(lab == k)
            dvals = depth[zz, aa]
            if len(zz) * CELL * CELL < .75 or zz.min() == 0 or np.percentile(dvals, 80) > 2.0 or np.ptp(zz) * CELL < .5:
                continue
            blobs.append(dict(edge=e, a=a, along=along_dir, out=out_dir, s=[aa.min() * CELL, (aa.max() + 1) * CELL],
                              z=[zz.min() * CELL + 2.5, (zz.max() + 1) * CELL + 2.5], depth=float(np.percentile(dvals, 80)),
                              area=len(zz) * CELL * CELL))
    for e in sorted({b["edge"] for b in blobs}):
        mine = [b for b in blobs if b["edge"] == e]
        depth = float(np.median([b["depth"] for b in mine]))
        for key in ("s", "z"):  # shared column extents and row extents
            centres = np.array([np.mean(b[key]) for b in mine])
            for grp in clusters(centres, 1.2):
                lo_, hi_ = np.median([mine[k][key][0] for k in grp]), np.median([mine[k][key][1] for k in grp])
                for k in grp:
                    mine[k][key + "_reg"], mine[k][key + "_n"] = [float(lo_), float(hi_)], len(grp)
        for b in mine:
            a, al, out = b["a"], b["along"], b["out"]
            (s0, s1), (z0, z1) = b["s_reg"], b["z_reg"]
            base = [a + al * s0 - out * .05, a + al * s1 - out * .05, a + al * s1 + out * depth, a + al * s0 + out * depth]
            verts = [[*p, ground + z] for z in (z0, z1) for p in base]
            regular = b["s_n"] >= 2 and b["z_n"] >= 2 and s1 - s0 >= .75 and z1 - z0 >= .75
            item = dict(name=f"balcony_e{e}", verts=world(verts).tolist(), faces=BOX_FACES, edge=e, along=[s0, s1], z_above_ground=[z0, z1],
                        depth=depth, raw_along=b["s"], raw_z=b["z"], raw_depth=b["depth"], blob_area=b["area"],
                        confidence="medium" if regular else "low")
            if not regular:
                plan["rejected_protrusions"].append(item)
            elif min(depth, s1 - s0, z1 - z0) < min_feature:
                plan["dropped_for_scale"].append(dict(kind="balcony", **{k: v for k, v in item.items() if k not in ("verts", "faces")}))
            else:
                plan["balconies"].append(item)

    # ---- quality -------------------------------------------------------------------------------------
    iou = footprint.intersection(osmL).area / footprint.union(osmL).area
    plan["footprint"] = dict(area=footprint.area, osm_area=osmL.area, iou_with_osm=iou, hausdorff_to_osm=footprint.hausdorff_distance(osmL),
                             vertices=len(footprint.exterior.coords) - 1, sides_from_osm=osm_sides,
                             frame_minus_osm_deg=float(theta - np.degrees(np.arctan2(*np.diff(np.asarray(ring), axis=0)[0][::-1])) % 90))
    roof_ok = ok_weight / max(total_weight, 1)
    plan["quality"] = dict(iou_with_osm=iou, roof_within_30cm=roof_ok, accepted=bool(iou >= .7 and roof_ok >= .6))
    plan["facade_fits"], plan["notes"] = facade_fits, notes
    plan["footprint_world"] = world(np.c_[np.array(footprint.exterior.coords), np.full(len(footprint.exterior.coords), ground)]).tolist()
    return plan
