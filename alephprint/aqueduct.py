"""Aqueduct model from the unrolled mesh (see survey): a regular wall with a regular arcade cut by booleans.

Per OSM line, the mesh is unrolled to (distance along the line, height above terrain).
  wall    = swept rectangle following the measured centre line, thickness and top profile
  arches  = located where either face shows an opening: a void, a recess behind the wall face, or dark texture
            (the mesh often closes an arch on one side; the texture and the other face still show it)
  regular = Roman arcades are regular: one span for all arches, positions snapped to the local rhythm,
            crowns on one straight line (the channel has a constant gradient). Measured values drive the fit;
            no arch is placed where neither face shows evidence.
Scale rules: thickness is raised to the printable minimum; arches narrower than it, or leaving thinner piers, stay closed.
"""
import io
import json
import xml.etree.ElementTree as ET
from functools import partial

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from shapely.geometry import LineString
from shapely.ops import linemerge

from .capture import lonlat_to_enu, primitives, read_glb

RES = 0.25
H0, H1 = -1.0, 16.0
BAND = (1.0, 3.5)  # heights above ground where every arch is open


def survey(capture, out, log, progress):
    """Unroll the mesh along each OSM aqueduct line (historic=aqueduct) and analyse it: out/aqueduct.npz, empty if OSM has none."""
    found = {f"{k}/{name}": value for k, a in enumerate(unroll(capture, out, log, progress)) if a for name, value in a.items()}
    np.savez_compressed(out / "aqueduct.tmp.npz", **found)
    (out / "aqueduct.tmp.npz").replace(out / "aqueduct.npz")


def surveyed(out):
    """The lines with a wall in the mesh, as (number, analysis)."""
    with np.load(out / "aqueduct.npz") as saved:
        for k in sorted({int(key.split("/")[0]) for key in saved.files}):
            yield k, {key.split("/")[1]: saved[key] for key in saved.files if key.startswith(f"{k}/")}


def unroll(capture, out, log, progress):
    """Yield the analysis of each line, from samples of the mesh in the frame of the line."""
    root = ET.parse(capture / "map.osm").getroot()
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
    extras = json.loads((out / "extras.json").read_text())
    lines = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
        if tags.get("historic") == "aqueduct":
            ll = np.array([nodes[nd.get("ref")] for nd in way.iter("nd") if nd.get("ref") in nodes])
            e, n = lonlat_to_enu(ll[:, 0], ll[:, 1], extras["latitude"], extras["longitude"], extras["radius"])
            lines.append(LineString(np.stack((e, n), axis=1)))
    if not lines:
        return
    R = np.load(out / "rasters.npz")
    terrain, lo, cell = R["terrain"], R["lo"], float(R["cell"])
    gltf, blob = read_glb(capture / "mesh.glb")
    merged = linemerge(lines)
    merged = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]
    merged.sort(key=lambda g: g.bounds[0])
    zone = shapely.unary_union(merged).buffer(8)
    bx0, by0, bx1, by1 = zone.bounds
    rng = np.random.default_rng(0)

    points, colours, normals = [], [], []
    for mi, mname, pi, name, pos, uv, tri in primitives(gltf, blob, partial(progress, "Measuring the aqueduct")):
        if pos[:, 0].max() < bx0 or pos[:, 0].min() > bx1 or pos[:, 1].max() < by0 or pos[:, 1].min() > by1:
            continue
        c = pos[tri].mean(1)
        keep = shapely.contains_xy(zone, c[:, 0], c[:, 1])
        if not keep.any():
            continue
        tri = tri[keep]
        prim = gltf["meshes"][mi]["primitives"][pi]
        img = gltf["images"][gltf["textures"][gltf["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
        view = gltf["bufferViews"][img["bufferView"]]
        rgb = np.asarray(Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]].tobytes())).convert("RGB"))
        a, b, c3 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        normal = np.cross(b - a, c3 - a)
        area = 0.5 * np.linalg.norm(normal, axis=1)
        normal /= np.maximum(2 * area, 1e-12)[:, None]
        idx = np.repeat(np.arange(len(tri)), rng.poisson(area * 150))
        u, v = rng.random(len(idx)), rng.random(len(idx))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        w = np.stack((1 - u - v, u, v), 1)
        p = w[:, :1] * a[idx] + w[:, 1:2] * b[idx] + w[:, 2:] * c3[idx]
        t = w[:, :1] * uv[tri[idx, 0]] + w[:, 1:2] * uv[tri[idx, 1]] + w[:, 2:] * uv[tri[idx, 2]]
        px = np.clip((t[:, 0] * rgb.shape[1]).astype(int), 0, rgb.shape[1] - 1)
        py = np.clip((t[:, 1] * rgb.shape[0]).astype(int), 0, rgb.shape[0] - 1)
        points.append(p)
        colours.append(rgb[py, px])
        normals.append(normal[idx])
    if not points:
        return
    points, colours, normals = np.concatenate(points), np.concatenate(colours), np.concatenate(normals)

    for k, line in enumerate(merged):
        x, y, (bx0, by0, bx1, by1) = points[:, 0], points[:, 1], line.bounds
        mine = (x > bx0 - 16) & (x < bx1 + 16) & (y > by0 - 16) & (y < by1 + 16)  # with room to spare: 8 m are used
        pts, cols, nrm = points[mine], colours[mine], normals[mine]
        s = shapely.line_locate_point(line, shapely.points(pts[:, :2]))
        corners = np.array(line.coords)
        reached = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]  # length of the line up to each corner
        foot, ahead, back = (np.stack([np.interp(at, reached, values) for values in corners.T], axis=1) for at in (s, s + .5, s - .5))
        tangent = ahead - back
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
        left = np.stack((-tangent[:, 1], tangent[:, 0]), 1)
        d = ((pts[:, :2] - foot) * left).sum(1)
        near = (np.abs(d) < 8) & (s > 0) & (s < line.length)
        i, j = np.clip(((foot - lo) / cell).astype(int), 0, np.array(terrain.shape) - 1).T
        h = pts[:, 2] - terrain[i, j]
        side = (nrm[:, :2] * left).sum(1)  # >0: face looking left of the line
        log(f"aqueduct line {k}: length {line.length:.0f} m")
        yield analyse(line, s[near], d[near], h[near], side[near], cols[near].astype(float))


def median_smooth(values, window):
    """Running median ignoring NaN, then gaps filled from the nearest valid value."""
    n = len(values)
    out = np.array([np.nanmedian(values[max(0, i - window):i + window + 1]) if np.isfinite(values[max(0, i - window):i + window + 1]).any() else np.nan
                    for i in range(n)])
    ok = np.isfinite(out)
    return np.interp(np.arange(n), np.flatnonzero(ok), out[ok]) if ok.any() else out


def analyse(line, s, lat, h, side, rgb):
    """Wall profiles, silhouette and arch evidence of a line, from samples (distance along it, offset, height, facing, colour)."""
    green = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / (rgb.sum(1) + 1) > .04
    n, rows = int(line.length / RES) + 1, int((H1 - H0) / RES)
    col = np.clip((s / RES).astype(int), 0, n - 1)
    row = ((h - H0) / RES).astype(int)
    inrows = (row >= 0) & (row < rows)
    # Lateral position of the two faces, per column (masonry only, above the ground clutter).
    body = ~green & (h > 1.5) & (np.abs(lat) < 5)
    left, right = np.full(n, np.nan), np.full(n, np.nan)
    for arr, m in ((left, body & (side > .5)), (right, body & (side < -.5))):
        order = np.argsort(col[m])
        cs, ds = col[m][order], lat[m][order]
        starts = np.flatnonzero(np.r_[True, np.diff(cs) > 0])
        for a, b in zip(starts, np.r_[starts[1:], len(cs)]):
            if b - a >= 5:
                arr[cs[a]] = np.median(ds[a:b])
    w = int(6 / RES)
    left, right = median_smooth(left, w), median_smooth(right, w)
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return None
    centre, thick = (left + right) / 2, np.clip(left - right, 0.8, 6.0)
    # Silhouette from side faces close to the wall.
    close = ~green & (np.abs(side) > .5) & (np.abs(lat - centre[col]) < thick[col] / 2 + 1.0) & inrows
    mask = np.zeros((rows, n), bool)
    mask[row[close], col[close]] = True
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    lab, count = ndimage.label(mask)
    if not count:
        return None
    sizes = ndimage.sum(mask, lab, np.arange(1, count + 1)) * RES * RES
    mask = np.isin(lab, 1 + np.flatnonzero(sizes >= 15))
    has = mask.any(0)
    top_row = np.where(has, rows - 1 - np.argmax(mask[::-1], axis=0), 0)
    top = median_smooth(np.where(has, H0 + (top_row + 1) * RES, np.nan), int(2 / RES))
    hgrid = H0 + (np.arange(rows) + .5) * RES
    valid = (hgrid[:, None] < top[None, :] - .5) & (hgrid[:, None] > .4) & has[None, :]
    through = ~mask & valid
    # Evidence per face: no surface, surface recessed behind the wall face, or dark texture.
    lum = rgb.mean(1)
    evidence = np.zeros((rows, n), bool)
    for sign in (1, -1):
        plane = centre + sign * thick / 2
        behind = sign * (plane[col] - lat)  # > 0: inside the wall line
        m = (sign * side > .3) & (behind > -1.5) & (behind < thick[col] + 1.0) & inrows & ~green
        cnt, dep, lu = np.zeros((rows, n)), np.zeros((rows, n)), np.zeros((rows, n))
        np.add.at(cnt, (row[m], col[m]), 1)
        np.add.at(dep, (row[m], col[m]), behind[m])
        np.add.at(lu, (row[m], col[m]), lum[m])
        cover = cnt > 0
        dep, lu = dep / np.maximum(cnt, 1), lu / np.maximum(cnt, 1)
        flat = cover & (dep < .3)
        wall_lum = np.median(lu[flat]) if flat.any() else 255.0
        evidence |= ~cover | (cover & (dep > .5)) | (cover & (lu < .6 * wall_lum))
    evidence &= valid
    return dict(coords=np.array(line.coords), has=has, top=top, centre=centre, thick=thick, through=through, evidence=evidence)


def find_arches(a):
    """Arch candidates from the evidence of either face: centre, width, crown, and whether the mesh is open through."""
    band = slice(int((BAND[0] - H0) / RES), int((BAND[1] - H0) / RES))
    signal = ndimage.uniform_filter1d(a["evidence"][band].mean(0), 3)
    runs, n_runs = ndimage.label(signal > .5)
    arches, unclear = [], 0
    for q in range(1, n_runs + 1):
        cols = np.flatnonzero(runs == q)
        c0, c1 = cols[0], cols[-1]
        width = (c1 - c0 + 1) * RES
        if not 1.2 <= width <= 4.5:
            unclear += width > 4.5
            continue
        crown_row = band.stop
        while crown_row < len(a["evidence"]) - 1 and a["evidence"][crown_row, c0:c1 + 1].mean() > .35:
            crown_row += 1
        crown = float(H0 + crown_row * RES)
        mid = (c0 + c1) // 2
        if a["top"][mid] - crown < .5:  # not closed above: a gap or a buttress edge, not an arch
            unclear += 1
            continue
        arches.append(dict(s=float((c0 + c1 + 1) / 2 * RES), width=float(width), crown=crown,
                           through=bool(a["through"][band, c0:c1 + 1].mean() > .4)))
    return arches, unclear


def regularise(arches):
    """One span, positions snapped to the local rhythm. Returns the arches with the measured values kept alongside."""
    if len(arches) < 3:
        return arches, dict(groups=0)
    spans = [x["width"] for x in arches if x["through"]] or [x["width"] for x in arches]
    span = float(np.median(spans))
    s = np.array([x["s"] for x in arches])
    gaps = np.diff(s)
    pitch = float(np.median(gaps))
    pitch = float(np.median(gaps[(gaps > .7 * pitch) & (gaps < 1.3 * pitch)]))
    # Greedy groups of consecutive arches that follow one rhythm (a group ends where the rhythm breaks).
    groups, current = [], [0]
    for i in range(1, len(s)):
        trial = current + [i]
        idx = np.round((s[trial] - s[trial[0]]) / pitch)
        ok = len(set(idx)) == len(idx)
        if ok and len(trial) >= 3:
            fit = np.polyfit(idx, s[trial], 1)
            ok = np.abs(np.polyval(fit, idx) - s[trial]).max() <= .6 and abs(fit[0] - pitch) < .08 * pitch
        elif ok:
            ok = abs((s[i] - s[current[-1]]) / pitch - round((s[i] - s[current[-1]]) / pitch)) < .12
        if ok:
            current = trial
        else:
            groups.append(current)
            current = [i]
    groups.append(current)
    moved = []
    for g, members in enumerate(groups):
        idx = np.round((s[members] - s[members[0]]) / pitch)
        fit = np.polyfit(idx, s[members], 1) if len(members) >= 3 else None
        for i, j in zip(members, idx):
            x = arches[i]
            x.update(measured_s=x["s"], measured_width=x["width"], group=g, width=span)
            if fit is not None:
                x["s"] = float(np.polyval(fit, j))
                moved.append(abs(x["s"] - x["measured_s"]))
    return arches, dict(groups=len(groups), group_sizes=[len(g) for g in groups], pitch_m=pitch, span_m=span,
                        position_shift_median_m=float(np.median(moved)) if moved else 0.0, position_shift_max_m=float(np.max(moved)) if moved else 0.0)


def build(k, a, terrain, lo, cell, min_feature=0.0, bury=1.5):
    """Solids for line k from its analysis: walls and arch cutters (verts, faces), plus a report."""
    line, n = LineString(a["coords"]), len(a["has"])

    def frame(s):
        p = np.array(line.interpolate(s).coords[0])
        q0, q1 = np.array(line.interpolate(max(s - .5, 0)).coords[0]), np.array(line.interpolate(min(s + .5, line.length)).coords[0])
        t = (q1 - q0) / max(np.linalg.norm(q1 - q0), 1e-9)
        i, j = np.clip(((p - lo) / cell).astype(int), 0, np.array(terrain.shape) - 1)
        return p, t, np.array([-t[1], t[0]]), float(terrain[i, j])

    thick = np.maximum(a["thick"], min_feature)
    walls, covered = [], 0.0
    cols = np.flatnonzero(a["has"])
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > int(3 / RES)) + 1) if len(cols) else []
    for run in runs:
        if (run[-1] - run[0]) * RES < 4:
            continue
        stations = np.unique(np.r_[np.arange(run[0], run[-1], int(1 / RES)), run[-1]])
        verts = []
        for c in stations:
            p, t, nrm, z = frame((c + .5) * RES)
            for off in (a["centre"][c] + thick[c] / 2, a["centre"][c] - thick[c] / 2):
                x, y = p + nrm * off
                verts += [[x, y, z - bury], [x, y, z + max(a["top"][c], 1.0)]]
        faces = [[1, 3, 2, 0], [(len(stations) - 1) * 4 + q for q in (0, 2, 3, 1)]]
        for q in range(len(stations) - 1):
            b = 4 * q
            faces += [[b + 1, b + 5, b + 7, b + 3], [b, b + 2, b + 6, b + 4], [b, b + 4, b + 5, b + 1], [b + 2, b + 3, b + 7, b + 6]]
        walls.append(dict(verts=verts, faces=faces, s=[float(run[0] * RES), float(run[-1] * RES)]))
        covered += (run[-1] - run[0]) * RES

    arches, unclear = find_arches(a)
    arches, rhythm = regularise(arches)
    pitch = rhythm.get("pitch_m")
    if not pitch:  # too few arches for a rhythm: keep only those the mesh shows open on both faces
        unclear += sum(not x["through"] for x in arches)
        arches = [x for x in arches if x["through"]]
    if pitch:
        # An arch seen on one face only, with no neighbour within a pitch and a half, is not an arcade: leave it closed.
        pos = np.array([x["s"] for x in arches])
        lonely = [i for i, x in enumerate(arches) if not x["through"] and np.sort(np.abs(pos - x["s"]))[1] > 1.5 * pitch]
        unclear += len(lonely)
        arches = [x for i, x in enumerate(arches) if i not in lonely]
        # Where the rhythm leaves exactly one or two free places between two arches (a tree hides the wall), fill them.
        filled = []
        for x, y in zip(arches[:-1], arches[1:]):
            gap = (y["s"] - x["s"]) / pitch
            r = int(round(gap))
            if r in (2, 3) and abs(gap - r) < .2:
                for j in range(1, r):
                    filled.append(dict(s=x["s"] + (y["s"] - x["s"]) * j / r, width=x["width"], crown=(x["crown"] + y["crown"]) / 2, through=False, inferred=True))
        arches = sorted(arches + filled, key=lambda x: x["s"])
    # Crowns on one straight line in absolute height, fitted on the arches the mesh shows open on both faces.
    for x in arches:
        x["ground"] = frame(x["s"])[3]
        x["measured_crown"] = x["crown"]
    ref = [x for x in arches if x["through"]] or arches
    if len(ref) >= 4:
        ss, zz = np.array([x["s"] for x in ref]), np.array([x["ground"] + x["crown"] for x in ref])
        fit = np.polyfit(ss, zz, 1)
        keep = np.abs(np.polyval(fit, ss) - zz) < 2 * max(np.std(np.polyval(fit, ss) - zz), .2)
        fit = np.polyfit(ss[keep], zz[keep], 1)
        rhythm.update(crown_slope_percent=float(100 * fit[0]), crown_residual_rms_m=float(np.sqrt(np.mean((np.polyval(fit, ss[keep]) - zz[keep]) ** 2))))
        for x in arches:
            c = int(np.clip(x["s"] / RES, 0, n - 1))
            x["crown"] = float(min(np.polyval(fit, x["s"]) - x["ground"], a["top"][c] - .6))
    cutters, kept, closed, last_edge = [], [], 0, -1e9
    for x in arches:
        half = x["width"] / 2
        if x["width"] < min_feature or x["s"] - half - last_edge < max(min_feature, .4) or x["crown"] < half + .5:
            closed += 1
            continue
        last_edge = x["s"] + half
        p, t, nrm, z = frame(x["s"])
        c = int(np.clip(x["s"] / RES, 0, n - 1))
        spring = x["crown"] - half
        profile = [(-half, -.5)] + [(-half * np.cos(g), spring + half * np.sin(g)) for g in np.linspace(0, np.pi, 17)] + [(half, -.5)]
        m = len(profile)
        verts = []
        for off in (a["centre"][c] - thick[c] / 2 - 1.5, a["centre"][c] + thick[c] / 2 + 1.5):
            for ds, dh in profile:
                px, py = p + t * ds + nrm * off
                verts.append([px, py, z + dh])
        faces = [list(range(m)), list(range(2 * m - 1, m - 1, -1))] + [[q, m + q, m + (q + 1) % m, (q + 1) % m] for q in range(m)]
        cutters.append(dict(verts=verts, faces=faces))
        kept.append(dict(x, spring=float(spring)))
    report = dict(line=k, length_m=line.length, wall_m=covered, thickness_median_m=float(np.median(thick[a["has"]])) if a["has"].any() else None,
                  top_median_m=float(np.median(a["top"][a["has"]])) if a["has"].any() else None,
                  arches_cut=len(kept), open_in_mesh=sum(x["through"] for x in kept), from_one_face_or_texture=sum(not x["through"] and not x.get("inferred") for x in kept), from_rhythm_only=sum(bool(x.get("inferred")) for x in kept),
                  arches_left_closed=closed, unclear_openings=int(unclear), rhythm=rhythm)
    return dict(line=line, walls=walls, cutters=cutters, report=report)
