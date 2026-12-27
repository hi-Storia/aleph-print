"""Build the printable tiles from a print plan with the Manifold library.

Every solid of the plan (parts of a building, balconies, towers, aqueducts, bridges, trees) becomes a Manifold; the
booleans between them, the fusion into the terrain slab and the cut into tiles are all done by Manifold, which guarantees
closed, consistently oriented results. Each STL is then read back the way a slicer reads it (vertices merged by position)
and checked: every edge must belong to exactly two triangles, once in each direction.
"""
import json
import math
import re
import struct
import time
from collections import Counter, deque

import manifold3d as m3
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon, box

STL = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
CLEAN = 0.005  # mm: details smaller than this are removed before writing (single precision could not keep them apart)
FINE = 0.02    # mm: the same for the ground, an eighth of a layer: or its unevenness would make the files twice as large
GROW = 3e-4    # relative growth of each part (3 microns per 10 mm from its centre) so that touching parts overlap
THREAD = 0.05  # mm: half the side of what joins two solids that touch only along an edge, too thin to be seen
CUBE = np.stack(np.meshgrid((-1, 1), (-1, 1), (-1, 1)), -1).reshape(-1, 3)


def orient(tris):
    """Make the triangle windings consistent across shared edges; None if the mesh is not a closed 2-manifold."""
    edges = {}
    for t, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(u, v), max(u, v)), []).append((t, u < v))
    if any(len(e) != 2 for e in edges.values()):
        return None
    neighbours = [[] for _ in tris]
    for (t1, d1), (t2, d2) in edges.values():
        neighbours[t1].append((t2, d1 == d2))  # same direction on the shared edge means one of the two is flipped
        neighbours[t2].append((t1, d1 == d2))
    flip = np.zeros(len(tris), bool)
    seen = np.zeros(len(tris), bool)
    for start in range(len(tris)):
        if seen[start]:
            continue
        seen[start] = True
        queue = deque([start])
        while queue:
            t = queue.popleft()
            for other, differs in neighbours[t]:
                if not seen[other]:
                    seen[other] = True
                    flip[other] = flip[t] ^ differs
                    queue.append(other)
    out = np.array(tris)
    out[flip] = out[flip][:, ::-1]
    return out


def manifold(verts, tris):
    for order in (tris, tris[:, ::-1]):
        man = m3.Manifold(m3.Mesh64(vert_properties=np.ascontiguousarray(verts, np.float64), tri_verts=np.ascontiguousarray(order, np.uint64)))
        if man.status() == m3.Error.NoError and man.volume() > 0:
            return man
    return None


def from_polygons(item):
    """Manifold (metres) from a plan solid given as vertices and polygonal faces; None if it is not closed."""
    verts = np.asarray(item["verts"], np.float64)
    uniq, inv = np.unique(np.round(verts, 5), axis=0, return_inverse=True)
    tris = [(inv[f[0]], inv[f[i]], inv[f[i + 1]]) for f in item["faces"] for i in range(1, len(f) - 1)]
    tris = [t for t in tris if len(set(t)) == 3]
    tris = orient(tris) if tris else None
    return None if tris is None else manifold(uniq, tris)


def prism(item):
    """Manifold (metres) over the rings of a polygon, from a flat bottom up to the plane z = c + gx x + gy y.

    The top is lifted onto the plane, not cut by it: the walls of parts side by side keep exactly the same corners, and fuse.
    """
    c, gx, gy = item["plane"]

    def lift(corners):
        x, y, z = corners.T
        return np.stack((x, y, np.where(z > 0, c + gx * x + gy * y, item["bottom"])), 1)
    return m3.CrossSection([np.array(ring) for ring in item["rings"]], m3.FillRule.EvenOdd).extrude(1).warp_batch(lift)


def tree(t):
    """Manifold (metres) of a trunk, with its crown if it has one: a cone that widens upwards, under half an ellipsoid."""
    trunk = m3.Manifold.cylinder(t["z1"] - t["z0"], t["radius_bottom"], t["radius"], 10).translate([0, 0, t["z0"]])
    if "crown" in t:
        c, turn = t["crown"], np.linspace(0, math.pi / 2, 7)
        dome = np.stack((c["radius"] * np.cos(turn), c["z1"] + (c["z2"] - c["z1"]) * np.sin(turn)), 1)
        dome[-1, 0] = 0
        trunk += m3.CrossSection([np.concatenate(([[0, c["z0"]]], dome))]).revolve(20)
    return trunk.translate([t["x"], t["y"], 0])


def slab(top, xs, ys, bottom):
    """Closed solid under a grid of corner heights with a flat bottom (mm)."""
    n, m = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack((X.ravel(), Y.ravel(), np.asarray(top, np.float64).ravel()), 1)
    idx = np.arange(n * m).reshape(n, m)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = [np.stack((a, b, c), 1), np.stack((a, c, d), 1)]
    ring = np.concatenate((idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]))  # counter-clockwise seen from above
    r, b0 = len(ring), n * m
    q = np.arange(r)
    nxt = (q + 1) % r
    tris += [np.stack((ring[nxt], ring[q], b0 + q), 1), np.stack((ring[nxt], b0 + q, b0 + nxt), 1), np.stack((np.full(r, b0 + r), b0 + nxt, b0 + q), 1)]
    verts = np.concatenate((verts, np.stack((verts[ring, 0], verts[ring, 1], np.full(r, bottom)), 1), [[np.mean(xs), np.mean(ys), bottom]]))
    solid = manifold(verts, np.concatenate(tris))
    return solid and solid.simplify(FINE)


def corner(values):
    n, m = values.shape
    out = np.full((n + 1, m + 1), -np.inf)
    for di in (0, 1):
        for dj in (0, 1):
            out[di:n + di, dj:m + dj] = np.maximum(out[di:n + di, dj:m + dj], values)
    return out


def weld_short_edges(verts, tris, limit):
    """Merge the vertices that single precision cannot tell apart and the ends of every edge shorter than limit, then drop collapsed
    triangles and coincident back-to-back pairs: the two faces of a fin or a slit without thickness."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    verts, tris = np.asarray(verts, np.float64), np.asarray(tris, np.int64)
    n = len(verts)
    _, first, same = np.unique(verts.astype(np.float32), axis=0, return_index=True, return_inverse=True)
    alike = np.column_stack((np.arange(n), first[same]))
    for _ in range(8):
        e = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
        short = np.concatenate((e[np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1) < limit], alike[alike[:, 0] != alike[:, 1]]))
        if not len(short):
            break
        alike = alike[:0]
        count, label = connected_components(coo_matrix((np.ones(len(short)), (short[:, 0], short[:, 1])), (n, n)), directed=False)
        keep = np.full(count, n)
        np.minimum.at(keep, label, np.arange(n))  # each cluster keeps the position of its first vertex: nothing new is invented
        tris = keep[label][tris]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
        key = np.sort(tris, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        tris = tris[counts[inverse] % 2 == 1]
    used, inv = np.unique(tris, return_inverse=True)
    return verts[used], inv.reshape(-1, 3)


def contacts(verts, tris):
    """The ends of the edges that more than two triangles share, once the vertices are merged by position as a slicer does."""
    uniq, inv = np.unique(verts.astype(np.float32), axis=0, return_inverse=True)
    tris = inv[tris]
    edges, count = np.unique(np.sort(np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1), axis=0, return_counts=True)
    return uniq[edges[count > 2]].astype(np.float64)


def write_stl(path, verts, tris):
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-20)[:, None]
    record = np.zeros(len(tris), STL)
    record["n"], record["v"] = normal, np.stack((a, b, c), 1)
    with open(path, "wb") as f:
        f.write(b"Aleph recon print tile".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(record.tobytes())


def read_stl(path):
    """The corners of every triangle (n x 3 x 3), in mm."""
    return np.fromfile(path, STL, offset=84)["v"]


def check_stl(path):
    """Read the STL back as a slicer does and count what would make it non-manifold."""
    uniq, inv = np.unique(read_stl(path).reshape(-1, 3), axis=0, return_inverse=True)
    tri = inv.reshape(-1, 3)
    half = np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    counts = np.unique(np.sort(half, axis=1), axis=0, return_counts=True)[1]
    a, b, c = (uniq[tri[:, i]].astype(np.float64) for i in range(3))
    return dict(triangles=int(len(tri)), open_edges=int((counts == 1).sum()), overshared_edges=int((counts > 2).sum()),
                misoriented_edges=int((np.unique(half, axis=0, return_counts=True)[1] > 1).sum()),
                collapsed_triangles=int(((tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])).sum()),
                zero_area_triangles=int((0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-12).sum()),
                volume_cm3=round(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6) / 1000, 1), size_mm=np.ptp(uniq, axis=0).round(2).tolist())


def fuse(folder, log, progress):
    """Build and check the STL tiles of a print folder; return the report (also written to build.json)."""
    (folder / "build.json").unlink(missing_ok=True)  # the folder counts as finished only when the new report is written
    plan = json.loads((folder / "plan.json").read_text())
    F = np.load(folder / "fields.npz")
    S = plan["summary"]
    k = S["mm_per_m"]
    ex0, ey0, ex1, ey1 = plan["extent"]
    base = plan["base_bottom"]
    cell, lo = float(F["cell"]), F["lo"]
    t0 = time.time()
    issues = []

    def say(*a):
        log(f"[{time.time() - t0:5.1f}s]", *a)

    outline = MultiPolygon([Polygon(ring) for ring in plan["outline"]]) if plan["outline"] else None  # of a drawn area

    # ---- parts (metres) -----------------------------------------------------------------------------------------------
    progress("Building the solids")
    parts, kinds = [], Counter()

    def solids(name, items):
        made = [from_polygons(item) for item in items]
        if None in made:
            issues.append(dict(id=name, issue="solid not closed: left out"))
        return [man for man in made if man is not None]
    for s in plan["solids"]:
        man = m3.Manifold.batch_boolean([prism(item) for item in s["parts"]], m3.OpType.Add)
        if man.is_empty():
            issues.append(dict(id=s["id"], issue="no valid solid: left out"))
            continue
        # The balconies come after the parts are one solid (asking if it is empty computed it: Manifold is lazy). Their cuts in
        # a wall would keep it from matching exactly the wall of the next part.
        parts.append(m3.Manifold.batch_boolean([man, *map(prism, s["balconies"]), *solids(s["id"], s["towers"])], m3.OpType.Add))
        kinds[s["kind"]] += 1
    before = len(parts)
    for s in plan["structures"]:
        parts.append(m3.Manifold.batch_boolean(solids(s["id"], s["parts"]), m3.OpType.Add))
        kinds[s["kind"]] += 1
    structures = slice(before, len(parts))
    parts += map(tree, plan["trunks"])
    kinds["trunk"] = len(plan["trunks"])
    say("parts", len(parts), dict(kinds), "issues", len(issues))

    # Metres -> model millimetres (origin at the south-west corner, bottom of the base at z = 0), slightly grown.
    ready = []
    for man in parts:
        man = man.translate([-ex0, -ey0, -base]).scale(k)
        b = man.bounding_box()
        c = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2]
        man = man.translate([-c[0], -c[1], -c[2]]).scale(1 + GROW).translate(c)
        # At large scales the buried foot of a part is deeper than the base: the bottom of the model stays flat.
        ready.append((man.trim_by_plane([0, 0, 1], 0) if man.bounding_box()[2] < 0 else man, b))

    # ---- one height field: terrain + raw relief --------------------------------------------------------------------
    step = int(F["field_step"])

    def heights(field):
        """The model mm of a field at the corners of its cells; coarser for small prints, with the highest cell of each block."""
        if step > 1:
            n_, m_ = (np.array(field.shape) // step) * step
            field = field[:n_, :m_].reshape(n_ // step, step, m_ // step, step).max(axis=(1, 3))
        return (corner(field) - base) * k
    H = F["terrain"].astype(float)
    level = np.full(H.shape, -np.inf)
    if plan["water"]:
        # The water is cut in the land along its shores, down to its level. So each goes on a little beyond them, and the land is
        # always higher: where the two surfaces were the same, the cut would keep all their triangles.
        water, size = F["water"], 2 * (math.ceil(S["min_feature_m"] / cell) + 2 * step) + 1
        land, level = (ndimage.maximum_filter(np.where(cells, H, -np.inf), size) for cells in (~water, water))
        land = np.where(np.isfinite(land), np.maximum(land, H + .05), H + 1)
        H, level = np.where(water, land, H), np.where(water, H, level)
    mask = F["relief_mask"]
    H[mask] = np.maximum(H[mask], F["relief_top"][mask])
    hcell = cell * step
    HC = heights(H)
    zmax = float(HC.max()) + 200

    # ---- what is cut in the ground: one prism per layer of ways, one for the water, and the heights they go down to (model mm) --------
    def prism_of(polygons):
        contours = []
        for poly in polygons:
            for ring_xy, ccw in [(poly["exterior"], True)] + [(h, False) for h in poly["holes"]]:
                r = (np.asarray(ring_xy, np.float64)[:-1] - (ex0, ey0)) * k
                area2 = float((r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]).sum())
                contours.append(r if (area2 > 0) == ccw else r[::-1])
        section = m3.CrossSection(contours, m3.FillRule.Positive)
        return section.extrude(zmax + 20).translate([0, 0, -5]), section.area() / 100
    level, cuts = heights(level), []
    for layer in plan["ways"]:
        if layer["polygons"]:
            band, cm2 = prism_of(layer["polygons"])
            cuts.append((band, np.maximum(HC - layer["depth_m"] * k, level)))  # on a low quay, no deeper than the water
            say(f"{layer['layer']}: depth {layer['depth_m'] * k:.2f} mm, area {cm2:.1f} cm2")
    if plan["water"]:
        band, cm2 = prism_of(plan["water"])
        cuts.append((band, np.maximum(level, -9)))
        say(f"water: area {cm2:.1f} cm2")

    # ---- tiles ------------------------------------------------------------------------------------------------------
    report = dict(parts=len(parts), kinds=dict(kinds), issues=issues, tiles=[])
    min_mm = S["min_feature_m"] * k
    if outline is not None:
        shape = shapely.transform(outline, lambda xy: (xy - (ex0, ey0)) * k)
        rings = [np.array(g.exterior.coords)[:-1] for g in shape.geoms]
        border = m3.CrossSection(rings, m3.FillRule.EvenOdd).extrude(zmax + 10).translate([0, 0, -5])
    for number, tile in enumerate(plan["tiles"]):
        progress("Fusing and checking the pieces", number, len(plan["tiles"]))
        (tx0, tx1), (ty0, ty1) = tile["x"], tile["y"]
        xs = np.unique(np.r_[tx0, lo[0] + hcell * np.arange(math.ceil((tx0 - lo[0]) / hcell + 1e-6), math.floor((tx1 - lo[0]) / hcell - 1e-6) + 1), tx1])
        ys = np.unique(np.r_[ty0, lo[1] + hcell * np.arange(math.ceil((ty0 - lo[1]) / hcell + 1e-6), math.floor((ty1 - lo[1]) / hcell - 1e-6) + 1), ty1])
        ii = np.clip(np.round((xs - lo[0]) / hcell).astype(int), 0, HC.shape[0] - 1)
        jj = np.clip(np.round((ys - lo[1]) / hcell).astype(int), 0, HC.shape[1] - 1)
        body = slab(HC[np.ix_(ii, jj)], (xs - ex0) * k, (ys - ey0) * k, 0.0)
        assert body is not None, "the terrain slab must be a valid solid"
        x0, x1, y0, y1 = (tx0 - ex0) * k, (tx1 - ex0) * k, (ty0 - ey0) * k, (ty1 - ey0) * k
        for band, lowered in cuts:
            # Engrave: remove what lies above the lowered terrain inside the bands (crisp edges, depth follows the slope).
            body = body - (band - slab(lowered[np.ix_(ii, jj)], (xs - ex0) * k, (ys - ey0) * k, -10.0))
        cutter = m3.Manifold.cube([x1 - x0, y1 - y0, zmax + 10]).translate([x0, y0, -5])
        if outline is not None:
            cutter = cutter ^ border
        # A part cut by the border of the piece is checked on its own: what is left on this side must be printable.
        # Fragments whose footprint is nowhere as wide as the minimum feature (thin corners of a building that
        # belongs to the next piece) are left out, so a split model is not the whole model sawn blindly.
        here, slivers = [], []
        for man, b in ready:
            if not (b[3] > x0 and b[0] < x1 and b[4] > y0 and b[1] < y1):
                continue
            if b[0] >= x0 and b[3] <= x1 and b[1] >= y0 and b[4] <= y1 and (outline is None or shape.contains(box(b[0], b[1], b[3], b[4]))):
                here.append(man)
                continue
            for piece in (man ^ cutter).decompose():
                if piece.project().offset(-min_mm / 2, m3.JoinType.Round).is_empty():
                    slivers.append(piece)
                else:
                    here.append(piece)
        fused = m3.Manifold.batch_boolean([body] + here, m3.OpType.Add) if here else body

        def goes_on(solid):  # in another piece, as the deck of a bridge does
            b = solid.bounding_box()
            beyond = b[0] < x0 + CLEAN and tx0 > ex0, b[3] > x1 - CLEAN and tx1 < ex1, b[1] < y0 + CLEAN and ty0 > ey0, b[4] > y1 - CLEAN and ty1 < ey1
            return any(beyond) and any(not (solid ^ man).is_empty() for man, _ in ready[structures])
        # Whatever does not hang together with the base would be printed in mid-air: only what stands on the plate is kept (one solid,
        # or more where the border of a drawn area cuts the piece in two), and the stretch of a bridge that hangs between the pieces
        # beside: it is printed on supports and glued to them.
        standing, floating = [], []
        for solid in sorted((fused ^ cutter).decompose(), key=lambda s: -s.volume()):
            if solid.bounding_box()[2] < CLEAN:
                standing.append(solid)
            # A void closed on all sides has a negative volume: left out it is filled, and nothing is removed. What has no volume at all
            # is a film between two surfaces that nearly coincide.
            elif solid.volume() > CLEAN:
                (standing if goes_on(solid) else floating).append(solid)

        def where(solid):  # in the millimetres of the piece
            b = solid.bounding_box()
            return dict(x=round((b[0] + b[3]) / 2 - x0, 1), y=round((b[1] + b[4]) / 2 - y0, 1), z=[round(b[2], 2), round(b[5], 2)],
                        size=[round(b[3] - b[0], 2), round(b[4] - b[1], 2)], mm3=round(solid.volume(), 2))
        result = standing[0] if len(standing) == 1 else m3.Manifold.batch_boolean(standing, m3.OpType.Add)
        for _ in range(5):
            progress("Fusing and checking the pieces", number, len(plan["tiles"]))  # a long step: a chance to stop it here too
            mesh = result.translate([-x0, -y0, 0]).simplify(CLEAN).to_mesh64()
            # Intersection curves leave edges far shorter than single precision can represent: weld them while still in doubles.
            verts, tris = weld_short_edges(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), CLEAN)
            touching = contacts(verts, tris)
            if not len(touching):
                break
            # Where the model touches itself along an edge only, a thread around that edge makes it one solid.
            threads = [m3.Manifold.hull_points(np.concatenate([end + THREAD * CUBE for end in edge]) + [x0, y0, 0]) for edge in touching]
            result = m3.Manifold.batch_boolean([result, *threads], m3.OpType.Add) ^ cutter
        final = manifold(verts, tris)
        path = folder / f"{tile['name']}.tmp"
        write_stl(path, verts.astype(np.float32), tris)
        info = dict(name=tile["name"], parts_fused=len(here), valid_solid_after_weld=final is not None, **check_stl(path),
                    thin_fragments_removed=len(slivers), floating_parts_removed=len(floating),
                    removed=[dict(where(s), why="thin") for s in slivers] + [dict(where(s), why="floating") for s in floating])
        report["tiles"].append(info)
        say(info)
    progress("Fusing and checking the pieces", len(plan["tiles"]), len(plan["tiles"]))
    # The previous model stays until the new one is complete. With another bed its pieces were others: none may stay among the new.
    names = [tile["name"] for tile in plan["tiles"]]
    for name in names:
        (folder / f"{name}.tmp").replace(folder / f"{name}.stl")
    for old in folder.iterdir():
        if re.fullmatch(r"tile_r\d+_c\d+\.(stl|tmp)|preview\.html", old.name) and old.stem not in names:
            old.unlink()
    # Where the material goes: the flat base, the terrain relief above it, and everything standing on the terrain.
    area_cm2, terrain = (ex1 - ex0) * (ey1 - ey0) * k * k / 100, F["terrain"]
    if outline is not None:
        east, north = np.meshgrid(*(lo[i] + np.arange(terrain.shape[i]) * cell for i in (0, 1)), indexing="ij")
        area_cm2, terrain = shape.area / 100, terrain[shapely.contains_xy(outline, east, north)]
    total = sum(t["volume_cm3"] for t in report["tiles"])
    flat = area_cm2 * S["params"]["base_mm"] / 10
    ground = float(((terrain - base) * k).mean()) / 10 * area_cm2
    report["material"] = dict(total_cm3=round(total, 1), flat_base_cm3=round(flat, 1), terrain_relief_cm3=round(ground - flat, 1),
                              buildings_and_features_cm3=round(total - ground, 1), terrain_relief_mm=round(float(np.ptp(terrain)) * k, 1))
    say("material (solid, before infill):", report["material"])
    report["seconds"] = time.time() - t0
    (folder / "build.json").write_text(json.dumps(report, indent=1))
    say(Counter(i["issue"] for i in issues))
    return report
