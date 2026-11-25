"""Plan a 3D-printable model of the whole capture: print_<tag>/plan.json + fields.npz (built by fuse.py).

Everything is derived from three print parameters: model width (mm), nozzle (mm), bed (mm).
  scale        = width / real width of the area
  min feature  = 2 nozzle widths, converted to metres: smaller details are dropped, not approximated
  tiles        = fewest equal tiles that fit the bed

Layers: terrain slab (flat bottom), buildings (hybrid reconstruction, or OSM footprint + mesh height when the
reconstruction is rejected), raw relief kept from the mesh (aqueduct, unmapped structures), tree trunks.
"""
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from . import aqueduct as aq_model
from .capture import lonlat_to_enu, osm_buildings
from .reconstruct import build_plan, prism
from .stepped import stepped_roof


def option(default, help, choices=None):
    return field(default=default, metadata=dict(help=help, choices=choices))


@dataclass
class Params:
    """Print parameters; the metadata describes each one to the command line (and to any other interface)."""
    width_mm: float = option(640.0, "printed width of the whole model (east-west)")
    nozzle: float = option(0.4, "nozzle diameter in mm")
    bed: str = option("340x320", "printer bed in mm")
    base_mm: float = option(1.6, "minimum thickness of the base: what is left under the lowest point of the surface, engravings included")
    split: str = option("auto", "auto: tiles that fit the bed; none: one STL of the whole model, to be cut in the slicer (connectors, dovetails)", ("auto", "none"))
    margin_mm: float = option(5.0, "free margin on the bed")
    trees: str = option("trunks", "trees as trunks, or left out", ("trunks", "none"))
    trunk_flare_mm: float = option(0.2, "trunks are cones: this much wider at the ground than at the top, in mm of diameter (0 = cylinders)")
    roads_mm: float = option(0.32, "engrave carriageways this deep in the print (0 = off; use a multiple of the layer height, e.g. 0.32)")
    paths_mm: float = option(0.16, "engrave footpaths, cycleways, steps and pedestrian areas this deep (0 = off, e.g. 0.16)")
    sidewalks_mm: float = option(0.0, "engrave the sidewalks mapped in OSM this deep (0 = off, e.g. 0.16)")
    road_widths: str = option("", "override widths in metres, e.g. residential=5,footway=1.5,sidewalk=1.2")
    only: str = option("", "debug: comma-separated OSM ids")
    reuse: bool = option(False, "reuse the buildings of the previous run with these parameters")


def make_plan(capture, out, p, log=print):
    """Write the print plan for the capture into out/print_<tag>/ and return that folder."""
    osm_path = capture / "map.osm"
    R = np.load(out / "rasters.npz")
    dsm, terrain, green, lo, CELL = R["dsm"], R["terrain"], R["green"], R["lo"], float(R["cell"])
    extras = json.loads((out / "extras.json").read_text())
    scene = np.load(out / "scene.npz")
    P, T = scene["P"], scene["T"]
    ndsm = dsm - terrain
    shape = np.array(dsm.shape)

    # ---- print parameters -> scale, level of detail, tiles ---------------------------------------------
    TRIM = 2.0  # ragged crop edge of the mesh
    x0, y0 = lo + TRIM
    x1, y1 = lo + (shape - 1) * CELL - TRIM
    mm_per_m = p.width_mm / (x1 - x0)
    min_feature = 2 * p.nozzle / mm_per_m
    detail = p.nozzle / mm_per_m
    size_mm = np.array([x1 - x0, y1 - y0]) * mm_per_m
    bed = np.array([float(v) for v in p.bed.split("x")]) - 2 * p.margin_mm
    best = None
    for bx, by in (bed, bed[::-1]):
        nx, ny = math.ceil(size_mm[0] / bx - 1e-9), math.ceil(size_mm[1] / by - 1e-9)
        if best is None or nx * ny < best[0] * best[1]:
            best = (nx, ny)
    nx, ny = best if p.split == "auto" else (1, 1)
    tiles = [dict(name=f"tile_r{j + 1}_c{i + 1}" if p.split == "auto" else "model", x=[x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx],
                  y=[y0 + (y1 - y0) * j / ny, y0 + (y1 - y0) * (j + 1) / ny]) for j in range(ny) for i in range(nx)]
    engrave = dict(roads=p.roads_mm, paths=p.paths_mm, sidewalks=p.sidewalks_mm)
    # The base keeps its minimum thickness under the deepest engraving at the lowest point of the terrain.
    base_bottom = float(terrain.min() - (p.base_mm + max(engrave.values())) / mm_per_m)
    base_tag = f"{p.width_mm:g}mm_n{p.nozzle:g}"
    tag = base_tag + ("_ways" + "_".join(f"{n[0]}{v:g}" for n, v in engrave.items() if v > 0) if any(engrave.values()) else "") \
        + ("_whole" if p.split == "none" else "")
    folder = out / f"print_{tag}"
    log("folder:", folder.name)
    log(f"scale 1:{1000 / mm_per_m:.0f}  ({mm_per_m:.3f} mm per metre); model {size_mm[0]:.0f} x {size_mm[1]:.0f} mm; "
          f"{nx} x {ny} tiles of {size_mm[0] / nx:.0f} x {size_mm[1] / ny:.0f} mm; min feature {min_feature:.2f} m ({2 * p.nozzle:.1f} mm)")
    if p.split == "none" and (best != (1, 1)):
        log(f"not split: the model is larger than the bed ({p.bed} mm) and must be cut in the slicer; automatic tiling would use {best[0]} x {best[1]}")


    def cells(points):
        ij = ((np.asarray(points) - lo) / CELL).astype(int)
        return np.clip(ij[:, 0], 0, shape[0] - 1), np.clip(ij[:, 1], 0, shape[1] - 1)


    def rasterize(poly):
        """Boolean window mask of a polygon on the raster: (slices, mask)."""
        bx0, by0, bx1, by1 = poly.bounds
        i0, j0 = np.maximum(((np.array([bx0, by0]) - lo) / CELL).astype(int), 0)
        i1, j1 = np.minimum(((np.array([bx1, by1]) - lo) / CELL).astype(int) + 2, shape)
        if i1 <= i0 or j1 <= j0:
            return None, None
        gx, gy = np.meshgrid(lo[0] + (np.arange(i0, i1) + .5) * CELL, lo[1] + (np.arange(j0, j1) + .5) * CELL, indexing="ij")
        return (slice(i0, i1), slice(j0, j1)), shapely.contains_xy(poly, gx, gy)


    REGULAR_MIN = 0.65  # share of the roof within 0.5 m of the regular model needed to accept it
    dsm_smooth = ndimage.median_filter(dsm, size=3)


    def sample_scene(xy):
        i, j = np.clip(((xy - lo) / CELL).astype(int), 0, shape - 1).transpose(2, 0, 1)
        return dsm_smooth[i, j], green[i, j]


    # ---- buildings ------------------------------------------------------------------------------------
    area_box = box(x0, y0, x1, y1)
    buildings = [b for b in osm_buildings(extras, osm_path) if "building" in b["tags"]]
    if p.only:
        buildings = [b for b in buildings if b["id"] in p.only.split(",")]
    centroids = P[T].mean(1)
    # --reuse: building reconstructions depend only on width and nozzle, so any run with the same two can provide them.
    plans = [path for path in out.glob(f"print_{base_tag}*/plan.json") if path.parent.name[len(f"print_{base_tag}"):][:1] in ("", "_")]
    plans.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    reusable = next((path for path in plans if p.only == json.loads(path.read_text())["summary"]["params"]["only"]), None) if p.reuse else None
    previous = json.loads(reusable.read_text()) if reusable else None
    if previous is not None:
        old_solids = {s["id"]: s for s in previous["solids"]}
        old_report = {r["id"]: r for r in previous["report"] if r["mode"] != "skipped"}
    solids, report, roofs, building_mask = [], [], {}, np.zeros(shape, bool)
    for done, b in enumerate(buildings):
        log(f"buildings {done}/{len(buildings)}")
        poly = Polygon(b["ring"], b["holes"]).buffer(0)
        if poly.geom_type != "Polygon" or poly.is_empty:
            report.append(dict(id=b["id"], mode="skipped", reason="invalid OSM polygon"))
            continue
        if poly.intersection(area_box).area < .3 * poly.area:
            report.append(dict(id=b["id"], mode="skipped", reason="mostly outside the area"))
            continue
        sl, mask = rasterize(poly)
        if sl is None or mask.sum() < 8:
            report.append(dict(id=b["id"], mode="skipped", reason="too small"))
            continue
        building_mask[sl] |= ndimage.binary_dilation(mask, iterations=int(1.5 / CELL))
        inner = ndimage.binary_erosion(mask, iterations=2)
        inner = inner if inner.sum() >= 8 else mask
        height = float(np.median(ndsm[sl][inner]))
        ground, low = float(np.median(terrain[sl][mask])), float(terrain[sl][mask].min())
        short = min(np.linalg.norm(np.diff(np.array(poly.minimum_rotated_rectangle.exterior.coords)[:3], axis=0), axis=1))
        entry = dict(id=b["id"], area=poly.area, height=height)
        if height < 2.5:
            report.append(dict(**entry, mode="skipped", reason="no relief in the mesh (under 2.5 m)"))
            continue
        if short < min_feature or height < min_feature:
            report.append(dict(**entry, mode="skipped", reason="smaller than the printable feature"))
            continue
        bottom = low - 1.0
        reason = None
        if previous is not None:  # reuse the reconstruction verdicts; the cheap fallback below is recomputed
            if b["id"] not in old_report:
                continue
            if old_report[b["id"]]["mode"] == "hybrid":
                solids.append(old_solids[b["id"]])
                report.append(old_report[b["id"]])
                continue
            reason = old_report[b["id"]]["reason"]
        try:
            if reason is not None:
                raise ValueError(reason)
            bx0, by0, bx1, by1 = poly.buffer(6).bounds
            sel = (centroids[:, 0] > bx0) & (centroids[:, 0] < bx1) & (centroids[:, 1] > by0) & (centroids[:, 1] < by1)
            used, inv = np.unique(T[sel], return_inverse=True)
            plan = build_plan(P[used], inv.reshape(-1, 3), b["ring"], b["holes"], ground=ground, bottom=bottom, min_feature=min_feature, name=b["id"])
            if not plan["quality"]["accepted"]:
                reason = f"rejected: IoU {plan['quality']['iou_with_osm']:.2f}, roof within 30 cm {plan['quality']['roof_within_30cm']:.2f}"
        except Exception as error:  # the fallback below is the designed answer to any failure
            reason = reason or f"failed: {error}"
        if reason is None:
            solids.append(dict(id=b["id"], kind="hybrid", volumes=[dict(verts=v["verts"], faces=v["faces"]) for v in plan["volumes"]],
                               cuts=[dict(verts=c["verts"], faces=c["faces"]) for c in plan["cuts"]],
                               additions=[dict(verts=c["verts"], faces=c["faces"]) for c in plan["additions"] + plan["balconies"]]))
            report.append(dict(**entry, mode="hybrid", **plan["quality"], volumes=len(plan["volumes"]), roof_planes=sum(len(v["roof"]) for v in plan["volumes"]),
                               balconies=len(plan["balconies"]), roof_features=len(plan["cuts"]) + len(plan["additions"]),
                               dropped_for_scale=len(plan["dropped_for_scale"]), sides_from_osm=plan["footprint"]["sides_from_osm"]))
        else:
            # Fallback: clean vertical walls from the OSM footprint, roof heights straight from the mesh (no fitted planes).
            # Near the footprint edge the mesh already slopes to the ground (leaning walls, ~1 m misregistration):
            # trust only roof cells well inside the footprint and extend them out to the wall line.
            roofish = mask & (green[sl] <= .5) & (ndsm[sl] > max(2.5, .25 * height))
            clear = ndimage.binary_erosion(roofish, iterations=int(1.5 / CELL))
            clear = clear if clear.sum() >= 8 else roofish if roofish.sum() >= 8 else mask
            nearest = ndimage.distance_transform_edt(~clear, return_distances=False, return_indices=True)
            roof = np.maximum(ndimage.median_filter(dsm[sl], size=5)[tuple(nearest)], ground + 2)
            top = float(np.median(dsm[sl][inner]))
            tall, _ = prism(poly, lambda xy: np.full(len(xy), float(roof.max() + 5)), bottom)
            verts, faces = prism(poly, lambda xy: np.full(len(xy), top), bottom)
            roofs[f"roof_{len(solids)}"] = roof
            spare = dict(window=[int(sl[0].start), int(sl[1].start)], bottom=bottom, cutter=dict(verts=tall, faces=faces), block=dict(verts=verts, faces=faces))
            # First choice: regular roof by parts (flat, single slope, gable, hip); the raw mesh roof stays as the spare.
            try:
                regular = stepped_roof(poly, sample_scene, ground, bottom, height, min_feature)
            except Exception as error:
                regular = None
                reason += f"; regular roof failed: {error}"
            spread = float(np.percentile(dsm[sl][inner], 90) - np.percentile(dsm[sl][inner], 10))
            if regular is not None and regular["quality"] >= REGULAR_MIN:
                solids.append(dict(id=b["id"], kind="regular_roof", volumes=regular["volumes"], cuts=[], additions=[], **spare))
                report.append(dict(**entry, mode="regular_roof", reason=reason, roof_within_50cm=regular["quality"], roof_median_abs_m=regular["median_abs_m"],
                                   parts=regular["parts"]))
            else:
                solids.append(dict(id=b["id"], kind="mesh_roof", volumes=[dict(verts=verts, faces=faces)], cuts=[], additions=[], **spare))
                report.append(dict(**entry, mode="mesh_roof", reason=reason, roof_spread_p10_p90=spread,
                                   regular_roof_within_50cm=None if regular is None else regular["quality"]))

    # ---- raw relief kept from the mesh: aqueduct and unmapped structures -----------------------------------
    log("relief, ways and trees ...")
    root = ET.parse(osm_path).getroot()
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
    aqueduct = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
        if tags.get("historic") == "aqueduct":
            ll = np.array([nodes[nd.get("ref")] for nd in way.iter("nd") if nd.get("ref") in nodes])
            e, n = lonlat_to_enu(ll[:, 0], ll[:, 1], extras["latitude"], extras["longitude"], extras["radius"])
            aqueduct.append(LineString(np.stack((e, n), axis=1)))
    aq_mask = np.zeros(shape, bool)
    if aqueduct:
        sl, m = rasterize(unary_union(aqueduct).buffer(4).intersection(area_box.buffer(5)))
        if sl is not None:
            aq_mask[sl] = m
    top_surface = ndimage.median_filter(dsm, size=3)
    # Built relief has smooth tops, canopies are rough (many dark trees fail the colour test): keep smooth cores
    # and regrow them by 2 m inside the candidates, so that edges of structures are not lost.
    rough = ndimage.uniform_filter(np.abs(dsm - ndimage.gaussian_filter(dsm, 2)), size=5)
    candidates = (ndsm > 2) & ~building_mask
    core = ndimage.binary_opening(candidates & (green <= .5) & (rough <= .25), structure=np.ones((3, 3)))
    lab, count = ndimage.label(core)
    sizes = ndimage.sum(core, lab, np.arange(1, count + 1)) * CELL * CELL
    core = np.isin(lab, 1 + np.flatnonzero(sizes >= 20))
    relief = ndimage.binary_dilation(core, iterations=int(2 / CELL), mask=candidates & (green <= .5))
    lab, count = ndimage.label(relief)
    sizes = ndimage.sum(relief, lab, np.arange(1, count + 1)) * CELL * CELL
    # Smooth-topped trees (umbrella pines) pass the roughness test: drop components that are partly green as a whole.
    greenish = ndimage.mean(green, lab, np.arange(1, count + 1)) >= .15
    keep = np.isin(lab, 1 + np.flatnonzero((sizes >= max(30, (3 * min_feature) ** 2)) & ~greenish))
    canopy = np.isin(lab, 1 + np.flatnonzero(greenish))
    # The aqueduct is modelled apart (aqueduct.py): a regular wall with the arches measured in the mesh as boolean cutters.
    # Lines that cannot be modelled stay as raw relief.
    aqueduct_solids, aqueduct_report, modelled = [], [], np.zeros(shape, bool)
    for k in range(len(aqueduct)):
        if not (out / "aqueduct" / f"line{k}.npz").exists():
            continue
        built = aq_model.build(out / "aqueduct", k, terrain, lo, CELL, min_feature=min_feature)
        if built is None or not built["walls"]:
            continue
        aqueduct_solids.append(dict(line=k, walls=[dict(verts=w["verts"], faces=w["faces"]) for w in built["walls"]], cutters=built["cutters"]))
        aqueduct_report.append(built["report"])
        sl, m = rasterize(built["analysis"]["line"].buffer(5).intersection(area_box.buffer(5)))
        if sl is not None:
            modelled[sl] |= m
    aq = aq_mask & ~modelled & (ndsm > 1) & (green <= .6) & ~building_mask
    relief_mask = (keep & ~modelled) | aq
    if min_feature > 0:  # drop what is thinner than the printable feature
        k = max(1, int(round(min_feature / CELL)))
        if k > 1:
            relief_mask = ndimage.binary_opening(relief_mask, structure=np.ones((k, k))) | (aq & (k <= 4))
    for _ in range(10):  # no cells touching only by a corner (keeps the solid manifold)
        a, b_, c, d = relief_mask[:-1, :-1], relief_mask[1:, :-1], relief_mask[:-1, 1:], relief_mask[1:, 1:]
        bad = (a & d & ~b_ & ~c) | (b_ & c & ~a & ~d)
        if not bad.any():
            break
        i, j = np.nonzero(bad)
        relief_mask[i, j] = relief_mask[i + 1, j] = relief_mask[i, j + 1] = relief_mask[i + 1, j + 1] = True
    lab2, count2 = ndimage.label(relief_mask)
    relief_stats = dict(components=int(count2), area_m2=float(relief_mask.sum() * CELL * CELL), aqueduct_area_m2=float((relief_mask & aq_mask).sum() * CELL * CELL),
                        unmapped_area_m2=float((relief_mask & ~aq_mask).sum() * CELL * CELL))

    # ---- ways from OSM: bands to engrave in the terrain, in three layers with their own depth ------------------------
    # roads     = carriageways (highway = secondary ... service)
    # paths     = footpaths, cycleways, steps, pedestrian streets and squares
    # sidewalks = footways tagged footway=sidewalk (only those drawn in OSM; sidewalks noted as a tag on a road are not drawn)
    # Widths are assumed from the class unless OSM gives width or lanes; a band is never narrower than the printable feature.
    WAY_WIDTH = dict(motorway=12, trunk=10, primary=9, secondary=8, tertiary=7, residential=6, unclassified=6, living_street=6, service=4,
                     pedestrian=4, cycleway=2.5, footway=2, path=2, track=2.5, steps=2, sidewalk=1.5)
    for item in filter(None, p.road_widths.split(",")):
        name, value = item.split("=")
        WAY_WIDTH[name.strip()] = float(value)
    LAYER_OF = dict(pedestrian="paths", cycleway="paths", footway="paths", path="paths", track="paths", steps="paths", sidewalk="sidewalks")
    ways, way_stats = [], {}
    if any(engrave.values()):
        bands = dict(roads=[], paths=[], sidewalks=[])
        counts = dict(roads={}, paths={}, sidewalks={})
        for way in root.iter("way"):
            tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
            kind = tags.get("highway")
            if kind == "footway" and tags.get("footway") == "sidewalk":
                kind = "sidewalk"
            if kind not in WAY_WIDTH or tags.get("tunnel") in ("yes", "building_passage") or tags.get("footway") == "crossing":
                continue
            layer = LAYER_OF.get(kind, "roads")
            if engrave[layer] <= 0:
                continue
            ll = np.array([nodes[nd.get("ref")] for nd in way.iter("nd") if nd.get("ref") in nodes])
            if len(ll) < 2:
                continue
            e, n = lonlat_to_enu(ll[:, 0], ll[:, 1], extras["latitude"], extras["longitude"], extras["radius"])
            xy = np.stack((e, n), axis=1)
            if tags.get("area") == "yes" and len(xy) >= 4 and np.allclose(xy[0], xy[-1]):
                band = Polygon(xy).buffer(0)
            else:
                try:
                    width = float(tags["width"])
                except (KeyError, ValueError):
                    width = float(tags["lanes"]) * 3.2 if layer == "roads" and tags.get("lanes", "").isdigit() else WAY_WIDTH[kind]
                band = LineString(xy).buffer(max(width, min_feature) / 2, cap_style="round", join_style="round")
            if band.intersects(area_box):
                bands[layer].append(band)
                counts[layer][kind] = counts[layer].get(kind, 0) + 1
        footprints = unary_union([Polygon(b["ring"], b["holes"]).buffer(0).buffer(.5) for b in buildings])
        # Layers may overlap: where they do, the deeper cut wins. They are not trimmed against each other, because bands
        # that only touch along a border would leave zero-thickness walls.
        for layer in sorted(bands, key=lambda name: -engrave[name]):
            if not bands[layer]:
                continue
            net = unary_union(bands[layer]).intersection(area_box.buffer(2)).difference(footprints).buffer(-.05).buffer(.05).simplify(.1)
            polys = [g for g in getattr(net, "geoms", [net]) if g.geom_type == "Polygon" and g.area > max(4.0, min_feature ** 2)]
            ways.append(dict(layer=layer, depth_m=engrave[layer] / mm_per_m, polygons=[dict(exterior=np.array(g.exterior.coords).tolist(),
                                                                                           holes=[np.array(h.coords).tolist() for h in g.interiors]) for g in polys]))
            way_stats[layer] = dict(depth_mm=engrave[layer], ways=counts[layer], area_m2=float(sum(g.area for g in polys)))

    # ---- trees -> trunks -----------------------------------------------------------------------------------
    trunks = []
    if p.trees == "trunks":
        diameter_mm = max(2.0, 5 * p.nozzle)
        spacing = max(5.0, 2.5 * diameter_mm / mm_per_m)
        smooth = ndimage.gaussian_filter(ndsm, sigma=1 / CELL)
        tree = (ndsm > 3) & ~building_mask & ~modelled & ~ndimage.binary_dilation(relief_mask, iterations=2) & ((green > .5) | (rough > .25) | canopy)
        tree = ndimage.binary_opening(tree, structure=np.ones((5, 5)))
        peaks = (ndimage.maximum_filter(smooth, size=int(spacing / CELL) | 1) == smooth) & tree
        for i, j in zip(*np.nonzero(peaks)):
            x, y = lo + (np.array([i, j]) + .5) * CELL
            h = float(smooth[i, j])
            if not (x0 + 1 < x < x1 - 1 and y0 + 1 < y < y1 - 1) or .55 * h * mm_per_m < 2.0:
                continue
            # A cone, wider at the ground where a touch breaks a cylinder; the buried metre continues the same slope.
            ground, top = float(terrain[i, j]), float(terrain[i, j] + .55 * h)
            radius, flare = diameter_mm / mm_per_m / 2, p.trunk_flare_mm / mm_per_m / 2
            trunks.append(dict(x=float(x), y=float(y), z0=ground - 1, z1=top, radius=float(radius),
                               radius_bottom=float(radius + flare * (top - ground + 1) / (top - ground)), tree_height=h))

    # ---- fields for fuse.py ------------------------------------------------------------------------------
    step = int(np.clip(round(detail / CELL), 1, 8))  # height-field step in raster cells: about one nozzle width, 0.5 m at best
    folder.mkdir(exist_ok=True)
    (folder / "build.json").unlink(missing_ok=True)  # not a finished model any more: the process may be killed at any point from here
    np.savez_compressed(folder / "fields.npz", terrain=terrain, relief_mask=relief_mask, relief_top=top_surface, field_step=step, lo=lo, cell=CELL, **roofs)
    modes = {m: sum(r["mode"] == m for r in report) for m in ("hybrid", "regular_roof", "mesh_roof", "skipped")}
    summary = dict(params=asdict(p), scale=1000 / mm_per_m, mm_per_m=mm_per_m, min_feature_m=min_feature, model_mm=size_mm.tolist(), tiles_x=nx, tiles_y=ny,
                   tile_mm=[size_mm[0] / nx, size_mm[1] / ny], buildings=modes, balconies=sum(r.get("balconies", 0) for r in report),
                   roof_features=sum(r.get("roof_features", 0) for r in report), dropped_for_scale=sum(r.get("dropped_for_scale", 0) for r in report),
                   trunks=len(trunks), aqueduct=aqueduct_report, ways=way_stats, trunk_diameter_mm=max(2.0, 5 * p.nozzle), relief=relief_stats, height_field_step_m=step * CELL,
                   terrain_relief_m=float(terrain.max() - terrain.min()))
    (folder / "plan.tmp").write_text(json.dumps(dict(summary=summary, extent=[x0, y0, x1, y1], base_bottom=base_bottom, tiles=tiles, solids=solids,
                                                      trunks=trunks, report=report, aqueduct=aqueduct_solids, ways=ways)))
    (folder / "plan.tmp").replace(folder / "plan.json")
    (folder / "buildings_report.json").write_text(json.dumps(report, indent=1))
    log(json.dumps({k: v for k, v in summary.items() if k != "params"}, indent=1))
    for r in report:
        if r["mode"] != "hybrid":
            log(f"  {r['id']:>18} {r['mode']:8s} {r.get('reason', '')}")
    return folder
