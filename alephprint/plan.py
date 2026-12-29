"""Plan a 3D-printable model of the whole capture: print_<tag>/plan.json + fields.npz (built by fuse.py).

Everything is derived from three print parameters: model width (mm), nozzle (mm), bed (mm).
  scale        = width / real width of the area
  min feature  = 2 nozzle widths, converted to metres: smaller details are dropped, not approximated
  tiles        = fewest tiles that fit the bed: equal, but for the cuts that move aside to spare a bridge

Layers: terrain slab (flat bottom) with the water cut in it (water.py), buildings (buildings.py), aqueducts and bridges (structures.py), trees.
"""
import json
import math
from dataclasses import asdict
from functools import partial
from itertools import compress

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from . import bridges, structures, towers
from .aqueduct import WIDE
from .buildings import flush, mapped, on_deck, onto_mesh, unmapped
from .capture import Map, footprints, outline, width
from .roof import spread
from .scene import TALLEST, Scene
from .terrain import LOWEST, indoor, on_ground, planes

MAX_SPAN = 20  # mm that a printer lays in the air between two supports
VEHICLE = 5.0  # m, no vehicle is higher
RISE = 0.5  # m over the ground from which something low can be a structure
FLUSH = 0.3  # the share of its surroundings, as high as it is, from which it is ground: around a roof there is a step everywhere
LAYER_OF = dict(pedestrian="paths", cycleway="paths", footway="paths", path="paths", track="paths", steps="paths", sidewalk="sidewalks")  # the others are roads


def at_least(mask, cells):
    """The connected areas of a mask that have that many cells."""
    label = ndimage.label(mask)[0]
    return mask & (np.bincount(label.ravel()) >= cells)[label]


def rings(polygons):
    """Polygons as plan.json holds them."""
    return [dict(exterior=np.array(g.exterior.coords).tolist(), holes=[np.array(h.coords).tolist() for h in g.interiors]) for g in polygons]


def breadth(tags, kind, widths):
    """The width in metres of a way of OSM of some kind: its own, that of its lanes, or the usual one."""
    lanes = tags.get("lanes", "")
    return width(tags, int(lanes) * 3.2 if kind not in LAYER_OF and lanes.isdecimal() else widths[kind])


def streets(osm, scene, widths):
    """The cells on the open streets of OSM: all of them, and those where vehicles pass."""
    found = np.zeros((2, *scene.heights.shape), bool)
    for tags, _, xy in osm.ways.values():
        kind = tags.get("highway")
        if kind in widths and len(xy) > 1 and tags.get("area") != "yes" and tags.get("footway") not in ("sidewalk", "crossing") and on_ground(tags) and not indoor(tags):
            window, inside = scene.window(LineString(xy).buffer(breadth(tags, kind, widths) / 2))
            found[(slice(None), *window)] |= np.array([inside, inside & (kind not in LAYER_OF)])
    return found


def divide(low, high, n, most, through):
    """The borders of n pieces along a side: equal ones, unless a cut goes through less of the bridges a little aside, where no piece
    is longer than most. A metre of bridge is worth moving it by ten. through: the metres of bridge at a place."""
    even, room = [low + (high - low) * i / n for i in range(n + 1)], (most - (high - low) / n) / (2 if n > 2 else 1)
    steps = sorted(range(-int(room), int(room) + 1), key=abs)
    return [even[0], *(at + min(steps, key=lambda step: through(at + step) + abs(step) / 10) for at in even[1:-1]), even[-1]]


def crowns(tree, height, room, cell, trunk, progress):
    """Where crowns fill the cells of trees: (i, j, height, radius) of each, in metres; room is the distance from the
    nearest wall, trunk the radius of the trunks.

    The first ones stand where the trees are widest, the next ones in what is still free, until nothing is left that is one
    and a half times as wide as a trunk. The canopy is irregular: a crown goes a little beyond the nearest edge of it, but not
    into a wall, so that the roofs stay as they are.
    """
    free, found = tree.copy(), []
    while True:
        progress("Adding roads and trees")
        depth = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * cell
        widest = (depth >= 1.5 * trunk) & (depth == ndimage.maximum_filter(depth, size=int(3 * trunk / cell) | 1))
        if not widest.any():
            return found
        for i, j in zip(*np.nonzero(widest)):
            if not free[i, j]:
                continue  # taken by the crown before
            n = int(1.3 * depth[i, j] / cell) + 1
            window = tuple(slice(max(at - n, 0), min(at + n + 1, size)) for at, size in zip((i, j), tree.shape))
            east, north = np.ogrid[window]
            away = np.hypot(east - i, north - j) * cell
            h = float(height[window][(away <= depth[i, j] / 2) & tree[window]].max())
            radius = min(1.3 * float(depth[i, j]), float(room[i, j]), trunk + .45 * h)  # wider, it would not stand on its own while it is printed
            found.append((i, j, h, radius))
            free[window] &= away > radius


def make_plan(capture, out, p, log, progress):
    """Write the print plan for the capture into out/print_<tag>/ and return that folder."""
    progress("Rebuilding the buildings")
    scene = Scene(out)
    dsm, terrain, green, regular, lo, CELL = scene.heights, scene.terrain, scene.green, scene.regular, scene.lo, scene.cell
    extras = json.loads((out / "extras.json").read_text())
    osm = Map(extras, capture / "map.osm")
    known = footprints(osm)
    outlines = onto_mesh(np.array(list(known.values()), dtype=object), scene)
    towers.let_down(scene, WIDE, outlines)
    ndsm = np.where(scene.water | ~scene.shown, 0, dsm - terrain)  # boats and waves are not printed, nor what the mesh does not show
    shape = np.array(dsm.shape)

    # ---- print parameters -> scale, level of detail, tiles ---------------------------------------------
    TRIM = 2.0  # ragged crop edge of the mesh
    x0, y0 = lo + TRIM
    x1, y1 = lo + (shape - 1) * CELL - TRIM
    mm_per_m = p.width_mm / (x1 - x0)
    min_feature = 2 * p.nozzle / mm_per_m
    detail = p.nozzle / mm_per_m
    size_mm = np.array([x1 - x0, y1 - y0]) * mm_per_m
    best = None
    for bx, by in (p.plate, p.plate[::-1]):
        nx, ny = math.ceil(size_mm[0] / bx - 1e-9), math.ceil(size_mm[1] / by - 1e-9)
        if best is None or nx * ny < best[0] * best[1]:
            best, longest = (nx, ny), np.array([bx, by]) / mm_per_m
    nx, ny = best if p.split == "auto" else (1, 1)
    measured, pylons, raised = structures.surveyed(out)
    below = shapely.union_all([bridges.footprint(one["sides"]) for one in measured if one["z"] is not None])
    spared = below.union(shapely.union_all([LineString(pylon[:, :2]).buffer(10) for pylon in pylons]))  # cut, a pylon would lose what leans over the border
    east = divide(x0, x1, nx, longest[0], lambda at: LineString([(at, y0), (at, y1)]).intersection(spared).length)
    north = divide(y0, y1, ny, longest[1], lambda at: LineString([(x0, at), (x1, at)]).intersection(spared).length)
    tiles = [dict(name=f"tile_r{j + 1}_c{i + 1}" if p.split == "auto" else "model", x=east[i:i + 2], y=north[j:j + 2]) for j in range(ny) for i in range(nx)]
    tile_mm = [float(np.diff(side).max() * mm_per_m) for side in (east, north)]
    # The captured area: the whole rectangle, or the drawn polygon. There is no mesh beyond it, so the model ends there.
    area = box(x0, y0, x1, y1)
    ring = outline(capture, extras)
    if ring is not None:
        area = area.intersection(Polygon(ring).buffer(-TRIM, join_style="mitre"))
        tiles = [t for t in tiles if box(t["x"][0], t["y"][0], t["x"][1], t["y"][1]).intersection(area).area > min_feature ** 2]
        if not tiles:
            raise ValueError("the captured area is too narrow to print")
    engrave = dict(roads=p.roads_mm, paths=p.paths_mm, sidewalks=p.sidewalks_mm)
    # The base keeps its minimum thickness under the deepest engraving at the lowest point of the terrain.
    base_bottom = float((terrain - scene.raised).min() - (p.base_mm + max(engrave.values())) / mm_per_m)
    base_tag = f"{p.width_mm:g}mm_n{p.nozzle:g}"
    tag = base_tag + ("_ways" + "_".join(f"{n[0]}{v:g}" for n, v in engrave.items() if v > 0) if any(engrave.values()) else "") \
        + ("_crowns" if p.trees == "crowns" else "") + ("_whole" if p.split == "none" else "")
    folder = out / f"print_{tag}"
    log("folder:", folder.name)
    log(f"scale 1:{1000 / mm_per_m:.0f}  ({mm_per_m:.3f} mm per metre); model {size_mm[0]:.0f} x {size_mm[1]:.0f} mm; "
          f"{nx} x {ny} tiles of up to {tile_mm[0]:.0f} x {tile_mm[1]:.0f} mm; min feature {min_feature:.2f} m ({2 * p.nozzle:.1f} mm)")
    if p.split == "none" and (best != (1, 1)):
        log(f"not split: the model is larger than the bed ({p.bed} mm) and must be cut in the slicer; automatic tiling would use {best[0]} x {best[1]}")

    # ---- buildings ------------------------------------------------------------------------------------
    outlines = structures.beside(measured, outlines, scene, LOWEST)
    lone = towers.lone(osm.places, outlines, scene, min_feature)
    known, outlines = known | lone, np.append(outlines, list(lone.values()))
    near = area.buffer(.5)  # the border is cut later, across the solids
    hidden = structures.hidden(measured, outlines, scene).buffer(-.5)
    reach = near.difference(hidden)
    here = {name: outline for name, outline in zip(known, outlines) if outline.intersects(area) and (not p.only or name in p.only.split(","))}
    decks = {list(known)[k]: deck for k, deck in structures.carried(measured, outlines, scene, LOWEST).items()}
    solids, report, building_mask = mapped({name: outline for name, outline in here.items() if name not in decks}, scene, reach, min_feature, progress)
    above, above_report, covered = mapped({name: outline for name, outline in here.items() if name in decks}, scene, near, min_feature, progress, decks)
    for solid in above:
        solid["parts"] = on_deck(solid["parts"], decks[solid["id"]], hidden)
    solids, report, building_mask = solids + [solid for solid in above if solid["parts"]], report + above_report, building_mask | covered

    # ---- where something rises that OSM does not have -------------------------------------------------------
    progress("Rebuilding what OSM does not have")
    # Aqueducts and bridges are modelled apart (structures.py): walls, decks, piers and pylons.
    built, built_report, supports, ground = [], [], [], []
    borders = shapely.union_all([area.boundary, *(box(t["x"][0], t["y"][0], t["x"][1], t["y"][1]).boundary for t in tiles)])
    for k, one in enumerate(measured):
        kind, middle = "aqueduct" if one["z"] is None else "bridge", one["sides"].mean(axis=0)
        parts, covered, spans = structures.build(one, min_feature, MAX_SPAN / mm_per_m)
        if not parts:
            continue  # smaller than the printable feature
        built.append(dict(id=f"{kind} {k}", kind=kind, parts=parts))
        openings = [round((last - first) * structures.CELL * mm_per_m, 1) for first, last in spans]
        built_report.append(dict(kind=kind, length_m=len(middle) * structures.CELL, height_m=float(one["shape"].bounds[3] - one["ground"].min()), openings_mm=openings))
        # An opening cut by the border of a piece has only one side to rest on, until the pieces are joined.
        supports += [mm for mm, (first, last) in zip(openings, spans) if mm > MAX_SPAN or LineString(middle[first:last + 1]).intersects(borders)]
        ground.append(covered)
    thickness = max(2.0, 5 * p.nozzle) / mm_per_m
    for k, pylon in enumerate(pylons):
        built.append(dict(id=f"pylon {k}", kind="pylon", parts=[bridges.cone(pylon, thickness / 2, min_feature / 2)]))
        ground.append(LineString(pylon[:, :2]).buffer(thickness / 2))
    modelled = np.zeros(shape, bool)
    if built:
        window, inside = scene.window(shapely.union_all(ground).buffer(2).intersection(area.buffer(5)))
        modelled[window] = inside

    def means(label, *values):
        """The cells of each piece, and the means of some values on them."""
        size = np.bincount(label.ravel())
        return size, *(np.bincount(label.ravel(), one.ravel()) / np.maximum(size, 1) for one in values)

    def structures_in(cells, regular, height, least):
        """Which of the cells where something stands, that high, can be structures of at least so many square metres."""
        # What is built is regular, most crowns are not: keep the cores that are, and regrow them by 2 m, so that the edges of structures are not
        # lost. The crowns that are left are told from roofs one by one (buildings.py).
        core = at_least(ndimage.binary_opening(cells & regular, structure=np.ones((3, 3))), least / 1.5 / CELL ** 2)
        rises = ndimage.binary_dilation(core, iterations=int(2 / CELL), mask=cells)
        pieces, _ = ndimage.label(rises)
        level = rises & (ndimage.maximum_filter(dsm, 3) - ndimage.minimum_filter(dsm, 3) < 2)
        levels = np.where(spread(pieces, level) == pieces, spread(ndimage.label(level)[0], level), 0)
        smallest = max(least, (3 * min_feature) ** 2) / CELL ** 2  # cells of a structure worth printing
        rises = at_least(rises, smallest) & ~modelled
        # What stands on an open street is a vehicle, or the mesh itself, that fills the narrow ones in the shade of their houses. A roof over
        # the street, or a house where the map is some metres off, is made of planes, not at the foot of known walls, and higher than vehicles.
        foot = ndimage.maximum_filter(np.where(building_mask, dsm, -np.inf), int(4 / CELL) + 1) > dsm + 2
        size, street, lane, even, foot, high = means(levels, *streets(osm, scene, p.widths), plane, foot, height)
        rises &= ~((levels > 0) & ((street >= .5) & ((even < .6) | (foot >= .5) | (lane >= .5) & (high < VEHICLE)) & (size >= 20 / CELL ** 2))[levels])
        # A band of cables along the houses, or the roof over an entrance, hangs too. Not a wide thing: that is a filling station.
        narrow = np.zeros(levels.shape, int)
        for k, window in enumerate(ndimage.find_objects(levels), 1):
            if window and size[k] >= 20 / CELL ** 2:
                part = rises[window] & (levels[window] == k)
                narrow[window] += k * (part & ~ndimage.binary_opening(part, np.ones((int(WIDE / CELL),) * 2)))
        size, hung = means(narrow, towers.hanging(scene, narrow > 0, scene.terrain, 4))
        rises &= ~((narrow > 0) & ((size >= 20 / CELL ** 2) & (hung > .4))[narrow])
        return at_least(rises, smallest)

    def footprints_of(solids):
        return [shapely.union_all([Polygon(part["rings"][0], part["rings"][1:]) for part in solid["parts"]]) for solid in solids]

    # What proves to be a building is modelled like the others, what proves to be a tree goes with the trees.
    gone, plane = {entry["id"] for entry in report if entry.get("absent")}, planes(dsm, CELL)
    others = [outline for name, outline in zip(known, outlines) if name not in gone]
    rises = structures_in((ndsm > LOWEST) & ~building_mask & (green <= .5), regular, ndsm, 30)
    more, more_report, covered, leafy = unmapped(rises, others, scene, reach, min_feature, partial(progress, "Rebuilding what OSM does not have"))
    solids, report, building_mask = solids + more, report + more_report, building_mask | covered

    progress("Rebuilding low roofs and terraces")
    # So are low roofs and terraces, that until now are rises in the ground (terrain.py), but not lawns, nor what goes on as high beside them:
    # that is ground, and stays a rise, as does what is wide and made of planes. The rest is cars, bushes and heaps, and is not printed.
    low = (scene.raised > RISE) & ~modelled
    if low.any():
        scene.terrain, (stands, goes_on) = terrain - scene.raised, np.zeros((2, *shape), bool)
        height, (label, _) = dsm - scene.terrain, ndimage.label(low)
        bare = low & (means(label, green > .3)[1] < .5)[label]
        # The ground fades into them: their edges are up to 2 m farther, where the mesh is not higher than they are.
        top = ndimage.maximum_filter(np.where(bare, dsm, -np.inf), int(4 / CELL) + 1) + RISE
        bare = ndimage.binary_dilation(bare, iterations=int(2 / CELL), mask=bare | (height > RISE) & (dsm < top) & (green <= .5) & ~modelled)
        rises, others = structures_in(bare, plane, height, 10), others + footprints_of(more)
        more, more_report, _, _ = unmapped(rises, others, scene, reach, min_feature, partial(progress, "Rebuilding low roofs and terraces"), RISE, len(more))
        shapes = footprints_of(more)
        beside = shapely.STRtree(others + shapes)
        kept = [flush(one, shapely.union_all([other for other in beside.geometries[beside.query(one.buffer(3))] if other is not one]), scene) < FLUSH for one in shapes]
        for one, stood in zip(shapes, kept):
            window, inside = scene.window(one)
            (stands if stood else goes_on)[window] |= inside
        solids, report, building_mask = solids + [*compress(more, kept)], report + [*compress(more_report, kept)], building_mask | stands
        rest = ndimage.binary_opening(low & ~stands, np.ones((3, 3)))
        label, _ = ndimage.label(rest)
        size, even = means(label, plane)
        rest &= ((size >= 40 / CELL ** 2) & (even >= .5))[label]
        rest |= ndimage.binary_dilation(goes_on & low, iterations=int(2 / CELL), mask=low & ~stands)
        lower = ndimage.binary_dilation(low & ~rest, iterations=int(1 / CELL)) & ~rest
        terrain = scene.terrain = terrain - scene.raised * ndimage.gaussian_filter(lower.astype(float), sigma=.5 / CELL)
        ndsm = np.where(scene.water | ~scene.shown, 0, dsm - terrain)

    # ---- ways from OSM: bands to engrave in the terrain, in three layers with their own depth ------------------------
    progress("Adding roads and trees")
    # roads     = carriageways (highway = secondary ... service)
    # paths     = footpaths, cycleways, steps, pedestrian streets and squares
    # sidewalks = footways tagged footway=sidewalk (only those drawn in OSM; sidewalks noted as a tag on a road are not drawn)
    # Widths are those of the options unless OSM gives width or lanes; a band is never narrower than the printable feature.
    way_width = p.widths
    ways, way_stats = [], {}
    if any(engrave.values()):
        bands = dict(roads=[], paths=[], sidewalks=[])
        counts = dict(roads={}, paths={}, sidewalks={})
        raised = raised.buffer(.3)
        for tags, _, xy in osm.ways.values():
            kind = tags.get("highway")
            if kind == "footway" and tags.get("footway") == "sidewalk":
                kind = "sidewalk"
            if kind not in way_width or tags.get("tunnel") in ("yes", "building_passage") or tags.get("footway") == "crossing":
                continue
            layer = LAYER_OF.get(kind, "roads")
            if engrave[layer] <= 0 or len(xy) < 2:
                continue
            if tags.get("area") == "yes" and len(xy) >= 4 and np.allclose(xy[0], xy[-1]):
                band = Polygon(xy).buffer(0)
            else:
                line = LineString(xy).difference(raised)  # a deck is on the bridge, not on the ground
                band = line.buffer(max(breadth(tags, kind, way_width), min_feature) / 2, cap_style="round", join_style="round")
            if band.intersects(area):
                bands[layer].append(band)
                counts[layer][kind] = counts[layer].get(kind, 0) + 1
        walls = unary_union(shapely.buffer(outlines, .5))
        # Layers may overlap: where they do, the deeper cut wins. They are not trimmed against each other, because bands
        # that only touch along a border would leave zero-thickness walls.
        for layer in sorted(bands, key=lambda name: -engrave[name]):
            if not bands[layer]:
                continue
            net = unary_union(bands[layer]).intersection(area.buffer(2)).difference(walls).buffer(-.05).buffer(.05).simplify(.1)
            polys = [g for g in getattr(net, "geoms", [net]) if g.geom_type == "Polygon" and g.area > max(4.0, min_feature ** 2)]
            ways.append(dict(layer=layer, depth_m=engrave[layer] / mm_per_m, polygons=rings(polys)))
            way_stats[layer] = dict(depth_mm=engrave[layer], ways=counts[layer], area_m2=float(sum(g.area for g in polys)))

    # ---- trees -> trunks, with their crowns if asked ---------------------------------------------------------
    progress("Adding roads and trees")
    trunks = []
    if p.trees != "none":
        diameter_mm = max(2.0, 5 * p.nozzle)
        spacing = max(5.0, 2.5 * diameter_mm / mm_per_m)
        smooth = ndimage.gaussian_filter(ndsm, sigma=1 / CELL)
        tree = (ndsm > 3) & (ndsm < TALLEST) & ~building_mask & ~modelled & ((green > .5) | ~regular | leafy)
        tree = ndimage.binary_opening(tree, structure=np.ones((5, 5)))
        peaks = (ndimage.maximum_filter(smooth, size=int(spacing / CELL) | 1) == smooth) & tree
        inner_area = area.buffer(-1)
        radius, flare = diameter_mm / mm_per_m / 2, p.trunk_flare_mm / mm_per_m / 2
        whole = p.trees == "crowns"
        room = ndimage.distance_transform_edt(~(building_mask | modelled)) * CELL
        for i, j, h, wide in crowns(tree, smooth, room, CELL, radius, progress) if whole else [(i, j, float(smooth[i, j]), 0) for i, j in zip(*np.nonzero(peaks))]:
            x, y = lo + (np.array([i, j]) + .5) * CELL
            if not shapely.contains_xy(inner_area, x, y) or (1 if whole else .55) * h * mm_per_m < 2.0 or green[i, j] <= .5 and towers.hangs(scene, (slice(i, i + 1), slice(j, j + 1)), terrain[i:i + 1, j:j + 1], .5, 3.5).any():
                continue
            # A cone, wider at the ground where a touch breaks a cylinder; the buried metre continues the same slope.
            ground, top = float(terrain[i, j]), float(terrain[i, j] + .55 * h)
            trunks.append(dict(x=float(x), y=float(y), z0=ground - 1, z1=top, radius=float(radius),
                               radius_bottom=float(radius + flare * (top - ground + 1) / (top - ground)), tree_height=h))
            if whole:
                # Below it widens at 45 degrees, to print without supports, and leaves a quarter of the tree as bare trunk; above it is a dome.
                widest = ground + max(.55 * h, .25 * h + wide - radius)
                trunks[-1].update(z1=widest, crown=dict(radius=wide, z0=widest - wide, z1=widest, z2=ground + h))

    # ---- fields for fuse.py ------------------------------------------------------------------------------
    progress("Adding roads and trees")
    step = int(np.clip(round(detail / CELL), 1, 8))  # height-field step in raster cells: about one nozzle width, 0.5 m at best
    water = scene.shore.intersection(area.buffer(5))
    for side in (min_feature / 2, -min_feature / 2):  # what is narrower than the printable feature goes: piers, then channels
        water = water.buffer(side, join_style="mitre").buffer(-side, join_style="mitre")
    folder.mkdir(exist_ok=True)
    (folder / "build.json").unlink(missing_ok=True)  # not a finished model any more: the process may be killed at any point from here
    np.savez_compressed(folder / "fields.npz", terrain=terrain, water=scene.water, field_step=step, lo=lo, cell=CELL)
    modes = {m: sum(r["mode"] == m for r in report) for m in ("roof", "block", "skipped", "unmapped")}
    summary = dict(params=asdict(p), scale=1000 / mm_per_m, mm_per_m=mm_per_m, min_feature_m=min_feature, model_mm=size_mm.tolist(), tiles_x=nx, tiles_y=ny,
                   tile_mm=tile_mm, buildings=modes, balconies=sum(r.get("balconies", 0) for r in report), towers=sum(r.get("towers", 0) for r in report),
                   trunks=len(trunks), structures=built_report, supports_mm=supports, ways=way_stats, trunk_diameter_mm=max(2.0, 5 * p.nozzle), height_field_step_m=step * CELL,
                   terrain_relief_m=float(terrain.max() - terrain.min()))
    polygons = None if ring is None else [np.array(g.exterior.coords).tolist() for g in getattr(area, "geoms", [area])]
    (folder / "plan.tmp").write_text(json.dumps(dict(summary=summary, extent=[x0, y0, x1, y1], outline=polygons, base_bottom=base_bottom, tiles=tiles, solids=solids,
                                                      trunks=trunks, report=report, structures=built, ways=ways,
                                                      water=rings(g for g in shapely.get_parts(water) if g.area > 0))))
    (folder / "plan.tmp").replace(folder / "plan.json")
    (folder / "buildings_report.json").write_text(json.dumps(report, indent=1))
    log(json.dumps({k: v for k, v in summary.items() if k != "params"}, indent=1))
    for r in report:
        if "reason" in r:
            log(f"  {r['id']:>18} {r['mode']:8s} {r['reason']}")
    return folder
