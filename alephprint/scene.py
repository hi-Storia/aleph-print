"""Caches derived once from the capture: welded mesh (scene.npz), scene rasters (rasters.npz), bare ground and water (terrain.npz),
aqueducts and bridges (structures.npz).

prepare() writes them, Scene reads them.
"""
import io
import json
from functools import partial

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage

from . import structures, water
from .capture import primitives, read_glb

CELL = 0.5
RULES = "4"  # to change whenever a cache would come out different: those made by other rules are made again
TALLEST = 60.0  # metres above the ground that no tree of a town reaches: what is green there is the glass of a skyscraper


def weld(glb, out, report):
    """Mesh with the vertices split by UV seams welded inside each tile and degenerate triangles dropped."""
    all_pos, all_tri, offset = [], [], 0
    for mi, mname, pi, name, pos, uv, tri in primitives(*read_glb(glb), report):
        uniq, inv = np.unique(pos, axis=0, return_inverse=True)
        wtri = inv[tri]
        a, b, c = uniq[wtri[:, 0]], uniq[wtri[:, 1]], uniq[wtri[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        degenerate = (area < 1e-8) | (wtri[:, 0] == wtri[:, 1]) | (wtri[:, 1] == wtri[:, 2]) | (wtri[:, 0] == wtri[:, 2])
        all_pos.append(uniq)
        all_tri.append(wtri[~degenerate] + offset)
        offset += len(uniq)
    np.savez_compressed(out / "scene.tmp.npz", P=np.concatenate(all_pos), T=np.concatenate(all_tri))
    (out / "scene.tmp.npz").replace(out / "scene.npz")  # a cache exists only complete: the process may be killed while writing


def rasters(glb, out, log, report):
    """Rasters on a 0.5 m grid (local east/north): surface height, greenness.

    Greenness comes from the textures (only used to tell vegetation from built relief, never for output). The green of old copper does
    not count: on average over a few metres it is lighter than any leaf, and leans to blue where leaves lean to yellow.
    """
    gltf, blob = read_glb(glb)
    bounds = np.array([[a["min"], a["max"]] for a in gltf["accessors"] if a["type"] == "VEC3"])
    lo = np.array([bounds[:, 0, 0].min(), -bounds[:, 1, 2].max()])  # east min, north min
    hi = np.array([bounds[:, 1, 0].max(), -bounds[:, 0, 2].min()])
    shape = np.ceil((hi - lo) / CELL).astype(int) + 1
    dsm = np.full(shape, -np.inf)
    green_sum, blue_sum, light_sum, weight = np.zeros((4, *shape))
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    rng = np.random.default_rng(0)

    for mi, mname, pi, name, pos, uv, tri in primitives(gltf, blob, report):
        prim = gltf["meshes"][mi]["primitives"][pi]
        img = gltf["images"][gltf["textures"][gltf["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
        view = gltf["bufferViews"][img["bufferView"]]
        rgb = np.asarray(Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]].tobytes())).convert("RGB"), float)
        a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        normal = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(normal, axis=1)
        # Height: dense random samples per triangle. Not of the flat bottom of the mesh, which shows through its holes.
        n = np.maximum(1, np.round(area * 16)).astype(int)
        idx = np.repeat(np.arange(len(tri)), n)
        u, v = rng.random(len(idx)), rng.random(len(idx))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        s = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
        s = s[(normal[:, 2] > -1.98 * area)[idx]]
        ij = ((s[:, :2] - lo) / CELL).astype(int)
        np.maximum.at(dsm, (ij[:, 0], ij[:, 1]), s[:, 2])
        # Greenness: four texture samples per triangle.
        for w in bary:
            p = w[0] * a + w[1] * b + w[2] * c
            t = w[0] * uv[tri[:, 0]] + w[1] * uv[tri[:, 1]] + w[2] * uv[tri[:, 2]]
            px = np.clip((t[:, 0] * rgb.shape[1]).astype(int), 0, rgb.shape[1] - 1)
            py = np.clip((t[:, 1] * rgb.shape[0]).astype(int), 0, rgb.shape[0] - 1)
            col = rgb[py, px]
            total = col.sum(1) + 1
            ij = ((p[:, :2] - lo) / CELL).astype(int)
            np.add.at(weight, (ij[:, 0], ij[:, 1]), area)
            at = np.flatnonzero((2 * col[:, 1] - col[:, 0] - col[:, 2]) / total > .04)
            for sums, share in ((green_sum, 1), (blue_sum, (col[at, 2] - col[at, 0]) / total[at]), (light_sum, total[at] / 3)):
                np.add.at(sums, (ij[at, 0], ij[at, 1]), area[at] * share)

    valid = np.isfinite(dsm)
    # Fill pinholes with the nearest valid cell.
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    dsm = dsm[tuple(nearest)]
    green = ndimage.uniform_filter(np.where(weight > 0, green_sum / np.maximum(weight, 1e-9), 0), size=5)
    around, blue, light = (ndimage.uniform_filter(sums, size=9) for sums in (green_sum, blue_sum, light_sum))
    green[(blue > -.02 * around) & (light > 110 * around)] = 0  # copper
    (out / "extras.json").write_text(json.dumps(gltf["asset"]["extras"]))
    np.savez_compressed(out / "rasters.tmp.npz", dsm=dsm, green=green, lo=lo, cell=CELL)
    (out / "rasters.tmp.npz").replace(out / "rasters.npz")
    log("grid", shape)


def prepare(capture, out, log, progress):
    """Compute what is missing in out; everything here depends on the capture only, not on the print parameters."""
    glb, rules = capture / "mesh.glb", out / "rules.txt"
    if not rules.exists() or rules.read_text() != RULES:
        for name in ("scene.npz", "rasters.npz", "terrain.npz", "structures.npz"):
            (out / name).unlink(missing_ok=True)
        rules.write_text(RULES)
    if not (out / "scene.npz").exists():
        weld(glb, out, partial(progress, "Reading the 3D mesh"))
    if not (out / "rasters.npz").exists():
        rasters(glb, out, log, partial(progress, "Mapping terrain and vegetation"))
    if not (out / "terrain.npz").exists():
        water.ground(capture, out, Grid(out), log, progress)
    if not (out / "structures.npz").exists():
        with np.load(out / "terrain.npz") as saved:
            structures.survey(capture, out, Grid(out), saved["terrain"], log, progress)


class Grid:
    """The surface of a capture on a grid of cells (east, north)."""

    def __init__(self, out):
        with np.load(out / "rasters.npz") as saved:
            self.heights, self.green, self.lo, self.cell = saved["dsm"], saved["green"], saved["lo"], float(saved["cell"])

    def cells(self, xy):
        """Indices of the cells that hold the points; beyond the edge of the grid, of the nearest ones."""
        ij = np.clip(((xy - self.lo) / self.cell).astype(int), 0, np.array(self.heights.shape) - 1)
        return ij[..., 0], ij[..., 1]

    def xy(self, window):
        """Centres of the cells of a window."""
        return np.stack(np.meshgrid(*(self.lo[k] + (np.arange(window[k].start, window[k].stop) + .5) * self.cell for k in (0, 1)), indexing="ij"), -1)

    def window(self, polygon):
        """The cells around a polygon, as two slices, and which of them have their centre in it."""
        low, high = np.nan_to_num(np.array(polygon.bounds).reshape(2, 2))  # an empty polygon has no bounds
        first = np.clip(((low - self.lo) / self.cell).astype(int), 0, self.heights.shape)
        last = np.clip(((high - self.lo) / self.cell).astype(int) + 2, first, self.heights.shape)
        window = tuple(map(slice, first.tolist(), last.tolist()))
        xy = self.xy(window)
        return window, shapely.contains_xy(polygon, xy[..., 0], xy[..., 1])

    def outline(self, cells):
        """The polygon around some cells (indices, n x 2), with straight sides instead of steps."""
        low = self.lo + cells * self.cell
        return shapely.simplify(shapely.coverage_union_all(shapely.box(*low.T, *(low + self.cell).T)), self.cell)


class Scene(Grid):
    """The same with the bare terrain, the water (its cells and its outline) and the mesh."""

    def __init__(self, out):
        super().__init__(out)
        with np.load(out / "terrain.npz") as saved:
            self.terrain, self.water, self.shore = saved["terrain"], saved["water"], shapely.from_wkb(saved["shore"].tobytes())
        self.green = np.where(self.heights - self.terrain > TALLEST, 0, self.green)
        self.top = water.smooth_spikes(self.heights, 3)
        with np.load(out / "scene.npz") as mesh:
            triangles = mesh["P"][mesh["T"]]
        centres = triangles.mean(1)
        order = np.argsort(centres[:, 0], kind="stable")  # from west to east, to find those around a place quickly
        self.triangles, self.centres = triangles[order], centres[order]

    def sample(self, xy):
        """Height, bare terrain and greenness at the points."""
        at = self.cells(xy)
        return self.top[at], self.terrain[at], self.green[at]

    def mesh(self, polygon):
        """Triangles of the mesh in the bounds of a polygon, as corners (n x 3 x 3)."""
        x0, y0, x1, y1 = polygon.bounds
        strip = slice(*np.searchsorted(self.centres[:, 0], (x0, x1)))
        y = self.centres[strip, 1]
        return self.triangles[strip.start + np.flatnonzero((y > y0) & (y < y1))]
