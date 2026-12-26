"""Caches derived once from the capture: welded mesh (scene.npz), scene rasters (rasters.npz), aqueduct (aqueduct.npz)."""
import io
import json
from functools import partial

import numpy as np
from PIL import Image
from scipy import ndimage

from . import aqueduct
from .capture import primitives, read_glb

CELL = 0.5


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
    """Rasters on a 0.5 m grid (local east/north): surface height, bare terrain, greenness.

    Greenness comes from the textures (only used to tell vegetation from built relief, never for output).
    """
    gltf, blob = read_glb(glb)
    bounds = np.array([[a["min"], a["max"]] for a in gltf["accessors"] if a["type"] == "VEC3"])
    lo = np.array([bounds[:, 0, 0].min(), -bounds[:, 1, 2].max()])  # east min, north min
    hi = np.array([bounds[:, 1, 0].max(), -bounds[:, 0, 2].min()])
    shape = np.ceil((hi - lo) / CELL).astype(int) + 1
    dsm = np.full(shape, -np.inf)
    green_sum, weight = np.zeros(shape), np.zeros(shape)
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    rng = np.random.default_rng(0)

    for mi, mname, pi, name, pos, uv, tri in primitives(gltf, blob, report):
        prim = gltf["meshes"][mi]["primitives"][pi]
        img = gltf["images"][gltf["textures"][gltf["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
        view = gltf["bufferViews"][img["bufferView"]]
        rgb = np.asarray(Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]].tobytes())).convert("RGB"), float)
        a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        # Height: dense random samples per triangle.
        n = np.maximum(1, np.round(area * 16)).astype(int)
        idx = np.repeat(np.arange(len(tri)), n)
        u, v = rng.random(len(idx)), rng.random(len(idx))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        s = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
        ij = ((s[:, :2] - lo) / CELL).astype(int)
        np.maximum.at(dsm, (ij[:, 0], ij[:, 1]), s[:, 2])
        # Greenness: four texture samples per triangle.
        for w in bary:
            p = w[0] * a + w[1] * b + w[2] * c
            t = w[0] * uv[tri[:, 0]] + w[1] * uv[tri[:, 1]] + w[2] * uv[tri[:, 2]]
            px = np.clip((t[:, 0] * rgb.shape[1]).astype(int), 0, rgb.shape[1] - 1)
            py = np.clip((t[:, 1] * rgb.shape[0]).astype(int), 0, rgb.shape[0] - 1)
            col = rgb[py, px]
            exg = (2 * col[:, 1] - col[:, 0] - col[:, 2]) / (col.sum(1) + 1)
            ij = ((p[:, :2] - lo) / CELL).astype(int)
            np.add.at(green_sum, (ij[:, 0], ij[:, 1]), area * (exg > .04))
            np.add.at(weight, (ij[:, 0], ij[:, 1]), area)

    valid = np.isfinite(dsm)
    # Fill pinholes with the nearest valid cell.
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    dsm = dsm[tuple(nearest)]
    green = ndimage.uniform_filter(np.where(weight > 0, green_sum / np.maximum(weight, 1e-9), 0), size=5)
    # Bare terrain: grey opening wider than any building, then smoothing.
    size = int(80 / CELL)
    terrain = ndimage.gaussian_filter(ndimage.grey_opening(ndimage.median_filter(dsm, size=5), size=(size, size)), sigma=8 / CELL)
    terrain = np.minimum(terrain, ndimage.gaussian_filter(dsm, sigma=2))
    terrain = ndimage.gaussian_filter(terrain, sigma=3 / CELL)
    (out / "extras.json").write_text(json.dumps(gltf["asset"]["extras"]))
    np.savez_compressed(out / "rasters.tmp.npz", dsm=dsm, terrain=terrain, green=green, lo=lo, cell=CELL)
    (out / "rasters.tmp.npz").replace(out / "rasters.npz")
    nd = dsm - terrain
    log("grid", shape, "terrain z range", terrain.min().round(2), terrain.max().round(2), "ndsm p99", np.percentile(nd, 99).round(1))


def prepare(capture, out, log, progress):
    """Compute what is missing in out; everything here depends on the capture only, not on the print parameters."""
    glb = capture / "mesh.glb"
    if not (out / "scene.npz").exists():
        weld(glb, out, partial(progress, "Reading the 3D mesh"))
    if not (out / "rasters.npz").exists():
        rasters(glb, out, log, partial(progress, "Mapping terrain and vegetation"))
    if not (out / "aqueduct.npz").exists():
        aqueduct.survey(capture, out, log, progress)
