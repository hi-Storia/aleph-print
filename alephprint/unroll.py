"""The textured mesh along a line, as points in the frame of the line: what elevation.py, aqueduct.py and bridges.py measure."""
import io

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .capture import primitives, read_glb

CELL = .25    # metres between the places of a line, and the side of the cells of an elevation
DENSITY = 50  # points per square metre of wall
LEVEL = .95   # vertical part of the normal from which a surface is not a wall


class Mesh:
    """Random points of the mesh from west to east: places, colours, normals (each n x 3), and the light on the walls in the shade.

    limit: the height up to which they are wanted, for every cell of the grid (-inf: none there). Walls get DENSITY points per square
    metre, what is level a tenth of that.
    """

    def __init__(self, capture, grid, limit, report):
        gltf, blob = read_glb(capture / "mesh.glb")
        rng, wanted, found = np.random.default_rng(0), limit > -np.inf, []
        for mi, mname, pi, name, pos, uv, tri in primitives(gltf, blob, report):
            (i0, i1), (j0, j1) = grid.cells(np.array([pos[:, :2].min(axis=0), pos[:, :2].max(axis=0)]))
            if not wanted[i0:i1 + 1, j0:j1 + 1].any():
                continue
            centre = pos[tri].mean(axis=1)
            keep = centre[:, 2] < limit[grid.cells(centre[:, :2])]
            if not keep.any():
                continue
            prim = gltf["meshes"][mi]["primitives"][pi]
            img = gltf["images"][gltf["textures"][gltf["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
            view = gltf["bufferViews"][img["bufferView"]]
            rgb = np.asarray(Image.open(io.BytesIO(blob[view["byteOffset"]:view["byteOffset"] + view["byteLength"]].tobytes())).convert("RGB"))
            a, b, c = (pos[tri[:, k]] for k in range(3))
            normal = np.cross(b - a, c - a)
            area = .5 * np.linalg.norm(normal, axis=1)
            normal /= np.maximum(2 * area, 1e-12)[:, None]
            rate = np.where(keep, np.where(np.abs(normal[:, 2]) < LEVEL, DENSITY, DENSITY / 10), 1)  # the others only tell the light
            k = np.repeat(np.arange(len(tri)), rng.poisson(area * rate))
            u, v = rng.random(len(k)), rng.random(len(k))
            flip = u + v > 1
            u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
            w = np.stack((1 - u - v, u, v), axis=1)[:, :, None]
            place, at = ((w * values[tri[k]]).sum(axis=1) for values in (pos, uv))
            row, column = (np.clip((at[:, n] * rgb.shape[1 - n]).astype(int), 0, rgb.shape[1 - n] - 1) for n in (1, 0))
            found.append((place.astype(np.float32), rgb[row, column], normal[k].astype(np.float32), keep[k]))
        places, colours, normals, keep = map(np.concatenate, zip(*found or [(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)), np.empty(0, bool))]))
        others = ~keep if (~keep).sum() > 5000 else slice(None)
        self.shade = shade(colours[others], normals[others])
        order = np.flatnonzero(keep)[np.argsort(places[keep, 0], kind="stable")]
        self.places, self.colours, self.normals = places[order], colours[order], normals[order]

    def near(self, xy, reach):
        """The points within reach of a line, given by its places CELL apart: which ones, their place on the line, how far to its left."""
        low, high = xy.min(axis=0) - reach, xy.max(axis=0) + reach
        first, last = np.searchsorted(self.places[:, 0], (low[0], high[0]))
        found = first + np.flatnonzero((self.places[first:last, 1] > low[1]) & (self.places[first:last, 1] < high[1]))
        far, i = cKDTree(xy).query(self.places[found, :2], distance_upper_bound=reach, workers=-1)
        found, i = found[np.isfinite(far)], i[np.isfinite(far)]
        away, left = self.places[found, :2] - xy[i], lefts(xy)[i]
        inside = ((i > 0) & (i < len(xy) - 1)) | (np.abs(away[:, 0] * left[:, 1] - away[:, 1] * left[:, 0]) < CELL)  # not beyond the ends
        return found[inside], i[inside], (away * left).sum(axis=1)[inside]


def places(line):
    """The places of a line, CELL apart."""
    return shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(int(line.length / CELL) + 1) * CELL))


def smooth(line, reach=2.):
    """The places of a line without its corners: beside one, a wall would be read twice, or not at all."""
    xy = places(line)
    n = min(int(4 * reach / CELL), len(xy) - 1)
    return places(shapely.LineString(ndimage.gaussian_filter1d(np.pad(xy, ((n, n), (0, 0)), mode="reflect", reflect_type="odd"), reach / CELL, axis=0)[n:n + len(xy)]))


def lefts(xy):
    """The direction to the left of a line at each of its places."""
    ahead = np.gradient(ndimage.uniform_filter1d(xy, 5, axis=0, mode="nearest"), axis=0)
    return ahead[:, ::-1] * (-1, 1) / np.maximum(np.linalg.norm(ahead, axis=1), 1e-9)[:, None]


def unfolded(xy, high, low):
    """The two sides of a line, from how far each is to its left: inside a bend no farther than its centre, or they would fold."""
    left = lefts(xy)
    turn = np.gradient(np.unwrap(np.arctan2(left[:, 1], left[:, 0]))) / CELL
    centre = .9 / np.maximum(np.abs(turn), 1e-6)
    return np.where(turn > 0, np.minimum(high, centre), high), np.where(turn < 0, np.maximum(low, -centre), low)


def light(colours):
    return colours.astype(np.float32).mean(axis=1)


def green(colours):
    colours = colours.astype(np.float32)
    return (2 * colours[:, 1] - colours[:, 0] - colours[:, 2]) / (colours.sum(axis=1) + 1) > .04


def shade(colours, normals):
    """The light on the walls that the sun does not reach: of the eight directions that walls face, the one that has least."""
    wall = (np.abs(normals[:, 2]) < .3) & ~green(colours)
    sector = np.round(np.arctan2(normals[wall, 1], normals[wall, 0]) / (np.pi / 4)).astype(int) % 8
    values = light(colours[wall])
    return min((float(np.median(values[sector == k])) for k in range(8) if (sector == k).sum() > 100), default=60.)


def by_place(i, values, n, share, least=5):
    """For each of n places the percentile of the values that belong to it; nan where they are too few."""
    order, out = np.argsort(i, kind="stable"), np.full(n, np.nan)
    i, values = i[order], values[order]
    starts = np.flatnonzero(np.diff(i, prepend=-1))
    for first, last in zip(starts, np.r_[starts[1:], len(i)]):
        if last - first >= least:
            out[i[first]] = np.percentile(values[first:last], share)
    return out


def rolling(values, reach):
    """The median of what is known up to so many places away; nan where nothing is."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(values, reach, constant_values=np.nan), 2 * reach + 1)
    known, out = np.isfinite(windows).any(axis=1), np.full(len(values), np.nan)
    out[known] = np.nanmedian(windows[known], axis=1)
    return out


def carried(values):
    """Values along a line, straight from one known place to the next. All nan if none is known."""
    known = np.flatnonzero(np.isfinite(values))
    return np.interp(np.arange(len(values)), known, values[known]) if len(known) else values


def runs(mask):
    """The stretches of a mask, as (first, one past the last)."""
    return np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])).reshape(-1, 2)
