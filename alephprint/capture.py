"""Readers of an Aleph capture: mesh.glb, local frame, OSM buildings. Read-only."""
import json
import math
import struct
import xml.etree.ElementTree as ET

import numpy as np

DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def read_glb(path):
    """Return (gltf json, binary chunk as memoryview)."""
    data = np.memmap(path, mode="r")
    magic, version, total = struct.unpack("<III", data[:12].tobytes())
    assert magic == 0x46546C67 and version == 2
    size, kind = struct.unpack("<II", data[12:20].tobytes())
    assert kind == 0x4E4F534A
    gltf = json.loads(data[20:20 + size].tobytes())
    start = 20 + size
    bsize, bkind = struct.unpack("<II", data[start:start + 8].tobytes())
    assert bkind == 0x004E4942
    return gltf, data[start + 8:start + 8 + bsize]


def accessor(gltf, blob, index):
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    width = WIDTH[acc["type"]]
    offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    values = np.frombuffer(blob, DTYPES[acc["componentType"]], acc["count"] * width, offset)
    return values.reshape(-1, width) if width > 1 else values


def to_enu(positions):
    """glTF (x east, y up, z south) -> working frame (x east, y north, z up)."""
    return np.stack((positions[:, 0], -positions[:, 2], positions[:, 1]), axis=1)


def primitives(gltf, blob, report):
    """Yield (mesh index, mesh name, primitive index, material name, ENU float64 positions, uv, triangles).

    report(done, total) is called before each one, so that a build can show how far it is and be stopped.
    """
    done, total = 0, sum(len(mesh["primitives"]) for mesh in gltf["meshes"])
    for mi, mesh in enumerate(gltf["meshes"]):
        for pi, prim in enumerate(mesh["primitives"]):
            report(done, total)
            done += 1
            pos = to_enu(accessor(gltf, blob, prim["attributes"]["POSITION"]).astype(np.float64))
            uv = accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"])
            tri = accessor(gltf, blob, prim["indices"]).astype(np.int64).reshape(-1, 3)
            yield mi, mesh["name"], pi, gltf["materials"][prim["material"]]["name"], pos, uv, tri


def frame(lat, lon):
    """East/north/up unit axes on the sphere, as in alephgeo.mesh.frame."""
    la, lo = math.radians(lat), math.radians(lon)
    east = np.array([-math.sin(lo), math.cos(lo), 0.0])
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    north = np.cross(up, east)
    return east, north, up


def lonlat_to_enu(lat, lon, lat0, lon0, radius):
    """Spherical lat/lon (degrees, arrays) -> local east/north meters, matching Aleph's mesh frame."""
    east, north, up = frame(lat0, lon0)
    la, lo = np.radians(lat), np.radians(lon)
    p = radius * np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)
    return p @ east, p @ north


def outline(capture, extras):
    """The polygon of the capture (Nx2, working frame), outside which the mesh is cut away; None for a north-up rectangle."""
    path = capture / "manifest.json"
    corners = json.loads(path.read_text(encoding="utf-8"))["polygon"] if path.exists() else []
    lat, lon = np.array(corners).reshape(-1, 2).T
    if len(corners) < 3 or (len(corners) == 4 and len(set(lat)) == len(set(lon)) == 2):
        return None
    return np.stack(lonlat_to_enu(lat, lon, extras["latitude"], extras["longitude"], extras["radius"]), axis=1)


def osm_buildings(extras, path):
    """Closed building ways (and multipolygon outers) as dicts with tags and an Nx2 ENU ring."""
    root = ET.parse(path).getroot()
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
    ways = {w.get("id"): w for w in root.iter("way")}
    lat0, lon0, radius = extras["latitude"], extras["longitude"], extras["radius"]

    def ring(way):
        refs = [nd.get("ref") for nd in way.iter("nd")]
        if len(refs) < 4 or refs[0] != refs[-1] or any(r not in nodes for r in refs):
            return None
        ll = np.array([nodes[r] for r in refs])
        e, n = lonlat_to_enu(ll[:, 0], ll[:, 1], lat0, lon0, radius)
        return np.stack((e, n), axis=1)

    out = []
    for wid, way in ways.items():
        tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
        if "building" in tags or "building:part" in tags:
            r = ring(way)
            if r is not None:
                out.append(dict(id=f"way/{wid}", tags=tags, ring=r, holes=[]))
    for rel in root.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
        if tags.get("type") == "multipolygon" and ("building" in tags or "building:part" in tags):
            outers = [m.get("ref") for m in rel.iter("member") if m.get("type") == "way" and m.get("role") == "outer"]
            inners = [m.get("ref") for m in rel.iter("member") if m.get("type") == "way" and m.get("role") == "inner"]
            if len(outers) == 1 and outers[0] in ways:
                r = ring(ways[outers[0]])
                if r is not None:
                    holes = [h for h in (ring(ways[i]) for i in inners if i in ways) if h is not None]
                    out.append(dict(id=f"relation/{rel.get('id')}", tags=tags, ring=r, holes=holes))
    return out
