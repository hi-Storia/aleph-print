"""Readers of an Aleph capture: mesh.glb, local frame, OSM buildings. Read-only."""
import json
import math
import struct
import xml.etree.ElementTree as ET
from typing import NamedTuple

import numpy as np
import shapely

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


class Way(NamedTuple):
    """A way of OSM: its tags, the ids of its nodes, and the places (Nx2, working frame) of those that the map has."""
    tags: dict
    nodes: list
    xy: np.ndarray

    @property
    def ring(self):
        """Its places if it is closed and none is missing, otherwise None."""
        return self.xy if len(self.nodes) >= 4 and self.nodes[0] == self.nodes[-1] and len(self.xy) == len(self.nodes) else None


class Map:
    """The OSM map of a capture: ways by id, relations as (id, tags, ids of their ways by role), tagged nodes as (id, tags, place)."""

    def __init__(self, extras, path):
        root = ET.parse(path).getroot()
        where = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}

        def tags(item):
            return {t.get("k"): t.get("v") for t in item.iter("tag")}

        def xy(ids):
            lat, lon = np.array([where[i] for i in ids if i in where]).reshape(-1, 2).T
            return np.stack(lonlat_to_enu(lat, lon, extras["latitude"], extras["longitude"], extras["radius"]), axis=1)
        self.ways, self.relations = {}, []
        for way in root.iter("way"):
            nodes = [nd.get("ref") for nd in way.iter("nd")]
            self.ways[way.get("id")] = Way(tags(way), nodes, xy(nodes))
        for relation in root.iter("relation"):
            members = {}
            for m in relation.iter("member"):
                if m.get("type") == "way":
                    members.setdefault(m.get("role"), []).append(m.get("ref"))
            self.relations.append((relation.get("id"), tags(relation), members))
        self.places = [(n.get("id"), tags(n), xy([n.get("id")])[0]) for n in root.iter("node") if len(n)]

    def rings(self, ids):
        """The rings (Nx2) that ways make: those closed, and those of several ways joined end to end."""
        ways = [self.ways[i] for i in ids if i in self.ways]
        pieces = [shapely.LineString(way.xy.round(6)) for way in ways if way.ring is None and len(way.xy) == len(way.nodes) > 1]
        return [way.ring for way in ways if way.ring is not None] + [np.array(polygon.exterior.coords) for polygon in shapely.get_parts(shapely.polygonize(pieces))]


def width(tags, usual):
    """The width in metres that OSM gives to a way, or the usual one where there is none or it cannot be true."""
    try:
        found = float(tags["width"])
    except (KeyError, ValueError):
        return usual
    return found if 0 < found < 100 else usual


# Values of man_made for what stands up like a building, also where OSM does not say that it is one.
TALL = {"beacon", "campanile", "chimney", "column", "communications_tower", "dovecote", "gasometer", "kiln", "lighthouse", "minaret", "obelisk",
        "observatory", "silo", "storage_tank", "stupa", "tower", "water_tower", "windmill"}


def stands(tags):
    """Whether something of OSM is a building, or as good as one, and not a part of another."""
    return tags.get("building", "no") != "no" or tags.get("man_made") in TALL and "building:part" not in tags


def osm_buildings(osm):
    """Closed building ways (and multipolygon outers), and the parts of buildings, as dicts with tags and an Nx2 ENU ring."""
    built = lambda tags: stands(tags) or "building:part" in tags
    out = [dict(id=f"way/{i}", tags=way.tags, ring=way.ring, holes=[]) for i, way in osm.ways.items()
           if built(way.tags) and way.ring is not None]
    for i, tags, members in osm.relations:
        if tags.get("type") == "multipolygon" and built(tags):
            outer, inner = (osm.rings(members.get(role, [])) for role in ("outer", "inner"))
            for k, ring in enumerate(outer):
                holes = [hole for hole in inner if len(outer) == 1 or shapely.contains_xy(shapely.Polygon(ring), *hole.mean(axis=0))]
                out.append(dict(id=f"relation/{i}" + f"/{k + 1}" * (len(outer) > 1), tags=tags, ring=ring, holes=holes))
    return out


def footprints(osm):
    """The buildings as polygons, by id. A part that OSM draws outside all of them is one too, unless it is below the ground or hangs."""
    drawn = {b["id"]: (b["tags"], shapely.Polygon(b["ring"], b["holes"]).buffer(0)) for b in osm_buildings(osm)}
    whole = shapely.union_all([shape for tags, shape in drawn.values() if stands(tags)])
    hangs = lambda tags: tags["building:part"] == "roof" or tags.get("layer", "0").startswith("-") or any(tags.get(key, "0") != "0" for key in ("min_height", "building:min_level"))
    return {name: shape for name, (tags, shape) in drawn.items() if stands(tags) or not hangs(tags) and shape.difference(whole).area > shape.area / 2}
