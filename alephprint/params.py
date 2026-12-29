"""The print parameters. Nothing heavy is imported here: Aleph reads the options every time it starts."""
from dataclasses import dataclass, field, fields


def option(default, help, label=None, unit="", choices=(), group=""):
    return field(default=default, metadata=dict(help=help, label=label, unit=unit, choices=choices, group=group))


def way(metres, label, help):
    """Width of a type of way; the field is called as its highway class in OSM, plus _width."""
    return option(metres, help, label, "m", group="Advanced road widths")


@dataclass
class Options:
    """What the user chooses; the metadata describes each option to the command lines and to Aleph's dashboard."""
    width_mm: float = option(640.0, "printed width of the whole model, from west to east, in mm", "Model width", "mm", group="Size and pieces")
    nozzle: float = option(0.4, "diameter of the printer's nozzle, in mm: sets the smallest detail", "Nozzle", "mm", group="Size and pieces")
    bed: str = option("340x320", "size of the printer's bed in mm, width x depth", "Printer bed", "mm", group="Size and pieces")
    split: str = option("auto", "auto: pieces that fit the bed; none: a single piece, to be cut in the slicer if larger than the bed", "Split into pieces", choices=("auto", "none"), group="Size and pieces")
    roads_mm: float = option(0.32, "depth of the roads in mm; use a multiple of the layer height, or 0 for none", "Roads", "mm", group="Engravings")
    paths_mm: float = option(0.16, "depth of footpaths, cycleways, steps and pedestrian areas in mm, or 0 for none", "Paths", "mm", group="Engravings")
    sidewalks_mm: float = option(0.0, "depth of the sidewalks in mm, or 0 for none; only those drawn in OSM", "Sidewalks", "mm", group="Engravings")
    motorway_width: float = way(12.0, "Motorway", "real width in metres, like all those below; each is used where OSM gives neither a width nor the lanes")
    trunk_width: float = way(10.0, "Trunk road", "fast roads that are not motorways")
    primary_width: float = way(9.0, "Primary road", "main roads between large towns, or across a city")
    secondary_width: float = way(8.0, "Secondary road", "roads between towns, or between districts")
    tertiary_width: float = way(7.0, "Tertiary road", "roads between villages, or through a district")
    unclassified_width: float = way(6.0, "Minor road", "public roads that connect little else, unclassified in OSM")
    residential_width: float = way(6.0, "Residential street", "streets lined with houses")
    living_street_width: float = way(6.0, "Living street", "streets where people on foot come first")
    service_width: float = way(4.0, "Service road", "driveways, alleys, and lanes of car parks")
    pedestrian_width: float = way(4.0, "Pedestrian street", "streets closed to cars")
    cycleway_width: float = way(2.5, "Cycleway", "cycle paths apart from the road")
    track_width: float = way(2.5, "Track", "farm and forest roads")
    footway_width: float = way(2.0, "Footway", "paths made for walking, as in parks")
    path_width: float = way(2.0, "Path", "trails open to everyone but cars")
    steps_width: float = way(2.0, "Steps", "outdoor stairs")
    sidewalk_width: float = way(1.5, "Sidewalk", "only those drawn in OSM")
    trees: str = option("trunks", "trunks: ideal if you add the crowns yourself, printed apart or drawn with a 3D pen; crowns: trunk and crown in one piece, "
                        "as tall and wide as in the mesh; none: no trees", "Trees", choices=("trunks", "crowns", "none"), group="Trees")
    trunk_flare_mm: float = option(0.2, "how much wider a trunk is at the ground than at the top, in mm: a cone is stronger; 0 makes cylinders", "Trunk flare", "mm", group="Trees")
    base_mm: float = option(1.6, "least thickness of the base in mm, under the lowest point of the engravings", "Base", "mm", group="Advanced")
    margin_mm: float = option(5.0, "space left free along the edges of the bed, in mm", "Bed margin", "mm", group="Advanced")

    def __post_init__(self):
        labels = {item.name: item.metadata["label"] for item in fields(self)}
        for name in ("width_mm", "nozzle", "base_mm", *(name for name in labels if name.endswith("_width"))):
            if not getattr(self, name) > 0:
                raise ValueError(f"{labels[name]}: use a number greater than 0")
        for name in ("margin_mm", "trunk_flare_mm", "roads_mm", "paths_mm", "sidewalks_mm"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{labels[name]}: use 0 or more")
        self.plate  # raises if its text cannot be read

    @property
    def plate(self):
        """Width and depth of the bed inside the margins."""
        try:
            width, depth = (float(side) - 2 * self.margin_mm for side in self.bed.lower().split("x"))
        except ValueError:
            raise ValueError("Printer bed: use width x depth, such as 340x320") from None
        if not min(width, depth) > 0:
            raise ValueError("Printer bed: the margins leave no room")
        return width, depth

    @property
    def widths(self):
        """Width in metres of each type of way, by its highway class in OSM. The ramps of a road (motorway_link) carry one way of its traffic."""
        found = {item.name.removesuffix("_width"): getattr(self, item.name) for item in fields(self) if item.name.endswith("_width")}
        return found | {f"{kind}_link": found[kind] / 2 for kind in ("motorway", "trunk", "primary", "secondary", "tertiary")}


@dataclass
class Params(Options):
    only: str = option("", "debug: comma-separated OSM ids")
