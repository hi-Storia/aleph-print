"""The print parameters. Nothing heavy is imported here: Aleph reads the options every time it starts."""
from dataclasses import dataclass, field


def option(default, help, label=None, unit="", choices=()):
    return field(default=default, metadata=dict(help=help, label=label, unit=unit, choices=choices))


@dataclass
class Options:
    """What the user chooses; the metadata describes each option to the command lines and to Aleph's dashboard."""
    width_mm: float = option(640.0, "printed width of the whole model (east-west) in mm", "Model width", "mm")
    nozzle: float = option(0.4, "nozzle diameter in mm", "Nozzle", "mm")
    bed: str = option("340x320", "printer bed in mm, width x depth", "Printer bed (mm)")
    base_mm: float = option(1.6, "minimum thickness of the base in mm: what is left under the lowest point of the surface, engravings included", "Base", "mm")
    split: str = option("auto", "auto: tiles that fit the bed; none: one STL of the whole model, to be cut in the slicer (connectors, dovetails)", "Split into tiles", choices=("auto", "none"))
    margin_mm: float = option(5.0, "free margin on the bed in mm", "Bed margin", "mm")
    trees: str = option("trunks", "trees as trunks, or left out", "Trees", choices=("trunks", "none"))
    trunk_flare_mm: float = option(0.2, "trunks are cones: this much wider at the ground than at the top, in mm of diameter (0 = cylinders)", "Trunk flare", "mm")
    roads_mm: float = option(0.32, "engrave carriageways this deep in the print, in mm (0 = off; use a multiple of the layer height)", "Road depth", "mm")
    paths_mm: float = option(0.16, "engrave footpaths, cycleways, steps and pedestrian areas this deep, in mm (0 = off)", "Path depth", "mm")
    sidewalks_mm: float = option(0.0, "engrave the sidewalks mapped in OSM this deep, in mm (0 = off)", "Sidewalk depth", "mm")
    road_widths: str = option("", "override widths in metres, e.g. residential=5,footway=1.5,sidewalk=1.2", "Road widths (m)")

    def __post_init__(self):
        for name in ("width_mm", "nozzle", "base_mm"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name}: use a number greater than 0")
        for name in ("margin_mm", "trunk_flare_mm", "roads_mm", "paths_mm", "sidewalks_mm"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name}: use 0 or more")
        self.plate, self.widths  # both raise if their text cannot be read

    @property
    def plate(self):
        """Width and depth of the bed inside the margins."""
        try:
            width, depth = (float(side) - 2 * self.margin_mm for side in self.bed.lower().split("x"))
        except ValueError:
            raise ValueError("bed: use width x depth, such as 340x320") from None
        if not min(width, depth) > 0:
            raise ValueError("bed: the margins leave no room")
        return width, depth

    @property
    def widths(self):
        """Road widths in metres by OSM class."""
        try:
            return {name.strip(): float(value) for name, value in (item.split("=") for item in self.road_widths.split(",") if item.strip())}
        except ValueError:
            raise ValueError("road_widths: use class=metres, such as residential=5,footway=1.5") from None


@dataclass
class Params(Options):
    only: str = option("", "debug: comma-separated OSM ids")
    reuse: bool = option(False, "reuse the buildings of the previous run with these parameters")
