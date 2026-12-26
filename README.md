# alephprint

Turns an [Aleph](https://github.com/Belluxx/Aleph) capture into STL files to print in 3D: terrain on a flat base, buildings with regular walls and roofs, engraved roads, trees as trunks, all cut into pieces that fit your printer.

It works as a plugin of Aleph or on its own. Everything runs on your computer, without Blender or AI models.

## With Aleph

You need an Aleph that supports plugins. Install alephprint in the same environment:

```sh
python -m pip install ./aleph-print
```

Capture an area with the **OSM map** and **3D mesh** sources. Then open the capture in the dashboard and use **3D print** under Plugins, or run:

```sh
alephgeo print captures/aleph-20261025T101500Z-abc123 --width-mm 640 --nozzle 0.4 --bed 340x320
```

`alephgeo print --help` lists the options. The result is in the `print` folder of the capture: one STL for each piece, and `preview.html`, a page that shows them in 3D without needing anything else.

The first model of a 670 × 465 m area takes about two minutes. Changing only the engravings, the base, the trees, or the bed reuses the buildings and takes much less.

## On its own

```sh
alephprint                              # local web page, in Italian
alephprint CAPTURE --width-mm 640       # command line
```

## How it works

- **Scale** follows from the width you choose. Details narrower than two nozzle widths are left out, not approximated.
- **Buildings** get the walls and roof planes measured in the mesh, made regular. Where the measures do not fit well enough, a building gets a simpler regular roof, and as a last resort the roof of the mesh, always on its OSM outline.
- **Nothing is invented.** Every element is supported by the mesh, its textures, or OSM. A drawn area is cut along its outline.
- **Every STL is read back** the way a slicer does and checked to be a closed solid with a flat bottom.

## Good to know

- It was developed on one capture in Rome, and tried on others cut from it. Other places may show new cases.
- The 3D mesh is © Google and the map is © OpenStreetMap contributors: the [licenses in Aleph's README](https://github.com/Belluxx/Aleph#readme) also apply to what you make from them.
