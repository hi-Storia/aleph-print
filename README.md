# alephprint

Turns an [Aleph](https://github.com/Belluxx/Aleph) capture into STL files to print in 3D: terrain on a flat base, buildings with regular walls and roofs, bridges and aqueducts with their arches and piers, level water with its quays, engraved roads, trees as trunks or with their crowns, all cut into pieces that fit your printer.

It works as a plugin of Aleph or on its own. Everything runs on your computer, without Blender or AI models.

## With Aleph

Use the [Aleph fork with plugin support](https://github.com/colarelli/Aleph). Install alephprint in the same environment:

```sh
git clone https://github.com/hi-Storia/aleph-print.git
python -m pip install ./aleph-print
```

Capture an area with the **OSM map** and **3D mesh** sources. Then open the capture in the dashboard and choose **3D print** under Plugins: the model appears in 3D next to its options, with its size and the name of each piece. Or run:

```sh
alephgeo print captures/aleph-20261025T101500Z-abc123 --width-mm 640 --nozzle 0.4 --bed 340x320
```

`alephgeo print --help` lists the options. The result is in the `print` folder of the capture: one STL for each piece, and `preview.html`, a page that shows them in 3D without needing anything else.

The first model of a 670 × 465 m area takes one or two minutes. The next ones, with other options, take a little less.

## On its own

```sh
alephprint                              # local web page, in Italian
alephprint CAPTURE --width-mm 640       # command line
```

## How it works

- **Scale** follows from the width you choose. Details narrower than two nozzle widths are left out, not approximated.
- **Ground** is as high as the mesh shows it, in streets, squares, yards, terraces and in the gardens on a hill that no street reaches. Under buildings and trees it joins what is around them.
- **Buildings** stand on their OSM outlines. Their roofs are made of the planes measured in the mesh: slopes that meet at their ridges, terraces, stairheads. Domes, spires and towers are read slice by slice, as round, square or many-sided as the mesh shows them, and a pagoda keeps its roofs one above the other; lighthouses and chimneys too, where OSM has only a point. Courtyards are as deep as the mesh shows. Balconies are added where the mesh shows them in rows.
- **Bridges and aqueducts** follow the lines of OSM. A deck is as wide and as high as in the mesh. What is below it, arches, piers or iron lattices, is read from both its sides in the mesh. Aqueducts and town walls that OSM does not have are found by their shape. A cut between two pieces that would cross a bridge moves aside, as far as the bed allows. Spans up to 20 mm print without supports; for longer ones the result tells you that supports are needed.
- **Water** is level in each basin, a step below its quays, with the piers of OSM and without boats.
- **What OSM does not have** is rebuilt in the same way, with straight walls, where the mesh shows something built, low roofs and terraces included: colours and shapes tell it from the trees. What is neither, like heaps and hedges, is left out, and so are vehicles on the streets, cables and the arms of cranes; now and then a kiosk on a street, or the roof over an entrance, goes with them.
- **Trees** are trunks by default: ideal if you add the crowns yourself, printed apart or drawn with a 3D pen. With `--trees crowns` each tree has its crown, as tall and wide as the mesh shows, in a shape that prints without supports.
- **Nothing is invented.** Every element is supported by the mesh, its textures, or OSM. A drawn area is cut along its outline.
- **Every STL is read back** the way a slicer does and checked to be a closed solid with a flat bottom.

## Good to know

- It was tried on 26 captures on all inhabited continents, in flat and in hilly towns, with aqueducts, harbours, domes and many kinds of bridges. Nothing in it is written for one place, but other places may show new cases.
- It needs a place that Google shows in 3D. Where its mesh is flat, the buildings are left out: the result tells you how many, and warns you if they are more than those that it has.
- Some things do not look right yet: vaults and sails, like those of the Sydney Opera House, come out as flat facets; arched passages under a building are filled; roof gardens, lawns on a terrace and pale green roofs may be taken for trees; vehicles parked off the streets come out as small blocks; and dark courtyards and narrow alleys may be partly filled.
- The 3D mesh is © Google and the map is © OpenStreetMap contributors: the [licenses in Aleph's README](https://github.com/Belluxx/Aleph#readme) also apply to what you make from them.

## License

Aleph Print is available under the [MIT License](LICENSE). Captured data and third-party dependencies retain their own terms.
