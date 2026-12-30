# read-or-recall

Is an ink reader reading a surface, or remembering its label?

    python recall.py check https://.../PHerc0343P/segments/20250902170441--4_b2/surface-volumes/....zarr --model reader-v3.pth

![Reader V3 on two surfaces of its training set and on one it never saw](docs/hero.png)

*Reader V3 on native 9 µm scans. The papyrus, the model and the way of joining the windows are the same in the first two columns; the only change is that every window
starts 4 pixels further down and to the right. The two PHerc0343P places are where the change was largest in those surfaces.*

A reader that has seen a surface many times in training can learn its label by heart. The ink map then looks better than what the reader really sees there, and nothing in the
map says so. It matters when such a map is used to read, to choose letters, to compare models, or as the label for training the next one.

There is a simple way to notice it, and it needs no labels. In the `flat` mode of villa's trainer the windows of a surface are always cut at the same places, multiples of a
fixed step, and only their depth changes from one time to the next. What is learned by heart is tied to those places. Move the windows 4 pixels and the papyrus is the same,
but the memory no longer fits.

## What I found

**With the labels in hand.** Average precision of Reader V3 against the labels, with the windows moved 0, 4, 8 and 12 pixels:

| | 0 px | 4 px | 8 px | 12 px |
|---|---|---|---|---|
| 10 surfaces of the training set, against their training label | **0.705** | 0.627 | 0.695 | 0.621 |
| 3 surfaces of PHerc0841, never seen, against the team's label of 2026-09-18 | 0.254 | 0.258 | 0.254 | 0.257 |

All ten lose precision at 4 pixels (the most, from 0.56 to 0.37) and get almost all of it back at 8. The new ones do not care.

**Without labels**, which is what `check` does. Similarity (Pearson's r) between the reading with the windows in place and moved 4 pixels, on 77 public surfaces of eight scrolls,
38 that were in the training list written in the checkpoint and 39 that were not:

| | in the training set: median, lowest | below 0.90 | new: median, lowest | below 0.90 |
|---|---|---|---|---|
| [Reader V3](https://huggingface.co/domenicor046/reader-v3) | 0.947, 0.706 | **9 of 38** | 0.963, 0.907 | **0 of 39** |
| [Argus V3](https://huggingface.co/ruiconte/argus-v3) | 0.980, 0.886 | 1 of 38 | 0.987, 0.968 | 0 of 39 |
| [Reader V4](https://huggingface.co/domenicor046/reader-v4) | 0.995, 0.989 | 0 of 38 | 0.996, 0.993 | 0 of 39 |

All the values, surface by surface, are in [docs/surfaces.csv](docs/surfaces.csv). The nine are in PHerc0343P (4), PHerc0139 (2), PHerc0500P2 (2) and PHerc0814 (1). Reader V4, whose
last training passes were made to remove tiling artefacts, gives the same answer wherever the windows start.

**What to do with a map of a training surface.** Read it with the windows moved 4 pixels. On 18 training surfaces that reading was closer to the one of Reader V4 than the usual one was
(average precision against V4's ink, +0.069 on average); on 23 new surfaces it made no difference (-0.002).
Reader V4 learned from the same surfaces, so this shows agreement with a reader that does not have the problem, not a check against something independent.

None of this touches the results that the authors of Reader V3 and Argus V3 give, which are on surfaces their models never saw. They are good readers, and it is because they are public,
with their training lists inside, that this could be measured.

## The published maps of training surfaces, read again

The Vesuvius Challenge's open data has 68 ink maps made with Reader V3, and 28 of them are of surfaces that were in its training set. Nothing in their metadata says so
([ScrollPrize/villa#3229](https://github.com/ScrollPrize/villa/issues/3229)). I have read the 28 again with every window moved 4 pixels. They are the same size as the published ones, and are
**[here, to download](https://github.com/GDSALex/read-or-recall/releases/tag/maps-2026-12-30)**.

![Two places of PHerc0343P in the published map and read again](docs/reread.png)

*Above, segment 20250902170441; below, 20250511003658. Dark is ink. They are the 900 x 700 pixels of each map where most ink is lost.*

* Where the published map draws whole, sharp strokes, the new one sees blurred spots, and in some places a different shape. The ink is still there in part. What goes away is the
  certainty, and with it the clean outline that invites one to read a letter.
* **It is a problem of a few maps, not of all.** Correlation between the published map and the new one, near the ink: below 0.90 in 3, between 0.90 and 0.95 in 8, above 0.95 in 17. Six of
  the seven lowest are of PHerc0343P, where the surface marked as ink (0.5 or more) falls from 3.2 to 1.6 % in one segment, from 8.1 to 5.2 % in another and from 3.2 to 2.0 % in a third.
  In most maps of PHerc0009B and PHerc0814 it hardly changes.
* The change comes from moving the windows and not from my program: with the windows in place, my reading of PHerc0343P 20250511003658 has a correlation of 0.997 with the published map.
* The new maps are 0 where there is no papyrus.

The 28, one by one, are in [docs/reread.csv](docs/reread.csv). There, `ink_published` and `ink_reread` are the part of the surface at 0.5 or more in each map, and the last two columns count only the
ink of one map that falls below 0.25 in the other. They are almost always 0, because the ink fades more than it disappears. These numbers are of the whole map against the published file, so they are not the same as those of `check`, which looks only at the
windows with the clearest ink and makes both readings itself.

## Can training avoid it?

Partly. I added an option to villa's trainer that starts every training window at a random place inside the step instead of always at the same one:
[`flat_xy_window_jitter`](https://github.com/GDSALex/villa/tree/flat-xy-window-jitter), off by default, with tests. Then I continued from the public `ink_9um` checkpoint (seed 42) for
6,000 steps on four surfaces, two of PHerc0139 and two of PHerc0343P, with fixed and with random windows. Average precision against the labels, reading in place and moved 28 pixels
(4 more than a multiple of 8):

| windows in training | seed | 4 training surfaces: in place | moved | 2 surfaces not used: in place | moved |
|---|---|---|---|---|---|
| fixed | 42 | **0.249** | 0.226 | 0.211 | 0.208 |
| fixed | 7 | **0.261** | 0.241 | 0.228 | 0.223 |
| random | 42 | 0.228 | 0.229 | 0.216 | 0.213 |
| random | 7 | 0.232 | 0.234 | 0.213 | 0.214 |

With fixed windows every training surface scores better in place than moved, in both seeds. With random ones none does. So the option takes away the advantage that is not reading.
**It does not make a better reader**, at least in a run this short: on the two surfaces that were not used (PHerc0814 and PHerc0009B) one seed goes up a little and the other goes down. I had
also expected the similarity between both readings to tell the two trainings apart, and it does not: with random windows it rises as much on the surfaces that were not used.

## Use

    pip install -r requirements.txt
    python recall.py check SURFACE_VOLUME... --model reader-v3.pth --out result

For example, a training surface that is found out and a new one that passes:

    curl -LO https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth
    python recall.py check https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/surface-volumes/8.64um-1.2m-116keV-volume-20250521134555.zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/surface-volumes/9.366um-1.2m-113keV-volume-20250821151531.zarr --model reader-v3.pth --out result

    20250902170441--4_b2       moved 8 px 0.980   moved 4 px 0.706   REMEMBERS: part of this map is not a reading
    20260220213127-w00         moved 8 px 0.992   moved 4 px 0.973   reads

`SURFACE_VOLUME` is a rendered surface (OME-Zarr), a folder or its https address; only the blocks needed are downloaded. It takes the windows with the clearest ink, reads each one in place,
8 pixels further (where nothing should change) and 4 pixels further, and says one of these:

| | |
|---|---|
| `reads` | the same reading in both places |
| `REMEMBERS` | r below 0.90 at 4 pixels, though it was stable at 8. Part of this map is not a reading |
| `cannot tell` | not even the 8-pixel reading was stable. It happens with the 128 px `ink_9um` checkpoints, which change a lot with any movement, on new surfaces too |

About a minute per surface without a graphics card (i7-14700F), 17 seconds with one (RTX 4070). `--box Y X H W` also draws both readings of a part, with Y and X multiples of `--step`.
It works with the checkpoints of the `ink_9um` family: Reader V3, Argus V3, Reader V4 and those trained with the same network.

**To make the whole map without the memory**, with the windows moved 4 pixels, the same size as the surface:

    python recall.py read SURFACE_VOLUME MAP.tif --model reader-v3.pth

With `--shift 0` it is the usual map. A surface of 4,600 x 24,000 pixels takes about a minute and a half with an RTX 4070.

**For any other program or model**, take away the first 4 rows and columns of the surface and read it as always:

    python recall.py trim SURFACE.zarr TRIMMED.zarr
    # run your own inference on both
    python recall.py compare MAP.tif MAP_TRIMMED.tif --out both.png

`python test_recall.py` checks the method on an invented surface, with a reader that reads and another that only knows the label. It needs no downloads and no model.

## Where the line is, and what it does not say

* The line, 0.90, was written in the program before measuring the 77 surfaces. The lowest new surface gave 0.907, so near the line look at the picture and not only at the number.
* **`reads` does not mean that the surface is new for the model.** 29 of the 38 training surfaces pass. The test finds maps that are visibly affected; it does not find out what a model was
  trained with.
* The moved reading of a training surface is more honest, but it is not a test on unseen data. For comparing models there is no substitute for surfaces that none of them has seen.
* Only 8-pixel steps bring the memory back. I have measured it and not explained it. For a network with other strides the distance could be another; try several with `--shift` in `trim`.
* The training labels were made from the team's ink maps of a finer scan of the same surfaces, so they are the output of another model and not the work of people. A lower precision
  against them means that the reading is further from what was taught, not always that it is further from the ink.
* The labels of the new surfaces come from the 2.4 µm scan and mark less than what the reader finds, hence their low precision. What counts there is that it does not change.

## Related

The labels of the training surfaces are those of [reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels) (MIT); the surfaces, scans and the labels of PHerc0841 are the Vesuvius Challenge's open data. MIT licence. The maps of the release are made from that open data and carry its licence, CC BY-NC 4.0.
