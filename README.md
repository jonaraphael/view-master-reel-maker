# View-Master reel maker

Turns a single photograph into a matched left/right pair for a physical
View-Master reel: `NN-L.png` and `NN-R.png`, 1255 x 1130 px, sRGB, with a
1175 x 1050 visible window and 40 px of bleed.

The photograph is the centre view. A depth model measures the scene, the
picture is split into soft layers along its occlusion edges, the surface
hidden behind each edge is painted once, and both eyes are rendered from the
same layers. Pixels only move along their own row.

`AGENTS.md` is the runbook for doing a picture, for a person or a coding agent.

## Example

[`scenes/02-cat`](scenes/02-cat) is a finished scene. Its source photograph,
`scene.yaml`, the rendered pair in `out/`, and every review picture in `qa/`
are tracked, so each step of the runbook can be compared with its result.

| Photograph, crop in red, visible window in green | Designed disparity, window plane in white | Depth impression |
|---|---|---|
| ![Cat sitting on a garden wall, with the crop and window boxes drawn over a pixel grid](scenes/02-cat/qa/grid.jpg) | ![Disparity map: the cat's face at the window, the plants behind it](scenes/02-cat/qa/disparity.jpg) | ![The left and right views alternating](scenes/02-cat/qa/wiggle.gif) |

The pair for parallel free viewing. `qa/pair_cross.jpg` is the cross-eyed
version and `qa/anaglyph.jpg` the red-cyan one.

![Left-eye and right-eye views side by side](scenes/02-cat/qa/pair_parallel.jpg)

[`scene.yaml`](scenes/02-cat/scene.yaml) holds three decisions:

- **Crop.** Ear tips, tail tip and front paws sit inside the visible window.
- **Focus.** The pupil of the nearer eye, set by hand because the face finder
  knows human faces only. The head is the nearest thing in the picture, so the
  whole scene lies behind the window: chest -2 px, front paws -3, tail -5,
  the plants -9, the park behind them -11 to -12. The near half of the
  budget stays unused.
- **`layers.jump: 1.5`.** With 12 px from front to back, the contours of the
  legs, the tail and the leaves step less than the default 2.5 px, and an edge
  under the threshold is stretched instead of cut. At 2.5 the vertical-drift
  check failed at 0.26 px (limit 0.15) at a point in the foliage. At 1.5
  those contours are cut as layers, drift is 0.10 px, and the verdict is PASS
  with no warnings.

Measured on the finished PNGs: the near and window details are both the pupil
(+0.03 px and 0.00 px), and the far detail is an out-of-focus spot in the park
seen through the foliage at the top-left corner (-11.27 px, design -11.42).
A second reviewer found no halo, doubled contour or mismatch between the eyes
in `qa/edges.jpg` and the pair; in the enlarged crop the white chest fur shows
a fine row-by-row serration against the dark leaves.

`uv run vmreel run scenes/02-cat --force` rebuilds it in about 5.5 minutes on
an Apple silicon Mac, 4.8 of them in the fill stage.

Photograph: ["Cat Queen of Horniman Circle in Mumbai"](https://commons.wikimedia.org/wiki/File:Cat_Queen_of_Horniman_Circle_in_Mumbai..JPG)
by Rudolph.A.furtado, CC0 1.0, 3840 px rendition from Wikimedia Commons.

## Setup

Apple silicon Mac, [uv](https://docs.astral.sh/uv/), and an arm64 Python 3.12.

```bash
uv venv --python cpython-3.12-macos-aarch64-none
uv sync
uv run pytest
uv run vmreel guard --install
```

The last command installs git hooks that keep photographs out of commits and
pushes (see below).

Model weights download on first use into `checkpoints/` (Depth Pro 2 large
1.3 GB plus a 94 MB field-of-view estimator, big-LaMa 200 MB, MediaPipe face
landmarker 4 MB). Everything runs locally.

## Frame the pictures

```bash
uv run vmreel frame
```

The framing tool opens in the browser, served from this machine only. The same
page is at
[jonaraphael.com/viewmaster/framing](https://jonaraphael.com/viewmaster/framing/)
and runs there with nothing installed ([below](#on-the-website)). Drop
photographs on the page, then for each one:

- **Frame it.** The viewfinder has the proportions of the reel picture. The
  rounded outline is the 1175 x 1050 visible window and the dashed box the
  whole 1255 x 1130 picture with its bleed. Drag the photograph to move it,
  drag a handle to scale it, drag outside the photograph to rotate it. Shift
  keeps a move on one axis and snaps a rotation to 15 degrees, Alt scales
  about the centre of the frame, the wheel zooms about the pointer, the arrow
  keys nudge, and Cmd/Ctrl+Z steps back. The panel takes typed values and has
  quarter-turn buttons, a straighten slider and **Fill frame**.
- **Hide what is cut off.** A click outside the window switches the part of
  the photograph outside it between dimmed and hidden.
- **See it printed.** **Shown as** switches the window between the photograph
  and a model of a laser print on transparency at 230 or 170 lines per inch:
  about 106 or 79 toner dots across the 11.75 mm window.
- **Put it in a reel.** Drag the photograph into one of the seven slots of a
  reel. Drag it to another slot, to another reel, or back to the photographs
  to change that. **Add reel** names a new reel at any time.
- **See what is left.** A photograph not framed yet is drawn whole inside a
  dashed outline. A framed one takes the shape of the reel window and a tick,
  and the tray counts them. **Fill frame** frames a photograph that is right
  as first shown.
- **Clear the table.** Drag a photograph onto the trash can, from the tray or
  from a slot. Its folder goes to the system Trash.

Every change is saved as it is made, and the folder is the only state:

```
scenes/garden-cat/source.jpg     the photograph as dropped, untouched
scenes/garden-cat/scene.yaml     crop.center, crop.height, crop.rotate, title, slot
reels/family-2026.yaml           the reel's title and which scene is in which slot
```

Stop with **Done** or Ctrl-C and run `uv run vmreel frame` again later: the
same photographs, framings and reels come back, including reels made in
earlier sessions. **Done** prints the `vmreel reel` command for each reel, and
the stereo work starts from the folders above ([Print a reel](#print-a-reel)).

### On the website

[jonaraphael.com/viewmaster/framing](https://jonaraphael.com/viewmaster/framing/)
is that page with no tool behind it. The browser reads, frames and stores the
photographs, and the page's content policy allows no network request, so
nothing is uploaded. It keeps the same `scenes/` and `reels/` in one of two
places:

- **In the browser**, in any browser. Photographs, framings and reels come back
  on the next visit. **Download folder** saves them as
  `viewmaster-frames.zip`.
- **In a folder on disk**, in Chrome and Edge. **Open a folder** reads and
  writes `scenes/` and `reels/` in a folder you choose, saving each change as
  it is made. A checkout of this repository is such a folder, and so is an
  unzipped `viewmaster-frames`.

A browser frames the formats it can display: JPEG, PNG and WebP in all of
them, HEIC in Safari. `uv run vmreel frame` reads HEIC, TIFF and DNG whatever
the browser. The trash can there removes the page's copy: **Undo** brings it
back for 12 seconds in the browser's storage, and a folder on disk is asked
about first. **Start over** empties the browser's storage after a warning
that offers the download.

The stereo work runs on this machine, on the folder where it lies:

```bash
uv run vmreel frame --root ~/Downloads/viewmaster-frames              # carry on framing with the local tool
uv run vmreel reel ~/Downloads/viewmaster-frames/reels/<name>.yaml    # build a reel; its scenes are found beside it
```

## One picture

Without the framing tool, a scene starts from the command line:

```bash
uv run vmreel init ~/Pictures/IMG_4704.heic --slot 1 --name bubble-bath
uv run vmreel run scenes/01-bubble-bath
open scenes/01-bubble-bath/qa/wiggle.gif scenes/01-bubble-bath/qa/edges.jpg
```

Edit `scenes/01-bubble-bath/scene.yaml` (crop, focus, depth budget, depth
corrections) and run again; only the affected stages rerun. The pair lands in
`scenes/01-bubble-bath/out/`.

## Print a reel

```bash
uv run vmreel reel reels/<name>.yaml
open reels/<name>/print.html
```

`vmreel reel` builds the seven scenes of a reel and writes a print page beside
the 14 PNGs, with the reel already loaded. The page previews each pair in 3D,
lays out the film disc and the paper faces at actual size, and shows how to cut
and assemble them. The same page is at
[jonaraphael.com/viewmaster](https://jonaraphael.com/viewmaster/) for pairs
made elsewhere, and its **See an example** button loads the cat pair from the
section above. The [printing guide](printing/README.md) covers print stock,
fit-test PDFs, dimensions, and film labs.

## Layout

```
AGENTS.md            runbook: stages, decisions per picture, review, scene.yaml reference
vmreel/
  ingest.py          photo -> working canvas
  depth.py           Depth Pro 2 (or a depth file)
  landmarks.py       face landmarks -> focus
  disparity.py       depth -> designed disparity map
  matte.py           occlusion edges -> soft front/back layers
  plate.py           LaMa fill behind near edges, grain match
  render.py          forward scanline warp, compositing, export
  qa.py              measurements on the PNGs, review pictures
  reel.py            reel builds and depth calibration
  frame.py           framing tool: local server, edits to scene.yaml and reel files
  guard.py           refuses photographs at commit and push
tests/               synthetic scenes with known geometry
scenes/<name>/       source photo, scene.yaml, work/, qa/, out/
reels/               reel definitions; collected pairs and their print page
framing/             the framing tool's page; also published, where it keeps the folder itself
printing/            print page, toner-dot comparison, fit-test PDFs, printing guide
checkpoints/         model weights (not tracked)
```

Photographs, intermediates, and outputs are excluded from git by
`.gitignore`; `scene.yaml` files are tracked. The hooks from
`vmreel guard --install` check content as well: a commit or push that carries
a binary file, or a picture embedded as base64 in a text file, is refused
unless its SHA-256 is listed in `.guard-allowlist`. That list holds the four
vector fit-test proofs in `printing/proofs/`, the NASA portrait and its
screened versions in `printing/assets/dots/`, and the files of the example
scene `scenes/02-cat`. `.gitignore` un-ignores each of those paths.

## Models and licences

| Model | Used for | Licence note |
|---|---|---|
| [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | depth | weights: research use only |
| [big-LaMa](https://github.com/advimman/lama), TorchScript export from [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting) | background plate | Apache 2.0 |
| [MediaPipe face landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | pupils | Apache 2.0 |

`depth.file` in `scene.yaml` accepts a nearness map from any other source.
