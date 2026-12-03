# View-Master reel maker

Turns a single photograph into a matched left/right pair for a physical
View-Master reel: `NN-L.png` and `NN-R.png`, 1255 x 1130 px, sRGB, with a
1175 x 1050 visible window and 40 px of bleed.

The photograph is the centre view. A depth model measures the scene, the
picture is split into soft layers along its occlusion edges, the surface
hidden behind each edge is painted once, and both eyes are rendered from the
same layers. Pixels only move along their own row.

`AGENTS.md` is the runbook for doing a picture, for a person or a coding agent.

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

## One picture

```bash
uv run vmreel init ~/Pictures/IMG_4704.heic --slot 1 --name bubble-bath
uv run vmreel run scenes/01-bubble-bath
open scenes/01-bubble-bath/qa/wiggle.gif scenes/01-bubble-bath/qa/edges.jpg
```

Edit `scenes/01-bubble-bath/scene.yaml` (crop, focus, depth budget, depth
corrections) and run again; only the affected stages rerun. The pair lands in
`scenes/01-bubble-bath/out/`.

## Print a reel

Run `uv run vmreel reel reels/<name>.yaml` with seven scenes, then load the 14
PNGs from `reels/<name>/` into the [whole-reel template](printing/whole-reel-template.html).
The [printing guide](printing/README.md) includes fit-test PDFs, assembly instructions,
a cut-apart option, a print-resolution comparison, and film lab contacts.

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
  guard.py           refuses photographs at commit and push
tests/               synthetic scenes with known geometry
scenes/NN-name/      source photo, scene.yaml, work/, qa/, out/
reels/               reel definitions and collected pairs
checkpoints/         model weights (not tracked)
```

Photographs, intermediates, and outputs are excluded from git by
`.gitignore`; `scene.yaml` files are tracked. The hooks from
`vmreel guard --install` check content as well: a commit or push that carries
a binary file, or a picture embedded as base64 in a text file, is refused
unless its SHA-256 is listed in `.guard-allowlist`. That list holds the three
vector print proofs and the NASA portrait in `printing/print-resolution.html`.

## Models and licences

| Model | Used for | Licence note |
|---|---|---|
| [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | depth | weights: research use only |
| [big-LaMa](https://github.com/advimman/lama), TorchScript export from [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting) | background plate | Apache 2.0 |
| [MediaPipe face landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | pupils | Apache 2.0 |

`depth.file` in `scene.yaml` accepts a nearness map from any other source.
