# View-Master reel maker: runbook

Turns one photograph into a matched stereo pair (`NN-L.png`, `NN-R.png`,
1255 x 1130 px, sRGB) for a physical View-Master reel. The code does the
rendering and the measuring. The agent supplies a few decisions per picture in
`scene.yaml` and reviews the QA pictures.

Do not write per-picture scripts and do not edit files in `work/`. If a
picture needs something the pipeline cannot express, add the capability to
`vmreel/` with a test.

## Conventions

- Coordinates in `scene.yaml` are source-photo pixels, x right, y down. Read
  them off `qa/grid.jpg`.
- Disparity `d = x_left - x_right`, in output pixels. Positive is in front of
  the reel window, negative behind. Each eye carries half: the left image moves
  a point right by `d/2`, the right image left by `d/2`.
- The cameras are level and parallel. Pixels move along their own row only.
- Family photographs stay on this machine. Every model runs locally. Do not
  send a source photo or anything derived from it to an outside service.
- Git carries text only. `vmreel/guard.py` refuses every binary file, and every
  run of 512 or more base64 characters inside a text file, unless its SHA-256
  is in `.guard-allowlist`. It runs before each commit and each push once
  `uv run vmreel guard --install` has been run in the clone. Do not add an
  allowlist entry, `git add -f` an ignored path, or pass `--no-verify` unless
  the user approves that file by name. Photos, arrays, and PDFs that show
  photos live in `scenes/<name>/` and `reels/<name>/`, which git ignores.
- `scenes/02-cat` is the one scene tracked in full: a CC0 photograph from
  Wikimedia Commons with its `scene.yaml`, rendered pair, and `qa/` pictures.
  Read it as a finished example. After rerunning it, replace its entries in
  `.guard-allowlist` with the new hashes that `uv run vmreel guard` prints.
  The print page's **See an example** button loads `out/02-L.png` and
  `out/02-R.png` from this scene.

## Commands

```bash
uv run vmreel init ~/Pictures/IMG_4704.heic --slot 1 --name bubble-bath   # new scene folder
uv run vmreel run scenes/01-bubble-bath                                   # run stale stages
uv run vmreel run scenes/01-bubble-bath --from disparity                  # force from a stage on
uv run vmreel run scenes/01-bubble-bath --set budget.near=20              # try a value without editing
uv run vmreel status scenes/*                                             # stale stages, last verdict
uv run vmreel reel reels/family.yaml                                      # all scenes of a reel
uv run vmreel calibrate scenes/01-bubble-bath --budgets 20 28 36          # one scene, three depths
uv run pytest                                                             # after any change to vmreel/
uv run vmreel guard --install                                             # once per clone: commit and push hooks that keep photos out of git
uv run vmreel guard                                                       # check every tracked file for photo content
```

The hooks run a copy of `vmreel/guard.py` kept in the hooks directory. Run
`vmreel guard --install` again after changing that file.

`run` exits 0 on PASS or WARN and 2 on FAIL. Editing `scene.yaml` reruns only
the stages that depend on the edited keys. After changing code in `vmreel/`,
pass `--from <stage>` (or bump the stage's number in `VERSIONS` in
`vmreel/scene.py`), because cached outputs do not track code changes.

## Stages

| Stage | What it does | Writes | Look at |
|---|---|---|---|
| `ingest` | Loads the photo upright in sRGB, fixes the crop, builds the working canvas (at most 2 working px per output px) | `work/image.npy`, `work/ingest.json` | `qa/grid.jpg`: red box is the crop, green box the visible window |
| `depth` | Depth Pro 2 on the whole photo, plus a mirrored pass for a confidence map | `work/depth.npz` | |
| `landmarks` | MediaPipe face landmarks; pupils become the focus | `work/landmarks.json` | |
| `disparity` | Depth corrections, focus on the window, depth curve, budget, side-edge hold | `work/disparity.npy` | `qa/disparity.jpg`: white contour is the window plane, cross is the focus |
| `matte` | Finds occlusion edges, solves a soft matte along them, gives each side its own disparity | `work/matte.npz` | `qa/matte.jpg`: magenta is the front layer, cyan the plate zone |
| `plate` | LaMa paints the far surface under each near edge; grain is matched | `work/plate.npy` | `qa/plate.jpg`: near objects look shaved at their edges |
| `render` | Warps and composites both eyes, exports the PNGs | `out/NN-L.png`, `out/NN-R.png` | |
| `qa` | Measures the finished PNGs and builds review pictures | `qa/checks.json`, `qa/*.jpg`, `qa/wiggle.gif` | everything below |

## Procedure for one picture

1. **Create the scene.** `vmreel init <photo> --slot N --name short-name`. Use
   the camera original (HEIC or full-size JPEG), not an export or a screenshot.
2. **Run it once with defaults**, then open `qa/grid.jpg` and `qa/disparity.jpg`.
3. **Decide the crop.** Set `crop.center` and `crop.height`. Keep important
   detail inside the green box in `qa/grid.jpg`. A prominent object should not
   be cut by the left or right edge unless it belongs behind the window.
4. **Decide the focus.** With a face in the picture the pupils are used
   automatically. Otherwise set `focus.mode: point` and `focus.point` to the
   main point of attention. Check that the white contour in `qa/disparity.jpg`
   passes through it.
5. **Correct the depth.** Compare `qa/disparity.jpg` with the photo. Depth
   models misread mirrors, windows, glass, screens, framed pictures, posters,
   printed text, and reflections on water. Fix each with an entry under
   `corrections` (see below). Check the ordering of overlapping objects.
6. **Decide the budget.** Defaults are `near: 16`, `far: -12`. Pin
   `budget.near_point` to the nearest important detail when something
   unimportant is nearer (a blurred hand at the frame edge, a foreground leaf).
   Use a smaller budget for a scene with little real depth. All scenes of one
   reel should share a budget; set it in the reel file.
7. **Run again and review** (next section). Change `scene.yaml` and rerun until
   the verdict is PASS or WARN with warnings you accept, and the pictures show
   no artifact.
8. **Report** the three check details from the `qa` stage output: near detail,
   window-plane detail, far detail, each with its measured parallax. Name them
   by looking at `qa/details.jpg`.

## Review

Numbers first: `qa/checks.json`.

| Check | Fails when |
|---|---|
| Focus | the focus point is more than 0.3 px off the window |
| Vertical drift | any measured point drifts more than 0.15 px between the eyes |
| Budget | parallax passes 1.3 x the budget on either side |
| Side edges | anything sits more than +0.5 px in front of the window in the outer 6 px of the visible frame |
| File | size, mode, or colour profile is wrong |

Warnings: measured parallax more than 0.6 px from the design, texture
stretched more than 50%, pixels with no source, a fallback fill in place of
LaMa, no focus found, a budget limit that bound.

Then the pictures. The checks cannot see these:

- `qa/edges.jpg`: enlarged crops of the largest depth jumps, centre / left /
  right. Look for a pale or dark fringe along a foreground edge (halo), a
  contour drawn twice, smeared or repeated texture in the sliver beside an
  edge, and hair or fur stuck to the background.
- `qa/details.jpg`: the near, window, and far check points. The cross marks the
  same output pixel in all three columns: the window detail must sit under it
  in both eyes, the near detail to its right in the left eye and to its left
  in the right eye, the far detail the other way round.
- `qa/plate.jpg`: fills should continue the background. A fill that repeats
  the foreground object means the context is too narrow: raise `plate.context`.
- `qa/matte.jpg`: the magenta band should follow every real occlusion contour
  and nothing else. Bands across a continuous surface mean `layers.jump` is too
  low or the depth has a false step there.
- `qa/anaglyph.jpg` (red-cyan glasses), `qa/pair_parallel.jpg`,
  `qa/pair_cross.jpg` (free viewing), `qa/wiggle.gif`: overall depth
  impression. Show these to the user for a decision on strength.

Have a second agent review `qa/edges.jpg`, `qa/details.jpg`, and the pair
without the design notes when one is available; the author of `scene.yaml`
tends to see what was intended.

## scene.yaml

Every key is optional. Defaults are in `DEFAULTS` in `vmreel/scene.py`.

```yaml
title: Bubble Bath
slot: 1                      # output prefix: 01-L.png, 01-R.png

crop:
  center: [982, 805]         # source pixels
  height: 1378               # source pixels; width follows 1255:1130

focus:
  mode: auto                 # auto (eyes of the largest face, else frame centre) | eyes | point
  point: [x, y]
  face: 0                    # which face, when several are found

budget:
  near: 16                   # disparity of the nearest important detail
  far: -12                   # disparity of the far background
  near_point: [x, y]         # pins the nearest important detail; default is the 99.7th percentile
  far_point: [x, y]
  max_ratio: 6               # how much harder the near side may be stretched than the far side
  max_hyper: 12              # largest camera spacing in eye-spacings, for distant scenes

curve:
  equalize: 0.35             # 0 = plain camera geometry; higher gives objects more relief and gaps less
  subject_weight: 3          # extra weight of faces when sharing out the budget
  confidence: 0.5            # how strongly doubtful depth is flattened

corrections:                 # applied in order
  - region: {box: [x0, y0, x1, y1]}        # or ellipse: [cx, cy, rx, ry] or polygon: [[x, y], ...]
    op: plane                              # see table
    feather: 20                            # source pixels
    value: 0

edges:
  taper: 0.06                # fraction of the width over which near objects ease to the window at a side edge

layers:
  jump: 2.5                  # disparity step that is treated as an occlusion edge
  band: 10                   # matting band half-width, output pixels; raise for long loose hair

plate:
  method: lama               # lama | diffuse (smooth fill, no network)
  context: 4
  grain: 1.0

depth:
  model: depthpro2-l         # depthpro2-s | -b | -l | -h
  max_side: 2048
  file: null                 # nearness map made elsewhere (npy/npz/PNG, larger = nearer) instead of the model
```

Correction operations:

| `op` | Effect | Typical use |
|---|---|---|
| `plane` | continues the surrounding surface through the region | mirror, window, framed picture, screen, poster |
| `flatten` | sets the region to its median depth | a reflection or print the model gave relief to |
| `scale` | multiplies the region's relief about its median by `value` | relief too strong or too weak on one object |
| `offset` | adds `value` px of disparity after the curve | nudge an object nearer (+) or farther (-) |
| `set` | sets disparity to `value` px after the curve | pin a region to an exact plane |

## Depth strength

- A stereo-slide guideline caps total deviation at 1/30 of the image width:
  39 px across the 1175 px visible window. The default budget totals 28 px.
- `budget.near` / `budget.far` set the total. `curve.equalize` and
  `budget.max_ratio` set how it is shared: higher values give the subject more
  roundness and compress the empty space behind it.
- With eyes on the window, a face has little depth in front of it. Reaching
  `near` on a nose tip needs a high `max_ratio`; values above about 8 make a
  face look caricatured.
- A real object in front of the window that touches no frame edge reads as
  coming out of the viewer. Use it once per picture at most.
- `vmreel calibrate` renders one scene at several totals and writes
  `calibration/print.html`, a print page with each total as the caption. Print
  that as a test reel, choose in the viewer, and use that total for every reel.

## Reels

```yaml
# reels/family-2026.yaml
name: family-2026
title: Family 2026           # printed around the hub of the paper face; optional
defaults:
  budget: {near: 16, far: -12}
scenes:                      # slot order; a reel holds 7 pairs
  - scenes/01-bubble-bath
  - scene: scenes/02-writing
    overrides: {budget: {near: 10}}
```

`vmreel reel` runs every scene with the shared values, copies the pairs to
`reels/<name>/`, and writes `contact.jpg`, `reel.json` and `print.html` there.
`print.html` is `printing/index.html` with this reel loaded: the pairs, each
scene's `title` as its caption, and its QA verdict. Open it to preview the
pairs in 3D and print the film and paper faces. It refers to the PNGs by file
name and sends nothing anywhere. Change the page in `printing/index.html`, then
run `vmreel reel` again to refresh the copy.

## Limits

- Two layers per pixel. A wisp of a near object in front of a thin middle
  object in front of a background resolves only the nearest edge.
- Depth comes from a single photo. Transparent and mirrored surfaces need a
  correction every time.
- Depth Pro 2 weights are licensed for research use only. Reels for sale need
  a different depth model behind `depth.file` or a new backend in
  `vmreel/depth.py`.
- Depth embedded in portrait-mode HEIC files is detected and counted in the
  `ingest` summary but not used yet.
