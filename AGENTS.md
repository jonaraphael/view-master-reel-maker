# View-Master reel maker: runbook

Turns one photograph into a matched stereo pair (`NN-L.png`, `NN-R.png`,
1255 x 1130 px, sRGB) for a physical View-Master reel. The code does the
rendering and the measuring. A person frames each photograph and fills the
reels in the framing tool. The agent supplies the remaining decisions per
picture in `scene.yaml` and reviews the QA pictures.

Do not write per-picture scripts and do not edit files in `work/`. If a
picture needs something the pipeline cannot express, add the capability to
`vmreel/` with a test.

## Conventions

- Coordinates in `scene.yaml` are source-photo pixels, x right, y down. Read
  them off `qa/grid.jpg`. They stay source-photo pixels when the crop is
  rotated: the grid shows the photograph unturned, with the crop drawn as a
  tilted box and a tick on its top edge.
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
uv run vmreel frame                                                       # framing tool: drop photos, frame them, fill reels
uv run vmreel frame ~/Pictures/IMG_47*.heic                               # the same, with these photos added first
uv run vmreel frame --root ~/Downloads/viewmaster-frames                  # the same, on a folder of scenes/ and reels/ elsewhere
uv run vmreel init ~/Pictures/IMG_4704.heic --slot 1 --name bubble-bath   # new scene folder, without the tool
uv run vmreel run scenes/01-bubble-bath                                   # run stale stages
uv run vmreel run scenes/01-bubble-bath --from disparity                  # force from a stage on
uv run vmreel run scenes/01-bubble-bath --set budget.near=20              # try a value without editing
uv run vmreel status scenes/*                                             # stale stages, last verdict
uv run vmreel reel reels/family.yaml                                      # all scenes of a reel
uv run vmreel reel ~/Downloads/viewmaster-frames/reels/family.yaml        # a reel elsewhere; its scenes are found beside it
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

## Framing tool

`uv run vmreel frame` serves `framing/index.html` on 127.0.0.1 and opens it in
the browser. A person drops photographs on the page, moves, scales and rotates
each one under a viewfinder with the proportions of the reel picture, previews
it as a laser print on transparency, and drags it into a slot of a reel. The
page sends nothing outside this machine, and the server answers only requests
that carry the token in the printed address.

The folder is the only state. Stop the tool with **Done** or Ctrl-C and start
it again later: it shows the same photographs, framings and reels.

| The person does | The tool writes |
|---|---|
| drops `Garden Cat.jpg` | `scenes/garden-cat/source.jpg`, the untouched original, and `scenes/garden-cat/scene.yaml` |
| moves, scales, rotates | `crop.center`, `crop.height`, `crop.rotate` in that `scene.yaml` |
| types a caption | `title` in that `scene.yaml` |
| adds a reel and names it | `reels/<name>.yaml` |
| drags a photograph into a slot | the `scenes` list of the reel file, one `scene` and `slot` per entry, and `slot` in `scene.yaml` |
| drags a photograph onto the trash can | the scene leaves its reel, then `scenes/<name>/` goes to `~/.Trash` |

The tool edits `scene.yaml` and reel files as text. Comments, `defaults`,
`overrides` and every other key stay as they were. It keeps its preview
pictures in `work/frame-preview.jpg`, `work/frame-thumb.jpg` and
`work/frame.json`.

A photograph counts as framed once its `scene.yaml` has a `crop`. The page
draws an unframed one whole inside a dashed outline and a framed one as the
reel window with a tick, and counts the framed ones above the tray. **Fill
frame** writes the crop of a photograph that is right as first shown.

A scene from the tool arrives with its crop decided. Leave `crop` as it is
unless the user asks for a change, and start the procedure below at step 4.
On **Done** the tool prints one `uv run vmreel reel reels/<name>.yaml` line per
reel with a filled slot, and lists the scenes that are in no reel.

### The page without the tool

`framing/index.html` is also published at
<https://jonaraphael.com/viewmaster/framing/>. Opened from there, or from any
static host, it keeps the folder itself and makes no network request: its
content policy is `default-src 'none'`. `vmreel frame` serves the same file
with the `frame-host` script block set to `true`, which tells the page to talk
to the tool.

| Where the page keeps the work | Browsers | How it reaches this machine |
|---|---|---|
| the browser's storage for the site | all | **Download folder** saves `viewmaster-frames.zip`: `scenes/` and `reels/` under one top folder |
| a folder the person opens | Chrome, Edge | written in place as each change is made |

Either way the files are the ones in the table above, minus the `work/`
previews. A scene from the page arrives with its crop decided, like one from
the tool. Build a reel where the folder lies with
`uv run vmreel reel <folder>/reels/<name>.yaml`: a relative `scene` path is
looked up beside the reel file first, then in this checkout. Outputs land in
`<folder>/reels/<name>/` and in each scene folder.

- The page's script block `folder-code` does in the browser what
  `vmreel/frame.py` does for the tool. `tests/test_frame_page.py` runs that
  block under node and holds the two to the same files; change them together.
- The page reads the plain YAML this repository writes. A file with anchors,
  tags, block scalars or values spread over several lines is listed as
  unreadable and left as it is; `vmreel frame --root <folder>` reads it.
- A browser frames only the formats it displays: JPEG, PNG and WebP in all of
  them, HEIC in Safari. The tool reads HEIC, TIFF and DNG in any browser.
- The trash can has no system Trash behind it there. In the browser's storage
  a removed photograph comes back with **Undo** for 12 seconds. In a folder on
  disk the page asks first and then deletes `scenes/<name>/` for good.
- **Start over** empties the browser's storage: every photograph, framing and
  reel. Its warning offers **Download folder**, **Cancel** and **Clear
  everything**. The button is absent with the tool and with a folder on disk,
  where starting over means opening another folder.
- The homepage repository publishes the page (`tools/sync-viewmaster.py`
  there). The copy on the site follows `main`.

## Stages

| Stage | What it does | Writes | Look at |
|---|---|---|---|
| `ingest` | Loads the photo upright in sRGB, fixes the crop, turns the photo by `crop.rotate`, builds the working canvas (at most 2 working px per output px) | `work/image.npy`, `work/ingest.json` | `qa/grid.jpg`: red box is the crop, green box the visible window |
| `depth` | Depth Pro 2 on the whole photo, turned by the nearest quarter turn so the model sees it upright, plus a mirrored pass for a confidence map | `work/depth.npz` | |
| `landmarks` | MediaPipe face landmarks; pupils become the focus | `work/landmarks.json` | |
| `disparity` | Depth corrections, focus on the window, depth curve, budget, side-edge hold | `work/disparity.npy` | `qa/disparity.jpg`: white contour is the window plane, cross is the focus |
| `matte` | Finds occlusion edges, solves a soft matte along them, gives each side its own disparity | `work/matte.npz` | `qa/matte.jpg`: magenta is the front layer, cyan the plate zone |
| `plate` | LaMa paints the far surface under each near edge; grain is matched | `work/plate.npy` | `qa/plate.jpg`: near objects look shaved at their edges |
| `render` | Warps and composites both eyes, exports the PNGs | `out/NN-L.png`, `out/NN-R.png` | |
| `qa` | Measures the finished PNGs and builds review pictures | `qa/checks.json`, `qa/*.jpg`, `qa/wiggle.gif` | everything below |

## Procedure for one picture

1. **Create the scene.** A scene framed in the framing tool already exists as
   `scenes/<name>/`. Otherwise `vmreel init <photo> --slot N --name short-name`.
   Use the camera original (HEIC or full-size JPEG), not an export or a
   screenshot.
2. **Run it once with defaults**, then open `qa/grid.jpg` and `qa/disparity.jpg`.
3. **Decide the crop**, unless the framing tool set it. Set `crop.center` and
   `crop.height`, and `crop.rotate` to level a tilted horizon or turn the
   picture. Keep important detail inside the green box in `qa/grid.jpg`. A
   prominent object should not be cut by the left or right edge unless it
   belongs behind the window.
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
| Vertical drift | any measured point drifts more than 0.15 px between the eyes, beyond twice its own measuring error |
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
  center: [982, 805]         # source pixels; the point of the photo at the middle of the picture
  height: 1378               # source pixels; width follows 1255:1130
  rotate: 0                  # degrees the photo is turned clockwise under the frame, about `center`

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
  relief: 2                  # each object's own shape, as a multiple of what the curve gives it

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

`crop.rotate` splits into whole quarter turns, which move pixels without
resampling them, and a tilt within 45 degrees either way, which resamples the
photo once. A tilted frame that reaches past the photograph is filled with the
photo's mirror image there, and `ingest` reports it as a warning. `vmreel
frame` writes all three `crop` keys.

Correction operations:

| `op` | Effect | Typical use |
|---|---|---|
| `plane` | continues the surrounding surface through the region | mirror, window, framed picture, screen, poster |
| `flatten` | sets the region to its median depth | a reflection or print the model gave relief to |
| `scale` | multiplies the region's relief about its median by `value` | relief too strong or too weak on one object |
| `offset` | adds `value` px of disparity after the curve | nudge an object nearer (+) or farther (-) |
| `set` | sets disparity to `value` px after the curve | pin a region to an exact plane |
| `lift` | brings whatever lies behind `value` px forward to it after the curve, and leaves nearer things as they are | the background beside a person, raised to the outline's disparity so no ghost outline shows, while the person keeps their shape |
| `ramp` | adds a slope after the curve: `value: [a, b]` px, `a` at the point `from: [x, y]`, `b` at `to: [x, y]`, level beyond either end | a hat brim, a table top or an arm reaching toward the camera; a depth map tilted like the print it was photographed from |

`flatten`, `plane` and `scale` never push anything farther than the farthest
point of the depth map: a `scale` whose feather reaches the sky would otherwise
shift the far end of the curve.

## Depth strength

- A stereo-slide guideline caps total deviation at 1/30 of the image width:
  39 px across the 1175 px visible window. The default budget totals 28 px.
- `budget.near` / `budget.far` set the total. `curve.equalize` and
  `budget.max_ratio` set how it is shared: higher values give the subject more
  roundness and compress the empty space behind it.
- The curve shares the budget by depth, so the gaps between objects take most
  of it and a head or an arm keeps 1 to 3 px of shape: it reads as a flat cut-out
  on its own level. `curve.relief` adds each object's shape again without moving
  the object: an edge-aware smoothing of the depth (`RELIEF_SCALE`, `RELIEF_RANGE`
  in `vmreel/disparity.py`) keeps the layout and the steps between objects, and
  what lies above or below it is the shape. The default 2 doubles it; an
  object the curve compressed gets its shape back at the curve's average gain.
  At 3 it looks caricatured. The added shape never rises more than
  `RELIEF_STEP` px within the matte's window, so fine detail (glasses, fingers,
  petals, hair) gains no new occlusion edge and no fill beside it. The focus
  stays on the window, a side the shape makes shorter is stretched back to the
  curve's end, and a side it makes longer keeps its length up to the budget:
  with the eyes of the nearest face on the window, the nose comes forward.
- `set` flattens whatever it covers, and stacked `offset` bands make terraces.
  Keep both off the surfaces of people: `lift` and `ramp` do those jobs and
  leave the shape in place.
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
  - scene: scenes/garden-cat  # as the framing tool writes an entry
    slot: 5                    # the slot, whatever the entry's place in the list
```

An entry without `slot` takes its place in the list as its slot. The framing
tool writes `slot` on every entry and names scene folders without a slot
prefix, so a photograph can change slot or reel without its folder changing
name. The output files take the slot of the reel being built: `05-L.png`,
`05-R.png`.

`vmreel reel` runs every scene with the shared values, copies the pairs to
`reels/<name>/`, and writes `contact.jpg`, `reel.json` and `print.html` there.
`print.html` is `printing/index.html` with this reel loaded: the pairs, each
scene's `title` as its caption, and its QA verdict. Open it to preview the
pairs in 3D and print the film and paper faces. It refers to the PNGs by file
name and sends nothing anywhere. Change the page in `printing/index.html`, then
run `vmreel reel` again to refresh the copy.

- **Photo**, **Print, 230 lpi** and **170 lpi** set how the page shows the pair
  on screen: on the stage, in the 3D preview and in the wiggle. The print
  settings draw the window as a laser print on transparency. The sheets and
  the printer get the pictures unchanged.
- The page's script block `toner-code` holds the same print model as the
  framing page (`screens` and `drawPrint` in `framing/index.html`).
  `tests/test_reel.py` runs both under node and holds them to the same dots;
  change them together.
- The right eye's four screens are turned 22.5 degrees (`RIGHT_TURN` in
  `toner-code`), so that the dots of the two eyes do not fuse into one sheet
  in the 3D preview. A printed film has no such turn: its two pictures lie the
  same way up, and their grids differ by a shift.
- Chrome shows a picture that a page opened from disk loaded by file name and
  refuses to let the page read it. `print.html` opened with `open` therefore
  stays on **Photo**, with a line that says to drop the reel folder on the
  page. Pictures dropped or chosen are read as files and take every setting.
  So do pictures loaded by name once the page is served over http.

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
