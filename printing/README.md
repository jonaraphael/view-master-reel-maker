# Print and assemble a reel

A reel is one film disc between two paper faces. The film carries seven stereo scenes, 14 pictures, around its rim. [`index.html`](index.html) previews each pair, lays out both layers at actual size, and shows how to cut, stack and test them. It is published at <https://jonaraphael.com/viewmaster/> and opens straight from this folder. The page reads your pictures in the browser and sends them nowhere. **See an example** loads the finished pair of [`scenes/02-cat`](../scenes/02-cat) as scene 1.

## From pairs to paper

1. **Build the reel.** `uv run vmreel reel reels/<name>.yaml` collects the 14 PNGs in `reels/<name>/` and writes `print.html` beside them.
2. **Open it.** `open reels/<name>/print.html` starts with the reel loaded: pictures, scene titles as captions, and each scene's QA verdict. For pairs made elsewhere, open `index.html` and drop the pictures, or their whole folder, anywhere on the page. Files named `01-L.png` through `07-R.png` go to their places and other files are skipped. One picture dropped on an L or R place fills that place whatever its name.
3. **Check the pairs.** **Advance** turns the reel one scene, as the viewer's lever does. **3D preview** shows each pair alone on black for cross-eyed or parallel viewing; drag an edge or the slider until the pair fuses easily. **Wiggle** alternates the two eyes. **Photo**, **Print, 230 lpi** and **170 lpi**, under the pair and in the 3D preview, set how the page shows the pair, in the 3D preview and the wiggle too: as photographic film holds it, or as a laser print on transparency, in cyan, magenta, yellow and black toner dots at that ruling. The dots are the framing page's model of a 1200 dpi printer, about 106 or 79 rows across the window. The right eye's screens are turned 22.5°, so the dots of the two eyes do not line up when the pair is fused. The setting changes the screen only: the sheets print the pictures as they are. Chrome does not let a page opened from disk read the pictures it loaded by file name, so `print.html` opened that way stays on **Photo** until the reel folder is dropped on it.
4. **Print.** Film: 1 sheet on clear transparency. Paper faces: 2 copies on thin matte paper. US Letter, 100% scale, headers and footers off, one-sided. Each sheet carries a 50 mm rule and a 20 mm rule. Measure both before cutting.
5. **Cut, stack, test.** Steps 3 and 4 of the page draw each cut and list what to check in the viewer.

With no pictures loaded the page prints the fit-test reel: numbered scenes with an L or R in each picture. Run one through the viewer before cutting real reels. Saved copies: [film](proofs/fit-test-film.pdf) · [paper faces](proofs/fit-test-faces.pdf) · [4 × 5 in film](proofs/fit-test-film-4x5.pdf) · [loose chips](proofs/fit-test-chips.pdf).

## Sheets

| Sheet | Print on | Holds |
|---|---|---|
| Film, US Letter | clear transparency, 1 sheet | up to four reels: copies of one reel or up to four different reels |
| Film, 4 × 5 in | photographic film at a lab | one reel, 90 mm across |
| Paper faces, US Letter | thin matte paper, 2 sheets | windows, rim and slots to cut, the reel title around the hub, a numbered caption for each scene |
| Loose chips, US Letter | clear transparency, 1 sheet | each picture twice at reel scale, with crop marks at 13 × 12 mm, for a blank mount with pockets |

A reel with fewer than seven pairs prints with its empty windows black. `vmreel calibrate` writes a `print.html` into the scene's `calibration/` folder, with each depth budget as the caption.

Printing was checked in Chrome: each sheet saves as a single page at the stated size, and every picture stays at 1255 × 1130 px. If another browser adds its own margins, set them to None and measure the rules.

## Dimensions

| | |
|---|---|
| Disc | 90 mm |
| Centre hole | 5 mm |
| Window | 11.75 × 10.5 mm |
| Picture on film | 12.55 × 11.3 mm: the window plus 0.4 mm of bleed on each edge, matching the renderer's 40 px |
| Between the two pictures of a pair | 65.25 mm, centre to centre |
| Scenes | 7, spaced 360°/7 |
| Advance slot | 2.3 × 4.7 mm, centred 40.8 mm from the hub (estimate) |
| Window corner radius, top notches | estimates |

The estimates were read off a photograph of an original reel. Lay a paper face over a real reel and compare before cutting a batch. [Dimensioned drawing](https://commons.wikimedia.org/wiki/File:View-Master-DinNorm.jpg) · [Original reel photograph](https://commons.wikimedia.org/wiki/File:Toronto_view-master.jpg)

## Choosing a print process

- **Laser transparency, for the proof.** Ask a full-service print counter whether it can print a single-sided colour PDF on its own clear transparency stock at actual size. FedEx Office's published self-service options cover paper only. [FedEx Office copy services](https://www.office.fedex.com/copy-and-print-services)
- **What the dots look like.** An 11.75 mm window is 0.463 inches wide. At 170 or 230 lines per inch that is about 79 or 106 rows of dots across the picture, and the viewer enlarges them with it. [`print-resolution.html`](print-resolution.html) models both screens on a photograph. The ruling a shop's printer uses, and its transparency stock, change the result.
- **Photographic film, for the keeper.** Ask for one unmounted 4 × 5 inch colour-positive transparency from a digital file. Switch the film sheet to **4 × 5 in** and send that PDF: it holds one reel at exactly 90 mm. Scaling the Letter sheet down to 4 × 5 would shrink the windows and slots with it. Ross Imaging Center in Hamden, CT lists this service at **203-281-6996**. [Ross digital film output](https://www.ctprints.com/services/digital-services/digital-film-output-services)
- **Near Boston.** Studio 3D in Maynard, MA (**978-897-4221**) makes finished View-Master reels and lists 35 mm film output from scans. Ask about loose film at reel size from your own stereo PNGs. Colortek near South Station (**617-451-0894**) lists slide-film processing. Whether it outputs digital files to slide film is unconfirmed. [Studio 3D reels](https://www.studio3d.com/pages/viewmaster.htm) · [Stereo slide services](https://studio3d.com/pages/slideservices.html) · [Colortek services](https://www.colortekofboston.com/lab-services/) · [Colortek contact](https://www.colortekofboston.com/hours-contact/)

Lab listings are as published in December 2026.

Family photographs and everything derived from them stay on this machine. Use the fit-test PDFs for print-shop tests and quotes.

## Prompt for another local agent

> Use this project and its AGENTS.md runbook to turn my still into a stereo pair for reel slot [1–7]. Treat the still as the center view. Preserve faces, text, framing and lighting. Place the main point of attention at the reel window. Inspect foreground, subject and background depth, and correct errors at hair, glass, reflections and overlapping objects. Render both eyes from the same scene with horizontal parallax. Use the reel’s shared depth budget. Deliver the two named sRGB PNGs at 1255 × 1130 px. Inspect the edge crops and wiggle preview, and report measured parallax for one near detail, one at the window and one far detail. Identify any visible artifact or unresolved QA failure.
