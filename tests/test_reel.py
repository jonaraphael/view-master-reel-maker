import json
import re
import shutil
import subprocess

import pytest

from vmreel import reel
from vmreel.scene import REPO

NODE = shutil.which("node")
FRAMING_PAGE = REPO / "framing" / "index.html"


def manifest_of(page_text):
    found = re.search(r'<script id="reel-manifest" type="application/json">(.*?)</script>', page_text, re.S)
    return json.loads(found.group(1))


def test_print_page_carries_the_reel_and_points_back_at_the_tools(tmp_path):
    out_dir = tmp_path / "reels" / "family-2026"
    out_dir.mkdir(parents=True)
    rows = [
        {"slot": 1, "scene": "01-bubble-bath", "title": "Bubble Bath", "verdict": "PASS", "problems": []},
        {"slot": 2, "scene": "02-writing", "title": None, "verdict": "WARN", "problems": ["texture stretched"]},
    ]

    page = reel.write_print_page(out_dir, "family-2026", None, rows)

    assert page == out_dir / "print.html"
    manifest = manifest_of(page.read_text())
    assert manifest["name"] == "family-2026"
    assert [(s["slot"], s["L"], s["R"]) for s in manifest["scenes"]] == [(1, "01-L.png", "01-R.png"), (2, "02-L.png", "02-R.png")]
    assert manifest["scenes"][0]["title"] == "Bubble Bath"
    assert manifest["scenes"][1] == {"slot": 2, "title": "", "verdict": "WARN", "problems": ["texture stretched"], "L": "02-L.png", "R": "02-R.png"}
    # Sibling pages and proofs are linked relative to the reel folder.
    assert (out_dir / manifest["home"] / "index.html").resolve() == reel.PRINT_PAGE


def test_a_title_cannot_close_the_manifest_script(tmp_path):
    page = reel.write_print_page(tmp_path, "x", "</script><b>", [{"slot": 1}])
    text = page.read_text()
    assert text.count("</script>") == reel.PRINT_PAGE.read_text().count("</script>")
    assert manifest_of(text)["title"] == "</script><b>"


# ---- shown as a photo or as a laser print ----


def test_the_page_offers_photo_and_two_print_rulings_and_starts_on_photo(tmp_path):
    for text in (reel.PRINT_PAGE.read_text(), reel.write_print_page(tmp_path, "x", None, [{"slot": 1}]).read_text()):
        groups = re.findall(r'<span class="seg" role="group" aria-label="Shown as">(.*?)</span>', text, re.S)
        assert len(groups) == 2  # under the stage, and in the 3D preview
        for group in groups:
            assert re.findall(r'<button data-as="(\w+)" aria-pressed="(\w+)">([^<]*)</button>', group) == [
                ("photo", "true", "Photo"), ("230", "false", "Print, 230 lpi"), ("170", "false", "170 lpi")]
    # The dots are drawn on canvases over the pairs on screen; a sheet for the printer is built from the pictures alone.
    page = reel.PRINT_PAGE.read_text()
    assert page.count('<canvas class="toner"') == 4
    sheets = page[page.index("function filmDisc"):page.index("/* ---------- screen ---------- */")]
    assert "Toner" not in sheets and "canvas" not in sheets


# The framing page's model, lifted out of its script as it stands: its numbers, its tables,
# its screens, and the loop that lays toner on the film.
FRAMING_MODEL = """
%(numbers)s
%(rad)s
const screensFor = {};
%(tables)s
function film(lpi) { %(film)s return [fw, fh]; }
function dots(d, fw, fh, lpi) {
  const [TC, TM, TY, TK] = screens(fw, fh, lpi);
  %(loop)s
  return d;
}
return {WINDOW_MM, PRINTER_DPI, POINTS_PER_DOT, SCREEN, film, dots, raster: [%(raster)s]};
"""

SAME_DOTS = r"""
const fs = require('node:fs');
const Toner = new Function(fs.readFileSync(process.argv[2], 'utf8') + '\nreturn Toner;')();
const Framing = new Function(fs.readFileSync(process.argv[3], 'utf8'))();
// A picture with every tone of each colour, dark and light greys among them, and noise.
function picture(w, h) {
  const d = new Uint8ClampedArray(w * h * 4);
  let seed = 7;
  const noise = () => (seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296;
  for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p += 4) {
    const grey = y % 64 < 8 ? 255 * x / (w - 1) : -1;
    d[p] = grey < 0 ? 255 * x / (w - 1) : grey;
    d[p + 1] = grey < 0 ? 255 * y / (h - 1) : grey;
    d[p + 2] = grey < 0 ? 155 * ((x + 3 * y) % 251) / 250 + 100 * noise() : grey;
    d[p + 3] = 255;
  }
  return d;
}
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const out = {
  window: [Toner.WINDOW_MM, Framing.WINDOW_MM], printer: [Toner.PRINTER_DPI, Framing.PRINTER_DPI],
  points: [Toner.POINTS_PER_DOT, Framing.POINTS_PER_DOT], raster: [Toner.raster, Framing.raster],
  sameScreenValues: same(Toner.SCREEN, Framing.SCREEN), rulings: {},
};
for (const lpi of [230, 170]) {
  const [w, h] = Toner.filmSize(lpi), shot = picture(w, h);
  const film = Toner.expose(shot, Toner.ANGLES.map(deg => Toner.screen(w, h, lpi, deg))), mine = new Uint8ClampedArray(shot.length);
  Toner.light(film, mine);
  const theirs = Framing.dots(shot.slice(), w, h, lpi);
  let differing = 0, lit = 0;
  for (let p = 0; p < mine.length; p++) { differing += mine[p] !== theirs[p]; lit += p % 4 < 3 && mine[p] === 255; }
  const encoded = Uint8ClampedArray.of(0, 64, 128, 255, 188, 200, 255, 255);
  Toner.encode(encoded);
  out.rulings[lpi] = {size: [w, h], framingSize: Framing.film(lpi), cells: Toner.cells(lpi), differing, lit: lit / (3 * w * h),
    encoded: [...encoded], framingEncoded: [0, 64, 128, 255, 188, 200, 255, 255].map((v, i) => i % 4 < 3 ? Framing.SCREEN[v] : v)};
}
// The right eye: a flat mid-grey under the screens turned by RIGHT_TURN, beside the left eye's film.
{
  const [w, h] = Toner.filmSize(230), flat = new Uint8ClampedArray(w * h * 4).fill(128);
  const eye = turn => Toner.expose(flat, Toner.ANGLES.map(deg => Toner.screen(w, h, 230, deg + turn)));
  const passed = film => film.reduce((n, v) => n + (v & 1) + (v >> 1 & 1) + (v >> 2 & 1), 0) / (3 * film.length);
  const left = eye(0), right = eye(Toner.RIGHT_TURN);
  let apart = 0;
  for (let i = 0; i < left.length; i++) apart += left[i] !== right[i];
  out.rightEye = {turn: Toner.RIGHT_TURN, angles: Toner.ANGLES, apart: apart / left.length, light: [passed(left), passed(right)]};
}
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_reel_page_and_the_framing_page_draw_the_same_dots(tmp_path):
    page, framing = reel.PRINT_PAGE.read_text(), FRAMING_PAGE.read_text()
    section = framing[framing.index("/* ---- Laser print on transparency"):framing.index("/* ---- Controls ---- */")]
    rw, rh = re.search(r"const rw = (.*?), rh = (.*?), q = ", section).groups()
    (tmp_path / "framing.js").write_text(FRAMING_MODEL % {
        "numbers": re.search(r"const WINDOW_MM = [^;]*;", framing).group(0),
        "rad": re.search(r"const rad = [^;]*;", framing).group(0),
        "tables": section[section.index("const POINTS_PER_DOT"):section.index("let printQueued")],
        "film": re.search(r"const fw = [^;]*;", section).group(0),
        "loop": re.search(r"\n  (for \(let i = 0, p = 0; p < d\.length;.*?\n  \})\n", section, re.S).group(1),
        "raster": f"{rw}, {rh}",
    })
    (tmp_path / "toner.js").write_text(re.search(r'<script id="toner-code">(.*?)</script>', page, re.S).group(1))
    (tmp_path / "same.cjs").write_text(SAME_DOTS)
    done = subprocess.run([NODE, str(tmp_path / "same.cjs"), str(tmp_path / "toner.js"), str(tmp_path / "framing.js")], capture_output=True, text=True, check=True)
    got = json.loads(done.stdout)

    for mine, theirs in (got["window"], got["printer"], got["points"], got["raster"]):
        assert mine == theirs
    assert got["window"][0] == [11.75, 10.5] and got["raster"][0] == [555, 496]
    assert got["sameScreenValues"]
    # The page's own window, in its reel geometry, is the one the screens are ruled against:
    # a 1255 x 1130 px picture carries 40 px of bleed outside it on each edge.
    assert [float(v) for v in re.search(r"windowW: ([\d.]+), windowH: ([\d.]+)", page).groups()] == got["window"][0]
    assert {lpi: r["size"] for lpi, r in got["rulings"].items()} == {"230": [1170, 1046], "170": [865, 773]}
    for lpi, ruling in got["rulings"].items():
        assert ruling["size"] == ruling["framingSize"]
        assert ruling["cells"] == [round(11.75 / 25.4 * int(lpi)), round(10.5 / 25.4 * int(lpi))]
        assert ruling["differing"] == 0
        assert 0.2 < ruling["lit"] < 0.8  # toner on part of the film, clear film on the rest
        assert ruling["encoded"] == ruling["framingEncoded"]

    # The right eye is printed under the same screens, turned: the same tone, with its dots elsewhere.
    right = got["rightEye"]
    assert "eye === 'R' ? Toner.RIGHT_TURN : 0" in page
    apart = [abs((a + right["turn"] - b + 45) % 90 - 45) for a in right["angles"] for b in right["angles"]]
    assert min(apart) >= 7.5  # no screen of one eye runs close to a screen of the other
    assert right["apart"] > 0.4
    assert abs(right["light"][0] - right["light"][1]) < 0.01
