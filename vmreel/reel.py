"""Reel-level commands: build every scene of a reel, and calibrate the depth budget.

A reel file lists scenes in slot order and may set values shared by all of
them, typically the depth budget, so the eyes do not have to readjust from one
picture to the next::

    name: family-2026
    defaults:
      budget: {near: 16, far: -12}
    scenes:
      - scenes/01-bubble-bath
      - scene: scenes/02-writing
        overrides: {budget: {near: 12}}
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from .cli import run_scene
from .scene import REPO, Scene, merge

PAIRS_PER_REEL = 7
PRINT_PAGE = REPO / "printing" / "index.html"
MANIFEST_SLOT = '<script id="reel-manifest" type="application/json">null</script>'


def build(reel_path: Path, force: bool = False) -> None:
    reel_path = reel_path.resolve()
    cfg = yaml.safe_load(reel_path.read_text())
    name = cfg.get("name") or reel_path.stem
    out_dir = reel_path.parent / name
    out_dir.mkdir(exist_ok=True)
    entries = [{"scene": e} if isinstance(e, str) else e for e in cfg["scenes"]]
    if len(entries) != PAIRS_PER_REEL:
        print(f"note: a reel holds {PAIRS_PER_REEL} pairs; this file lists {len(entries)}")
    rows, thumbs = [], []
    for slot, entry in enumerate(entries, start=1):
        scene_dir = scene_path(reel_path, entry["scene"])
        overrides = merge(cfg.get("defaults") or {}, entry.get("overrides") or {})
        overrides["slot"] = entry.get("slot", slot)
        print(f"== slot {overrides['slot']}: {scene_dir.name}")
        run_scene(scene_dir, force=force, overrides=overrides)
        scene = Scene(scene_dir, overrides)
        for eye in ("L", "R"):
            shutil.copy2(scene.eye_path(eye), out_dir / scene.eye_path(eye).name)
        checks = json.loads((scene.qa / "checks.json").read_text())
        low, high = checks["parallax_visible_p0.1_p99.9"]
        rows.append({"slot": overrides["slot"], "scene": scene_dir.name, "title": scene.cfg["title"], "verdict": checks["verdict"], "far": low, "near": high, "problems": checks["failures"] + checks["warnings"]})
        thumbs.append((overrides["slot"], scene.qa / "anaglyph.jpg", checks["verdict"]))
    (out_dir / "reel.json").write_text(json.dumps(rows, indent=1))
    _contact_sheet(thumbs, out_dir / "contact.jpg")
    page = write_print_page(out_dir, name, cfg.get("title"), rows)
    print(f"\n{name}: pairs in {out_dir}")
    for row in rows:
        print(f"  {row['slot']:02d} {row['scene']:<28} {row['verdict']:<5} far {row['far']:+6.1f}  near {row['near']:+6.1f}  {'; '.join(row['problems'])}")
    print(f"print: open {page}")


def scene_path(reel_path: Path, listed: str) -> Path:
    """The folder a reel file means by a scene.

    A relative path is looked up from the folder that holds ``reels/``, so a
    folder of ``scenes/`` and ``reels/`` works wherever it sits, then from this
    checkout.
    """
    scene_dir = Path(listed)
    if scene_dir.is_absolute():
        return scene_dir
    beside = reel_path.resolve().parent.parent / scene_dir
    return beside if beside.is_dir() else REPO / scene_dir


def write_print_page(out_dir: Path, name: str, title: str | None, rows: list[dict]) -> Path:
    """Copy the print page into a folder of pairs, with those pairs already loaded.

    ``rows`` holds one entry per pair: ``slot``, and optionally ``title``,
    ``verdict`` and ``problems``. The pictures are referenced by file name, so
    the page keeps working when the folder moves; nothing is embedded or sent.
    """
    page = PRINT_PAGE.read_text()
    if MANIFEST_SLOT not in page:
        raise SystemExit(f"{PRINT_PAGE} has lost its reel-manifest slot")
    scenes = [
        {
            "slot": row["slot"],
            "title": row.get("title") or "",
            "verdict": row.get("verdict") or "",
            "problems": row.get("problems") or [],
            **{eye: f"{row['slot']:02d}-{eye}.png" for eye in ("L", "R")},
        }
        for row in rows
    ]
    home = Path(os.path.relpath(PRINT_PAGE.parent, out_dir)).as_posix() + "/"
    manifest = json.dumps({"name": name, "title": title or "", "home": home, "scenes": scenes})
    target = out_dir / "print.html"
    # "<" is escaped so that no title can close the script element.
    target.write_text(page.replace(MANIFEST_SLOT, MANIFEST_SLOT.replace("null", manifest.replace("<", "\\u003c"))))
    return target


def calibrate(scene_dir: Path, totals: list[float]) -> None:
    """Render one scene at several total depth budgets, for judging in the real viewer."""
    scene_dir = scene_dir.resolve()
    base = Scene(scene_dir)
    near0, far0 = float(base.cfg["budget"]["near"]), float(base.cfg["budget"]["far"])
    own_slot = int(base.cfg["slot"])
    out_dir = scene_dir / "calibration"
    out_dir.mkdir(exist_ok=True)
    notes, rows = [], []
    for slot, total in enumerate(totals, start=1):
        factor = total / (near0 - far0)
        overrides = {"slot": slot, "budget": {"near": near0 * factor, "far": far0 * factor}}
        print(f"== budget {total:g} px (near {near0 * factor:+.1f}, far {far0 * factor:+.1f})")
        run_scene(scene_dir, overrides=overrides)
        variant = Scene(scene_dir, overrides)
        for eye in ("L", "R"):
            produced = variant.eye_path(eye)
            shutil.copy2(produced, out_dir / produced.name)
            if slot != own_slot:
                produced.unlink()
        notes.append(f"{slot:02d}: total {total:g} px, near {near0 * factor:+.1f}, far {far0 * factor:+.1f}")
        rows.append({"slot": slot, "title": f"{total:g} px"})
    (out_dir / "budgets.txt").write_text("\n".join(notes) + "\n")
    page = write_print_page(out_dir, f"{scene_dir.name}-depth", "Depth test", rows[:PAIRS_PER_REEL])
    print(f"\ncalibration pairs in {out_dir}\n" + "\n".join(notes))
    print(f"print: open {page}")
    print(f"run `vmreel run {scene_dir}` to restore the scene's own pair")


def _contact_sheet(thumbs: list, path: Path) -> None:
    w, h = 418, 376
    sheet = Image.new("RGB", (4 * w, ((len(thumbs) + 3) // 4) * (h + 22)), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (slot, image_path, verdict) in enumerate(thumbs):
        x, y = (i % 4) * w, (i // 4) * (h + 22)
        sheet.paste(Image.open(image_path).resize((w - 6, h), Image.Resampling.LANCZOS), (x, y + 20))
        draw.text((x + 4, y + 4), f"{slot:02d}  {verdict}", fill=(235, 235, 235))
    sheet.save(path, quality=90)
