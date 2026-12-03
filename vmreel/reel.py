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
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from .cli import run_scene
from .scene import REPO, Scene, merge

PAIRS_PER_REEL = 7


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
        scene_dir = Path(entry["scene"])
        scene_dir = scene_dir if scene_dir.is_absolute() else REPO / scene_dir
        overrides = merge(cfg.get("defaults") or {}, entry.get("overrides") or {})
        overrides["slot"] = entry.get("slot", slot)
        print(f"== slot {overrides['slot']}: {scene_dir.name}")
        run_scene(scene_dir, force=force, overrides=overrides)
        scene = Scene(scene_dir, overrides)
        for eye in ("L", "R"):
            shutil.copy2(scene.eye_path(eye), out_dir / scene.eye_path(eye).name)
        checks = json.loads((scene.qa / "checks.json").read_text())
        low, high = checks["parallax_visible_p0.1_p99.9"]
        rows.append({"slot": overrides["slot"], "scene": scene_dir.name, "verdict": checks["verdict"], "far": low, "near": high, "problems": checks["failures"] + checks["warnings"]})
        thumbs.append((overrides["slot"], scene.qa / "anaglyph.jpg", checks["verdict"]))
    (out_dir / "reel.json").write_text(json.dumps(rows, indent=1))
    _contact_sheet(thumbs, out_dir / "contact.jpg")
    print(f"\n{name}: pairs in {out_dir}")
    for row in rows:
        print(f"  {row['slot']:02d} {row['scene']:<28} {row['verdict']:<5} far {row['far']:+6.1f}  near {row['near']:+6.1f}  {'; '.join(row['problems'])}")


def calibrate(scene_dir: Path, totals: list[float]) -> None:
    """Render one scene at several total depth budgets, for judging in the real viewer."""
    scene_dir = scene_dir.resolve()
    base = Scene(scene_dir)
    near0, far0 = float(base.cfg["budget"]["near"]), float(base.cfg["budget"]["far"])
    own_slot = int(base.cfg["slot"])
    out_dir = scene_dir / "calibration"
    out_dir.mkdir(exist_ok=True)
    notes = []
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
    (out_dir / "budgets.txt").write_text("\n".join(notes) + "\n")
    print(f"\ncalibration pairs in {out_dir}\n" + "\n".join(notes))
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
