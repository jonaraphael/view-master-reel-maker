"""Command line: ``vmreel frame``, ``init``, ``run``, ``status``, ``reel``, ``calibrate``, ``guard``."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .scene import DEPENDS, REPO, STAGES, Scene, yaml_scalar

SCENE_TEMPLATE = """\
# {header}
# Coordinates are source-photo pixels; read them off qa/grid.jpg.
# Disparities are output pixels, left minus right: + in front of the window, - behind.
title: {title}
slot: {slot}

# crop:                 # `vmreel frame` writes this block when the picture is framed there
#   center: [x, y]      # middle of the frame
#   height: 1400        # source pixels; width follows the reel aspect
#   rotate: 0           # degrees the photograph is turned clockwise under the frame

# focus:
#   mode: point         # auto uses the eyes of the largest face, else the sharpest central region
#   point: [x, y]       # this detail sits at the reel window

# budget:
#   near: 16            # nearest important detail
#   far: -12            # far background
#   near_point: [x, y]  # pin the nearest important detail instead of using a percentile

# corrections:          # depth edits, applied in order
#   - region: {{box: [x0, y0, x1, y1]}}     # or ellipse: [cx, cy, rx, ry], polygon: [[x, y], ...]
#     op: flatten                          # flatten | scale | plane | offset | set | lift | ramp
#     feather: 20
"""


def scene_text(title: str | None, slot: int, header: str | None = None) -> str:
    """A new ``scene.yaml``. ``header`` is the comment on its first line: the title unless given."""
    header = " ".join(str(header or title or "Untitled").split())
    text = SCENE_TEMPLATE.format(header=header, title=yaml_scalar(title), slot=int(slot))
    return "\n".join(line.rstrip() for line in text.splitlines()) + "\n"


def _stage(scene_dir: str, stage: str, overrides: dict | None) -> dict:
    scene = Scene(scene_dir, overrides)
    module = importlib.import_module(f"vmreel.{stage}")
    started = time.time()
    summary = module.run(scene) or {}
    scene.mark(stage)
    log_path = scene.work / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log[stage] = {"seconds": round(time.time() - started, 1), **summary}
    scene.save_json("log.json", log)
    return log[stage]


def _show(stage: str, summary: dict) -> None:
    print(f"[{stage}] {summary.get('seconds', 0)} s")
    for key, value in summary.items():
        if key == "seconds" or value is None:
            continue
        if isinstance(value, float):
            value = f"{value:.3g}"
        if isinstance(value, (dict, list)):
            value = json.dumps(value, default=str)
        print(f"    {key}: {value}")


def run_scene(scene_dir, start=None, only=None, force=False, overrides=None, isolate=True) -> bool:
    """Run every stale stage of a scene. Returns False if the QA stage reports a failure."""
    scene = Scene(scene_dir, overrides)
    stages = [only] if only else STAGES
    dirty: set[str] = set()
    ok = True
    for stage in stages:
        stale = (
            force
            or (start is not None and STAGES.index(stage) >= STAGES.index(start))
            or not scene.is_fresh(stage)
            or any(dep in dirty for dep in DEPENDS[stage])
        )
        if not stale:
            print(f"[{stage}] up to date")
            continue
        dirty.add(stage)
        if isolate:  # one process per stage: frees GPU memory and keeps libraries apart
            cmd = [sys.executable, "-m", "vmreel", "stage", str(scene.dir), stage]
            if overrides:
                cmd += ["--overrides", json.dumps(overrides)]
            result = subprocess.run(cmd, cwd=REPO)
            if result.returncode != 0:
                raise SystemExit(f"stage {stage} failed for {scene.name}")
            summary = Scene(scene_dir, overrides).load_json("log.json")[stage]
        else:
            summary = _stage(str(scene.dir), stage, overrides)
        _show(stage, summary)
        if stage == "qa" and summary.get("verdict") == "FAIL":
            ok = False
    return ok


def cmd_init(args) -> None:
    photo = Path(args.photo).expanduser().resolve()
    if not photo.is_file():
        raise SystemExit(f"No photograph at {photo}")
    name = args.name or photo.stem.lower().replace(" ", "-")
    folder = REPO / "scenes" / f"{args.slot:02d}-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"source{photo.suffix.lower()}"
    if not target.exists():
        shutil.copy2(photo, target)
    config = folder / "scene.yaml"
    if not config.exists():
        config.write_text(scene_text(args.title or name.replace("-", " ").title(), args.slot))
    print(folder)


def cmd_frame(args) -> None:
    from . import frame

    root = Path(args.root).expanduser() if args.root else frame.REPO
    if not root.is_dir():
        raise SystemExit(f"No folder at {root}")
    frame.serve([Path(photo) for photo in args.photo], root=root, port=args.port, open_browser=not args.no_open)


def cmd_run(args) -> None:
    overrides = _parse_sets(args.set)
    ok = True
    for scene_dir in args.scene:
        print(f"== {Path(scene_dir).name}")
        ok &= run_scene(scene_dir, args.start, args.only, args.force, overrides)
    raise SystemExit(0 if ok else 2)


def cmd_stage(args) -> None:
    overrides = json.loads(args.overrides) if args.overrides else None
    _stage(args.scene, args.stage, overrides)


def cmd_status(args) -> None:
    for scene_dir in args.scene:
        scene = Scene(scene_dir)
        fresh = {stage: scene.is_fresh(stage) for stage in STAGES}
        print(scene.name, " ".join(f"{s}{'' if ok else '*'}" for s, ok in fresh.items()))
        checks = scene.qa / "checks.json"
        if checks.exists():
            data = json.loads(checks.read_text())
            age = "" if fresh["qa"] else " (from an earlier run; stages marked * are stale)"
            problems = data.get("failures") or data.get("warnings") or ["all checks pass"]
            print(f"    verdict {data['verdict']}{age}:", "; ".join(problems))


def cmd_reel(args) -> None:
    from . import reel

    reel.build(Path(args.reel), force=args.force)


def cmd_calibrate(args) -> None:
    from . import reel

    reel.calibrate(Path(args.scene), [float(b) for b in args.budgets])


def _parse_sets(pairs: list[str] | None) -> dict:
    """Turn ``budget.near=20`` style arguments into a nested override dictionary."""
    out: dict = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def cmd_guard(args) -> None:
    from . import guard

    sys.exit(guard.main(["install" if args.install else "scan"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vmreel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("frame", help="open the framing tool: crop photographs and sort them into reels")
    p.add_argument("photo", nargs="*", help="photographs to add before the page opens; more can be dropped on it")
    p.add_argument("--root", help="folder holding scenes/ and reels/, such as one made by the page on the website; this checkout by default")
    p.add_argument("--port", type=int, default=0, help="port on this machine; any free one by default")
    p.add_argument("--no-open", action="store_true", help="print the address without opening a browser")
    p.set_defaults(func=cmd_frame)

    p = sub.add_parser("init", help="create a scene folder from a photograph")
    p.add_argument("photo")
    p.add_argument("--slot", type=int, default=1)
    p.add_argument("--name")
    p.add_argument("--title")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("run", help="run the stale stages of one or more scenes")
    p.add_argument("scene", nargs="+")
    p.add_argument("--from", dest="start", choices=STAGES, help="rerun from this stage on")
    p.add_argument("--only", choices=STAGES)
    p.add_argument("--force", action="store_true")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a scene.yaml value")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("stage")  # internal: one stage in its own process
    p.add_argument("scene")
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--overrides")
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser("status", help="show which stages are stale and the last QA verdict")
    p.add_argument("scene", nargs="+")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("reel", help="build every scene of a reel and collect the pairs")
    p.add_argument("reel")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_reel)

    p = sub.add_parser("calibrate", help="render one scene at several depth budgets")
    p.add_argument("scene")
    p.add_argument("--budgets", nargs="+", default=["20", "28", "36"])
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("guard", help="check that no tracked file carries a photograph")
    p.add_argument("--install", action="store_true", help="install the pre-commit and pre-push hooks")
    p.set_defaults(func=cmd_guard)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
