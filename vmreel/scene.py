"""Scene folders, configuration, and stage caching.

A scene is a folder holding one source photograph and a ``scene.yaml``. Every
stage reads its inputs from ``work/`` and writes its outputs back there, so a
stage reruns only when its configuration or an upstream stage changed.

All coordinates in ``scene.yaml`` are source-image pixels (x right, y down) of
the upright photograph. All disparities are full left-minus-right shifts in
output pixels: positive in front of the reel window, negative behind it.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent

DEFAULTS: dict = {
    "title": None,
    "slot": 1,
    "source": None,  # file name inside the scene folder; found automatically when omitted
    "crop": {
        "center": None,  # [x, y]; image centre when omitted
        "height": None,  # source pixels; the largest crop that fits when omitted
    },
    "output": {
        "size": [1255, 1130],
        "visible": [1175, 1050],
    },
    "working": {
        "max_scale": 2.0,  # working pixels per output pixel, upper bound
        "margin": 96,  # output pixels kept around the crop for the warps to draw from
    },
    "depth": {
        "model": "depthpro2-l",
        "max_side": 2048,
        "flip_average": True,
        "file": None,  # a nearness map made elsewhere (npy, npz, 16-bit PNG) instead of the model
    },
    "focus": {
        "mode": "auto",  # auto | eyes | point
        "point": None,  # [x, y] for mode point
        "face": None,  # index of the face to use when several are found (largest by default)
    },
    "budget": {
        "near": 16.0,  # disparity of the nearest important detail
        "far": -12.0,  # disparity of the far background
        "near_percentile": 99.7,
        "far_percentile": 0.5,
        "near_point": None,  # [x, y] of the nearest important detail; percentile when omitted
        "far_point": None,
        "max_ratio": 6.0,  # largest allowed ratio between the gains in front of and behind the window
        "max_hyper": 12.0,  # largest camera spacing, in multiples of eye spacing (metric depth only)
    },
    "curve": {
        "equalize": 0.35,  # 0 keeps camera geometry; 1 fully compresses empty depth gaps
        "subject_weight": 3.0,  # extra weight of faces in the depth histogram
        "confidence": 0.5,  # how strongly low-confidence relief is flattened
    },
    "corrections": [],
    "edges": {
        "taper": 0.06,  # fraction of the visible width over which near objects at a side edge recede
    },
    "layers": {
        "jump": 2.5,  # disparity step that makes an occlusion edge
        "band": 10,  # half-width of the matting band, in output pixels
    },
    "plate": {
        "method": "lama",  # lama | diffuse
        "context": 4.0,  # inpaint this many times the needed reach so fills draw from the far side
        "grain": 1.0,  # strength of the grain added to revealed plate pixels
    },
    "qa": {
        "crops": 8,
        "points": 24,
    },
}

STAGES = ["ingest", "depth", "landmarks", "disparity", "matte", "plate", "render", "qa"]

DEPENDS = {
    "ingest": [],
    "depth": ["ingest"],
    "landmarks": ["ingest"],
    "disparity": ["depth", "landmarks"],
    "matte": ["disparity"],
    "plate": ["matte"],
    "render": ["plate"],
    "qa": ["render"],
}

CONFIG_KEYS = {
    "ingest": ["source", "crop", "output", "working"],
    "depth": ["depth"],
    "landmarks": [],
    "disparity": ["focus", "budget", "curve", "corrections", "edges"],
    "matte": ["layers", "edges"],
    "plate": ["plate"],
    "render": ["slot", "layers"],
    "qa": ["qa"],
}

# Bump a stage's number when its code changes in a way that invalidates cached outputs.
VERSIONS = {
    "ingest": 1,
    "depth": 1,
    "landmarks": 1,
    "disparity": 1,
    "matte": 1,
    "plate": 1,
    "render": 1,
    "qa": 1,
}

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".heic", ".heif", ".png", ".tif", ".tiff", ".dng", ".webp")


def merge(base: dict, extra: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Scene:
    def __init__(self, path: str | Path, overrides: dict | None = None):
        self.dir = Path(path).resolve()
        if not self.dir.is_dir():
            raise FileNotFoundError(f"No scene folder at {self.dir}")
        self.yaml_path = self.dir / "scene.yaml"
        user = yaml.safe_load(self.yaml_path.read_text()) if self.yaml_path.exists() else {}
        self.cfg = merge(merge(DEFAULTS, user), overrides)
        self.work = self.dir / "work"
        self.qa = self.dir / "qa"
        self.out = self.dir / "out"
        for folder in (self.work, self.qa, self.out):
            folder.mkdir(exist_ok=True)

    # ---- files -----------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def source(self) -> Path:
        if self.cfg["source"]:
            return self.dir / self.cfg["source"]
        found = sorted(
            p for p in self.dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not found:
            raise FileNotFoundError(f"No source photograph in {self.dir}")
        preferred = [p for p in found if p.stem.lower() == "source"]
        return (preferred or found)[0]

    def eye_path(self, eye: str) -> Path:
        return self.out / f"{int(self.cfg['slot']):02d}-{eye}.png"

    def load_json(self, name: str) -> dict:
        return json.loads((self.work / name).read_text())

    def save_json(self, name: str, data: dict, folder: Path | None = None) -> None:
        (folder or self.work).joinpath(name).write_text(json.dumps(data, indent=1, default=_plain))

    @property
    def geometry(self) -> "Geometry":
        return Geometry(self.load_json("ingest.json"))

    # ---- caching ---------------------------------------------------------------
    def stamp(self, stage: str) -> str:
        parts: list = [stage, VERSIONS[stage], {k: self.cfg[k] for k in CONFIG_KEYS[stage]}]
        if stage == "ingest":
            stat = self.source.stat()
            parts.append([self.source.name, stat.st_size, int(stat.st_mtime)])
        parts.extend(self.stamp(dep) for dep in DEPENDS[stage])
        text = json.dumps(parts, sort_keys=True, default=_plain)
        return hashlib.sha1(text.encode()).hexdigest()

    def stamps(self) -> dict:
        path = self.work / "stamps.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def is_fresh(self, stage: str) -> bool:
        return self.stamps().get(stage) == self.stamp(stage)

    def mark(self, stage: str) -> None:
        stamps = self.stamps()
        stamps[stage] = self.stamp(stage)
        (self.work / "stamps.json").write_text(json.dumps(stamps, indent=1))


class Geometry:
    """Maps between source, working, and output pixel grids.

    ``f`` is working pixels per source pixel, ``ws`` working pixels per output
    pixel. Pixel centres sit at integer coordinates in every grid.
    """

    def __init__(self, data: dict):
        self.data = data
        self.f = float(data["f"])
        self.ws = float(data["ws"])
        self.canvas_origin = np.array(data["canvas_src"][:2], dtype=float)  # source px of working (−.5, −.5)
        self.size = tuple(data["canvas_size"])  # (W, H) working
        self.crop = tuple(data["crop_canvas"])  # (x0, y0, x1, y1) working, edge coordinates
        self.out_size = tuple(data["output_size"])
        self.visible = tuple(data["visible"])

    def to_working(self, xy) -> np.ndarray:
        """Source pixel-centre coordinates to working pixel-centre coordinates."""
        xy = np.asarray(xy, dtype=float)
        return (xy + 0.5 - self.canvas_origin) * self.f - 0.5

    def to_source(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        return (xy + 0.5) / self.f + self.canvas_origin - 0.5

    def working_to_output(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        origin = np.array(self.crop[:2])
        return (xy + 0.5 - origin) / self.ws - 0.5

    def output_to_working(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        origin = np.array(self.crop[:2])
        return (xy + 0.5) * self.ws + origin - 0.5

    def visible_box_working(self) -> tuple[float, float, float, float]:
        """Edge coordinates of the visible window on the working grid."""
        ow, oh = self.out_size
        vw, vh = self.visible
        mx, my = (ow - vw) / 2 * self.ws, (oh - vh) / 2 * self.ws
        x0, y0, x1, y1 = self.crop
        return x0 + mx, y0 + my, x1 - mx, y1 - my


def _plain(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))
