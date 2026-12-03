"""Stage 2: monocular depth.

Depth Pro 2 predicts focal-normalised inverse depth, which is proportional to
stereo disparity for any parallel camera pair. The model sees the whole
photograph for context; its output is resampled onto the working canvas.

The mirror-image pass serves two purposes: the average of the two predictions
is less noisy, and their disagreement marks where depth is ambiguous.

With ``crop.rotate`` set, the model sees the photograph after its quarter
turns, so a picture framed on its side is read the right way up. The tilt that
remains is applied to the depth map as it was to the picture.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from PIL import Image

from .color import load_source, resize_linear
from .ops import quarter_turn, split_rotation, tilt_about
from .scene import REPO, Scene


def _config(name: str):
    from depth_pro_2.model import PRESETS

    preset = PRESETS[name]
    updates = {}
    for field in ("checkpoint_uri", "fov_checkpoint_uri"):
        uri = getattr(preset, field)
        if uri:
            local = REPO / "checkpoints" / uri.rsplit("/", 1)[-1]
            if local.exists():
                updates[field] = str(local)
    return dataclasses.replace(preset, **updates)


def predict(rgb8: np.ndarray, model_name: str, flip: bool = True, f_px: float | None = None):
    """Inverse depth and a confidence map for an upright sRGB uint8 image."""
    import torch
    from depth_pro_2 import create_model_and_transforms

    model, transform = create_model_and_transforms(_config(model_name))
    with torch.no_grad():
        first = model.infer(transform(rgb8), f_px=f_px)
        inv = first["inverse_depth"].float().cpu().numpy()
        focal = first["focallength_px"]
        focal = float(focal) if focal is not None else None
        if flip:
            mirrored = model.infer(transform(np.ascontiguousarray(rgb8[:, ::-1])), f_px=focal)
            inv_m = mirrored["inverse_depth"].float().cpu().numpy()[:, ::-1]
            # Relative disagreement, smoothed so that sub-pixel edge jitter does not count.
            from scipy import ndimage as ndi

            diff = np.abs(inv - inv_m) / np.maximum(inv + inv_m, 1e-6)
            conf = 1 - np.clip(ndi.gaussian_filter(diff, 3) / 0.08, 0, 1)
            inv = 0.5 * (inv + inv_m)
        else:
            conf = np.ones_like(inv)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return inv.astype(np.float32), conf.astype(np.float32), focal


def _from_file(path) -> np.ndarray:
    """A nearness map made elsewhere: larger values are nearer the camera."""
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".npz":
        data = np.load(path)
        arr = data["inv"] if "inv" in data else data[data.files[0]]
    else:
        arr = np.asarray(Image.open(path)).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
    return np.asarray(arr, dtype=np.float32)


def run(scene: Scene) -> dict:
    cfg = scene.cfg["depth"]
    geo = scene.load_json("ingest.json")
    rgb8, info = load_source(scene.source)
    quarters, tilt = split_rotation(float(geo.get("rotate") or 0.0))
    rgb8 = quarter_turn(rgb8, quarters)
    h, w = rgb8.shape[:2]
    f_px = None
    if cfg.get("file"):
        # Depth supplied as a file covering the whole upright photograph at any resolution.
        inv = quarter_turn(_from_file(scene.dir / cfg["file"]), quarters)
        inv = inv - min(float(inv.min()), 0.0)
        conf, focal, metric = np.ones_like(inv), None, False
        shrink = inv.shape[1] / w
        source = f"file {cfg['file']}"
    else:
        shrink = min(1.0, cfg["max_side"] / max(h, w))
        if shrink < 1:
            size = (round(w * shrink), round(h * shrink))
            rgb8 = np.asarray(Image.fromarray(rgb8).resize(size, Image.Resampling.LANCZOS))
            shrink = rgb8.shape[1] / w
        if info.get("focal_35mm"):
            f_px = info["focal_35mm"] * np.hypot(rgb8.shape[1], rgb8.shape[0]) / np.hypot(36, 24)
        inv, conf, focal = predict(rgb8, cfg["model"], cfg["flip_average"], f_px)
        metric = focal is not None
        source = cfg["model"]

    # Resample onto the working canvas, mirroring where the canvas leaves the photograph.
    cx0, cy0, cx1, cy1 = geo["canvas_src"]
    wc, hc = geo["canvas_size"]
    if tilt:
        # Level the map on its own grid first, about the crop centre, as ingest levelled the picture.
        pivot = [v * shrink for v in geo["pivot_level"]]
        left, top = (int(np.floor(v * shrink)) - 4 for v in (cx0, cy0))
        patch = (left, top, int(np.ceil(cx1 * shrink)) + 4, int(np.ceil(cy1 * shrink)) + 4)
        left, top = -left, -top
    else:
        pads = [max(0.0, -cy0), max(0.0, cy1 - h), max(0.0, -cx0), max(0.0, cx1 - w)]
        top, bottom, left, right = (int(np.ceil(p * shrink)) + 1 for p in pads)
    box = (cx0 * shrink + left, cy0 * shrink + top, cx1 * shrink + left, cy1 * shrink + top)
    out = {}
    for name, arr in (("inv", inv), ("conf", conf)):
        if tilt:
            padded = tilt_about(arr, tilt, pivot, patch)
        else:
            padded = np.pad(arr, ((top, bottom), (left, right)), mode="symmetric")
        out[name] = resize_linear(padded, (wc, hc), box=box, resample=Image.Resampling.BICUBIC)
    out["inv"] = np.maximum(out["inv"], 0)
    out["conf"] = np.clip(out["conf"], 0, 1)
    np.savez(scene.work / "depth.npz", **out)

    depth_m = None
    if focal:
        centre = inv[inv.shape[0] // 2, inv.shape[1] // 2]
        depth_m = focal / (inv.shape[1] * max(float(centre), 1e-6))
    summary = {
        "source": source,
        "input": f"{inv.shape[1]}x{inv.shape[0]}",
        "metric": metric,
        "focal_px": focal,
        "focal_from": None if not metric else ("EXIF" if f_px else "estimated"),
        "depth_at_centre_m": depth_m,
        "mean_confidence": float(out["conf"].mean()),
    }
    scene.save_json("depth.json", summary)
    return summary
