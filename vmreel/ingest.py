"""Stage 1: load the photograph, fix the crop, and build the working canvas.

The working canvas is the crop plus a margin, resampled so that it holds at
most ``working.max_scale`` pixels per output pixel. Every later stage works on
this grid; only the final export resamples to the reel size.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .color import load_source, resize_linear, to_linear, to_uint8
from .scene import Scene


def run(scene: Scene) -> dict:
    cfg = scene.cfg
    rgb8, info = load_source(scene.source)
    hs, ws_src = rgb8.shape[:2]
    ow, oh = cfg["output"]["size"]
    aspect = ow / oh

    crop_h = float(cfg["crop"]["height"] or min(hs, ws_src / aspect))
    crop_w = crop_h * aspect
    centre = cfg["crop"]["center"] or [ws_src / 2, hs / 2]
    x0, y0 = centre[0] - crop_w / 2, centre[1] - crop_h / 2

    scale = oh / crop_h  # output pixels per source pixel
    f = min(1.0, cfg["working"]["max_scale"] * scale)  # working pixels per source pixel
    ws = f / scale  # working pixels per output pixel
    margin = cfg["working"]["margin"] / scale  # source pixels

    cx0, cy0 = x0 - margin, y0 - margin
    if f == 1.0:  # keep source pixels untouched when no downsampling is needed
        cx0, cy0 = math.floor(cx0), math.floor(cy0)
    wc = int(math.ceil((x0 + crop_w + margin - cx0) * f))
    hc = int(math.ceil((y0 + crop_h + margin - cy0) * f))
    cx1, cy1 = cx0 + wc / f, cy0 + hc / f

    pad_l, pad_t = max(0, math.ceil(-cx0)), max(0, math.ceil(-cy0))
    pad_r, pad_b = max(0, math.ceil(cx1 - ws_src)), max(0, math.ceil(cy1 - hs))
    padded = np.pad(rgb8, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="symmetric")
    linear = to_linear(padded.astype(np.float32) / 255)
    box = (cx0 + pad_l, cy0 + pad_t, cx1 + pad_l, cy1 + pad_t)
    if f == 1.0:
        bx, by = int(box[0]), int(box[1])
        canvas = np.ascontiguousarray(linear[by : by + hc, bx : bx + wc])
    else:
        canvas = resize_linear(linear, (wc, hc), box=box, resample=Image.Resampling.LANCZOS)
        canvas = np.clip(canvas, 0, 1)

    geometry = {
        "source": info,
        "source_size": [ws_src, hs],
        "crop_src": [x0, y0, x0 + crop_w, y0 + crop_h],
        "scale": scale,
        "f": f,
        "ws": ws,
        "canvas_src": [cx0, cy0, cx1, cy1],
        "canvas_size": [wc, hc],
        "crop_canvas": [(x0 - cx0) * f, (y0 - cy0) * f, (x0 + crop_w - cx0) * f, (y0 + crop_h - cy0) * f],
        "valid_canvas": [-cx0 * f, -cy0 * f, (ws_src - cx0) * f, (hs - cy0) * f],
        "output_size": [ow, oh],
        "visible": cfg["output"]["visible"],
    }
    np.save(scene.work / "image.npy", canvas.astype(np.float32))
    Image.fromarray(to_uint8(canvas)).save(scene.work / "image.png")
    scene.save_json("ingest.json", geometry)
    _grid(scene, rgb8, geometry)

    crop_outside = x0 < 0 or y0 < 0 or x0 + crop_w > ws_src or y0 + crop_h > hs
    return {
        "source": f"{info['file']} {ws_src}x{hs}, {info['profile']}",
        "crop": f"{crop_w:.0f}x{crop_h:.0f} at ({x0:.0f}, {y0:.0f}); {1 / scale:.2f} source px per output px",
        "working": f"{wc}x{hc}, {ws:.2f} px per output px",
        "embedded_depth_images": info["embedded_depth"],
        "warning": "crop extends past the photograph; the gap is mirrored" if crop_outside else None,
    }


def _grid(scene: Scene, rgb8: np.ndarray, geometry: dict) -> None:
    """A coordinate grid over the source, for reading off points to put in scene.yaml."""
    h, w = rgb8.shape[:2]
    view = 1600 / max(h, w)
    img = Image.fromarray(rgb8).resize((round(w * view), round(h * view)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(img, "RGBA")
    step = next(s for s in (50, 100, 200, 250, 500, 1000) if max(h, w) / s <= 22)
    for x in range(0, w, step):
        draw.line([(x * view, 0), (x * view, h * view)], fill=(255, 255, 255, 90), width=1)
        draw.text((x * view + 3, 2), str(x), fill=(255, 255, 0, 255))
    for y in range(0, h, step):
        draw.line([(0, y * view), (w * view, y * view)], fill=(255, 255, 255, 90), width=1)
        draw.text((3, y * view + 2), str(y), fill=(255, 255, 0, 255))
    x0, y0, x1, y1 = (v * view for v in geometry["crop_src"])
    draw.rectangle([x0, y0, x1, y1], outline=(255, 60, 60, 255), width=3)
    ow, oh = geometry["output_size"]
    vw, vh = geometry["visible"]
    mx, my = (x1 - x0) * (ow - vw) / 2 / ow, (y1 - y0) * (oh - vh) / 2 / oh
    draw.rectangle([x0 + mx, y0 + my, x1 - mx, y1 - my], outline=(60, 255, 60, 255), width=2)
    img.save(scene.qa / "grid.jpg", quality=88)
