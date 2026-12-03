"""Stage 1: load the photograph, fix the crop, and build the working canvas.

The working canvas is the crop plus a margin, resampled so that it holds at
most ``working.max_scale`` pixels per output pixel. Every later stage works on
this grid; only the final export resamples to the reel size.

``crop.rotate`` turns the photograph clockwise under the frame. Whole quarter
turns move pixels as they are; the tilt that remains is resampled once, at
source scale, before the canvas is cut from the levelled picture.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .color import load_source, resize_linear, to_linear, to_uint8
from .ops import quarter_turn, rotation, split_rotation, tilt_about
from .scene import Geometry, Scene


def run(scene: Scene) -> dict:
    cfg = scene.cfg
    source, info = load_source(scene.source)
    src_h, src_w = source.shape[:2]
    ow, oh = cfg["output"]["size"]
    aspect = ow / oh

    # From here on the photograph is the one after its quarter turns; the tilt comes later.
    rotate = float(cfg["crop"].get("rotate") or 0.0)
    quarters, tilt = split_rotation(rotate)
    rgb8 = quarter_turn(source, quarters)
    hs, ws_src = rgb8.shape[:2]

    crop_h = float(cfg["crop"]["height"] or min(hs, ws_src / aspect))
    crop_w = crop_h * aspect
    pivot = [float(v) for v in cfg["crop"]["center"] or [src_w / 2, src_h / 2]]
    centre = (np.array(pivot) - [src_w / 2, src_h / 2]) @ rotation(90 * quarters).T + [ws_src / 2, hs / 2]
    centre = [float(v) for v in centre] if quarters else pivot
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

    if tilt:
        # Level the picture at source scale, over the canvas plus room for the resampling filter.
        room = math.ceil(3 / f) + 2
        patch = (math.floor(cx0) - room, math.floor(cy0) - room, math.ceil(cx1) + room, math.ceil(cy1) + room)
        linear = tilt_about(to_linear(rgb8.astype(np.float32) / 255), tilt, centre, patch)
        linear = np.clip(linear, 0, 1)
        box = (cx0 - patch[0], cy0 - patch[1], cx1 - patch[0], cy1 - patch[1])
    else:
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
        "source_size": [src_w, src_h],
        "rotate": rotate,
        "pivot_src": pivot,  # the crop centre on the photograph
        "pivot_level": centre,  # the same point in the level frame, which the boxes below use
        "level_size": [ws_src, hs],  # the photograph after its quarter turns, as the depth model sees it
        "crop_src": [x0, y0, x0 + crop_w, y0 + crop_h],
        "scale": scale,
        "f": f,
        "ws": ws,
        "canvas_src": [cx0, cy0, cx1, cy1],
        "canvas_size": [wc, hc],
        "crop_canvas": [(x0 - cx0) * f, (y0 - cy0) * f, (x0 + crop_w - cx0) * f, (y0 + crop_h - cy0) * f],
        "output_size": [ow, oh],
        "visible": cfg["output"]["visible"],
    }
    geo = Geometry(geometry)
    photo = np.array([[0, 0], [src_w, 0], [src_w, src_h], [0, src_h]], dtype=float)
    geometry["photo_canvas"] = (geo.to_working(photo - 0.5) + 0.5).tolist()  # corners of the photograph, edge coordinates
    frame = _corners(geo, [x0, y0, x0 + crop_w, y0 + crop_h])
    np.save(scene.work / "image.npy", canvas.astype(np.float32))
    Image.fromarray(to_uint8(canvas)).save(scene.work / "image.png")
    scene.save_json("ingest.json", geometry)
    _grid(scene, source, geometry, frame)

    slack = 1e-6 * max(src_w, src_h)
    crop_outside = bool(
        (frame.min() < -slack) or (frame[:, 0].max() > src_w + slack) or (frame[:, 1].max() > src_h + slack)
    )
    turned = f", photograph turned {rotate:+.2f} deg" if rotate else ""
    return {
        "source": f"{info['file']} {src_w}x{src_h}, {info['profile']}",
        "crop": f"{crop_w:.0f}x{crop_h:.0f} at ({x0:.0f}, {y0:.0f}){turned}; {1 / scale:.2f} source px per output px",
        "working": f"{wc}x{hc}, {ws:.2f} px per output px",
        "embedded_depth_images": info["embedded_depth"],
        "warning": "crop extends past the photograph; the gap is mirrored" if crop_outside else None,
    }


def _corners(geo: Geometry, box) -> np.ndarray:
    """Corners of a level-frame box on the photograph, in source edge coordinates."""
    x0, y0, x1, y1 = box
    level = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    return (level - geo.pivot_level) @ geo.turn + geo.pivot_src if geo.rotate else level


def _grid(scene: Scene, rgb8: np.ndarray, geometry: dict, frame: np.ndarray) -> None:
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
    ow, oh = geometry["output_size"]
    vw, vh = geometry["visible"]
    if geometry["rotate"]:
        # The frame as it lies on the photograph, with a tick on its top edge.
        across, down = frame[1] - frame[0], frame[3] - frame[0]
        mx, my = (ow - vw) / 2 / ow, (oh - vh) / 2 / oh
        window = [frame[0] + a * across + b * down for a, b in ((mx, my), (1 - mx, my), (1 - mx, 1 - my), (mx, 1 - my))]
        for quad, colour, width in ((frame, (255, 60, 60, 255), 3), (window, (60, 255, 60, 255), 2)):
            points = [tuple(float(v) for v in p * view) for p in quad]
            draw.line(points + points[:2], fill=colour, width=width, joint="curve")
        top = (frame[0] + frame[1]) / 2
        tick = [tuple(float(v) for v in p * view) for p in (top, top - 0.04 * down)]
        draw.line(tick, fill=(255, 60, 60, 255), width=3)
    else:
        x0, y0, x1, y1 = (v * view for v in geometry["crop_src"])
        draw.rectangle([x0, y0, x1, y1], outline=(255, 60, 60, 255), width=3)
        mx, my = (x1 - x0) * (ow - vw) / 2 / ow, (y1 - y0) * (oh - vh) / 2 / oh
        draw.rectangle([x0 + mx, y0 + my, x1 - mx, y1 - my], outline=(60, 255, 60, 255), width=2)
    img.save(scene.qa / "grid.jpg", quality=88)
