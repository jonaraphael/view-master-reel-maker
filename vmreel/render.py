"""Stage 7: render the two eyes.

Both cameras are level and parallel, so every pixel moves along its own row:
the left eye shifts a point by +d/2, the right eye by -d/2. Each layer is
warped by a forward scanline pass that keeps the nearest surface where
surfaces fold over each other and leaves a hole where they pull apart. The
front layer is then composited over the back layer.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .color import SRGB_ICC, resize_linear, to_uint8
from .ops import fill
from .scene import Scene


def forward_warp(tex: np.ndarray, shift: np.ndarray, nearness: np.ndarray, max_span: float):
    """Move each pixel of ``tex`` horizontally by ``shift`` and resample on the pixel grid.

    Neighbouring pixels that stay within ``max_span`` of each other form a
    continuous surface and are interpolated (Catmull-Rom along the row, exact
    for whole-pixel shifts). Wider gaps are tears and stay empty. Where two
    surfaces land on the same pixel the one with the larger ``nearness`` wins.

    Returns the warped texture and a boolean coverage mask.
    """
    h, w = shift.shape
    xs = np.arange(w, dtype=np.float32)[None, :] + shift.astype(np.float32)
    a, b = xs[:, :-1], xs[:, 1:]
    span = b - a
    seg_ok = (span > 1e-4) & (span <= max_span)

    rows, targets, sources, depth = [], [], [], []
    first = np.ceil(a)
    for m in range(int(np.ceil(max_span)) + 1):
        t = first + m
        ok = seg_ok & (t < b) & (t >= 0) & (t <= w - 1)
        r, i = np.nonzero(ok)
        tt = t[r, i]
        frac = (tt - a[r, i]) / span[r, i]
        rows.append(r)
        targets.append(tt.astype(np.int64))
        sources.append(i + frac)
        depth.append(nearness[r, i] * (1 - frac) + nearness[r, i + 1] * frac)

    # A run of continuous pixels also owns half a pixel beyond each of its ends.
    starts = np.ones((h, w), bool)
    starts[:, 1:] = ~seg_ok
    ends = np.ones((h, w), bool)
    ends[:, :-1] = ~seg_ok
    for flags, t, ok_edge in (
        (starts, np.ceil(xs - 0.5), lambda t: t < xs),
        (ends, np.ceil(xs), lambda t: t <= xs + 0.5),
    ):
        ok = flags & ok_edge(t) & (t >= 0) & (t <= w - 1)
        r, i = np.nonzero(ok)
        rows.append(r)
        targets.append(t[r, i].astype(np.int64))
        sources.append(i.astype(np.float32))
        depth.append(nearness[r, i])

    rows = np.concatenate(rows)
    targets = np.concatenate(targets)
    sources = np.concatenate(sources).astype(np.float32)
    order = np.argsort(np.concatenate(depth), kind="stable")  # nearest written last
    src = np.full((h, w), np.nan, dtype=np.float32)
    src[rows[order], targets[order]] = sources[order]

    covered = ~np.isnan(src)
    r, t = np.nonzero(covered)
    u = src[r, t]
    i0 = np.clip(np.floor(u).astype(np.int64), 0, w - 1)
    frac = (u - i0).astype(np.float32)
    left_ok = np.zeros((h, w), bool)
    left_ok[:, 1:] = seg_ok  # the segment arriving at pixel i from its left
    i1 = np.minimum(i0 + 1, w - 1)
    im = np.where(left_ok[r, i0], i0 - 1, i0)
    i2 = np.where(left_ok[r, np.minimum(i1 + 1, w - 1)] & (i1 + 1 <= w - 1), i1 + 1, i1)
    multi = tex.ndim == 3
    p0, p1, p2, p3 = tex[r, im], tex[r, i0], tex[r, i1], tex[r, i2]
    f = frac[:, None] if multi else frac
    value = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
    out = np.zeros_like(tex, dtype=np.float32)
    out[r, t] = value
    return out, covered


def render_eye(front: np.ndarray, d_front: np.ndarray, back: np.ndarray, d_back: np.ndarray, sign: int, ws: float, max_span: float):
    """One eye. ``front`` is premultiplied RGBA, ``back`` is RGB plus a plate flag channel."""
    k = sign * 0.5 * ws
    f_img, _ = forward_warp(front, k * d_front, d_front, max_span)
    b_img, b_cover = forward_warp(back, k * d_back, d_back, max_span)
    alpha = np.clip(f_img[..., 3:4], 0, 1)
    colour = np.minimum(np.maximum(f_img[..., :3], 0), alpha)
    holes = ~b_cover & (alpha[..., 0] < 0.999)
    if holes.any():
        b_img = fill(b_img, b_cover)
    out = colour + (1 - alpha) * np.clip(b_img[..., :3], 0, None)
    revealed = (1 - alpha[..., 0]) * b_img[..., 3]
    return out, revealed, holes


def assemble(image: np.ndarray, plate: np.ndarray, layers) -> tuple[np.ndarray, np.ndarray]:
    """Front (premultiplied RGBA) and back (RGB + plate flag) layers from the stage outputs."""
    zone = layers["plate_zone"]
    back_rgb = np.where(zone[..., None], plate, image)
    alpha = layers["alpha"][..., None]
    weight = layers["front_weight"][..., None]
    # The centre view must reproduce the photograph: front + (1 - alpha) * back = image, with a
    # front colour between 0 and alpha. Where the matte is too low for that, the pixel differs
    # from the plate by more than the matte allows, so the matte is raised to the least value
    # that explains the pixel.
    with np.errstate(divide="ignore", invalid="ignore"):
        darker = np.where(back_rgb > image, 1 - image / np.maximum(back_rgb, 1e-6), 0.0)
        lighter = np.where(image > back_rgb, (image - back_rgb) / np.maximum(1 - back_rgb, 1e-6), 0.0)
    needed = np.clip(np.maximum(darker, lighter).max(axis=2, keepdims=True), 0, 1)
    alpha = np.maximum(alpha, np.where(zone[..., None], needed, 0.0))
    premult = np.clip(image - (1 - alpha) * back_rgb, 0, alpha)
    front = np.concatenate([premult * weight, alpha * weight], axis=2).astype(np.float32)
    back = np.concatenate([back_rgb, zone[..., None].astype(np.float32)], axis=2).astype(np.float32)
    return front, back


def finish(linear: np.ndarray, geo) -> np.ndarray:
    """Crop to the reel frame and resample in linear light to the output size, as sRGB uint8."""
    return to_uint8(resize_linear(linear, geo.out_size, box=geo.crop, resample=Image.Resampling.LANCZOS))


def run(scene: Scene) -> dict:
    geo = scene.geometry
    image = np.load(scene.work / "image.npy")
    plate = np.load(scene.work / "plate.npy")
    layers = np.load(scene.work / "matte.npz")
    front, back = assemble(image, plate, layers)
    max_span = 1 + 0.5 * geo.ws * float(scene.cfg["layers"]["jump"]) * 1.3

    centre = front[..., :3] + (1 - front[..., 3:4]) * back[..., :3]
    identity = np.abs(to_uint8(centre).astype(np.int16) - to_uint8(image).astype(np.int16))
    Image.fromarray(finish(image, geo)).save(scene.work / "center.png", icc_profile=SRGB_ICC)

    summary = {"identity_error_max_8bit": int(identity.max()), "identity_error_mean_8bit": float(identity.mean())}
    revealed = {}
    for sign, eye in ((1, "L"), (-1, "R")):
        out, shown, holes = render_eye(front, layers["d_front"], back, layers["d_back"], sign, geo.ws, max_span)
        Image.fromarray(finish(out, geo)).save(scene.eye_path(eye), icc_profile=SRGB_ICC, compress_level=7)
        small = resize_linear(shown.astype(np.float32), geo.out_size, box=geo.crop, resample=Image.Resampling.BILINEAR)
        revealed[eye] = small > 0.5
        x0, y0, x1, y1 = (int(round(v)) for v in geo.crop)
        summary[f"holes_{eye}"] = int(holes[max(y0, 0) : y1, max(x0, 0) : x1].sum())  # filled, but counted
        summary[f"revealed_share_{eye}"] = float(revealed[eye].mean())
    np.savez_compressed(scene.work / "render.npz", **revealed)
    summary["files"] = [scene.eye_path("L").name, scene.eye_path("R").name]
    return summary
