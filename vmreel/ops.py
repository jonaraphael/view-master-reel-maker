"""Shared numeric helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def smoothstep(a: float, b: float, v):
    t = np.clip((np.asarray(v, dtype=np.float32) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fill(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Keep ``values`` where ``valid``; elsewhere extend them smoothly from the nearest valid ones.

    Pull-push: valid samples are averaged down a pyramid, then each level fills
    its gaps from the level below. Valid pixels come back unchanged.
    """
    values = np.asarray(values, dtype=np.float32)
    multi = values.ndim == 3
    v = values if multi else values[..., None]
    w = np.asarray(valid, dtype=np.float32)[..., None]
    if not w.any():
        raise ValueError("fill needs at least one valid sample")
    levels = [(v * w, w)]
    while min(levels[-1][0].shape[:2]) > 1 and levels[-1][1].min() < 1:
        pv, pw = levels[-1]
        h, wd = pv.shape[:2]
        pv = np.pad(pv, ((0, h % 2), (0, wd % 2), (0, 0)))
        pw = np.pad(pw, ((0, h % 2), (0, wd % 2), (0, 0)))
        sv = pv[0::2, 0::2] + pv[1::2, 0::2] + pv[0::2, 1::2] + pv[1::2, 1::2]
        sw = pw[0::2, 0::2] + pw[1::2, 0::2] + pw[0::2, 1::2] + pw[1::2, 1::2]
        levels.append((sv, sw))
    pv, pw = levels[-1]
    estimate = pv / np.maximum(pw, 1e-8)
    for pv, pw in reversed(levels[:-1]):
        h, wd = pv.shape[:2]
        up = np.stack(
            [_upsample(estimate[..., c], (h, wd)) for c in range(estimate.shape[2])], axis=2
        )
        cover = np.clip(pw, 0, 1)
        estimate = pv / np.maximum(pw, 1e-8) * cover + up * (1 - cover)
    return estimate if multi else estimate[..., 0]


def _upsample(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    yy = (np.arange(h, dtype=np.float32) + 0.5) / 2 - 0.5
    xx = (np.arange(w, dtype=np.float32) + 0.5) / 2 - 0.5
    return ndi.map_coordinates(a, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest")


def region_mask(region: dict, geometry, feather: float = 0.0) -> np.ndarray:
    """A soft mask on the working grid for a region given in source pixels."""
    w, h = geometry.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    if "box" in region:
        x0, y0, x1, y1 = region["box"]
        (ax, ay), (bx, by) = geometry.to_working([x0, y0]), geometry.to_working([x1, y1])
        draw.rectangle([ax, ay, bx, by], fill=255)
    elif "ellipse" in region:
        cx, cy, rx, ry = region["ellipse"]
        (ax, ay), (bx, by) = geometry.to_working([cx - rx, cy - ry]), geometry.to_working([cx + rx, cy + ry])
        draw.ellipse([ax, ay, bx, by], fill=255)
    elif "polygon" in region:
        points = [tuple(geometry.to_working(p)) for p in region["polygon"]]
        draw.polygon(points, fill=255)
    else:
        raise ValueError(f"region needs box, ellipse, or polygon: {region}")
    out = np.asarray(mask, dtype=np.float32) / 255
    if feather > 0:
        out = ndi.gaussian_filter(out, feather * geometry.f / 2)
    return out


def sample(arr: np.ndarray, xy, radius: int = 2) -> float:
    """Median of ``arr`` in a small window around a working-grid point."""
    x, y = int(round(xy[0])), int(round(xy[1]))
    h, w = arr.shape[:2]
    x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
    window = arr[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
    return float(np.median(window))


def turbo(t: np.ndarray) -> np.ndarray:
    """A compact blue-to-red colour ramp for depth pictures; ``t`` in 0..1, returns uint8 RGB."""
    stops = np.array(
        [
            [48, 18, 59], [70, 107, 227], [40, 187, 236], [50, 242, 152],
            [164, 252, 60], [238, 207, 58], [251, 128, 34], [210, 49, 5], [122, 4, 3],
        ],
        dtype=np.float32,
    )
    t = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.clip(np.floor(t).astype(int), 0, len(stops) - 2)
    frac = (t - i)[..., None]
    return np.uint8(stops[i] * (1 - frac) + stops[i + 1] * frac)
