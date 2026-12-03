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


def split_rotation(degrees: float) -> tuple[int, float]:
    """Split a clockwise rotation into whole quarter turns and a tilt within ±45°.

    Quarter turns move pixels without resampling them, so only the tilt costs
    sharpness, and the depth model sees the photograph the right way up.
    """
    quarters = round(degrees / 90)
    return int(quarters) % 4, float(degrees - 90 * quarters)


def rotation(degrees: float) -> np.ndarray:
    """Matrix that turns an (x, y) offset clockwise on screen (x right, y down)."""
    quarters, tilt = split_rotation(degrees)
    c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[quarters]  # exact for quarter turns
    ct, st = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    return np.array([[c * ct - s * st, -(s * ct + c * st)], [s * ct + c * st, c * ct - s * st]])


def quarter_turn(arr: np.ndarray, quarters: int) -> np.ndarray:
    """Turn an image clockwise by whole quarter turns."""
    return np.ascontiguousarray(np.rot90(arr, -quarters)) if quarters % 4 else arr


def tilt_about(arr: np.ndarray, degrees: float, pivot, box) -> np.ndarray:
    """``arr`` turned clockwise by ``degrees`` about ``pivot``, sampled on the pixel box ``box``.

    ``pivot`` and the integer ``box`` (x0, y0, x1, y1) are edge coordinates on
    ``arr``'s own grid, so the result is a patch of the turned picture at the
    same scale. Whatever lies outside ``arr`` is its mirror image, as
    ``np.pad(mode="symmetric")`` would give.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    px, py = float(pivot[0]), float(pivot[1])
    back = rotation(-degrees)  # from the turned patch to where the sample comes from
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    reach = (corners - [px, py]) @ back.T + [px, py]
    lo = np.floor(reach.min(0)).astype(int) - 8
    hi = np.ceil(reach.max(0)).astype(int) + 8
    h, w = arr.shape[:2]
    window = arr[_mirror(np.arange(lo[1], hi[1]), h)][:, _mirror(np.arange(lo[0], hi[0]), w)]
    # ndimage maps output (row, col) to input (row, col): the same turn with the axes swapped.
    matrix = back[::-1, ::-1]
    first = np.array([x0 + 0.5 - px, y0 + 0.5 - py]) @ back.T + [px, py] - 0.5 - lo
    planes = window[..., None] if window.ndim == 2 else window
    out = np.stack(
        [
            ndi.affine_transform(
                planes[..., c].astype(np.float32),
                matrix,
                offset=first[::-1],
                output_shape=(y1 - y0, x1 - x0),
                order=3,
                mode="nearest",
            )
            for c in range(planes.shape[2])
        ],
        axis=2,
    )
    return out[..., 0] if window.ndim == 2 else out


def _mirror(index: np.ndarray, n: int) -> np.ndarray:
    """Indices along an axis of length ``n``, folded back at both ends."""
    index = np.mod(index, 2 * n)
    return np.where(index < n, index, 2 * n - 1 - index)


def region_mask(region: dict, geometry, feather: float = 0.0) -> np.ndarray:
    """A soft mask on the working grid for a region given in source pixels."""
    w, h = geometry.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    # Every shape is drawn as a polygon, so it stays true when the crop is rotated.
    if "box" in region:
        x0, y0, x1, y1 = region["box"]
        outline = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    elif "ellipse" in region:
        cx, cy, rx, ry = region["ellipse"]
        turn = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        outline = np.column_stack([cx + rx * np.cos(turn), cy + ry * np.sin(turn)])
    elif "polygon" in region:
        outline = region["polygon"]
    else:
        raise ValueError(f"region needs box, ellipse, or polygon: {region}")
    draw.polygon([tuple(float(v) for v in geometry.to_working(p)) for p in outline], fill=255)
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
