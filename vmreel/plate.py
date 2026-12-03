"""Stage 6: the background plate.

Behind every near-side band the far surface has to continue, because a shifted
eye sees a sliver of it. The plate is painted once, in the centre view, and
both eyes draw their revealed pixels from it.

LaMa paints the fill. The mask handed to it is several times wider than the
sliver that can be revealed, so that the part used sits next to far-side
context and away from the near object's own texture. Synthetic grain then
brings the fill up to the noise level of its surroundings.

A canvas longer than ``TILE`` on a side is painted in overlapping tiles, so
that a full-size camera photograph needs no more memory than a small one.
"""

from __future__ import annotations

import urllib.request

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .color import to_linear, to_srgb
from .ops import fill
from .scene import REPO, Scene

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


TILE = 1536  # working pixels; the longest side LaMa paints in one piece
OVERLAP = 256  # working pixels neighbouring tiles share at least; their fills cross-fade over it


def spans(length: int, tile: int = TILE, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """Start and end of each tile along one side of the canvas.

    One span when the side fits in a tile. Otherwise equal tiles, evenly
    spread from edge to edge, each sharing at least ``overlap`` with the next.
    """
    if length <= tile:
        return [(0, length)]
    count = -(-(length - overlap) // (tile - overlap))
    return [(start, start + tile) for start in (round(i * (length - tile) / (count - 1)) for i in range(count))]


def _fades(tiles: list[tuple[int, int]]) -> list[np.ndarray]:
    """Weight of each tile along its side: 1, falling towards 0 across what it shares with a neighbour."""
    out = []
    for i, (start, end) in enumerate(tiles):
        at = np.arange(start, end, dtype=np.float32) + 0.5
        weight = np.ones(end - start, np.float32)
        if i > 0:
            weight = np.minimum(weight, (at - start) / (tiles[i - 1][1] - start))
        if i < len(tiles) - 1:
            weight = np.minimum(weight, (end - at) / (end - tiles[i + 1][0]))
        out.append(weight)
    return out


def in_tiles(rgb8: np.ndarray, mask: np.ndarray, paint, tile: int = TILE, overlap: int = OVERLAP) -> np.ndarray:
    """Fill ``mask`` with ``paint``, one tile of the canvas at a time.

    ``paint(rgb8, hole)`` gives the filled picture of one tile as floats in
    0..1. It is asked only for tiles that hold part of the mask and never for
    more than ``tile`` pixels a side, which bounds the memory a fill needs
    whatever the size of the canvas. Where tiles overlap their fills are
    cross-faded. Pixels outside the mask keep their values.
    """
    h, w = mask.shape
    rows, cols = spans(h, tile, overlap), spans(w, tile, overlap)
    total = np.zeros((h, w, 3), np.float32)
    weight = np.zeros((h, w), np.float32)
    for (y0, y1), fade_y in zip(rows, _fades(rows)):
        for (x0, x1), fade_x in zip(cols, _fades(cols)):
            hole = mask[y0:y1, x0:x1]
            if not hole.any():
                continue
            share = fade_y[:, None] * fade_x[None, :] * hole
            total[y0:y1, x0:x1] += paint(rgb8[y0:y1, x0:x1], hole) * share[..., None]
            weight[y0:y1, x0:x1] += share
    out = rgb8.copy()
    out[mask] = np.uint8(np.round(np.clip(total[mask] / weight[mask][:, None], 0, 1) * 255))
    return out


def lama(rgb8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint ``mask`` with the TorchScript export of big-LaMa.

    The model runs on the GPU when there is one. On the processor it needs
    about 13 GB for each megapixel it is shown; on Apple's GPU a 1536 px tile
    takes 4.5 GB and a second, and gives the same picture.
    """
    import torch

    path = REPO / "checkpoints" / "big-lama.pt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(LAMA_URL, path)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(str(path), map_location="cpu").eval().to(device)

    def paint(image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        h, w = hole.shape
        ph, pw = -h % 8, -w % 8
        image = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
        hole = np.pad(hole, ((0, ph), (0, pw)), mode="symmetric")
        image_t = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
        hole_t = torch.from_numpy(hole.astype(np.float32))[None, None]
        with torch.inference_mode():
            out = model(image_t.to(device), hole_t.to(device))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return out[:h, :w]

    return in_tiles(rgb8, mask, paint)


def diffuse(srgb: np.ndarray, far_valid: np.ndarray) -> np.ndarray:
    """Fallback fill: continue far-side colours smoothly under the near surface."""
    return fill(srgb, far_valid)


def add_grain(plate: np.ndarray, original: np.ndarray, zone: np.ndarray, far_valid: np.ndarray, sigma: float, strength: float, seed: int = 7) -> np.ndarray:
    """Raise the fine-scale noise of ``plate`` inside ``zone`` to that of the far side around it."""
    if strength <= 0 or not zone.any() or not far_valid.any():
        return plate

    def fine(img):
        return img - ndi.gaussian_filter(img, (sigma, sigma, 0))

    def local_std(img, weight=None):
        weight = np.ones(img.shape[:2], np.float32) if weight is None else weight.astype(np.float32)
        norm = np.maximum(ndi.gaussian_filter(weight, 6 * sigma), 1e-4)[..., None]
        mean_sq = ndi.gaussian_filter(img**2 * weight[..., None], (6 * sigma, 6 * sigma, 0)) / norm
        return np.sqrt(np.maximum(mean_sq, 0))

    target = fill(local_std(fine(original), far_valid), far_valid & (ndi.gaussian_filter(far_valid.astype(np.float32), 6 * sigma) > 0.5))
    current = local_std(fine(plate))
    lacking = np.sqrt(np.maximum(target**2 - current**2, 0))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(plate.shape[:2]).astype(np.float32)
    noise = noise - ndi.gaussian_filter(noise, sigma)
    noise /= max(float(noise.std()), 1e-6)
    grainy = plate + strength * lacking * noise[..., None]
    return np.where(zone[..., None], grainy, plate)


def run(scene: Scene) -> dict:
    cfg = scene.cfg["plate"]
    geo = scene.geometry
    image = np.load(scene.work / "image.npy")
    layers = np.load(scene.work / "matte.npz")
    zone = layers["plate_zone"]
    srgb = to_srgb(image)
    method = cfg["method"]
    note = None
    if not zone.any():
        plate, method = srgb, "none needed"
    else:
        needed = layers["band_near"] + layers["reach"] + 1
        context = zone | (layers["near"] & (layers["depth_in"] <= needed * float(cfg["context"])))
        context = ndi.binary_dilation(context, iterations=1)
        plate = None
        if method == "lama":
            try:
                painted = lama(np.uint8(np.round(srgb * 255)), context).astype(np.float32) / 255
                # Only the hole is LaMa's; everywhere else keeps the photograph's exact pixels.
                plate = np.where(context[..., None], painted, srgb)
            except Exception as error:
                note, method = f"LaMa unavailable ({error}); used the smooth fill", "diffuse"
        if plate is None:
            plate = np.where(context[..., None], diffuse(srgb, layers["far_valid"]), srgb)
        plate = add_grain(plate, srgb, zone, layers["far_valid"], 1.0 * geo.ws, float(cfg["grain"]))
        plate = np.where(zone[..., None], plate, srgb)
    plate = np.clip(plate, 0, 1).astype(np.float32)
    np.save(scene.work / "plate.npy", to_linear(plate))
    ow, oh = geo.out_size
    Image.fromarray(np.uint8(np.round(plate * 255))).resize((ow, oh), Image.Resampling.LANCZOS, box=geo.crop).save(
        scene.qa / "plate.jpg", quality=90
    )
    return {"method": method, "plate_share": float(zone.mean()), "note": note}
