"""Stage 6: the background plate.

Behind every near-side band the far surface has to continue, because a shifted
eye sees a sliver of it. The plate is painted once, in the centre view, and
both eyes draw their revealed pixels from it.

LaMa paints the fill. The mask handed to it is several times wider than the
sliver that can be revealed, so that the part used sits next to far-side
context and away from the near object's own texture. Synthetic grain then
brings the fill up to the noise level of its surroundings.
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


def lama(rgb8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint ``mask`` with the TorchScript export of big-LaMa."""
    import torch

    path = REPO / "checkpoints" / "big-lama.pt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(LAMA_URL, path)
    model = torch.jit.load(str(path), map_location="cpu").eval()
    h, w = mask.shape
    ph, pw = -h % 8, -w % 8
    image = np.pad(rgb8, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
    hole = np.pad(mask, ((0, ph), (0, pw)), mode="symmetric")
    image_t = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
    hole_t = torch.from_numpy(hole.astype(np.float32))[None, None]
    with torch.inference_mode():
        out = model(image_t, hole_t)[0].permute(1, 2, 0).clamp(0, 1).numpy()
    return np.uint8(np.round(out[:h, :w] * 255))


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
