"""Colour handling: sRGB transfer curves, ICC conversion, and image loading."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

try:  # HEIC originals from phones
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pillow_heif = None

SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_ICC = SRGB_PROFILE.tobytes()


def to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


def to_uint8(linear: np.ndarray) -> np.ndarray:
    return np.uint8(np.round(to_srgb(linear) * 255))


def load_source(path: Path) -> tuple[np.ndarray, dict]:
    """Load a photograph upright as sRGB uint8, with what was learned about the file."""
    img = Image.open(path)
    info: dict = {"file": path.name, "format": img.format, "mode": img.mode}
    exif = img.getexif()
    sub = exif.get_ifd(0x8769) if exif else {}
    info["make"] = exif.get(271) if exif else None
    info["model"] = exif.get(272) if exif else None
    f35 = sub.get(0xA405) if sub else None
    info["focal_35mm"] = float(f35) if f35 else None
    depth_images = img.info.get("depth_images") or []
    info["embedded_depth"] = len(depth_images)
    icc = img.info.get("icc_profile")
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "RGBA", "L"):
        if img.mode.startswith("I;16"):
            img = Image.fromarray((np.asarray(img) >> 8).astype(np.uint8))
        img = img.convert("RGB")
    img = img.convert("RGB")
    info["profile"] = "sRGB (assumed)"
    if icc:
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            name = ImageCms.getProfileDescription(profile).strip()
            info["profile"] = name
            if "srgb" not in name.lower():
                img = ImageCms.profileToProfile(
                    img,
                    profile,
                    SRGB_PROFILE,
                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                    outputMode="RGB",
                )
                info["converted_to_srgb"] = True
        except (ImageCms.PyCMSError, OSError):
            info["profile"] = "unreadable, treated as sRGB"
    info["size"] = list(img.size)
    return np.asarray(img), info


def save_png(path: Path, rgb8: np.ndarray, compress: int = 6) -> None:
    Image.fromarray(rgb8).save(path, icc_profile=SRGB_ICC, compress_level=compress)


def resize_linear(arr: np.ndarray, size: tuple[int, int], box=None, resample=None) -> np.ndarray:
    """Resample a float image channel by channel (PIL has no multi-channel float mode)."""
    resample = Image.Resampling.LANCZOS if resample is None else resample
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return np.asarray(
            Image.fromarray(np.ascontiguousarray(arr)).resize(size, resample, box=box)
        )
    channels = [
        np.asarray(Image.fromarray(np.ascontiguousarray(arr[:, :, j])).resize(size, resample, box=box))
        for j in range(arr.shape[2])
    ]
    return np.stack(channels, axis=2)
