import numpy as np
import pytest
from scipy import ndimage as ndi


def make_texture(h, w, seed, lo=0.15, hi=0.85):
    """A smooth random colour texture with detail at several scales."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w, 3), np.float32)
    for sigma, gain in ((1.2, 0.5), (4, 0.3), (12, 0.2)):
        noise = ndi.gaussian_filter(rng.standard_normal((h, w, 3)), (sigma, sigma, 0))
        out += gain * noise / noise.std()
    out = (out - out.min()) / (out.max() - out.min())
    return (lo + (hi - lo) * out).astype(np.float32)


@pytest.fixture
def texture():
    return make_texture


def shift_rows(img, dx):
    """Shift an image horizontally by a whole number of pixels, repeating the edge."""
    out = np.roll(img, dx, axis=1)
    if dx > 0:
        out[:, :dx] = img[:, :1]
    elif dx < 0:
        out[:, dx:] = img[:, -1:]
    return out


@pytest.fixture
def two_surface_scene():
    """A soft-edged disc at +10 px in front of a background at -8 px, with ground truth for both eyes."""
    h, w = 160, 220
    bg = make_texture(h, w, 1, 0.05, 0.45)
    fg = make_texture(h, w, 2, 0.55, 0.95)
    yy, xx = np.mgrid[:h, :w]
    inside = ((xx - 110) ** 2 + (yy - 80) ** 2) <= 42**2
    alpha = ndi.gaussian_filter(inside.astype(np.float32), 1.2)[..., None]
    image = alpha * fg + (1 - alpha) * bg
    # The depth map puts the edge two pixels off, as depth models do.
    off = ((xx - 112) ** 2 + (yy - 80) ** 2) <= 42**2
    d = np.where(off, 10.0, -8.0).astype(np.float32)
    truth = {}
    for sign, eye in ((1, "L"), (-1, "R")):
        f, a, b = shift_rows(fg, sign * 5), shift_rows(alpha, sign * 5), shift_rows(bg, -sign * 4)
        truth[eye] = a * f + (1 - a) * b
    return {"image": image, "d": d, "bg": bg, "fg": fg, "alpha": alpha[..., 0], "truth": truth}
