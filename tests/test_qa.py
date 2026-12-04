import numpy as np
from scipy import ndimage as ndi

from vmreel.qa import measure_shift


def _texture(h=120, w=160, seed=4):
    rng = np.random.default_rng(seed)
    return ndi.gaussian_filter(rng.random((h, w)), 1.5) * 4


def _row_warp(tex, shift):
    """The eye a renderer that moves pixels along rows only would draw: each pixel taken from ``shift`` px to its left."""
    yy, xx = np.mgrid[: tex.shape[0], : tex.shape[1]].astype(np.float64)
    return ndi.map_coordinates(tex, [yy, xx - shift], order=3, mode="nearest")


def _measure(tex, eye, x, y, guess):
    return measure_shift(tex, ndi.spline_filter(eye, order=3), x, y, guess)


def _true_dx(shift, x, y):
    """Where the pixel at (x, y) of the centre view lands in the eye: x' = x + shift(x')."""
    xp = x + float(shift[int(y), int(x)])
    for _ in range(30):
        xp = x + float(ndi.map_coordinates(shift, [[y], [xp]], order=1)[0])
    return xp - x


def test_rounded_surface_reads_as_no_vertical_movement():
    # A dome of disparity, as on a face with relief, under texture that runs diagonally: a fit without the bend
    # reads up to 0.6 px of vertical movement here.
    yy, xx = np.mgrid[:120, :160].astype(np.float64)
    noise = _texture()
    shift = 3.0 + 0.004 * ((xx - 70) ** 2 + 0.7 * (yy - 55) ** 2) + 0.0024 * (xx - 70) * (yy - 55)
    for tex in (noise, np.sin((xx + 0.8 * yy) / 1.8) + 0.15 * noise, np.sin((xx - 1.4 * yy) / 2.2) + 0.1 * noise):
        eye = _row_warp(tex, shift)
        for x, y in [(70, 55), (80, 62), (60, 47)]:
            dx, dy = _measure(tex, eye, x, y, (3.0, 0.0))
            assert abs(dy) < 0.02, (x, y, dy)
            assert abs(dx - _true_dx(shift, x, y)) < 0.02, (x, y, dx)


def test_true_vertical_movement_is_measured():
    tex = _texture()
    yy, xx = np.mgrid[: tex.shape[0], : tex.shape[1]].astype(np.float64)
    eye = ndi.map_coordinates(tex, [yy - 0.3, xx - 2.0], order=3, mode="nearest")
    dx, dy = _measure(tex, eye, 80, 60, (2.0, 0.0))
    assert abs(dx - 2.0) < 0.02 and abs(dy - 0.3) < 0.02


def test_the_measuring_error_is_large_along_a_single_edge_and_small_on_texture():
    yy, xx = np.mgrid[:120, :160].astype(np.float64)
    noise = _texture()
    edge = np.tanh((xx - 80 + 0.9 * (yy - 60)) / 1.5) + 0.002 * noise  # one diagonal edge, almost nothing else
    errors = {}
    for name, tex in (("texture", noise), ("edge", edge)):
        eye = _row_warp(tex, np.full(tex.shape, 2.0)) + 0.01 * np.random.default_rng(1).standard_normal(tex.shape)
        errors[name] = measure_shift(tex, ndi.spline_filter(eye, order=3), 80, 60, (2.0, 0.0), spread=True)[2]
    assert errors["texture"] < 0.01
    assert errors["edge"] > 5 * errors["texture"]
