import numpy as np

from scipy import ndimage as ndi

from vmreel.disparity import RELIEF_STEP, _correct_depth, add_relief, apply_curve, correct_disparity, design_curve, keep_ends
from vmreel.ops import sample
from vmreel.scene import Geometry


def scene_depths(seed=0):
    rng = np.random.default_rng(seed)
    # A subject around 1.0, a background around 0.3, and an empty gap between them.
    return np.concatenate([rng.normal(1.0, 0.05, 6000), rng.normal(0.3, 0.03, 14000)]).clip(0.01)


def curve(u, u0, u_near, u_far, **kw):
    args = dict(near=16.0, far=-12.0, equalize=0.35, max_ratio=2.5)
    args.update(kw)
    table_u, table_d, info = design_curve(u, np.ones_like(u), u0, u_near, u_far, **args)
    return (lambda x: apply_curve(np.asarray(x, np.float32), table_u, table_d, args["near"], args["far"])), info


def test_focus_sits_on_the_window_and_the_ends_meet_the_budget():
    u = scene_depths()
    f, _ = curve(u, 1.0, 1.1, 0.25, max_ratio=100.0)
    assert abs(float(f(1.0))) < 1e-3
    assert abs(float(f(1.1)) - 16.0) < 0.05
    assert abs(float(f(0.25)) + 12.0) < 0.05


def test_curve_is_monotone():
    u = scene_depths()
    f, _ = curve(u, 1.0, 1.1, 0.25)
    d = f(np.linspace(0.0, 1.5, 4000))
    assert (np.diff(d) >= -1e-6).all()


def test_values_past_the_budget_ease_off():
    u = scene_depths()
    f, _ = curve(u, 1.0, 1.1, 0.25, max_ratio=100.0)
    assert float(f(5.0)) <= 16.0 * 1.25 + 1e-3
    assert float(f(0.0)) >= -12.0 * 1.25 - 1e-3


def test_gain_ratio_limit_shrinks_the_larger_side():
    u = scene_depths()
    f, info = curve(u, 1.0, 1.1, 0.25, max_ratio=2.5)
    assert info["ratio"] <= 2.5 + 1e-6
    assert float(f(1.1)) < 16.0  # the near side had to give way
    assert abs(float(f(0.25)) + 12.0) < 0.05


def test_equalizing_compresses_the_empty_gap():
    u = scene_depths()
    flat, _ = curve(u, 1.0, 1.1, 0.25, equalize=0.0, max_ratio=100.0)
    shaped, _ = curve(u, 1.0, 1.1, 0.25, equalize=0.8, max_ratio=100.0)
    gap = lambda f: float(f(0.85) - f(0.45))  # the stretch of depth with nothing in it
    assert gap(shaped) < gap(flat)


def test_focus_on_the_nearest_thing_puts_everything_behind_the_window():
    u = scene_depths()
    f, _ = curve(u, 1.1, 1.1, 0.25)
    d = f(u)
    assert d.max() < 1.0
    assert abs(float(f(0.25)) + 12.0) < 0.05


def test_flat_scene_gets_no_parallax():
    u = np.full(1000, 0.5)
    f, info = curve(u, 0.5, 0.5, 0.5)
    assert info["limited_by"] == "flat scene"
    assert float(np.abs(f(u)).max()) == 0.0


def test_hyperstereo_cap_limits_distant_scenes():
    u = scene_depths() * 0.001  # everything a thousand times farther away
    f, info = curve(u, 1.0e-3, 1.1e-3, 0.25e-3, natural=0.065 * 1640, max_hyper=12.0, max_ratio=100.0)
    assert "hyperstereo" in info["limited_by"]
    assert float(f(1.1e-3) - f(0.25e-3)) < 2.0


def dome(n=240, radius=60.0):
    """A rounded object (+2 at its rim, +5 at its centre) in front of a flat background at -8."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.hypot(xx - n / 2, yy - n / 2) / radius
    lin = np.where(r < 1, 2.0 + 3.0 * np.sqrt(np.clip(1 - r**2, 0, 1)), -8.0).astype(np.float32)
    return lin, r


def height(d, r):
    return float(np.median(d[r < 0.15]) - np.median(d[(r > 0.8) & (r < 0.9)]))


def test_relief_one_leaves_the_map_as_it_is():
    lin, _ = dome()
    assert np.array_equal(add_relief(lin, lin, 1.0, 60, 16.0, -12.0), lin)


def test_relief_rounds_an_object_without_moving_it_or_its_background():
    lin, r = dome()
    flat = np.where(r < 1, 0.4 * (lin - 2.0) + 2.0, lin).astype(np.float32)  # the curve gave it 40% of its shape
    out = add_relief(flat, lin, 2.0, 60, 16.0, -12.0)
    assert height(out, r) > height(flat, r) + 0.6 * height(lin, r)
    ring = (r > 1.1) & (r < 1.5)
    assert np.abs(out[ring] - flat[ring]).max() < 0.2  # no halo on the background beside it
    inside = r < 0.9
    assert abs(float(np.mean(out[inside] - flat[inside]))) < 0.3  # the object as a whole stays put


def test_relief_below_one_flattens():
    lin, r = dome()
    assert height(add_relief(lin, lin, 0.5, 60, 16.0, -12.0), r) < 0.8 * height(lin, r)


def test_keep_ends_puts_the_focus_and_both_ends_back():
    lin, r = dome()
    old = np.where(r < 1, lin + 8.0, lin - 4.0).astype(np.float32)  # dome +10..+13, background -12
    old[:, :20] = 16.0  # the nearest detail, at the left edge
    focus = [np.array([120.0 + 30.0, 120.0])]  # on the dome's flank
    new = old + 2.5 + np.where(r < 1, 1.5 * (lin - 3.5), 0.0).astype(np.float32)  # more shape, and everything shifted
    visible = (slice(0, 240), slice(0, 240))
    out = keep_ends(new, old, visible, focus, {"near": 99.0, "far": 1.0})
    assert abs(sample(out, focus[0], 3)) < 1e-3
    for pct in (99.0, 1.0):
        want = np.percentile(old[visible] - sample(old, focus[0], 3), pct)
        assert abs(float(np.percentile(out[visible], pct)) - want) < 0.05
    assert height(out, r) > height(old, r)


def test_relief_cuts_no_new_edges_on_fine_detail():
    # Glasses on a face: a thin ridge 1.8 px high, under RELIEF_RANGE, so it counts as shape. Tripled, it would
    # rise 5 px within the matte's window and be layered as an occlusion edge, with a fill beside it: a halo.
    lin, r = dome()
    lin[150:153, 80:160] += 1.8
    flat = np.where(r < 1, 0.4 * (lin - 2.0) + 2.0, lin).astype(np.float32)
    out = add_relief(flat, lin, 3.0, 60, 16.0, -12.0)

    def rise(a):
        return ndi.maximum_filter(a, 5) - ndi.minimum_filter(a, 5)

    inside = ndi.binary_erosion(r < 1, iterations=8)
    assert (rise(out) - np.maximum(rise(flat), RELIEF_STEP))[inside].max() < 0.1
    assert height(out, r) > height(flat, r) + 0.6 * height(lin, r)  # the dome itself still rounds


def unit_geometry(n=120):
    return Geometry({"f": 1.0, "ws": 1.0, "canvas_src": [0, 0, n, n], "canvas_size": [n, n],
                     "crop_canvas": [0, 0, n, n], "output_size": [n, n], "visible": [n, n]})


def test_lift_brings_the_background_forward_and_leaves_the_person():
    lin, r = dome(120, 30.0)  # +2 at the rim to +5 at the centre, background at -8
    out = correct_disparity(lin, {"op": "lift", "region": {"box": [0, 0, 119, 119]}, "value": 2.0}, unit_geometry())
    person = r < 0.95
    assert np.array_equal(out[person], lin[person])
    assert np.allclose(out[r > 1.05], 2.0)


def test_ramp_slopes_from_one_point_to_the_other_and_holds_beyond():
    d = np.zeros((120, 120), np.float32)
    item = {"op": "ramp", "region": {"box": [0, 0, 119, 119]}, "from": [20, 60], "to": [80, 60], "value": [0.0, 6.0]}
    out = correct_disparity(d, item, unit_geometry())
    assert np.allclose(out[60, [0, 20, 50, 80, 110]], [0.0, 0.0, 3.0, 6.0, 6.0], atol=1e-4)
    assert np.allclose(out[10], out[100])  # the slope runs along the line from one point to the other only


def test_keep_ends_lets_a_face_on_the_window_come_forward():
    # Eyes of the nearest face on the window: the curve's near side is almost empty (+0.1). Relief brings the
    # nose forward to about +2.5; holding the near end at +0.1 would press the whole face flat against the window.
    lin, r = dome()
    old = np.where(r < 1, 0.03 * (lin - 2.0), lin - 4.0).astype(np.float32)  # face 0..+0.09, background -12
    focus = [np.array([120.0, 120.0 - 40.0])]  # on the face, near its rim
    new = np.where(r < 1, 3.0 * (lin - 2.0), lin - 4.0).astype(np.float32)
    visible = (slice(0, 240), slice(0, 240))
    ends = {"near": 99.7, "far": 0.5}
    out = keep_ends(new, old, visible, focus, ends, {"near": 16.0, "far": -12.0})
    assert float(np.percentile(out[visible], 99.7)) > 2.0
    held = keep_ends(new * 10, old, visible, focus, ends, {"near": 16.0, "far": -12.0})
    assert float(np.percentile(held[visible], 99.7)) < 16.0 + 1e-3  # past the budget it is held there


def test_scale_over_the_sky_puts_nothing_beyond_the_farthest_point():
    # A head (inverse depth 0.5) against sky (0): a scale of 3 whose feather reaches the sky would push it to -1.
    u = np.zeros((120, 120), np.float32)
    yy, xx = np.mgrid[:120, :120]
    head = (xx - 60) ** 2 + (yy - 60) ** 2 < 30**2
    u[head] = 0.5 + 0.1 * np.cos((xx[head] - 60) / 10)
    out = _correct_depth(u, {"op": "scale", "region": {"ellipse": [60, 60, 34, 34]}, "feather": 20, "value": 3.0}, unit_geometry())
    assert float(out.min()) >= 0.0
    assert np.ptp(out[head]) > 2.5 * np.ptp(u[head])  # the head itself is still scaled
