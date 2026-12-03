import numpy as np

from vmreel.disparity import apply_curve, design_curve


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
