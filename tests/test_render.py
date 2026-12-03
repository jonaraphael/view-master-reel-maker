import numpy as np

from vmreel.matte import build
from vmreel.render import assemble, forward_warp, render_eye


def test_zero_shift_returns_the_texture(texture):
    tex = texture(40, 60, 0)
    zero = np.zeros((40, 60), np.float32)
    out, covered = forward_warp(tex, zero, zero, 3.0)
    assert covered.all()
    assert np.array_equal(out, tex)


def test_whole_pixel_shift_copies_pixels_exactly(texture):
    tex = texture(40, 60, 0)
    shift = np.full((40, 60), 3.0, np.float32)
    out, covered = forward_warp(tex, shift, shift, 3.0)
    assert np.array_equal(out[:, 3:], tex[:, :-3])
    assert not covered[:, :3].any() and covered[:, 3:].all()


def test_fractional_shift_moves_a_feature_by_that_amount():
    xx = np.arange(80, dtype=np.float32)
    row = np.exp(-0.5 * ((xx - 30.0) / 3.0) ** 2)
    tex = np.tile(row, (4, 1))
    shift = np.full((4, 80), 2.5, np.float32)
    out, _ = forward_warp(tex, shift, shift, 3.0)
    centroid = (out[0] * xx).sum() / out[0].sum()
    assert abs(centroid - 32.5) < 0.02
    assert np.allclose(out, out[0])  # rows never mix


def test_nearer_surface_wins_and_gaps_stay_empty(texture):
    tex = texture(10, 60, 3)
    near = np.zeros((10, 60), np.float32)
    near[:, 20:40] = 10.0
    out, covered = forward_warp(tex, near * 0.5, near, 2.0)
    assert np.array_equal(out[:, 25:45], tex[:, 20:40])  # the near strip moved 5 px and covers the far one
    assert not covered[:, 20:25].any()  # the strip left a gap behind it
    assert covered[:, :20].all() and covered[:, 45:].all()


def test_gentle_slope_stretches_without_holes(texture):
    tex = texture(10, 100, 4)
    d = np.tile(np.linspace(-6, 6, 100, dtype=np.float32), (10, 1))
    out, covered = forward_warp(tex, 0.5 * d, d, 2.5)
    assert covered[:, 4:-4].all()


def test_two_surfaces_render_like_the_ground_truth(two_surface_scene):
    s = two_surface_scene
    layers = build(s["image"], s["d"], ws=1.0, jump=2.5, band=8)
    front, back = assemble(s["image"], s["bg"], layers)
    centre = front[..., :3] + (1 - front[..., 3:4]) * back[..., :3]
    assert np.abs(centre - s["image"]).max() < 1e-4  # the centre view reproduces the photograph
    for sign, eye in ((1, "L"), (-1, "R")):
        out, _, holes = render_eye(front, layers["d_front"], back, layers["d_back"], sign, 1.0, 2.7)
        error = np.abs(out - s["truth"][eye])[10:-10, 12:-12]
        assert not holes[:, 12:-12].any()  # only the frame edges run out of picture
        assert error.mean() < 0.004
        assert np.percentile(error, 99.5) < 0.08


def test_matte_follows_the_image_edge_not_the_depth_edge(two_surface_scene):
    s = two_surface_scene
    layers = build(s["image"], s["d"], ws=1.0, jump=2.5, band=8)
    near_edge = layers["unknown"]
    assert np.abs(layers["alpha"] - s["alpha"])[near_edge].mean() < 0.06
    # Disparity on each layer comes from its own side, with no blend across the edge.
    assert np.allclose(layers["d_front"][near_edge], 10.0, atol=0.01)
    assert np.allclose(layers["d_back"][near_edge], -8.0, atol=0.01)


def test_scene_without_depth_jumps_needs_no_layers(texture):
    image = texture(60, 80, 5)
    d = np.tile(np.linspace(-4, 4, 80, dtype=np.float32), (60, 1))
    layers = build(image, d, ws=1.0)
    assert not layers["plate_zone"].any()
    assert layers["front_weight"].max() == 0
