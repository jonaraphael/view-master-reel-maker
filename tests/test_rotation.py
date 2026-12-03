"""A rotated crop: the picture, the depth map and scene.yaml coordinates must stay registered."""

import json

import numpy as np
import pytest
import yaml
from PIL import Image

from vmreel import depth, ingest
from vmreel.ops import quarter_turn, rotation, split_rotation, tilt_about
from vmreel.scene import Geometry, Scene

DOTS = [(0.50, 0.50), (0.62, 0.44), (0.41, 0.58), (0.57, 0.63)]  # fractions of the photograph, off every symmetry


def write_dots(folder, width, height, radius, crop):
    """A dark photograph with bright dots, and a nearness map with the same dots."""
    yy, xx = np.mgrid[:height, :width]
    centres = [(round(a * width), round(b * height)) for a, b in DOTS]
    dots = np.zeros((height, width), bool)
    for cx, cy in centres:
        dots |= (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    Image.fromarray(np.uint8(dots[..., None] * [230, 230, 230] + 12)).save(folder / "source.png")
    np.save(folder / "nearness.npy", (0.2 + 0.6 * dots).astype(np.float32))
    (folder / "scene.yaml").write_text(yaml.safe_dump({"crop": crop, "depth": {"file": "nearness.npy"}}))
    return centres


def centroid(arr, xy, reach):
    """Centre of brightness of ``arr`` above its floor, in a window around a working-grid point."""
    x, y = (int(round(v)) for v in xy)
    window = arr[y - reach : y + reach + 1, x - reach : x + reach + 1].astype(np.float64)
    window = np.clip(window - np.median(window), 0, None)  # the dot alone; resampling ripples dip below the floor
    yy, xx = np.mgrid[: window.shape[0], : window.shape[1]]
    return np.array([(window * xx).sum(), (window * yy).sum()]) / window.sum() + [x - reach, y - reach]


def test_rotation_splits_into_quarter_turns_and_a_tilt():
    assert split_rotation(0) == (0, 0.0)
    assert split_rotation(90) == (1, 0.0)
    assert split_rotation(-90) == (3, 0.0)
    assert split_rotation(187.5) == (2, 7.5)
    assert split_rotation(-31) == (0, -31.0)
    # Clockwise on screen with y down: right becomes down. Quarter turns are exact.
    assert rotation(90).tolist() == [[0, -1], [1, 0]]
    assert np.allclose(rotation(30) @ [1, 0], [np.cos(np.pi / 6), 0.5])


def test_tilt_agrees_with_quarter_turns_and_mirrors_past_the_edge(texture):
    arr = texture(30, 40, 5)[..., 0]
    # A quarter turn about the centre, done by resampling, is the exact quarter turn.
    turned = tilt_about(arr, 90, (20, 15), (5, -5, 35, 35))
    assert np.allclose(turned, quarter_turn(arr, 1), atol=1e-4)
    # With no tilt the patch is the picture, continued past its edges as its mirror image.
    patch = tilt_about(arr, 0, (20, 15), (-7, -4, 46, 33))
    assert np.allclose(patch, np.pad(arr, ((4, 3), (7, 6)), mode="symmetric"), atol=1e-4)


def test_coordinates_follow_the_rotation():
    data = {
        "f": 0.5,
        "ws": 1.25,
        "canvas_src": [100.0, 50.0, 2100.0, 1850.0],
        "canvas_size": [1000, 900],
        "crop_canvas": [40.0, 40.0, 960.0, 868.0],
        "output_size": [1255, 1130],
        "visible": [1175, 1050],
        "pivot_src": [1300.0, 700.0],
        "pivot_level": [1100.0, 950.0],
    }
    for degrees in (90, -17.25, 204):
        geo = Geometry({**data, "rotate": degrees})
        p = np.array([[640.0, 480.0], [1500.5, 90.25]])
        assert np.allclose(geo.to_source(geo.to_working(p)), p)
        # The crop centre stays at the centre of the crop on the canvas.
        assert np.allclose(geo.to_working(np.array(data["pivot_src"]) - 0.5) + 0.5, [500, 450])
    # Turned a quarter clockwise, a detail right of the centre ends up below it.
    geo = Geometry({**data, "rotate": 90})
    step = geo.to_working([1310.0, 700.0]) - geo.to_working([1300.0, 700.0])
    assert np.allclose(step, [0, 5])


@pytest.mark.parametrize(
    "width,height,crop_height,degrees",
    [
        (900, 700, 300, 0),
        (900, 700, 300, 90),
        (900, 700, 300, 180),
        (900, 700, 300, -90),
        (900, 700, 300, 7.5),
        (900, 700, 300, -31),
        (900, 700, 300, 97.5),
        (3400, 2900, 2600, 0),  # more than two source pixels per output pixel: the canvas is downsampled
        (3400, 2900, 2600, -12),
        (3400, 2900, 2600, 100),
    ],
)
def test_picture_and_depth_land_where_the_geometry_says(tmp_path, width, height, crop_height, degrees):
    radius = max(6, crop_height // 60)
    centre = [round(0.52 * width), round(0.53 * height)]
    dots = write_dots(tmp_path, width, height, radius, {"center": centre, "height": crop_height, "rotate": degrees})
    scene = Scene(tmp_path)
    ingest.run(scene)
    depth.run(scene)
    geo = scene.geometry
    image = np.asarray(Image.open(scene.work / "image.png").convert("L"))
    inv = np.load(scene.work / "depth.npz")["inv"]
    assert image.shape == inv.shape == geo.size[::-1]
    reach = int(radius * geo.f * 2) + 3
    for dot in dots:
        expected = geo.to_working(dot)
        assert np.abs(centroid(image, expected, reach) - expected).max() < 0.1
        assert np.abs(centroid(inv, expected, reach) - expected).max() < 0.1
    # The centre of the crop is the centre of the frame.
    x0, y0, x1, y1 = geo.crop
    assert np.allclose(geo.to_working(np.array(centre) - 0.5) + 0.5, [(x0 + x1) / 2, (y0 + y1) / 2])


def test_quarter_turns_are_cut_without_resampling(tmp_path, texture):
    photo = np.uint8(texture(700, 900, 3) * 255)
    Image.fromarray(photo).save(tmp_path / "source.png")
    for degrees in (0, 90, 180, 270):
        crop = {"center": [450, 350], "height": 300, "rotate": degrees}
        (tmp_path / "scene.yaml").write_text(yaml.safe_dump({"crop": crop}))
        scene = Scene(tmp_path)
        ingest.run(scene)
        geo = scene.geometry
        canvas = np.asarray(Image.open(scene.work / "image.png"))
        # Every canvas pixel inside the photograph is one of its pixels, unchanged.
        yy, xx = np.mgrid[20 : canvas.shape[0] - 20 : 7, 20 : canvas.shape[1] - 20 : 7]
        src = np.rint(geo.to_source(np.column_stack([xx.ravel(), yy.ravel()]))).astype(int)
        inside = (src[:, 0] >= 0) & (src[:, 0] < 900) & (src[:, 1] >= 0) & (src[:, 1] < 700)
        assert inside.sum() > 1000
        assert np.array_equal(canvas[yy.ravel()[inside], xx.ravel()[inside]], photo[src[inside, 1], src[inside, 0]])


def test_a_tilted_frame_past_the_photograph_is_reported(tmp_path):
    write_dots(tmp_path, 900, 700, 8, {"center": [450, 350], "height": 690, "rotate": 20})
    summary = ingest.run(Scene(tmp_path))
    assert "extends past the photograph" in summary["warning"]
    assert "turned +20.00 deg" in summary["crop"]
    quad = np.array(json.loads((tmp_path / "work" / "ingest.json").read_text())["photo_canvas"])
    assert quad.shape == (4, 2)
    write_dots(tmp_path, 900, 700, 8, {"center": [450, 350], "height": 300, "rotate": 20})
    assert ingest.run(Scene(tmp_path))["warning"] is None
