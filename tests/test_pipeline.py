"""The whole pipeline on a synthetic photograph, with no neural networks involved."""

import json

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy import ndimage as ndi

from conftest import make_texture
from vmreel import landmarks
from vmreel.cli import run_scene
from vmreel.scene import STAGES, Scene


def write_scene(folder, width, height, **config):
    bg = make_texture(height, width, 1, 0.1, 0.5)
    fg = make_texture(height, width, 2, 0.5, 0.9)
    yy, xx = np.mgrid[:height, :width]
    radius = 0.22 * height
    disc = ((xx - width / 2) ** 2 + (yy - height / 2) ** 2) <= radius**2
    alpha = ndi.gaussian_filter(disc.astype(np.float32), 1.5)[..., None]
    Image.fromarray(np.uint8((alpha * fg + (1 - alpha) * bg) * 255)).save(folder / "source.png")
    # Nearness: a tilted background plane with a domed disc in front of it.
    dome = np.sqrt(np.clip(1 - ((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / radius**2, 0, 1))
    nearness = 0.2 + 0.2 * yy / height + disc * (0.6 + 0.3 * dome)
    np.save(folder / "nearness.npy", nearness.astype(np.float32))
    config = {
        "slot": 3,
        "depth": {"file": "nearness.npy"},
        # Focus on the background below the disc: the disc sits in front of the window,
        # the top of the background behind it.
        "focus": {"mode": "point", "point": [width / 2, 0.93 * height]},
        "plate": {"method": "diffuse"},
        **config,
    }
    (folder / "scene.yaml").write_text(yaml.safe_dump(config))


@pytest.fixture(autouse=True)
def no_face_model(monkeypatch):
    monkeypatch.setattr(landmarks, "detect", lambda rgb8, max_faces=6: [])


@pytest.mark.parametrize("width,height", [(1400, 1100), (3200, 2600)])
def test_synthetic_scene_passes_its_own_checks(tmp_path, width, height):
    write_scene(tmp_path, width, height)
    run_scene(tmp_path, isolate=False)
    scene = Scene(tmp_path)
    checks = json.loads((scene.qa / "checks.json").read_text())
    assert checks["failures"] == []
    for eye in ("L", "R"):
        img = Image.open(scene.eye_path(eye))
        assert img.size == (1255, 1130) and img.mode == "RGB"
        assert scene.eye_path(eye).name == f"03-{eye}.png"
    assert abs(checks["focus"][0]["measured"]) < 0.3
    assert checks["vertical_drift_max"] < 0.15
    low, high = checks["parallax_visible_p0.1_p99.9"]
    assert high > 6 and low < -6  # both sides of the window are in use
    assert checks["details"]["near"]["measured"] > 0 > checks["details"]["far"]["measured"]
    assert all(scene.is_fresh(stage) for stage in STAGES)


@pytest.mark.parametrize(
    "crop,focus",
    [
        ({"center": [700, 550], "height": 960, "rotate": 90}, [700, 1020]),  # a quarter turn: no resampling
        ({"center": [700, 560], "height": 800, "rotate": 12}, [700, 900]),  # a tilt, as the framing tool writes it
    ],
)
def test_rotated_crop_passes_its_own_checks(tmp_path, crop, focus):
    write_scene(tmp_path, 1400, 1100, crop=crop, focus={"mode": "point", "point": focus})
    run_scene(tmp_path, isolate=False)
    scene = Scene(tmp_path)
    checks = json.loads((scene.qa / "checks.json").read_text())
    assert checks["failures"] == []
    assert abs(checks["focus"][0]["measured"]) < 0.3
    assert checks["vertical_drift_max"] < 0.15
    assert checks["details"]["near"]["measured"] > 0 > checks["details"]["far"]["measured"]
    # The disc at the middle of the photograph is at the middle of both pictures, in front of the window.
    geo = scene.geometry
    x0, y0, x1, y1 = geo.crop
    assert np.allclose(geo.to_working(np.array(crop["center"]) - 0.5) + 0.5, [(x0 + x1) / 2, (y0 + y1) / 2])
    disparity = np.load(scene.work / "disparity.npy")
    cx, cy = (int(v) for v in geo.to_working(crop["center"]))
    fx, fy = (int(v) for v in geo.to_working(focus))
    assert disparity[cy, cx] > 4 and abs(disparity[fy, fx]) < 0.5


def test_changing_the_budget_reruns_only_later_stages(tmp_path):
    write_scene(tmp_path, 1400, 1100)
    run_scene(tmp_path, isolate=False)
    changed = Scene(tmp_path, {"budget": {"near": 8, "far": -6}})
    fresh = {stage: changed.is_fresh(stage) for stage in STAGES}
    assert fresh["ingest"] and fresh["depth"] and fresh["landmarks"]
    assert not fresh["disparity"] and not fresh["render"]
    run_scene(tmp_path, isolate=False, overrides={"budget": {"near": 8, "far": -6}})
    checks = json.loads((changed.qa / "checks.json").read_text())
    low, high = checks["parallax_visible_p0.1_p99.9"]
    assert high <= 8 * 1.3 and low >= -6 * 1.3


def test_near_object_cut_by_a_side_edge_is_eased_to_the_window(tmp_path):
    write_scene(
        tmp_path, 1400, 1100, crop={"center": [1000, 550], "height": 700}, focus={"mode": "point", "point": [1200, 800]}
    )
    run_scene(tmp_path, isolate=False)
    checks = json.loads((Scene(tmp_path).qa / "checks.json").read_text())
    assert checks["side_edge_max"] <= 0.5
