import numpy as np

from vmreel.scene import DEFAULTS, Geometry, merge


def geometry():
    return Geometry(
        {
            "f": 0.5,
            "ws": 1.25,
            "canvas_src": [100.0, 50.0, 2100.0, 1850.0],
            "canvas_size": [1000, 900],
            "crop_canvas": [40.0, 40.0, 960.0, 868.0],
            "output_size": [1255, 1130],
            "visible": [1175, 1050],
        }
    )


def test_source_and_working_coordinates_round_trip():
    geo = geometry()
    p = np.array([640.0, 480.0])
    assert np.allclose(geo.to_source(geo.to_working(p)), p)
    # The first working pixel covers source pixels 100 and 101, so its centre is at 100.5.
    assert np.allclose(geo.to_source([0, 0]), [100.5, 50.5])


def test_working_and_output_coordinates_round_trip():
    geo = geometry()
    p = np.array([300.0, 200.0])
    assert np.allclose(geo.output_to_working(geo.working_to_output(p)), p)


def test_merge_keeps_defaults_that_a_scene_does_not_override():
    cfg = merge(DEFAULTS, {"budget": {"near": 20}})
    assert cfg["budget"]["near"] == 20
    assert cfg["budget"]["far"] == DEFAULTS["budget"]["far"]
    assert DEFAULTS["budget"]["near"] != 20  # the defaults themselves are untouched
