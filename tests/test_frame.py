"""The framing tool: what it writes into scene folders and reel files, and what its server accepts."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import yaml
from PIL import Image

from vmreel import frame, ingest
from vmreel.cli import scene_text
from vmreel.scene import STAGES, Scene

CAT = """\
# Garden Cat
title: Garden Cat
slot: 2

crop:
  center: [1790, 1340]   # ear tips, tail tip and front paws inside the visible window
  height: 2600

focus:
  mode: point            # the face finder knows human faces only
  point: [1973, 924]
"""


def photo(path, width=640, height=480, seed=0):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(path)
    return path


@pytest.fixture
def desk(tmp_path):
    return frame.Workspace(tmp_path / "project")


# ---- scene.yaml and reel files, edited as text ----


def test_crop_replaces_the_template_block_and_keeps_every_other_line():
    before = scene_text("Bubble Bath", 1)
    after = frame.set_crop(before, {"center": [982.4, 805.2], "height": 1378.3, "rotate": -1.504})
    assert yaml.safe_load(after)["crop"] == {"center": [982, 805], "height": 1378, "rotate": -1.5}
    assert "# crop:" not in after and "#   center:" not in after
    kept = [line for line in before.splitlines() if not line.startswith(("# crop", "#   center", "#   height", "#   rotate"))]
    assert [line for line in after.splitlines() if line in kept] == kept


def test_crop_keeps_comments_and_values_it_does_not_own():
    after = frame.set_crop(CAT, {"center": [1800, 1300], "height": 2400, "rotate": 3})
    assert "  center: [1800, 1300]   # ear tips, tail tip and front paws inside the visible window" in after
    assert "  height: 2400\n  rotate: 3\n" in after
    assert yaml.safe_load(after)["focus"] == {"mode": "point", "point": [1973, 924]}
    assert after.replace("[1800, 1300]", "[1790, 1340]").replace("2400\n  rotate: 3", "2600") == CAT
    # A second framing edits the three values in place.
    again = frame.set_crop(after, {"center": [10, 20], "height": 300, "rotate": 0})
    assert again.count("rotate:") == 1 and yaml.safe_load(again)["crop"] == {"center": [10, 20], "height": 300, "rotate": 0}


@pytest.mark.parametrize(
    "text",
    [
        "title: A\ncrop: {center: [1, 2], height: 3}\nfocus: {mode: auto}\n",
        "title: A\ncrop:\n  center:\n    - 1\n    - 2\n  height: 3\nfocus: {mode: auto}\n",
        "title: A\nfocus: {mode: auto}\n",
        "",
    ],
)
def test_crop_is_written_whatever_shape_the_file_has(text):
    after = yaml.safe_load(frame.set_crop(text, {"center": [50, 60], "height": 70, "rotate": 90}))
    assert after.pop("crop") == {"center": [50, 60], "height": 70, "rotate": 90}
    assert after == {key: value for key, value in (yaml.safe_load(text) or {}).items() if key != "crop"}


def test_crop_is_checked_before_it_is_written():
    assert frame.clean_crop({"center": [1, 2], "height": 100, "rotate": 270})["rotate"] == -90
    assert frame.clean_crop({"center": [1, 2], "height": 100, "rotate": -180})["rotate"] == 180
    for bad in ({}, {"center": [1], "height": 5}, {"center": [1, 2], "height": 0}, {"center": [1, float("nan")], "height": 9}):
        with pytest.raises(frame.Refused):
            frame.set_crop(CAT, bad)


def test_a_title_is_quoted_when_yaml_would_read_it_differently():
    for title in ("Lake: morning #2", "1984", "yes", "Plain words", ' "quoted" ', ""):
        text = frame.set_value(CAT, "title", title)
        assert yaml.safe_load(text)["title"] == title
        assert yaml.safe_load(scene_text(title, 3)) == {"title": title, "slot": 3}
    assert yaml.safe_load(scene_text(None, 3)) == {"title": None, "slot": 3}
    assert frame.set_value("slot: 2   # second window\n", "slot", 5) == "slot: 5   # second window\n"
    assert frame.set_value("# About\ntitle: A\ncrop:\n  height: 3\n", "slot", 4, after=("title",)).splitlines()[2] == "slot: 4"


def test_reel_list_is_rewritten_and_the_rest_of_the_file_kept():
    before = "# My reel\nname: example\ndefaults:\n  budget: {near: 16, far: -12}  # shared\nscenes:\n  - scenes/01-a\n  - scene: scenes/02-b\n    overrides: {budget: {near: 10}}\n"
    entries = [
        {"scene": "scenes/02-b", "overrides": {"budget": {"near": 10}}, "slot": 5},
        {"scene": "scenes/lake", "slot": 1},
    ]
    after = frame.set_scenes(before, entries)
    assert after.startswith("# My reel\nname: example\ndefaults:\n  budget: {near: 16, far: -12}  # shared\nscenes:\n")
    assert yaml.safe_load(after)["scenes"] == [
        {"scene": "scenes/lake", "slot": 1},
        {"scene": "scenes/02-b", "slot": 5, "overrides": {"budget": {"near": 10}}},
    ]
    assert yaml.safe_load(frame.set_scenes(after, []))["scenes"] == []
    # A list written flush with its key is replaced whole, and what follows it stays.
    flush = frame.set_scenes("scenes:\n- scenes/a\n# note\n- scenes/b\ntitle: T\n", [{"scene": "scenes/c", "slot": 2}])
    assert yaml.safe_load(flush) == {"scenes": [{"scene": "scenes/c", "slot": 2}], "title": "T"}


# ---- the folder ----


def test_a_dropped_photograph_becomes_a_scene_folder_with_the_original_inside(desk, tmp_path):
    original = photo(tmp_path / "IMG 4704.png")
    name, new = desk.add_photo(original)
    assert (name, new) == ("img-4704", True)
    folder = desk.scenes_dir / name
    assert (folder / "source.png").read_bytes() == original.read_bytes()
    assert yaml.safe_load((folder / "scene.yaml").read_text()) == {"title": None, "slot": 1}
    assert (folder / "scene.yaml").read_text().startswith("# IMG 4704.png\n")
    # The same file again is the same scene; another file with the same name gets its own folder.
    assert desk.add_photo(original) == ("img-4704", False)
    assert desk.add_photo(photo(tmp_path / "other" / "IMG 4704.png", seed=1) if (tmp_path / "other").mkdir() is None else None) == ("img-4704-2", True)
    scene = desk.scene("img-4704")
    assert (scene["width"], scene["height"], scene["path"]) == (640, 480, "scenes/img-4704")
    assert scene["crop"] == {"center": None, "height": None, "rotate": 0}
    assert Image.open(folder / "work" / "frame-preview.jpg").size == (640, 480)
    assert max(Image.open(folder / "work" / "frame-thumb.jpg").size) == frame.THUMB_SIDE


def test_what_is_not_a_photograph_leaves_nothing_behind(desk, tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "broken.jpg").write_text("not a picture")
    for file in ("notes.txt", "broken.jpg"):
        with pytest.raises(frame.Refused):
            desk.add_photo(tmp_path / file)
    assert desk.scene_names() == []


def test_framing_is_what_the_pipeline_cuts(desk, tmp_path):
    name, _ = desk.add_photo(photo(tmp_path / "lake.png", 900, 700))
    desk.update_scene(name, crop={"center": [450, 350], "height": 300, "rotate": 90}, title="  The   Lake ")
    scene = Scene(desk.scenes_dir / name)
    assert scene.cfg["title"] == "The Lake"
    assert scene.cfg["crop"] == {"center": [450, 350], "height": 300, "rotate": 90}
    assert "turned +90.00 deg" in ingest.run(scene)["crop"]
    assert desk.scene(name)["crop"] == {"center": [450, 350], "height": 300, "rotate": 90}
    # The tool's own pictures in work/ leave the pipeline's stamps alone.
    scene.mark("ingest")
    desk.pictures(name)
    assert Scene(desk.scenes_dir / name).is_fresh("ingest")


def test_an_upright_crop_keeps_its_stamp_and_a_turned_one_does_not(desk, tmp_path):
    name, _ = desk.add_photo(photo(tmp_path / "lake.png"))
    folder = desk.scenes_dir / name
    plain = Scene(folder).stamp("ingest")
    assert Scene(folder, {"crop": {"rotate": 0}}).stamp("ingest") == plain
    assert Scene(folder, {"crop": {"rotate": 2.5}}).stamp("ingest") != plain
    assert all(stage in STAGES for stage in ("ingest", "depth"))


def test_scenes_move_between_slots_reels_and_the_loose_pile(desk, tmp_path):
    a, b, c = (desk.add_photo(photo(tmp_path / f"{n}.png", seed=i))[0] for i, n in enumerate("abc"))
    first = desk.add_reel("Family 2026")
    assert first == "family-2026" and desk.add_reel("Family 2026") == "family-2026-2"
    text = (desk.reels_dir / "family-2026.yaml").read_text()
    assert yaml.safe_load(text) == {"name": "family-2026", "title": "Family 2026", "scenes": []}

    def slots(reel):
        return [s and s["scene"] for s in next(r for r in desk.state()["reels"] if r["name"] == reel)["slots"]]

    desk.place(a, first, 3)
    desk.place(b, first, 1)
    assert slots(first) == [b, None, a, None, None, None, None]
    assert yaml.safe_load((desk.reels_dir / "family-2026.yaml").read_text())["scenes"] == [
        {"scene": "scenes/b", "slot": 1},
        {"scene": "scenes/a", "slot": 3},
    ]
    assert Scene(desk.scenes_dir / a).cfg["slot"] == 3  # a scene run by itself names its pair by its slot

    desk.place(a, first, 1)  # onto a taken slot: the two trade places
    assert slots(first) == [a, None, b, None, None, None, None]
    assert (Scene(desk.scenes_dir / a).cfg["slot"], Scene(desk.scenes_dir / b).cfg["slot"]) == (1, 3)

    desk.place(c, first, 1)  # from the loose pile onto a taken slot: that scene goes back to the pile
    assert slots(first) == [c, None, b, None, None, None, None]

    desk.place(b, "family-2026-2", 7)  # to another reel
    assert slots(first) == [c] + [None] * 6 and slots("family-2026-2") == [None] * 6 + [b]

    desk.place(c, None, None)  # back to the pile
    assert slots(first) == [None] * 7
    assert yaml.safe_load((desk.reels_dir / "family-2026.yaml").read_text())["scenes"] == []

    for bad in ((a, "no-such-reel", 1), (a, first, 8), ("no-such-scene", first, 1)):
        with pytest.raises(frame.Refused):
            desk.place(*bad)


def test_reels_made_by_hand_are_shown_and_keep_what_the_tool_does_not_manage(desk, tmp_path):
    a, b = (desk.add_photo(photo(tmp_path / f"{n}.png", seed=i))[0] for i, n in enumerate("ab"))
    desk.reels_dir.mkdir(parents=True)
    path = desk.reels_dir / "trip.yaml"
    path.write_text(
        "# Trip\nname: trip\ndefaults:\n  budget: {near: 20, far: -14}\nscenes:\n"
        "  - scenes/a\n  - scene: scenes/gone\n    overrides: {budget: {near: 8}}\n"
    )
    reel = desk.state()["reels"][0]
    assert (reel["name"], reel["title"]) == ("trip", "trip")
    assert reel["slots"][:2] == [{"scene": "a", "path": "scenes/a"}, {"scene": None, "path": "scenes/gone"}]

    desk.place(b, "trip", 4)
    desk.rename_reel("trip", "Road Trip")
    cfg = yaml.safe_load(path.read_text())
    assert cfg["defaults"] == {"budget": {"near": 20, "far": -14}} and cfg["title"] == "Road Trip"
    assert cfg["scenes"] == [
        {"scene": "scenes/a", "slot": 1},
        {"scene": "scenes/gone", "slot": 2, "overrides": {"budget": {"near": 8}}},
        {"scene": "scenes/b", "slot": 4},
    ]
    with pytest.raises(frame.Refused):  # a loose scene may not push out an entry the tool cannot put back
        desk.place(desk.add_photo(photo(tmp_path / "c.png", seed=5))[0], "trip", 2)
    desk.place(b, "trip", 2)  # a scene from a slot trades places with it
    assert [e["slot"] for e in yaml.safe_load(path.read_text())["scenes"] if e["scene"] == "scenes/gone"] == [4]


def test_a_scene_in_a_reel_is_not_thrown_away(desk, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".Trash").mkdir(parents=True)
    monkeypatch.setattr(frame.Path, "home", lambda: home)
    name, _ = desk.add_photo(photo(tmp_path / "a.png"))
    reel = desk.add_reel("R")
    desk.place(name, reel, 1)
    with pytest.raises(frame.Refused):
        desk.remove_scene(name)
    desk.place(name, None, None)
    desk.remove_scene(name)
    assert desk.scene_names() == [] and (home / ".Trash" / name / "source.png").exists()


# ---- the server ----


@pytest.fixture
def served(desk):
    server = frame.make_server(desk)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def call(url, body=None, headers=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    headers = {"Content-Type": "application/json", **(headers or {})} if data is not None else headers or {}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read(), dict(error.headers)


def test_the_page_drives_the_folder_through_the_server(served, desk, tmp_path):
    url = served.url
    status, page, headers = call(url)
    assert status == 200 and b"Frame the pictures" in page
    assert "default-src 'none'" in headers["Content-Security-Policy"]  # the page can reach nothing but this server
    assert b'<script id="frame-host" type="application/json">true</script>' in page  # told that the tool keeps the folder

    original = photo(tmp_path / "Lake.png").read_bytes()
    status, body, _ = call(url + "api/photos?name=Lake.png&modified=1700000000000", raw=original, headers={"Content-Type": "application/octet-stream"})
    assert (status, json.loads(body)) == (200, {"name": "lake", "new": True})
    assert (desk.scenes_dir / "lake" / "source.png").read_bytes() == original
    assert int((desk.scenes_dir / "lake" / "source.png").stat().st_mtime) == 1700000000

    status, body, _ = call(url + "api/scene", {"name": "lake", "crop": {"center": [320.4, 240], "height": 200.2, "rotate": 12.346}})
    state = json.loads(body)
    assert status == 200 and state["scenes"][0]["crop"] == {"center": [320, 240], "height": 200, "rotate": 12.35}

    call(url + "api/reel", {"title": "Summer"})
    status, body, _ = call(url + "api/place", {"scene": "lake", "reel": "summer", "slot": 2})
    assert json.loads(body)["reels"][0]["slots"][1] == {"scene": "lake", "path": "scenes/lake"}
    assert json.loads(call(url + "api/state")[1])["reels"][0]["title"] == "Summer"

    status, picture, headers = call(url + "photo/lake/thumb.jpg")
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and picture[:3] == b"\xff\xd8\xff"

    status, body, _ = call(url + "api/place", {"scene": "lake", "reel": "summer", "slot": 9})
    assert status == 400 and "slots 1 to 7" in json.loads(body)["error"]
    assert "frame-preview" not in frame.summary(desk) and f"uv run vmreel reel {desk.root}/reels/summer.yaml" in frame.summary(desk)
    assert json.loads(call(url + "api/state")[1])["prefix"] == f"{desk.root}/"  # a folder outside the checkout is named in full


def test_the_tool_opens_a_folder_given_by_name(tmp_path, monkeypatch):
    from vmreel import cli

    opened = {}
    monkeypatch.setattr(frame, "serve", lambda photos, **given: opened.update(given, photos=photos))
    (tmp_path / "viewmaster-frames").mkdir()
    cli.main(["frame", "--root", str(tmp_path / "viewmaster-frames"), "--no-open"])
    assert opened["root"] == tmp_path / "viewmaster-frames" and opened["photos"] == [] and opened["open_browser"] is False
    cli.main(["frame", "--no-open"])
    assert opened["root"] == frame.REPO
    with pytest.raises(SystemExit, match="No folder at"):
        cli.main(["frame", "--root", str(tmp_path / "missing")])


def test_the_server_answers_only_its_own_page(served, desk, tmp_path):
    port = served.server_port
    photo(tmp_path / "a.png")
    desk.add_photo(tmp_path / "a.png")
    assert call(f"http://127.0.0.1:{port}/")[0] == 404
    assert call(f"http://127.0.0.1:{port}/wrong-token/api/state")[0] == 404
    assert call(f"http://127.0.0.1:{port}/wrong-token/photo/a/preview.jpg")[0] == 404
    # Another site that resolves to this machine sends its own name as Host.
    assert call(served.url + "api/state", headers={"Host": f"evil.example:{port}"})[0] == 403
    # A form on another site cannot post JSON without asking first, so anything else is refused.
    status, body, _ = call(served.url + "api/scene", raw=b'{"name": "a", "title": "x"}', headers={"Content-Type": "text/plain"})
    assert status == 400 and desk.scene("a")["title"] == ""
    for path in ("photo/../a/preview.jpg", "photo/.hidden/preview.jpg", "photo/a/scene.yaml"):
        assert call(served.url + path)[0] in (400, 404)
