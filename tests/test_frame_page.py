"""The framing page with no tool behind it keeps the folder itself, in the browser.

Its script block ``folder-code`` does there what ``vmreel/frame.py`` does for
``vmreel frame``. These tests run that block under node and hold the two to the
same files. They are skipped where node is not installed.
"""

import base64
import io
import json
import random
import re
import shutil
import subprocess
import zipfile

import numpy as np
import pytest
import yaml
from PIL import Image

from vmreel import frame
from vmreel.cli import scene_text
from vmreel.scene import REPO

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = r"""
const vm = require('node:vm'), fs = require('node:fs');
vm.runInThisContext(fs.readFileSync(process.argv[2], 'utf8') + '\n;globalThis.VMFolder = VMFolder;');
const F = globalThis.VMFolder, bytes = text => Buffer.from(text, 'base64');
// Width and height of a PNG, read from its header; anything else is not a picture here.
async function picture(file) {
  const head = new DataView(await file.slice(0, 24).arrayBuffer());
  if (head.byteLength < 24 || head.getUint32(0) !== 0x89504e47) throw new Error('not a picture');
  return {width: head.getUint32(16), height: head.getUint32(20)};
}
async function folder(job) {
  const files = new F.MemoryFiles('test'), space = new F.Workspace(files, picture), results = [];
  for (const [path, data] of Object.entries(job.files || {})) files.map.set(path, typeof data === 'string' ? data : new File([bytes(data.b64)], path.split('/').pop()));
  for (const [op, ...args] of job.steps) {
    try { results.push({ok: (op === 'addPhoto' ? await space.addPhoto(new File([bytes(args[1])], args[0])) : await space[op](...args)) ?? null}); }
    catch (error) { results.push({refused: error instanceof F.Refused, message: error.message}); }
  }
  const held = {};
  for (const {path, data} of files.entries()) held[path] = typeof data === 'string' ? data : {b64: Buffer.from(await data.arrayBuffer()).toString('base64')};
  const packed = job.zip ? await F.zip(files.entries().map(e => ({path: `${job.zip}/${e.path}`, data: e.data}))) : null;
  return {results, files: held, state: await space.state(), zip: packed && Buffer.from(await packed.arrayBuffer()).toString('base64')};
}
const ops = {
  sceneText: j => F.sceneText(j.title, j.slot, j.header), reelText: j => F.reelText(j.name, j.title), slug: j => F.slug(j.text),
  setCrop: j => F.setCrop(j.text, j.crop), setValue: j => F.setValue(j.text, j.key, j.value, j.after || []), setScenes: j => F.setScenes(j.text, j.entries),
  topValues: j => F.topValues(j.text, j.keys), folder,
};
(async () => {
  const out = [];
  for (const job of JSON.parse(fs.readFileSync(0, 'utf8'))) {
    try { out.push({ok: await ops[job.op](job)}); }
    catch (error) { out.push({error: error.constructor.name, message: error.message}); }
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="session")
def page_code(tmp_path_factory):
    """Runs a list of jobs through the page's own code and returns one result per job."""
    folder = tmp_path_factory.mktemp("page")
    page = frame.PAGE.read_text()
    (folder / "folder-code.js").write_text(re.search(r'<script id="folder-code">(.*?)</script>', page, re.S).group(1))
    (folder / "harness.cjs").write_text(HARNESS)

    def run(jobs):
        done = subprocess.run(
            [NODE, str(folder / "harness.cjs"), str(folder / "folder-code.js")],
            input=json.dumps(jobs), capture_output=True, text=True, check=True,
        )
        return json.loads(done.stdout)

    return run


def png(width=64, height=48, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    held = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(held, format="PNG")
    return held.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


CAT = (REPO / "scenes" / "02-cat" / "scene.yaml").read_text()
FLOW = "title: Lake\ncrop: {center: [982, 805], height: 1378, note: by hand}  # set by hand\nfocus:\n  mode: point\n"
SPREAD = "crop:\n  center:\n    - 10\n    - 20\n  height: 300\nbudget:\n  near: 12\n"
BARE = "# only a comment\n"


# ---- the page itself ----


def test_the_page_alone_may_reach_nothing_and_the_tool_serves_its_own_copy():
    page = frame.PAGE.read_text()
    policy = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)">', page).group(1)
    assert "default-src 'none'" in policy and "connect-src" not in policy and "http" not in policy
    assert frame.HOST_SLOT in page
    served = frame.hosted_page().decode()
    assert '<script id="frame-host" type="application/json">true</script>' in served
    assert "Content-Security-Policy" not in served  # the tool sends its policy as a header: this server and nothing else
    assert served.count("<script") == page.count("<script")
    # One file, with nothing fetched from anywhere: no script, style sheet, image or font address.
    assert not re.search(r"""(?:src|href)=["'](?!data:|https://(?:jonaraphael\.com|github\.com)/|#)""", page.replace("src=\"${", ""))


# ---- new files, and edits to files that are there ----


@needs_node
def test_new_files_have_the_text_the_tool_writes(page_code):
    cases = [(None, 1, "Garden Cat.jpg"), ("Bubble Bath", 3, None), ("Lake: morning #1", 7, None), (None, 2, "  IMG  4704.heic ")]
    got = page_code([{"op": "sceneText", "title": title, "slot": slot, "header": header} for title, slot, header in cases])
    assert [g["ok"] for g in got] == [scene_text(title, slot, header=header) for title, slot, header in cases]
    words = ["Garden Cat.JPG", "IMG_4704", "Été à la mer", "  --  ", "a.b.c", "Über_Öl 2", "Ångström ﬁn", "日本の猫", "Zoë’s 1ˢᵗ"]
    assert [g["ok"] for g in page_code([{"op": "slug", "text": w} for w in words])] == [frame.slug(w) for w in words]
    assert frame.slug("Été à la mer") == "ete-a-la-mer" and frame.slug("Über_Öl 2") == "uber-ol-2"


@needs_node
def test_crop_edits_give_the_same_text(page_code):
    rng = random.Random(4)
    crops = [
        {"center": [982.4, 805.2], "height": 1378.3, "rotate": -1.504},
        {"center": [1512.5, 2016.5], "height": 2723.5, "rotate": 180},  # halves round to the even neighbour
        {"center": [0.5, 1.5], "height": 8, "rotate": -180},
        {"center": [10, 20], "height": 300, "rotate": 12.125},
        {"center": [10, 20], "height": 300, "rotate": 1.115},
        {"center": [10, 20], "height": 300, "rotate": 359.996},
        {"center": [10, 20], "height": 300, "rotate": -540.004},
        {"center": [10, 20], "height": 300},
        {"center": [10, 20], "height": 7},  # refused: too small
        {"center": [10], "height": 300},  # refused
        {"height": 300},  # refused
    ]
    crops += [
        {"center": [rng.uniform(-50, 6000), rng.uniform(-50, 6000)], "height": rng.uniform(8, 9000), "rotate": rng.uniform(-720, 720)}
        for _ in range(60)
    ]
    crops += [{"center": [rng.randrange(8000) / 8, rng.randrange(8000) / 8], "height": 8 + rng.randrange(8000) / 8, "rotate": rng.randrange(-2880, 2880) / 8} for _ in range(60)]
    texts = [scene_text(None, 1, header="IMG_1.jpg"), scene_text("Bubble Bath", 1), CAT, FLOW, SPREAD, BARE, "", "title: x\nslot: 2\n", "crop:\n"]
    jobs = [{"op": "setCrop", "text": text, "crop": crop} for text in texts for crop in crops]
    for job, got in zip(jobs, page_code(jobs)):
        try:
            want = frame.set_crop(job["text"], job["crop"])
        except frame.Refused:
            assert got.get("error") == "Refused", (job, got)
            continue
        if job["text"] == FLOW:  # keys the tool does not own are written again; the two write a string differently
            assert yaml.safe_load(got["ok"]) == yaml.safe_load(want)
        else:
            assert got.get("ok") == want, job


@needs_node
def test_titles_and_slots_read_back_as_they_were_set(page_code):
    titles = [
        "Garden Cat", "Lake: morning #1", "2024 trip", "true", "null", "~", "5", "1.5", "- dash", "it's", 'say "hi"', "#hash", "@home",
        "100%", "C:\\path", "tab\there", "Été 2026", "a, b", "[x]", "{x}", "yes", "trailing:", "x" * 59, "日本の猫", "cat 🐈", "010", "1e5", "2026-12-03", "",
    ]
    texts = [scene_text(None, 1, header="x"), CAT, "slot: 4\n", "", "title: old  # kept\n", "title:\n  - not\n  - a title\nslot: 1\n"]
    jobs = [{"op": "setValue", "text": text, "key": "title", "value": title or None} for text in texts for title in titles]
    jobs += [{"op": "setValue", "text": text, "key": "slot", "value": slot, "after": ["title"]} for text in texts for slot in (1, 7)]
    for job, got in zip(jobs, page_code(jobs)):
        want = frame.set_value(job["text"], job["key"], job["value"], after=tuple(job.get("after", ())))
        assert yaml.safe_load(got["ok"]) == yaml.safe_load(want), job
        # Every line but the one set is the same, comment after the value included.
        mine, theirs = got["ok"].splitlines(), want.splitlines()
        assert len(mine) == len(theirs)
        assert [a for a, b in zip(mine, theirs) if a != b and not a.startswith(job["key"])] == []
        assert ("# kept" in got["ok"]) == ("# kept" in want)


@needs_node
def test_a_reel_list_is_rewritten_the_same_way(page_code):
    by_hand = (REPO / "reels" / "example.yaml").read_text()
    reels = [by_hand, "name: x\nscenes: []\ntitle: X\n", "name: x\n", "scenes:\n- scenes/a\n- scenes/b\n# after\nname: x\n"]
    lists = [
        [],
        [{"scene": "scenes/lake", "slot": 3}, {"scene": "scenes/01-bubble-bath", "slot": 1}],
        [{"scene": "scenes/a", "slot": 2, "overrides": {"budget": {"near": 10, "far": -6.5}, "focus": {"mode": "point", "point": [10, 20]}}}],
        [{"scene": "/abs/path with space", "slot": None, "note": "kept: as is", "flag": True}, {"scene": "scenes/b", "slot": 7}],
    ]
    jobs = [{"op": "setScenes", "text": text, "entries": entries} for text in reels for entries in lists]
    for job, got in zip(jobs, page_code(jobs)):
        want = frame.set_scenes(job["text"], job["entries"])
        assert yaml.safe_load(got["ok"]) == yaml.safe_load(want), job
        outside = lambda text: [line for line in text.splitlines() if not line.startswith((" ", "-", "scenes"))]  # noqa: E731
        assert outside(got["ok"]) == outside(want)


# ---- reading: the page reads a plain subset of YAML, and declines the rest ----


def tricky(rng):
    """A random value as it could stand in a scene or reel file."""
    words = ["cat", "Garden Cat", "scenes/02-cat", "10", "-3.5", "true", "null", "~", "a: b", "a #b", "it's", '"q"', "[x", "x]", "{y}", "a, b",
             "- z", "010", "1e5", "0x1F", "1_000", "12:30", "2026-12-03", ".5", "5.", "+7", "Été", "", " lead", "trail ", "&a", "*a", "!t", "|", ">", "%", "@", "`", "?"]
    kind = rng.random()
    if kind < 0.45:
        return rng.choice(words)
    if kind < 0.6:
        return rng.choice([0, 1, -12, 1378, 2.5, -0.25, True, False, None])
    if kind < 0.8:
        return [tricky(rng) for _ in range(rng.randrange(4))]
    return {rng.choice(["scene", "slot", "near", "far", "box", "mode", "k.x", "k-y"]): tricky(rng) for _ in range(rng.randrange(4))}


@needs_node
def test_the_reader_agrees_with_a_full_yaml_reader_or_declines(page_code):
    rng = random.Random(11)
    keys = ["title", "crop", "scenes", "name", "slot", "source", "defaults"]
    texts = [CAT, FLOW, SPREAD, BARE, "", (REPO / "reels" / "example.yaml").read_text(), scene_text("Bubble Bath", 2)]
    texts += [frame.set_crop(scene_text(None, 1, header="x"), {"center": [1, 2], "height": 30, "rotate": -7.25})]
    texts += [
        "title: >\n  folded\n  text\n", "title: |\n  kept\n", "title: 'two\n  lines'\n", "crop: [1,\n  2]\n", "--- \ntitle: x\n", "title: &a x\nname: *a\n",
        "title: !!str 5\n", "title: a\n  b\n", "scenes:\n  - - a\n", "title: x # c\nslot: 3 # c\n", "title: 'it''s'\n", 'title: "a\\tb\\u00e9"\n',
        "crop:\n    center: [1, 2]\n    height: 3\n", "scenes:\n- scene: scenes/a\n  slot: 2\n- scenes/b\n", "scenes:\n  -\n    scene: scenes/a\n",
        "title:\nslot: 1\n", "title:   \n", "crop: {}\n", "scenes: [scenes/a, {scene: scenes/b, slot: 4}]\n", "title: a:b\n", "title: http://x/y\n",
        "crop:\n  center: [1, 2]\n   height: 3\n", "crop:\n\theight: 3\n", "title: x\ntitle: y\n", "name: 2026-12-03\n", "slot: 0o7\n", "slot: 07\n", "slot: 1_0\n",
    ]
    for _ in range(400):
        doc, text = {rng.choice(keys): tricky(rng) for _ in range(rng.randrange(1, 4))}, ""
        for key, value in doc.items():  # each key in block style, flow style, or flow for the innermost collections only
            part = yaml.safe_dump({key: value}, default_flow_style=rng.choice([True, False, None]), width=10**6, allow_unicode=True)
            text += part[1:-2] + "\n" if part.startswith("{") else part
        texts.append(text)
    read, declined = 0, 0
    for text, got in zip(texts, page_code([{"op": "topValues", "text": text, "keys": keys} for text in texts])):
        if "error" in got:
            assert got["error"] == "Unread", (text, got)
            declined += 1
            continue
        doc = yaml.safe_load(text) or {}
        assert isinstance(doc, dict), text
        assert got["ok"] == json.loads(json.dumps({key: doc[key] for key in keys if key in doc})), text
        read += 1
    # The files the tool and the runbook write are all read; declining is for the rest.
    assert all("ok" in got for got in page_code([{"op": "topValues", "text": text, "keys": keys} for text in texts[:8]]))
    assert read > 250 and declined > 20


# ---- the folder: the same steps leave the same files ----


def run_both(page_code, tmp_path, monkeypatch, steps, files=None, zip_as=None):
    """Carry out ``steps`` with the tool and with the page. Gives (tool folder, tool results, page result)."""
    home = tmp_path / "home"
    (home / ".Trash").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    desk = frame.Workspace(tmp_path / "project")
    for path, data in (files or {}).items():
        target = desk.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data if isinstance(data, bytes) else data.encode())
    results = []
    for op, *args in steps:
        try:
            if op == "addPhoto":
                dropped = tmp_path / "dropped"
                dropped.write_bytes(args[1])
                name, new = desk.add_photo(dropped, args[0])
                results.append({"ok": {"name": name, "new": new}})
            elif op == "updateScene":
                results.append({"ok": desk.update_scene(args[0], **args[1])})
            else:
                call = {"addReel": desk.add_reel, "renameReel": desk.rename_reel, "place": desk.place, "removeScene": desk.remove_scene}[op]
                results.append({"ok": call(*args)})
        except frame.Refused as error:
            results.append({"refused": True, "message": str(error)})
    job = {
        "op": "folder",
        "files": {path: ({"b64": b64(data)} if isinstance(data, bytes) else data) for path, data in (files or {}).items()},
        "steps": [[op, args[0], b64(args[1])] if op == "addPhoto" else [op, *args] for op, *args in steps],
        "zip": zip_as,
    }
    return desk, results, page_code([job])[0]["ok"]


def written(desk):
    """Every file of a folder that the pipeline reads, by path."""
    keep = lambda p: p.is_file() and "work" not in p.parts  # noqa: E731 - the tool's own previews stay out
    return {p.relative_to(desk.root).as_posix(): p.read_bytes() for p in sorted(desk.root.rglob("*")) if keep(p)}


def shown(state):
    scenes = [(s["name"], s["title"], s["crop"], s["width"], s["height"]) for s in state["scenes"]]
    reels = [(r["name"], r["title"], r["path"], r["slots"], r["extra"]) for r in state["reels"]]
    return json.loads(json.dumps([scenes, reels]))


@needs_node
def test_the_same_steps_leave_the_same_folder(page_code, tmp_path, monkeypatch):
    lake, other, sea = png(640, 480, 1), png(640, 480, 2), png(300, 500, 3)
    steps = [
        ["addPhoto", "Lake.png", lake],
        ["addPhoto", "the same again.png", lake],  # already here
        ["addPhoto", "lake.PNG", other],  # lake-2
        ["addPhoto", "notes.txt", b"not a picture"],  # refused
        ["addPhoto", "broken.png", b"not a picture either"],  # refused
        ["addPhoto", "Été à la mer.png", sea],
        ["addReel", "Summer 2026"],
        ["addReel", "Summer 2026"],  # summer-2026-2
        ["addReel", "   "],  # refused
        ["place", "lake", "summer-2026", 2],
        ["place", "lake-2", "summer-2026", 2],  # from the loose pile onto a taken slot: lake goes back to it
        ["place", "lake", "summer-2026", 5],
        ["place", "lake-2", "summer-2026", 5],  # within a reel: the two trade places
        ["place", "ete-a-la-mer", "summer-2026-2", 1],
        ["place", "lake", "summer-2026-2", 1],  # across reels: the two trade places
        ["place", "lake", "summer-2026", 9],  # refused
        ["place", "nobody", "summer-2026", 1],  # refused
        ["place", "lake", "winter", 1],  # refused
        ["updateScene", "lake", {"crop": {"center": [320.5, 240.4], "height": 200.2, "rotate": 12.346}, "title": "Lake: morning #1"}],
        ["updateScene", "lake-2", {"title": "  Plain   title  "}],
        ["updateScene", "lake-2", {"crop": {"center": [100, 100], "height": 4}}],  # refused
        ["updateScene", "ete-a-la-mer", {"crop": {"center": [150, 250], "height": 260, "rotate": -90}}],
        ["updateScene", "ete-a-la-mer", {"crop": {"center": [151, 250], "height": 261, "rotate": 0}}],
        ["renameReel", "summer-2026", "Été 2026"],
        ["renameReel", "winter", "Winter"],  # refused
        ["removeScene", "lake"],  # refused: in a reel
        ["place", "lake", None, None],
        ["removeScene", "lake"],
        ["addPhoto", "Lake.png", lake],  # the name is free again
    ]
    desk, tool, page = run_both(page_code, tmp_path, monkeypatch, steps)

    assert len(page["results"]) == len(tool) == len(steps)
    for step, a, b in zip(steps, tool, page["results"]):
        assert a.get("refused", False) == b.get("refused", False), (step, a, b)
        if step[0] in ("addPhoto", "addReel") and "ok" in a:
            assert a["ok"] == b["ok"], step
    assert sum(1 for a in tool if a.get("refused")) == 9

    files = written(desk)
    assert sorted(files) == sorted(page["files"])
    for path, data in files.items():
        held = page["files"][path]
        assert (data.decode() == held) if isinstance(held, str) else (data == base64.b64decode(held["b64"])), path
    assert shown(desk.state()) == shown(page["state"])
    assert page["state"]["problems"] == desk.state()["problems"] == []


@needs_node
def test_reels_made_by_hand_keep_what_neither_manages(page_code, tmp_path, monkeypatch):
    reel = (
        "# Family\nname: family\ntitle: Family 2026\ndefaults:\n  budget: {near: 16, far: -12}   # shared\n"
        "scenes:\n  - scenes/first\n  - scene: scenes/second\n    overrides: {budget: {near: 10}}\n  - scenes/gone\n  - scene: scenes/third\n    slot: 6\n"
    )
    files = {"reels/family.yaml": reel, "reels/notes.txt": "not a reel", "scenes/second/scene.yaml": CAT}
    files |= {f"scenes/{name}/source.png": png(80, 60, seed) for seed, name in enumerate(["first", "second", "third", "fourth"])}
    steps = [
        ["place", "second", "family", 4],  # within the reel: the entry moves with its overrides
        ["place", "fourth", "family", 2],
        ["place", "third", "family", 1],  # trades places with first
        ["place", "fourth", "family", 3],  # trades places with scenes/gone, an entry with no folder here
        ["removeScene", "second"],  # refused: in a reel
        ["updateScene", "second", {"crop": {"center": [40, 30], "height": 50, "rotate": 7.5}}],
        ["renameReel", "family", "Family, 2026"],
    ]
    desk, tool, page = run_both(page_code, tmp_path, monkeypatch, steps, files)
    assert [a.get("refused", False) for a in tool] == [b.get("refused", False) for b in page["results"]] == [False, False, False, False, True, False, False]
    assert shown(desk.state()) == shown(page["state"])
    for path, data in written(desk).items():
        if path.endswith(".yaml"):
            assert yaml.safe_load(page["files"][path]) == yaml.safe_load(data), path
    after = yaml.safe_load(page["files"]["reels/family.yaml"])
    assert after["defaults"] == {"budget": {"near": 16, "far": -12}} and "# shared" in page["files"]["reels/family.yaml"]
    assert {"scene": "scenes/second", "slot": 4, "overrides": {"budget": {"near": 10}}} in after["scenes"]
    assert {"scene": "scenes/gone", "slot": 2} in after["scenes"] and {"scene": "scenes/fourth", "slot": 3} in after["scenes"]
    assert yaml.safe_load(page["files"]["scenes/second/scene.yaml"])["focus"] == yaml.safe_load(CAT)["focus"]


@needs_node
def test_a_file_the_page_cannot_read_is_reported_and_left_alone(page_code, tmp_path, monkeypatch):
    odd = "title: >\n  A folded\n  title\nslot: 1\n"
    files = {"scenes/odd/scene.yaml": odd, "scenes/odd/source.png": png(), "scenes/fine/source.png": png(seed=1), "reels/odd.yaml": "scenes: &all\n  - scenes/fine\n"}
    steps = [["updateScene", "odd", {"title": "New"}], ["place", "fine", "odd", 1], ["addReel", "Trip"], ["place", "fine", "trip", 1]]
    _, _, page = run_both(page_code, tmp_path, monkeypatch, steps, files)
    assert page["files"]["scenes/odd/scene.yaml"].startswith("title: New\n")  # a whole value is replaced as the tool replaces it
    assert page["files"]["reels/odd.yaml"] == files["reels/odd.yaml"]
    assert [r.get("refused", False) for r in page["results"]] == [False, True, False, False]
    assert [reel["name"] for reel in page["state"]["reels"]] == ["trip"]
    assert len(page["state"]["problems"]) == 1 and page["state"]["problems"][0].startswith("reels/odd.yaml: this page does not read")


@needs_node
def test_the_downloaded_folder_is_one_the_tool_and_the_pipeline_open(page_code, tmp_path, monkeypatch):
    steps = [
        ["addPhoto", "Lake.png", png(640, 480, 1)],
        ["addPhoto", "Hill.png", png(500, 700, 2)],
        ["addReel", "Summer"],
        ["place", "hill", "summer", 3],
        ["updateScene", "hill", {"crop": {"center": [250, 350], "height": 400, "rotate": 90}, "title": "The hill"}],
    ]
    _, _, page = run_both(page_code, tmp_path, monkeypatch, steps, zip_as="viewmaster-frames")
    packed = zipfile.ZipFile(io.BytesIO(base64.b64decode(page["zip"])))
    assert packed.testzip() is None
    assert sorted(packed.namelist()) == sorted(f"viewmaster-frames/{path}" for path in page["files"])
    packed.extractall(tmp_path / "unzipped")
    opened = frame.Workspace(tmp_path / "unzipped" / "viewmaster-frames")
    assert shown(opened.state()) == shown(page["state"])
    assert (opened.scenes_dir / "lake" / "source.png").read_bytes() == png(640, 480, 1)
    # `vmreel reel` finds the scenes beside the reel file, wherever the folder was unzipped.
    from vmreel import reel

    assert reel.scene_path(opened.reels_dir / "summer.yaml", "scenes/hill") == opened.scenes_dir / "hill"
    assert reel.scene_path(REPO / "reels" / "example.yaml", "scenes/02-cat") == REPO / "scenes" / "02-cat"
    assert f"uv run vmreel reel {opened.root}/reels/summer.yaml" in frame.summary(opened)
