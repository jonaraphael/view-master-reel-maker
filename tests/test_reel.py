import json
import re

from vmreel import reel


def manifest_of(page_text):
    found = re.search(r'<script id="reel-manifest" type="application/json">(.*?)</script>', page_text, re.S)
    return json.loads(found.group(1))


def test_print_page_carries_the_reel_and_points_back_at_the_tools(tmp_path):
    out_dir = tmp_path / "reels" / "family-2026"
    out_dir.mkdir(parents=True)
    rows = [
        {"slot": 1, "scene": "01-bubble-bath", "title": "Bubble Bath", "verdict": "PASS", "problems": []},
        {"slot": 2, "scene": "02-writing", "title": None, "verdict": "WARN", "problems": ["texture stretched"]},
    ]

    page = reel.write_print_page(out_dir, "family-2026", None, rows)

    assert page == out_dir / "print.html"
    manifest = manifest_of(page.read_text())
    assert manifest["name"] == "family-2026"
    assert [(s["slot"], s["L"], s["R"]) for s in manifest["scenes"]] == [(1, "01-L.png", "01-R.png"), (2, "02-L.png", "02-R.png")]
    assert manifest["scenes"][0]["title"] == "Bubble Bath"
    assert manifest["scenes"][1] == {"slot": 2, "title": "", "verdict": "WARN", "problems": ["texture stretched"], "L": "02-L.png", "R": "02-R.png"}
    # Sibling pages and proofs are linked relative to the reel folder.
    assert (out_dir / manifest["home"] / "index.html").resolve() == reel.PRINT_PAGE


def test_a_title_cannot_close_the_manifest_script(tmp_path):
    page = reel.write_print_page(tmp_path, "x", "</script><b>", [{"slot": 1}])
    text = page.read_text()
    assert text.count("</script>") == reel.PRINT_PAGE.read_text().count("</script>")
    assert manifest_of(text)["title"] == "</script><b>"
