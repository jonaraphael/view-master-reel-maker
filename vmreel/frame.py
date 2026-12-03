"""The framing tool: crop photographs for the reel and sort them into reels, in the browser.

``vmreel frame`` serves ``framing/index.html`` to this machine only. The page
is a view of two folders and keeps nothing to itself:

- ``scenes/<name>/`` holds one photograph, untouched, and its ``scene.yaml``.
  A photograph dropped on the page becomes such a folder. Moving, scaling and
  turning it under the viewfinder writes ``crop`` in that ``scene.yaml``.
- ``reels/<name>.yaml`` lists the scenes of a reel by slot. Dragging a
  photograph into a slot rewrites that list.

Every change is on disk as soon as it is made, so the tool can be closed and
opened again at any point, and the pipeline starts from the same files.

The same page also runs with no tool behind it, from a website or from disk.
It then keeps the folder itself: the script block ``folder-code`` in the page
does in the browser what this module does here, and
``tests/test_frame_page.py`` holds the two to the same results.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import unicodedata
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import yaml
from PIL import Image

from .cli import scene_text
from .color import load_source
from .scene import DEFAULTS, IMAGE_SUFFIXES, REPO, find_source, yaml_scalar

PAGE = REPO / "framing" / "index.html"
# The page finds out from this element whether the tool is behind it, and the tool fills it in.
HOST_SLOT = '<script id="frame-host" type="application/json">null</script>'
# The page's own policy forbids every request, for the copy on a website. The tool sends PAGE_POLICY instead.
POLICY_SLOT = re.compile(r'<meta http-equiv="Content-Security-Policy"[^>]*>\n')
SLOTS = 7  # pairs on a reel
PREVIEW_SIDE = 2400  # longest side of the picture the page works on
THUMB_SIDE = 360
MAX_UPLOAD = 1 << 30
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Refused(ValueError):
    """A request the tool will not carry out; the message is shown on the page."""


# ---- YAML files, edited as text so that comments and unrelated keys survive --------------------


def _find(lines: list[str], key: str) -> int | None:
    pattern = re.compile(rf"^{re.escape(key)}[ \t]*:(?:[ \t]|$)")
    return next((i for i, line in enumerate(lines) if pattern.match(line)), None)


def _block_end(lines: list[str], start: int) -> int:
    """One past the last line that belongs to the top-level key on line ``start``."""
    end = start + 1
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if not line.strip() or line.startswith("#"):
            continue  # part of the block only if more of the block follows
        if line[0] in " \t" or line.startswith("-"):
            end = i + 1
        else:
            break
    return end


def _after_head(lines: list[str], keys: tuple[str, ...]) -> int:
    """Where a new top-level key goes: after the last of ``keys`` present, else after the opening comments."""
    found = [_block_end(lines, at) for at in (_find(lines, key) for key in keys) if at is not None]
    if found:
        return max(found)
    return next((i for i, line in enumerate(lines) if not line.startswith("#")), len(lines))


def _inline(value) -> str:
    """A value in YAML flow style on one line."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10**6, allow_unicode=True).strip()
    return text.removesuffix("...").strip()


def _number(value: float, places: int = 0) -> str:
    text = f"{round(float(value), places):.{places}f}"
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text in ("-0", "") else text


VALUE_LINE = r"""[ \t]*:[ \t]*(?:"(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^#]*?)(?P<tail>[ \t]+#.*)?[ \t]*$"""


def set_value(text: str, key: str, value, after: tuple[str, ...] = ()) -> str:
    """Set a top-level scalar, keeping every other line and the comment that follows the value."""
    lines = text.splitlines()
    shown = f"{key}: {yaml_scalar(value)}".rstrip()
    at = _find(lines, key)
    if at is None:
        lines.insert(_after_head(lines, after), shown)
    else:
        end = _block_end(lines, at)
        match = re.match(rf"^{re.escape(key)}{VALUE_LINE}", lines[at]) if end == at + 1 else None
        lines[at:end] = [shown + (match.group("tail") or "" if match else "")]
    return "\n".join(lines) + "\n"


def clean_crop(crop: dict) -> dict:
    """A crop from the page, checked and rounded to what is written in ``scene.yaml``."""
    try:
        x, y = (float(v) for v in crop["center"])
        height, rotate = float(crop["height"]), float(crop.get("rotate") or 0.0)
    except (KeyError, TypeError, ValueError) as error:
        raise Refused(f"crop needs center [x, y], height and rotate: {error}") from None
    if not all(math.isfinite(v) for v in (x, y, height, rotate)) or height < 8:
        raise Refused("crop values must be finite, with a height of at least 8 source pixels")
    rotate = round((rotate + 180) % 360 - 180, 2)
    return {"center": [round(x), round(y)], "height": round(height), "rotate": 180.0 if rotate == -180 else rotate}


def set_crop(text: str, crop: dict) -> str:
    """Write ``crop.center``, ``crop.height`` and ``crop.rotate`` into a ``scene.yaml``.

    Lines the framing does not own stay as they are, including the comment
    after a value it replaces. The template's commented-out ``# crop:`` block
    becomes the live one.
    """
    crop = clean_crop(crop)
    want = {
        "center": f"[{_number(crop['center'][0])}, {_number(crop['center'][1])}]",
        "height": _number(crop["height"]),
        "rotate": _number(crop["rotate"], 2),
    }
    lines = text.splitlines()
    at = _find(lines, "crop")
    if at is None:
        block = ["crop:"] + [f"  {key}: {value}" for key, value in want.items()]
        template = next((i for i, line in enumerate(lines) if re.match(r"^#[ \t]*crop[ \t]*:", line)), None)
        if template is not None:
            end = template + 1
            while end < len(lines) and re.match(r"^#[ \t]+(center|height|rotate)[ \t]*:", lines[end]):
                end += 1
            lines[template:end] = block
        else:
            where = _after_head(lines, ("title", "slot"))
            lines[where:where] = ([""] if where and lines[where - 1].strip() else []) + block
        return _checked("\n".join(lines) + "\n", crop)

    end = _block_end(lines, at)
    body = lines[at + 1 : end]
    edited = None
    if not lines[at].split(":", 1)[1].split("#")[0].strip():  # block style: replace value by value
        indent = next((re.match(r"[ \t]+", line).group() for line in body if line[:1] in " \t" and line.strip()), "  ")
        last = -1
        for key, value in want.items():
            pattern = re.compile(rf"^[ \t]+{key}{VALUE_LINE}")
            found = next((i for i, line in enumerate(body) if pattern.match(line)), None)
            if found is None:
                last += 1
                body.insert(last, f"{indent}{key}: {value}")
            else:
                last = found
                body[found] = f"{indent}{key}: {value}{pattern.match(body[found]).group('tail') or ''}"
        edited = lines[:at] + [lines[at]] + body + lines[end:]
        try:
            return _checked("\n".join(edited) + "\n", crop)
        except Refused:
            pass  # a value spread over several lines: write the block afresh below
    try:
        kept = (yaml.safe_load("\n".join(lines[at:end])) or {}).get("crop") or {}
    except yaml.YAMLError:
        kept = {}
    others = [f"  {key}: {_inline(value)}" for key, value in kept.items() if key not in want]
    lines[at:end] = ["crop:"] + [f"  {key}: {value}" for key, value in want.items()] + others
    return _checked("\n".join(lines) + "\n", crop)


def _checked(text: str, crop: dict) -> str:
    try:
        got = (yaml.safe_load(text) or {}).get("crop") or {}
        same = [float(v) for v in got["center"]] == [float(v) for v in crop["center"]] and all(
            float(got[key]) == float(crop[key]) for key in ("height", "rotate")
        )
    except (yaml.YAMLError, KeyError, TypeError, ValueError):
        same = False
    if not same:
        raise Refused("scene.yaml could not be edited safely; set crop there by hand")
    return text


def set_scenes(text: str, entries: list[dict]) -> str:
    """Rewrite the ``scenes`` list of a reel file. Everything outside that list stays as it is."""
    block = ["scenes:"] if entries else ["scenes: []"]
    for entry in sorted(entries, key=lambda e: e["slot"] if isinstance(e["slot"], int) else 10**6):
        block += [f"  - scene: {yaml_scalar(entry.get('scene', ''))}", f"    slot: {yaml_scalar(entry['slot'])}"]
        block += [f"    {key}: {_inline(value)}" for key, value in entry.items() if key not in ("scene", "slot")]
    lines = text.splitlines()
    at = _find(lines, "scenes")
    if at is None:
        lines += block
    else:
        lines[at : _block_end(lines, at)] = block
    return "\n".join(lines) + "\n"


def slug(text: str) -> str:
    """A folder or file name from a title: "Été 2026" gives "ete-2026"."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.category(c).startswith("M"))
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


# ---- the folder ---------------------------------------------------------------------------------


class Workspace:
    """The scenes and reels under one root, read from disk on every request."""

    def __init__(self, root: Path = REPO):
        self.root = Path(root).resolve()
        self.scenes_dir = self.root / "scenes"
        self.reels_dir = self.root / "reels"
        self.lock = threading.RLock()

    def state(self) -> dict:
        with self.lock:
            scenes, problems = [], []
            for name in self.scene_names():
                try:
                    scenes.append(self.scene(name))
                except Exception as error:  # one unreadable folder must not hide the rest
                    problems.append(f"scenes/{name}: {error}")
            return {
                "root": str(self.root),
                "prefix": "" if self.root == REPO else f"{self.root}/",  # before reels/<name>.yaml in a command
                "output": DEFAULTS["output"],
                "slots": SLOTS,
                "scenes": scenes,
                "reels": [self._shown(reel) for reel in self.reels()],
                "problems": problems,
            }

    # ---- scenes ----
    def scene_names(self) -> list[str]:
        if not self.scenes_dir.is_dir():
            return []
        return sorted(p.name for p in self.scenes_dir.iterdir() if p.is_dir() and NAME.match(p.name))

    def _folder(self, name: str) -> Path:
        if not NAME.match(name or "") or not (self.scenes_dir / name).is_dir():
            raise Refused(f"no scene named {name!r}")
        return self.scenes_dir / name

    def _config(self, folder: Path) -> dict:
        path = folder / "scene.yaml"
        return (yaml.safe_load(path.read_text()) if path.exists() else None) or {}

    def scene(self, name: str) -> dict:
        folder = self._folder(name)
        cfg = self._config(folder)
        crop = cfg.get("crop") or {}
        pictures = self.pictures(name)
        return {
            "name": name,
            "path": f"scenes/{name}",
            "title": cfg.get("title") or "",
            "width": pictures["width"],
            "height": pictures["height"],
            "version": pictures["source"][2],
            "crop": {"center": crop.get("center"), "height": crop.get("height"), "rotate": crop.get("rotate") or 0},
            "rendered": any((folder / "out").glob("*-L.png")),
        }

    def pictures(self, name: str) -> dict:
        """Size of a scene's photograph, upright, with a preview and a thumbnail the browser can show.

        Kept in the scene's ``work/`` folder and remade when the photograph changes.
        """
        folder = self._folder(name)
        source = find_source(folder, self._config(folder).get("source"))
        stat = source.stat()
        key = [source.name, stat.st_size, int(stat.st_mtime)]
        work = folder / "work"
        meta_path = work / "frame.json"
        with self.lock:
            if meta_path.exists() and (work / "frame-preview.jpg").exists() and (work / "frame-thumb.jpg").exists():
                meta = json.loads(meta_path.read_text())
                if meta.get("source") == key:
                    return meta
            rgb8, _ = load_source(source)
            image = Image.fromarray(rgb8)
            work.mkdir(exist_ok=True)
            for file, side, quality in (("frame-preview.jpg", PREVIEW_SIDE, 88), ("frame-thumb.jpg", THUMB_SIDE, 82)):
                small = image.copy()
                small.thumbnail((side, side), Image.Resampling.LANCZOS)
                small.save(work / file, quality=quality)
            meta = {"source": key, "width": image.width, "height": image.height}
            meta_path.write_text(json.dumps(meta))
            return meta

    def add_photo(self, photo: Path, filename: str | None = None) -> tuple[str, bool]:
        """Copy a photograph into a new scene folder. Returns its name, and False if it was here already."""
        photo = Path(photo)
        filename = Path(filename or photo.name).name
        suffix = Path(filename).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            raise Refused(f"{filename}: not a photograph format the pipeline reads ({', '.join(IMAGE_SUFFIXES)})")
        with self.lock:
            size, digest = photo.stat().st_size, None
            for name in self.scene_names():
                try:
                    held = find_source(self.scenes_dir / name, self._config(self.scenes_dir / name).get("source"))
                except (FileNotFoundError, yaml.YAMLError):
                    continue
                if held.is_file() and held.stat().st_size == size:
                    digest = digest or _sha256(photo)
                    if _sha256(held) == digest:
                        return name, False
            base = slug(Path(filename).stem) or "photo"
            name = next(n for n in (base, *(f"{base}-{i}" for i in range(2, 10**6))) if not (self.scenes_dir / n).exists())
            folder = self.scenes_dir / name
            folder.mkdir(parents=True)
            try:
                shutil.copy2(photo, folder / f"source{suffix}")
                (folder / "scene.yaml").write_text(scene_text(None, 1, header=filename))
                self.pictures(name)
            except Exception as error:
                shutil.rmtree(folder)  # the folder made a moment ago; nothing else is in it
                raise Refused(f"{filename} could not be read as a photograph: {error}") from None
            return name, True

    def update_scene(self, name: str, crop: dict | None = None, title: str | None = None) -> None:
        with self.lock:
            path = self._folder(name) / "scene.yaml"
            text = path.read_text() if path.exists() else scene_text(None, 1, header=name)
            if title is not None:
                text = set_value(text, "title", " ".join(str(title).split()) or None)
            if crop is not None:
                text = set_crop(text, crop)
            path.write_text(text)

    def remove_scene(self, name: str) -> None:
        """Move a scene folder to the Trash. Refused while a reel lists the scene."""
        with self.lock:
            folder = self._folder(name)
            held = [reel["name"] for reel in self.reels() if any(e.get("name") == name for e in reel["entries"])]
            if held:
                raise Refused(f"scenes/{name} is in reel {held[0]}; take it out of the reel first")
            trash = Path.home() / ".Trash"
            if not trash.is_dir():
                raise Refused(f"no Trash folder on this system; delete scenes/{name} by hand")
            target = next(t for t in (trash / name, *(trash / f"{name} {i}" for i in range(2, 10**6))) if not t.exists())
            shutil.move(str(folder), str(target))

    # ---- reels ----
    def reels(self) -> list[dict]:
        """Every reel file, with each entry resolved to a slot and, where it is one of ours, a scene name."""
        out = []
        if not self.reels_dir.is_dir():
            return out
        for path in sorted(self.reels_dir.glob("*.yaml")):
            try:
                cfg = yaml.safe_load(path.read_text()) or {}
                listed = cfg.get("scenes") or []
                assert isinstance(cfg, dict) and isinstance(listed, list)
            except (yaml.YAMLError, AssertionError):
                continue
            entries = []
            for position, raw in enumerate(listed, start=1):
                entry = {"scene": raw} if isinstance(raw, str) else dict(raw or {})
                entry["slot"] = entry.get("slot", position)
                target = (self.root / str(entry.get("scene", ""))).resolve()
                known = target.parent == self.scenes_dir and target.is_dir() and NAME.match(target.name)
                entries.append({"data": entry, "name": target.name if known else None})
            out.append({"name": path.stem, "title": cfg.get("title") or cfg.get("name") or path.stem, "path": path, "entries": entries})
        return out

    def _shown(self, reel: dict) -> dict:
        slots: list = [None] * SLOTS
        extra = 0
        for entry in reel["entries"]:
            slot = entry["data"]["slot"]
            if isinstance(slot, int) and 1 <= slot <= SLOTS and slots[slot - 1] is None:
                slots[slot - 1] = {"scene": entry["name"], "path": str(entry["data"].get("scene", ""))}
            else:
                extra += 1
        return {"name": reel["name"], "title": reel["title"], "path": f"reels/{reel['path'].name}", "slots": slots, "extra": extra}

    def add_reel(self, title: str) -> str:
        title = " ".join(str(title or "").split())
        base = slug(title)
        if not base:
            raise Refused("a reel needs a name")
        with self.lock:
            self.reels_dir.mkdir(parents=True, exist_ok=True)
            taken = {p.stem for p in self.reels_dir.glob("*.yaml")} | {p.name for p in self.reels_dir.iterdir() if p.is_dir()}
            name = next(n for n in (base, *(f"{base}-{i}" for i in range(2, 10**6))) if n not in taken)
            text = (
                f"# {title}\n"
                "# Scenes by slot; a reel holds 7 pairs. The framing tool rewrites the `scenes` list.\n"
                "# `defaults` apply to every scene and override its scene.yaml: set the shared depth budget there.\n"
                f"name: {name}\ntitle: {yaml_scalar(title)}\nscenes: []\n"
            )
            (self.reels_dir / f"{name}.yaml").write_text(text)
            return name

    def rename_reel(self, name: str, title: str) -> None:
        title = " ".join(str(title or "").split())
        if not title:
            raise Refused("a reel needs a name")
        with self.lock:
            path = self._reel(name)["path"]
            path.write_text(set_value(path.read_text(), "title", title, after=("name",)))

    def _reel(self, name: str) -> dict:
        found = next((reel for reel in self.reels() if reel["name"] == name), None)
        if found is None:
            raise Refused(f"no reel named {name!r}")
        return found

    def place(self, scene: str, reel: str | None, slot: int | None) -> None:
        """Put a scene into a slot of a reel, or back among the loose photographs when ``reel`` is None.

        A scene sits in one slot at a time. Dropped on a taken slot it trades
        places with the scene there; coming from the loose photographs it
        sends that scene back to them.
        """
        with self.lock:
            self._folder(scene)
            reels = {r["name"]: r for r in self.reels()}
            if reel is not None:
                if reel not in reels:
                    raise Refused(f"no reel named {reel!r}")
                if not isinstance(slot, int) or not 1 <= slot <= SLOTS:
                    raise Refused(f"a reel has slots 1 to {SLOTS}")
            origin = next(((r, e) for r in reels.values() for e in r["entries"] if e["name"] == scene), None)
            moved = origin[1] if origin else {"data": {"scene": f"scenes/{scene}"}, "name": scene}
            changed: dict[str, dict] = {}
            for r in reels.values():  # a scene sits in one slot at a time
                if any(e["name"] == scene for e in r["entries"]):
                    r["entries"] = [e for e in r["entries"] if e["name"] != scene]
                    changed[r["name"]] = r
            renumber = []
            if reel is not None:
                target = reels[reel]
                there = next((e for e in target["entries"] if e["data"]["slot"] == slot), None)
                if there is not None:
                    target["entries"].remove(there)
                    if origin:  # trade places
                        there["data"]["slot"] = origin[1]["data"]["slot"]
                        origin[0]["entries"].append(there)
                        renumber.append(there)
                    elif there["name"] is None:
                        raise Refused(f"slot {slot} of {reel} holds {there['data'].get('scene')}, which is not in scenes/")
                moved["data"]["slot"] = slot
                target["entries"].append(moved)
                renumber.append(moved)
                changed[reel] = target
            for r in changed.values():
                r["path"].write_text(set_scenes(r["path"].read_text(), [e["data"] for e in r["entries"]]))
            for entry in renumber:  # a scene run by itself names its pair by the slot it sits in
                if entry["name"]:
                    path = self.scenes_dir / entry["name"] / "scene.yaml"
                    text = path.read_text() if path.exists() else scene_text(None, 1, header=entry["name"])
                    path.write_text(set_value(text, "slot", entry["data"]["slot"], after=("title",)))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---- the local server ---------------------------------------------------------------------------

PAGE_POLICY = (
    "default-src 'none'; img-src 'self' data: blob:; style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'"
)


def hosted_page() -> bytes:
    """The page as the tool serves it: told that the tool is behind it, and without its no-requests policy."""
    page = PAGE.read_text()
    if HOST_SLOT not in page or not POLICY_SLOT.search(page):
        raise SystemExit(f"{PAGE} has lost its frame-host slot or its policy line")
    return POLICY_SLOT.sub("", page, count=1).replace(HOST_SLOT, HOST_SLOT.replace("null", "true")).encode()


def make_server(workspace: Workspace, port: int = 0) -> ThreadingHTTPServer:
    """A server on 127.0.0.1. Every address starts with a random token, kept in ``server.token``."""
    token = secrets.token_urlsafe(16)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # the terminal shows what was written, not every request
            pass

        def _send(self, status: int, body: bytes, kind: str, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in {"Cache-Control": "no-store", **(extra or {})}.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _route(self) -> tuple[list[str], dict] | None:
            """Path segments below the token, or None after answering a request that may not proceed."""
            host = self.headers.get("Host", "")
            url = urlsplit(self.path)
            parts = [unquote(part) for part in url.path.split("/")[1:]]
            local = host in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
            if not local or not parts or not secrets.compare_digest(parts[0].encode(), token.encode()):
                self.close_connection = True  # the body, if any, is left unread
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND if local else HTTPStatus.FORBIDDEN)
                return None
            return parts[1:], parse_qs(url.query)

        def do_GET(self) -> None:
            route = self._route()
            if route is None:
                return
            parts, _ = route
            try:
                if parts == [""]:
                    self._send(200, hosted_page(), "text/html; charset=utf-8", {"Content-Security-Policy": PAGE_POLICY})
                elif parts == ["api", "state"]:
                    self._json(workspace.state())
                elif len(parts) == 3 and parts[0] == "photo" and parts[2] in ("preview.jpg", "thumb.jpg"):
                    workspace.pictures(parts[1])
                    file = workspace.scenes_dir / parts[1] / "work" / f"frame-{parts[2]}"
                    self._send(200, file.read_bytes(), "image/jpeg", {"Cache-Control": "private, max-age=31536000, immutable"})
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except Refused as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                self._json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            route = self._route()
            if route is None:
                return
            parts, query = route
            length = int(self.headers.get("Content-Length") or 0)
            try:
                if parts == ["api", "photos"]:
                    self._json(self._upload(length, query))
                    return
                # A JSON body makes a browser ask permission before another site may post here; none is given.
                if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json" or length > 1 << 20:
                    self.rfile.read(min(length, 1 << 20))
                    raise Refused("requests carry JSON")
                body = json.loads(self.rfile.read(length) or b"{}")
                if parts == ["api", "scene"]:
                    workspace.update_scene(body.get("name"), crop=body.get("crop"), title=body.get("title"))
                elif parts == ["api", "remove"]:
                    workspace.remove_scene(body.get("name"))
                    print(f"moved to the Trash: scenes/{body.get('name')}", flush=True)
                elif parts == ["api", "place"]:
                    workspace.place(body.get("scene"), body.get("reel"), body.get("slot"))
                elif parts == ["api", "reel"]:
                    if body.get("name"):
                        workspace.rename_reel(body["name"], body.get("title"))
                    else:
                        print(f"new reel: reels/{workspace.add_reel(body.get('title'))}.yaml", flush=True)
                elif parts == ["api", "done"]:
                    self._json({"ok": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._json(workspace.state())
            except Refused as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception as error:
                self._json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def _upload(self, length: int, query: dict) -> dict:
            """A photograph dropped on the page: the request body is the file, byte for byte."""
            filename = Path((query.get("name") or ["photo"])[0]).name
            if length <= 0 or length > MAX_UPLOAD:
                self.close_connection = True
                raise Refused(f"{filename}: empty, or larger than {MAX_UPLOAD >> 20} MB")
            with tempfile.TemporaryDirectory(prefix="vmreel-frame-") as staging:
                held = Path(staging) / "upload"
                with held.open("wb") as handle:
                    left = length
                    while left:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise Refused(f"{filename}: the upload stopped early")
                        handle.write(chunk)
                        left -= len(chunk)
                modified = (query.get("modified") or [""])[0]
                if modified.isdigit():
                    os.utime(held, (int(modified) / 1000, int(modified) / 1000))
                name, new = workspace.add_photo(held, filename)
            if new:
                print(f"new scene: scenes/{name}  ({filename})", flush=True)
            return {"name": name, "new": new}

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.token = token
    server.url = f"http://127.0.0.1:{server.server_port}/{token}/"
    return server


def serve(photos: list[Path] | tuple = (), root: Path = REPO, port: int = 0, open_browser: bool = True) -> None:
    """Run the framing tool until **Done** is pressed on the page, or Ctrl-C here."""
    workspace = Workspace(root)
    for photo in photos:
        photo = Path(photo).expanduser()
        if not photo.is_file():
            raise SystemExit(f"No photograph at {photo}")
        try:
            name, new = workspace.add_photo(photo)
        except Refused as error:
            raise SystemExit(str(error)) from None
        print(f"{'new scene' if new else 'already here'}: scenes/{name}  ({photo.name})")
    server = make_server(workspace, port)
    print(f"framing tool: {server.url}")
    if workspace.root != REPO:
        print(f"folder: {workspace.root}")
    print("Drop photographs on the page, frame them, and drag them into reel slots. Every change is saved as it is made.")
    print("Press Done on the page, or Ctrl-C here, to stop.", flush=True)
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print(summary(workspace))


def summary(workspace: Workspace) -> str:
    """What the folder holds now, with the command that takes each reel on."""
    state = workspace.state()
    lines = []
    placed = set()
    prefix = state["prefix"]
    for reel in state["reels"]:
        filled = [(i + 1, slot["scene"] or slot["path"]) for i, slot in enumerate(reel["slots"]) if slot]
        placed.update(scene for _, scene in filled)
        lines.append(f"{reel['path']}  \"{reel['title']}\"  {len(filled)} of {SLOTS} slots filled")
        lines += [f"    {slot}  scenes/{scene}" if "/" not in scene else f"    {slot}  {scene}" for slot, scene in filled]
        if filled:
            lines.append(f"    next: uv run vmreel reel {prefix}{reel['path']}")
    loose = [scene["path"] for scene in state["scenes"] if scene["name"] not in placed]
    if loose:
        lines.append(f"not in a reel: {' '.join(loose)}")
    lines += [f"unreadable: {problem}" for problem in state["problems"]]
    return "\n".join(lines) if lines else "no scenes and no reels yet"
