"""Keeps photographs out of git.

Git carries text in this project. Two kinds of content are refused unless
their SHA-256 is listed in ``.guard-allowlist``:

- a binary file of any kind: photo, video, array, PDF, archive;
- a run of 512 or more base64 characters inside a text file, which is how a
  picture travels inside HTML, SVG, JSON or a notebook.

The check reads content, so a renamed or force-added file is refused too.

``vmreel guard`` checks every tracked file. ``vmreel guard --install`` copies
this file into the repository's hooks directory. From there it checks the
staged files before each commit, and before each push every file version the
remote does not have yet, including versions deleted by a later commit.

Standard library only, Python 3.9+: the hooks run it with the system python3.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ALLOWLIST = ".guard-allowlist"
RUN = re.compile(rb"[A-Za-z0-9+/_-]{512,}")
HOOKS = ("pre-commit", "pre-push")
MARK = "# vmreel guard"
MAGIC = (
    (b"\xff\xd8\xff", "JPEG image"),
    (b"\x89PNG", "PNG image"),
    (b"GIF8", "GIF image"),
    (b"II*\x00", "TIFF or raw image"),
    (b"MM\x00*", "TIFF or raw image"),
    (b"\x93NUMPY", "NumPy array"),
    (b"PK\x03\x04", "zip archive or .npz"),
    (b"%PDF", "PDF"),
)
REMEDY = {
    "commit": "Unstage it: git restore --staged <path>",
    "push": "It sits in a commit the remote does not have, possibly an earlier one.\n"
    "  Take it out of that commit (git commit --amend, or git rebase) before pushing.",
    "scan": "Stop tracking it: git rm --cached <path>",
}


def kind(head: bytes) -> str:
    """Names the format that starts with these bytes."""
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WebP image"
    if head[4:8] == b"ftyp":
        return "HEIC, AVIF or video"
    for magic, name in MAGIC:
        if head.startswith(magic):
            return name
    return "unrecognised format"


def decoded_head(run: bytes) -> bytes:
    try:
        return base64.b64decode(run[:24].replace(b"-", b"+").replace(b"_", b"/"))
    except ValueError:
        return b""


def findings(path: str, data: bytes, allowed: set[str]) -> list[str]:
    """Reasons this content may not be committed; empty when it may."""
    try:
        is_text = b"\0" not in data and data.decode("utf-8") is not None
    except UnicodeDecodeError:
        is_text = False
    if not is_text:
        digest = hashlib.sha256(data).hexdigest()
        return [] if digest in allowed else [f"{path}\n    binary file ({kind(data[:16])})\n    sha256 {digest}"]
    out = []
    for match in RUN.finditer(data):
        run = match.group()
        digest = hashlib.sha256(run).hexdigest()
        if digest not in allowed:
            what = kind(decoded_head(run))
            out.append(f"{path}\n    {len(run):,} base64 characters inside text ({what})\n    sha256 {digest}")
    return out


def read_allowlist(path: Path) -> set[str]:
    if not path.exists():
        return set()
    lines = (line.strip() for line in path.read_text().splitlines())
    return {line.split()[0] for line in lines if line and not line.startswith("#")}


def git(*args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(("git",) + args, input=stdin, stdout=subprocess.PIPE, check=True).stdout


def succeeds(*args: str) -> bool:
    return subprocess.run(("git",) + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def index_blobs() -> dict[str, str]:
    """Blob id -> path for every tracked file."""
    blobs: dict[str, str] = {}
    for entry in git("ls-files", "-s", "-z").split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            mode, sha = meta.split()[:2]
            if mode != b"160000":
                blobs.setdefault(sha.decode(), path.decode("utf-8", "replace"))
    return blobs


def staged_blobs() -> dict[str, str]:
    """Blob id -> path for every file the commit adds or changes."""
    base = "HEAD" if succeeds("rev-parse", "--verify", "HEAD") else git("hash-object", "-t", "tree", os.devnull).decode().strip()
    fields = git("diff-index", "--cached", "-z", "--no-renames", "--no-abbrev", "--diff-filter=AMT", base).split(b"\0")
    blobs: dict[str, str] = {}
    for meta, path in zip(fields[0::2], fields[1::2]):
        mode, sha = meta.split()[1], meta.split()[3]
        if mode != b"160000":
            blobs.setdefault(sha.decode(), path.decode("utf-8", "replace"))
    return blobs


def push_blobs(remote: str, lines: list[str]) -> dict[str, str]:
    """Blob id -> path for every file version the push would add to the remote.

    ``lines`` is the pre-push hook's stdin: local ref, local id, remote ref, remote id.
    """
    zero = {"0"}
    tips, have = [], []
    for parts in (line.split() for line in lines):
        if len(parts) == 4 and set(parts[1]) != zero:
            tips.append(parts[1])
            if set(parts[3]) != zero and succeeds("cat-file", "-e", parts[3]):
                have.append(parts[3])
    if not tips:
        return {}
    listed = git("rev-list", "--objects", *tips, "--not", *have, "--remotes=" + remote).decode("utf-8", "replace")
    named = dict((line.split(" ", 1) + [""])[:2] for line in listed.splitlines())
    if not named:
        return {}
    types = git("cat-file", "--batch-check=%(objectname) %(objecttype)", stdin="\n".join(named).encode() + b"\n")
    return {line.split()[0]: named[line.split()[0]] for line in types.decode().splitlines() if line.endswith(" blob")}


def contents(shas: list[str]):
    """Yields (blob id, bytes) for each id."""
    if not shas:
        return
    out = git("cat-file", "--batch", stdin="\n".join(shas).encode() + b"\n")
    pos = 0
    for sha in shas:
        end = out.index(b"\n", pos)
        size = int(out[pos:end].split()[2])
        yield sha, out[end + 1 : end + 1 + size]
        pos = end + 2 + size


def check(blobs: dict[str, str], allowed: set[str]) -> list[str]:
    return [found for sha, data in contents(list(blobs)) for found in findings(blobs[sha], data, allowed)]


def install() -> None:
    """Copies this file and two hook scripts into the repository's hooks directory."""
    custom = subprocess.run(("git", "config", "--get", "core.hooksPath"), stdout=subprocess.PIPE).stdout.decode().strip()
    if custom:
        sys.exit(f"core.hooksPath is set to {custom}. Unset it, or call vmreel/guard.py from the hooks in that directory.")
    hooks = Path(git("rev-parse", "--git-path", "hooks").decode().strip())
    hooks.mkdir(parents=True, exist_ok=True)
    for name in HOOKS:
        hook = hooks / name
        if hook.exists() and MARK not in hook.read_text(errors="replace"):
            sys.exit(f'{hook} already exists. Add this line to it:\n  python3 "$(dirname "$0")/vmreel_guard.py" {name} "$@" || exit 1')
    shutil.copyfile(__file__, hooks / "vmreel_guard.py")
    for name in HOOKS:
        hook = hooks / name
        hook.write_text(
            f"#!/bin/sh\n{MARK}: installed by `vmreel guard --install`. Keeps photographs out of git.\n"
            f'exec python3 "$(dirname "$0")/vmreel_guard.py" {name} "$@"\n'
        )
        hook.chmod(0o755)
    print(f"guard installed: {', '.join(HOOKS)} in {hooks.resolve()}")


def main(argv: list[str] | None = None) -> int:
    mode, *rest = (sys.argv[1:] if argv is None else argv) or ["scan"]
    if mode == "install":
        install()
        return 0
    top = Path(git("rev-parse", "--show-toplevel").decode().strip())
    os.chdir(top)
    if mode == "pre-push":
        blobs, doing = push_blobs(rest[0] if rest else "", sys.stdin.read().splitlines()), "push"
    elif mode == "pre-commit":
        blobs, doing = staged_blobs(), "commit"
    else:
        blobs, doing = index_blobs(), "scan"
    found = check(blobs, read_allowlist(top / ALLOWLIST))
    if not found:
        return 0
    refused = {"commit": "commit refused", "push": "push refused", "scan": "tracked files fail the check"}[doing]
    print(
        f"\nvmreel guard: {refused}. Non-text content that is not in {ALLOWLIST}:\n\n  "
        + "\n  ".join(found)
        + "\n\nFamily photographs and everything derived from them stay on this machine (AGENTS.md).\n"
        "- Photos, arrays and PDFs with photos belong in scenes/<name>/ or reels/<name>/, which git ignores.\n"
        f"- {REMEDY[doing]}\n"
        f"- For content that is safe to publish, a person adds its sha256 to {ALLOWLIST}.\n",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
