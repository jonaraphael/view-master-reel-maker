import base64
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from vmreel import guard

REPO = Path(guard.__file__).resolve().parents[1]
JPEG = b"\xff\xd8\xff\xe0" + bytes(range(256)) * 4
EMBEDDED = base64.b64encode(JPEG)


def test_text_passes():
    assert guard.findings("vmreel/x.py", "print('höhe')\n".encode(), set()) == []


def test_binary_is_refused_under_any_name():
    (found,) = guard.findings("notes.txt", JPEG, set())
    assert "JPEG" in found and "notes.txt" in found


def test_picture_embedded_in_text_is_refused():
    page = b'<img src="data:image/jpeg;base64,' + EMBEDDED + b'">'
    (found,) = guard.findings("page.html", page, set())
    assert "base64" in found and "JPEG" in found


def test_allowlisted_content_passes():
    page = b'<img src="data:image/jpeg;base64,' + EMBEDDED + b'">'
    assert guard.findings("a.jpg", JPEG, {hashlib.sha256(JPEG).hexdigest()}) == []
    # The hashed run stops before the "=" padding.
    assert guard.findings("page.html", page, {hashlib.sha256(EMBEDDED.rstrip(b"=")).hexdigest()}) == []


def test_allowlist_ignores_comments_and_notes(tmp_path):
    path = tmp_path / guard.ALLOWLIST
    path.write_text("# heading\n\nabc123  printing/x.pdf  a note\n")
    assert guard.read_allowlist(path) == {"abc123"}


def test_tracked_files_pass():
    if not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run([sys.executable, guard.__file__, "scan"], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def git(repo, *args):
    return subprocess.run(("git",) + args, cwd=repo, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with the hooks installed and an empty remote."""
    import os

    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    work = tmp_path / "work"
    assert git(tmp_path, "init", "--bare", "remote.git").returncode == 0
    assert git(tmp_path, "init", "work").returncode == 0
    for key, value in (("user.name", "t"), ("user.email", "t@example.com")):
        git(work, "config", key, value)
    git(work, "remote", "add", "origin", str(tmp_path / "remote.git"))
    monkeypatch.chdir(work)
    guard.install()
    (work / "notes.md").write_text("text\n")
    git(work, "add", "notes.md")
    assert git(work, "commit", "-m", "notes").returncode == 0
    return work


def test_commit_of_a_photo_is_refused(repo):
    (repo / "IMG_0001.jpg").write_bytes(JPEG)
    git(repo, "add", "-f", "IMG_0001.jpg")
    result = git(repo, "commit", "-m", "photo")
    assert result.returncode != 0 and "IMG_0001.jpg" in result.stderr


def test_push_is_refused_after_the_photo_is_deleted_again(repo):
    (repo / "IMG_0001.jpg").write_bytes(JPEG)
    git(repo, "add", "-f", "IMG_0001.jpg")
    assert git(repo, "commit", "--no-verify", "-m", "photo").returncode == 0
    git(repo, "rm", "IMG_0001.jpg")
    assert git(repo, "commit", "-m", "remove photo").returncode == 0
    result = git(repo, "push", "origin", "HEAD:refs/heads/main")
    assert result.returncode != 0 and "IMG_0001.jpg" in result.stderr
    assert git(repo, "ls-remote", "origin").stdout == ""


def test_push_of_text_goes_through(repo):
    assert git(repo, "push", "origin", "HEAD:refs/heads/main").returncode == 0
    assert "refs/heads/main" in git(repo, "ls-remote", "origin").stdout


def test_push_of_a_second_name_for_pushed_commits_goes_through(repo):
    assert git(repo, "push", "origin", "HEAD:refs/heads/main").returncode == 0
    git(repo, "fetch", "origin")
    result = git(repo, "push", "origin", "HEAD:refs/heads/copy")
    assert result.returncode == 0, result.stderr


def test_allowlisted_file_can_be_committed_and_pushed(repo):
    (repo / "proof.pdf").write_bytes(b"%PDF-1.4\n\x00\xff vector proof")
    (repo / guard.ALLOWLIST).write_text(hashlib.sha256((repo / "proof.pdf").read_bytes()).hexdigest() + "  proof.pdf\n")
    git(repo, "add", "-f", "proof.pdf", guard.ALLOWLIST)
    assert git(repo, "commit", "-m", "proof").returncode == 0
    assert git(repo, "push", "origin", "HEAD:refs/heads/main").returncode == 0
