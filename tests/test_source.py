from io import BytesIO
import json
import os
import subprocess

import pytest

from pr_regression import source


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def history(tmp_path, monkeypatch):
    repo = tmp_path / "origin"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Fixture")
    git(repo, "config", "user.email", "fixture@example.org")

    def commit(filename, content):
        (repo / filename).write_bytes(content)
        git(repo, "add", filename)
        git(repo, "-c", "commit.gpgsign=false", "commit", "-qm", filename)
        return git(repo, "rev-parse", "HEAD")

    fork = commit("app.py", b"value = 1\n")
    git(repo, "checkout", "-qb", "topic")
    head = commit("app.py", b"value = 2\n")
    git(repo, "update-ref", "refs/pull/7/head", head)
    git(repo, "checkout", "-q", "main")
    base = commit("base-only.py", b"other = True\n")

    config = tmp_path / "gitconfig"
    git(repo, "config", "--file", str(config), f"url.{repo.as_uri()}.insteadOf",
        "https://github.com/example/demo.git")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))

    def api(request, *, timeout):
        assert request.full_url == "https://api.github.com/repos/example/demo/pulls/7"
        return BytesIO(json.dumps({"base": {"sha": base}, "head": {"sha": head}}).encode())

    monkeypatch.setattr(source, "urlopen", api)
    pr = source.read_pr("https://github.com/example/demo/pull/7")
    assert pr == source.PullRequest("example", "demo", 7, base, head)
    return pr, repo, fork


def test_fixed_snapshots_and_context(history, tmp_path):
    pr, _, fork = history
    pair = source.checkout_pr(pr, tmp_path)
    assert (pair.before_sha, pair.after_sha) == (fork, pr.head_sha)
    assert source.read_context(pair, "before", "app.py") == "value = 1\n"
    assert source.read_context(pair, "after", "app.py") == "value = 2\n"
    assert "-value = 1" in pair.diff and "+value = 2" in pair.diff
    assert "base-only.py" not in pair.diff
    for snapshot in (pair.before_dir, pair.after_dir):
        assert {p.name for p in snapshot.iterdir()} == {"app.py"}
    with pytest.raises(source.SourceError):
        source.read_context(pair, "after", "../origin/app.py")


def test_moved_head(history, tmp_path):
    pr, repo, _ = history
    git(repo, "update-ref", "refs/pull/7/head", pr.base_sha)
    with pytest.raises(source.SourceError, match="^PR head changed$"):
        source.checkout_pr(pr, tmp_path)


def test_external_link(history, tmp_path):
    pr, repo, _ = history
    pair = source.checkout_pr(pr, tmp_path)
    link = pair.after_dir / "link"
    if os.name == "nt":
        # Windows 的目录联接无需管理员创建符号链接的权限。
        subprocess.run(["cmd", "/d", "/c", "mklink", "/j", str(link), str(repo)], check=True)
    else:
        link.symlink_to(repo, target_is_directory=True)
    with pytest.raises(source.SourceError):
        source.read_context(pair, "after", "link/app.py")


@pytest.mark.parametrize("url", [
    "https://example.org/o/r/pull/1", "https://github.com/o/r/issues/1",
    "https://github.com/../r/pull/1",
])
def test_invalid_url(url):
    with pytest.raises(source.SourceError):
        source.read_pr(url)
