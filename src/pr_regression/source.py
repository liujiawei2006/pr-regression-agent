from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory, mkdtemp
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class SourceError(Exception):
    """无法取得或读取指定的 PR 快照。"""


@dataclass(frozen=True)
class PullRequest:
    owner: str
    repo: str
    number: int
    base_sha: str
    head_sha: str


@dataclass(frozen=True)
class RevisionPair:
    before_sha: str
    after_sha: str
    before_dir: Path
    after_dir: Path
    diff: str


def read_pr(url: str) -> PullRequest:
    """读取 GitHub PR 的当前 base 和 head，固定本次验证的输入。"""
    match = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)/?", url
    )
    if not match or match[2] in {".", ".."}:
        raise SourceError("Invalid GitHub PR URL")
    owner, repo, number = match.groups()
    request = Request(
        f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "pr-regression-agent"},
    )
    try:
        with urlopen(request, timeout=30) as response:
            metadata = json.load(response)
        base, head = metadata["base"]["sha"], metadata["head"]["sha"]
        if not all(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) for sha in (base, head)):
            raise ValueError("invalid commit SHA")
    except HTTPError as error:
        raise SourceError(f"GitHub API HTTP {error.code}") from error
    except (OSError, URLError, ValueError, TypeError, KeyError) as error:
        raise SourceError("Unable to read GitHub PR metadata") from error
    return PullRequest(owner, repo, int(number), base, head)


def _git(repository: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *args], capture_output=True, check=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SourceError(f"Git command failed ({args[0]})") from error
    return result.stdout.decode("utf-8", errors="replace")


def checkout_pr(pr: PullRequest, directory: Path) -> RevisionPair:
    """在 directory 下创建独立快照，成功后由调用方管理这些目录。"""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        repository = Path(scratch)
        _git(repository, "init", "--bare", "--quiet")
        remote = f"https://github.com/{pr.owner}/{pr.repo}.git"
        # 同一次 fetch 获取固定 base 和当前 PR ref，避免误用更新后的 head。
        _git(repository, "fetch", "--no-tags", remote, pr.base_sha,
             f"refs/pull/{pr.number}/head:refs/pr/head")
        after = _git(repository, "rev-parse", "refs/pr/head^{commit}").strip()
        if after != pr.head_sha:
            raise SourceError("PR head changed")
        base = _git(repository, "rev-parse", f"{pr.base_sha}^{{commit}}").strip()
        if base != pr.base_sha:
            raise SourceError("PR base SHA mismatch")
        before = _git(repository, "merge-base", base, after).strip()
        diff = _git(repository, "diff", "--no-ext-diff", "--no-textconv", before, after, "--")

        root = Path(mkdtemp(prefix="pr-", dir=directory))
        try:
            for name, sha in (("before", before), ("after", after)):
                snapshot = root / name
                snapshot.mkdir()
                # 每次重建索引，向空目录导出跟踪文件，两版不共享 .git。
                _git(repository, "read-tree", sha)
                _git(repository, "-c", "core.autocrlf=false", "-c", "core.symlinks=true",
                     f"--work-tree={snapshot}", "checkout-index", "--all")
        except BaseException:
            shutil.rmtree(root)
            raise
    return RevisionPair(before, after, root / "before", root / "after", diff)


def read_context(pair: RevisionPair, revision: Literal["before", "after"], path: str) -> str:
    """读取快照内的 UTF-8 文件，解析链接后再次检查边界。"""
    if revision not in ("before", "after"):
        raise SourceError("Unknown revision")
    root = pair.before_dir if revision == "before" else pair.after_dir
    relative = PureWindowsPath(path)
    if relative.anchor or ".." in relative.parts or ":" in path:
        raise SourceError("Path outside snapshot")
    try:
        target = (root / path).resolve(strict=True)
        if not target.is_relative_to(root.resolve()) or not target.is_file():
            raise SourceError("Path is not a file inside snapshot")
        return target.read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        raise SourceError("Unable to read snapshot file") from error
