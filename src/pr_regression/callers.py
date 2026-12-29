"""在场景枚举前，从固定的新版快照中有限查找 Python 调用点。"""

import ast
import os
from pathlib import Path, PurePosixPath
import re
from time import monotonic
from typing import Literal

from pydantic import BaseModel, Field

from .source import RevisionPair


MAX_FILES = 3
MAX_LINES = 100
MAX_BYTES = 32_768
_EXCLUDED = re.compile(
    r"(?:^|[_-])(?:tests?|testing|unittests?|conftest|fixtures?|specs?|examples?|samples?|docs?|"
    r"issues?\d*|tickets?\d*|answers?|references?|solutions?|golden|ground_truth|evaluation|"
    r"benchmarks?|snapshots?|replays?|vendor|venv|build|dist|testdata|__pycache__)(?:$|[_-])", re.I,
)


class CallerSnippet(BaseModel):
    path: str
    kind: Literal["caller", "callee_branch"]
    scope: str
    symbol: str
    call_line: int | None = None
    branch_lines: list[int]
    start_line: int
    end_line: int
    code: str


class ScenarioBasis(BaseModel):
    prior_state: str
    boundary_input: str
    consumer: str
    source_ids: list[int] = Field(max_length=MAX_FILES)


class ScenarioReference(ScenarioBasis):
    scenario_id: int
    rationale: str


class RetrievalUse(BaseModel):
    branch: Literal["empty_candidates", "both_pass", "related"]
    candidate_index: int | None = None
    # 全轮片段只在 CallerRetrieval 中存一份，各次请求单独记录实际采用的编号。
    snippets: list[CallerSnippet] = Field(default_factory=list, exclude=True)
    request_index: int | None = None
    request_input_tokens: int | None = None
    request_output_tokens: int | None = None
    source_ids: list[int] = Field(default_factory=list)
    added_input_bytes: int = 0
    skipped_reason: str = ""
    scenario_basis: list[ScenarioReference] = Field(default_factory=list)
    selected_ids: list[int] = Field(default_factory=list)
    paired_result_ids: list[int] = Field(default_factory=list)
    confirmed_ids: list[int] = Field(default_factory=list)

    def record_attempt(self, scenario_id: int, *, executed: bool, confirmed: bool) -> None:
        """按原场景编号区分通过去重、得到双版结果和严格确认三种证据。"""
        self.selected_ids.append(scenario_id)
        if executed:
            self.paired_result_ids.append(scenario_id)
        if confirmed:
            self.confirmed_ids.append(scenario_id)


class CallerRetrieval(BaseModel):
    symbols: list[str] = Field(default_factory=list)
    lines_read: dict[str, int] = Field(default_factory=dict)
    snippets: list[CallerSnippet] = Field(default_factory=list)
    duration_ms: int = 0
    uses: list[RetrievalUse] = Field(default_factory=list)


def _production_path(path: PurePosixPath) -> bool:
    """只认可快照内的 Python 生产模块，排除测试、参考答案和历史资料路径。"""
    return (path.suffix == ".py" and not path.is_absolute()
            and all(part.isidentifier() and not _EXCLUDED.search(part)
                    for part in (*path.parts[:-1], path.stem)))


def _changes(diff: str) -> tuple[dict[str, set[int]], set[str], set[str], set[str]]:
    """提取生产代码的变化行、修改对象、直接调用的名称和模块检索线索。"""
    changed: dict[str, set[int]] = {}
    symbols, callees, hints = set(), set(), set()
    path = ""
    line = 0
    scope = ""
    for text in diff.splitlines():
        if text.startswith("diff --git "):
            path, line = "", 0
            continue
        elif text.startswith("+++ b/") and not line:
            name = text[6:]
            path = name if _production_path(PurePosixPath(name)) else ""
            continue
        elif path and (match := re.match(r"@@ -[0-9,]+ \+(\d+)[^@]*@@(.*)", text)):
            line = int(match[1])
            marker, code = " ", match[2]
            scope = ""
        elif path and line and text.startswith(("+", "-", " ")):
            marker, code = text[0], text[1:].partition("#")[0]
            if marker != " ":
                changed.setdefault(path, set()).add(line)
            if marker != "-":
                line += 1
        else:
            continue
        declaration = re.match(r"\s*(?:async\s+)?(?:class|def)\s+(\w+)", code)
        if declaration and not declaration[1].startswith("__"):
            scope = declaration[1]
        # 上下文行可能已进入下一个未修改函数，等遇到实际变化再纳入符号。
        if marker != " ":
            if scope:
                symbols.add(scope)
            hints.update(word.lower() for word in re.findall(r"[A-Za-z][a-z]{2,}", code))
            if marker == "+" and not declaration:
                callees.update(re.findall(r"\b([A-Za-z_]\w*)\s*\(", code))
    return changed, symbols, callees, hints


def _modules(root: Path, changed: dict[str, set[int]], hints: set[str]) -> list[Path]:
    """只按目录和文件名排序，优先保留同包调用方及一个用于确定改动作用域的模块。"""
    parents = {Path(name).parent for name in changed}
    paths = []
    for directory, dirs, files in os.walk(root):
        folder = Path(directory)
        # Windows 目录联接和符号链接都不能让检索进入另一个目录。
        dirs[:] = [name for name in dirs if name.isidentifier() and not _EXCLUDED.search(name)
                   and (folder / name).resolve() == folder / name]
        for name in files:
            file = folder / name
            relative = file.relative_to(root)
            if not _production_path(PurePosixPath(relative.as_posix())) or file.is_symlink():
                continue
            stem = file.stem.lower()
            words = {word.removesuffix("s") for word in stem.split("_") if word}
            hint = bool(hints & words) or stem in {"caller", "callers", "consumer", "api"}
            paths.append((not hint, relative.parent not in parents, stem == "__init__", relative.as_posix()))
    ranked = [item[-1] for item in sorted(paths)]
    edited = [p for p in ranked if p in changed]
    others = [p for p in ranked if p not in changed]
    return [root / name for name in (edited[:1] + others + edited[1:])[:MAX_FILES]]


def _prefix(file: Path, counts: dict[str, int], name: str) -> tuple[list[str], ast.Module]:
    """有界读取文件前缀，截断落入复合语句时保留前面完整的 Python 语句。"""
    counts[name] = 0
    lines = []
    remaining = MAX_BYTES
    with file.open("rb") as stream:
        for _ in range(MAX_LINES):
            raw = stream.readline(remaining)
            if not raw:
                break
            counts[name] += 1
            remaining -= len(raw)
            if not remaining:
                break
            lines.append(raw.decode("utf-8").rstrip("\r\n"))
    # 不再向磁盘读取后续行来补齐被截断的表达式。
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError as error:
        tree = ast.parse("\n".join(lines[:(error.lineno or 1) - 1]))
    return lines, tree


def _excerpt(path: str, lines: list[str], tree: ast.Module, symbols: set[str],
             callees: set[str]) -> CallerSnippet | None:
    """优先截取带分支的直接调用者，缺少调用点时补充改动行所调用对象的分支。"""
    aliases = {item.asname: item.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for item in node.names if item.asname}
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    matches = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        if isinstance(call.func, ast.Name):
            symbol = aliases.get(call.func.id, call.func.id)
        elif isinstance(call.func, ast.Attribute):
            symbol = call.func.attr
        else:
            continue
        if symbol not in symbols:
            continue
        owner = call
        while owner in parents and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = parents[owner]
        start = max(getattr(owner, "lineno", 1), call.lineno - 35)
        end = min(getattr(owner, "end_lineno", len(lines)), call.lineno + 15)
        branches = sorted({node.lineno for node in ast.walk(owner)
                           if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Match))
                           and start <= node.lineno <= end})
        matches.append(CallerSnippet(path=path, kind="caller", scope=getattr(owner, "name", "<module>"),
                                     symbol=symbol, call_line=call.lineno, branch_lines=branches,
                                     start_line=start, end_line=end, code="\n".join(lines[start - 1:end])))
    if matches:
        return max(matches, key=lambda snippet: bool(snippet.branch_lines))
    # 只能证实改动行调用了同名对象，不能把它当成改动函数的上游调用者。
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in callees:
            branches = sorted({item.lineno for item in ast.walk(node)
                               if isinstance(item, (ast.If, ast.IfExp, ast.Match, ast.While, ast.ExceptHandler))})
            if branches:
                return CallerSnippet(path=path, kind="callee_branch", scope=node.name, symbol=node.name,
                                     branch_lines=branches, start_line=node.lineno, end_line=node.end_lineno,
                                     code="\n".join(lines[node.lineno - 1:node.end_lineno]))
    return None


def retrieve_callers(pair: RevisionPair) -> CallerRetrieval:
    """按 PR 共用的硬上限查找新版调用点，无法读取或解析时保留已有证据。"""
    started = monotonic()
    result = CallerRetrieval()
    changed, symbols, callees, hints = _changes(pair.diff)
    parsed = {}
    if changed:
        try:
            root = pair.after_dir.resolve(strict=True)
            files = _modules(root, changed, hints)
        except (OSError, RuntimeError):
            files = []
        for file in files:
            name = file.relative_to(root).as_posix()
            try:
                if file.resolve(strict=True) != file or not file.is_file():
                    continue
                lines, tree = _prefix(file, result.lines_read, name)
            except (OSError, RuntimeError, SyntaxError, ValueError):
                continue
            parsed[name] = lines, tree
            # 普通 Git hunk 可能只标类名，使用变化行定位实际被修改的方法。
            if name in changed:
                for node in ast.walk(tree):
                    if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                            and not node.name.startswith("__")
                            and any(node.lineno <= n <= node.end_lineno for n in changed[name])):
                        symbols.add(node.name)
    result.symbols = sorted(symbols)
    for name, (lines, tree) in parsed.items():
        snippet = _excerpt(name, lines, tree, symbols, callees)
        if snippet:
            result.snippets.append(snippet)
    result.snippets.sort(key=lambda snippet: (snippet.kind != "caller", not snippet.branch_lines, snippet.path in changed))
    result.duration_ms = round((monotonic() - started) * 1000)
    return result
