import ast
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from .judge import matches_target_call
from .models import CallFailure, Outcome, ProjectCall, RunResult, TestCase


def _classify(phases: list, exit_code: int, test: TestCase) -> tuple[Outcome, str]:
    """根据完整的 pytest 阶段记录区分目标断言、目标调用和未确认失败。"""
    if not phases:
        return "unverified", "未收集或未运行目标测试"
    if not all(isinstance(phase, dict) for phase in phases):
        return "unverified", "pytest 阶段记录格式错误"
    if [phase.get("phase") for phase in phases] != ["setup", "call", "teardown"]:
        return "unverified", "目标测试的 setup、call、teardown 记录不完整"
    setup, call, teardown = phases
    for phase in (setup, teardown):
        if phase.get("outcome") != "passed":
            return "unverified", f"{phase['phase']}: {phase.get('outcome')}"
    if exit_code == 0 and call.get("outcome") == "passed":
        return "pass", ""
    if (
        exit_code == 1
        and call.get("outcome") == "failed"
        and call.get("exception") == "AssertionError"
        and call.get("file") == f"/tests/{test.node_id.split('::', 1)[0]}"
        and call.get("line") == test.assertion_line
    ):
        return "target_assertion_failed", f"{call['file']}:{call['line']}: AssertionError"
    if call.get("exception") == "AttributeError":
        failure = _call_failure(phases, exit_code, test.assertion_line)
        if failure and failure.project_call:
            # 只检查选中测试的末尾断言，断言消息在调用抛错时尚未求值。
            functions = [node for node in ast.parse(test.source).body if isinstance(node, ast.FunctionDef)
                         and node.name == test.node_id.partition("::")[2]]
            if len(functions) == 1:
                target = functions[0].body[-1]
                if (isinstance(target, ast.Assert) and target.lineno == test.assertion_line
                        and matches_target_call(functions[0], target, failure)):
                    site = failure.project_call
                    return "target_call_failed", f"{site.callee} 抛出 AttributeError，位置 {site.origin_file}:{site.origin_line}"
    return "unverified", f"call: {call.get('outcome')}，未确认目标断言失败"


def _call_failure(phases: list, exit_code: int, assertion_line: int | None = None) -> CallFailure | None:
    """仅提取 setup 和 teardown 正常且调用确实失败时的结构化诊断。"""
    match phases:
        case [{"phase": "setup", "outcome": "passed"},
              {"phase": "call", "outcome": "failed", "test_line": int(line)} as call,
              {"phase": "teardown", "outcome": "passed"}] if exit_code == 1:
            # 断言求值异常单独核对，不能按断言之前的参数错误处理。
            if (line == assertion_line and isinstance(call.get("message_sha256"), str)
                    and call.get("error_class") == f"builtins.{call.get('exception')}"):
                return CallFailure(test_line=line, error_class=call["error_class"], message_sha256=call["message_sha256"])
            if call.get("exception") == "TypeError" and isinstance(call.get("unexpected_keyword"), str):
                return CallFailure(test_line=line, unexpected_keyword=call["unexpected_keyword"])
            if (call.get("exception") == "OperationalError" and isinstance(call.get("missing_column"), str)
                    and call.get("error_class") in ("django.db.utils.OperationalError", "sqlite3.OperationalError")):
                return CallFailure(test_line=line, missing_column=call["missing_column"], error_class=call["error_class"])
            # 入口和最终抛错点都必须在挂载的项目内，缺少列信息的旧探针不推测调用。
            match call:
                case {"call_span": [int(), int(), int(), int()] as span, "callee": str(name),
                      "callee_file": str(path), "file": str(origin), "line": int(end),
                      "error_class": str(kind), "message_sha256": str(digest)} if (
                    assertion_line and line < assertion_line and end > 0
                    and kind == f"builtins.{call.get('exception')}"
                    and all(p.startswith("/app/") and ".." not in PurePosixPath(p).parts for p in (path, origin))
                ):
                    return CallFailure(test_line=line, error_class=kind, message_sha256=digest,
                                       project_call=ProjectCall(span=tuple(span), callee=name, callee_file=path,
                                                                origin_file=origin, origin_line=end))
    return None


def _run_version(
    source: Path, tests: Path, test: TestCase, image: str, timeout_s: int,
    logs: dict[str, str] | None = None, side: str = "",
) -> RunResult:
    """在隔离容器运行单版测试，仅为阶段完整的调用失败保留修复线索。"""
    failure = None
    name = f"pr-regression-{uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--pull=never", "--name", name,
        "--network", "none", "--read-only", "--tmpfs", "/tmp",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--mount", f"type=bind,source={source},target=/app,readonly",
        "--mount", f"type=bind,source={tests},target=/tests,readonly",
        image, "/tests", test.node_id,
    ]
    started = monotonic()
    try:
        process = subprocess.run(
            command, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        outcome, detail = "unverified", f"运行超时（{timeout_s} 秒）"
        try:
            cleanup = subprocess.run(
                ["docker", "rm", "-f", name], capture_output=True, timeout=10
            )
            if cleanup.returncode and b"No such container" not in cleanup.stderr:
                detail += "，容器清理失败"
        except (OSError, subprocess.TimeoutExpired):
            detail += "，容器清理未完成"
    except OSError as error:
        outcome, detail = "unverified", f"无法启动 Docker：{error}"
    else:
        if logs is not None:
            logs[side] = process.stdout + ("\n" + process.stderr if process.stderr else "")
        prefix = "PR_REGRESSION_PHASES "
        records = [line[len(prefix):] for line in process.stdout.splitlines() if line.startswith(prefix)]
        if len(records) == 1:
            try:
                phases = json.loads(records[0])
            except ValueError:
                phases = None
            if isinstance(phases, list):
                outcome, detail = _classify(phases, process.returncode, test)
                failure = _call_failure(phases, process.returncode, test.assertion_line)
            else:
                outcome, detail = "unverified", "pytest 阶段记录格式错误"
        else:
            detail = process.stderr.strip().splitlines()
            outcome, detail = "unverified", (
                f"缺少唯一的 pytest 阶段报告（退出码 {process.returncode}）"
                + (f"：{detail[-1]}" if detail else "")
            )
    if logs is not None and side not in logs:
        logs[side] = detail
    return RunResult(outcome=outcome, duration_ms=int((monotonic() - started) * 1000), detail=detail, failure=failure)


def run_pair(
    before_dir: Path, after_dir: Path, test: TestCase, *, image: str, timeout_s: int,
    logs: dict[str, str] | None = None,
) -> tuple[RunResult, RunResult]:
    """在两个独立容器运行同一份测试，按需分别保留两版日志。"""
    filename, separator, selector = test.node_id.partition("::")
    path = PurePosixPath(filename)
    if (
        not separator or not selector or path.is_absolute() or ".." in path.parts
        or path.suffix != ".py" or ":" in filename or "\\" in filename
        or path.as_posix() != filename
    ):
        raise ValueError("node_id must identify a test in a relative Python file")
    with TemporaryDirectory(prefix="pr-regression-") as directory:
        tests = Path(directory)
        tests.chmod(0o755)
        test_file = tests.joinpath(*path.parts)
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_bytes(test.source.encode("utf-8"))
        (tests / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        return (
            _run_version(before_dir.resolve(), tests, test, image, timeout_s, logs, "before"),
            _run_version(after_dir.resolve(), tests, test, image, timeout_s, logs, "after"),
        )
