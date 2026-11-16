import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from .models import Outcome, RunResult, TestCase


def _classify(phases: list, exit_code: int, test: TestCase) -> tuple[Outcome, str]:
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
    return "unverified", f"call: {call.get('outcome')}，未确认目标断言失败"


def _run_version(
    source: Path, tests: Path, test: TestCase, image: str, timeout_s: int
) -> RunResult:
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
        prefix = "PR_REGRESSION_PHASES "
        records = [line[len(prefix):] for line in process.stdout.splitlines() if line.startswith(prefix)]
        if len(records) == 1:
            try:
                phases = json.loads(records[0])
            except ValueError:
                phases = None
            if isinstance(phases, list):
                outcome, detail = _classify(phases, process.returncode, test)
            else:
                outcome, detail = "unverified", "pytest 阶段记录格式错误"
        else:
            detail = process.stderr.strip().splitlines()
            outcome, detail = "unverified", (
                f"缺少唯一的 pytest 阶段报告（退出码 {process.returncode}）"
                + (f"：{detail[-1]}" if detail else "")
            )
    return RunResult(outcome=outcome, duration_ms=int((monotonic() - started) * 1000), detail=detail)


def run_pair(
    before_dir: Path, after_dir: Path, test: TestCase, *, image: str, timeout_s: int
) -> tuple[RunResult, RunResult]:
    """Run the same test against two snapshots in separate containers."""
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
            _run_version(before_dir.resolve(), tests, test, image, timeout_s),
            _run_version(after_dir.resolve(), tests, test, image, timeout_s),
        )
