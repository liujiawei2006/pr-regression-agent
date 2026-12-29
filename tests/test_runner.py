from pathlib import Path
import shutil

import pytest

from pr_regression.models import TestCase as Case
from pr_regression.runner import _classify, run_pair

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "empty_retrieval"
IMAGE = "pr-regression-test"
TEST_ID = "test_case.py::test_sample"
TARGET = "/tests/test_case.py"
docker_required = pytest.mark.skipif(shutil.which("docker") is None, reason="Docker unavailable")


def phase(name, outcome="passed", **extra):
    return {"phase": name, "outcome": outcome, **extra}


@pytest.mark.parametrize(
    ("phases", "exit_code", "expected"),
    [
        ([phase("setup"), phase("call"), phase("teardown")], 0, "pass"),
        ([phase("setup"), phase("call", "skipped"), phase("teardown")], 0, "unverified"),
        ([], 4, "unverified"),
        ([phase("setup"), phase("call")], 0, "unverified"),
        ([phase("setup"), phase("call", "failed", exception="AssertionError",
                               file=TARGET, line=2), phase("teardown")], 1,
         "target_assertion_failed"),
        ([phase("setup"), phase("call", "failed", exception="AssertionError",
                               file="/app/test_case.py", line=2), phase("teardown")], 1,
         "unverified"),
        ([phase("setup"), phase("call", "failed", exception="AssertionError",
                               file=TARGET, line=2), phase("teardown", "failed")], 1,
         "unverified"),
    ],
)
def test_classify(phases, exit_code, expected):
    case = Case(source="def test_sample():\n    assert False\n", node_id=TEST_ID, assertion_line=2)
    outcome, _ = _classify(phases, exit_code, case)
    assert outcome == expected


@pytest.mark.parametrize(("change", "comparison", "expected"), [
    ({}, "result == 3, result", "target_call_failed"),
    ({}, "result == 3", "target_call_failed"),
    ({}, "other == 3", "unverified"),
    ({"call_span": [2, 2, 26, 33], "callee": "build"}, "result == 3", "unverified"),
    ({"file": "/tests/test_case.py"}, "result == 3", "unverified"),
    ({"callee_file": "/lib/helper.py"}, "result == 3", "unverified"),
    ({"message_sha256": None}, "result == 3", "unverified"),
    ({"exception": "TypeError", "error_class": "builtins.TypeError"}, "result == 3", "unverified"),
])
def test_target_call_failure(change, comparison, expected):
    """验证断言消息不影响项目调用归因，嵌套调用及证据不符的异常仍待验证。"""
    source = f"def test_sample():\n    result = qs.aggregate(build())\n    assert {comparison}\n"
    test = Case(source=source, node_id=TEST_ID, assertion_line=3)
    call = phase("call", "failed", exception="AttributeError", error_class="builtins.AttributeError",
                 test_line=2, call_span=[2, 2, 13, 34], callee="aggregate", callee_file="/app/query.py",
                 file="/app/compiler.py", line=577, message_sha256="a" * 64)
    call.update(change)
    assert _classify([phase("setup"), call, phase("teardown")], 1, test)[0] == expected
    assert _classify([phase("setup"), call, phase("teardown", "failed")], 1, test)[0] == "unverified"


@docker_required
@pytest.mark.parametrize(
    ("after", "expected"),
    [
        ("after_regression", "target_assertion_failed"),
        ("after_unchanged", "pass"),
        ("after_missing_dependency", "unverified"),
    ],
)
def test_run_pair_sample(after, expected):
    source = (EXAMPLE / "test_empty_retrieval.py").read_text(encoding="utf-8")
    case = Case(
        source=source,
        node_id="test_case.py::test_empty_retrieval_explains_why_it_cannot_answer",
        assertion_line=5,
    )
    before, after = run_pair(EXAMPLE / "before", EXAMPLE / after, case, image=IMAGE, timeout_s=30)
    assert (before.outcome, after.outcome) == ("pass", expected)

@docker_required
@pytest.mark.parametrize(
    ("body", "node_id", "reason"),
    [
        ("import pytest; pytest.skip('skip')", TEST_ID, "skipped"),
        ("assert True", "test_case.py::test_missing", "未收集"),
        ("raise AssertionError('before target')", TEST_ID, "目标断言"),
        ("import time; time.sleep(60)", TEST_ID, "超时"),
    ],
)
def test_unverified_runs(body, node_id, reason):
    case = Case(
        source=f"def test_sample():\n    {body}\n    assert True\n",
        node_id=node_id,
        assertion_line=3,
    )
    results = run_pair(EXAMPLE / "before", EXAMPLE / "before", case, image=IMAGE, timeout_s=5)
    for result in results:
        assert result.outcome == "unverified"
        assert reason in result.detail



def test_same_test_bytes_and_timeout_cleanup(monkeypatch):
    import subprocess

    source = "def test_sample():\n    assert True\n"
    case = Case(source=source, node_id=TEST_ID, assertion_line=2)
    commands = []
    payloads = []

    def docker(command, **kwargs):
        commands.append(command)
        if command[1] == "rm":
            return subprocess.CompletedProcess(command, 0, b"", b"")
        mount = next(arg for arg in command if ",target=/tests," in arg)
        tests_dir = Path(mount.removeprefix("type=bind,source=").split(",target=", 1)[0])
        payloads.append((tests_dir / "test_case.py").read_bytes())
        if len(payloads) == 1:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(
            command, 0,
            'PR_REGRESSION_PHASES [{"phase":"setup","outcome":"passed"},'
            '{"phase":"call","outcome":"passed"},{"phase":"teardown","outcome":"passed"}]\n',
            "",
        )

    monkeypatch.setattr(subprocess, "run", docker)
    before, after = run_pair(
        EXAMPLE / "before", EXAMPLE / "after_unchanged", case, image=IMAGE, timeout_s=5
    )
    assert (before.outcome, after.outcome) == ("unverified", "pass")
    assert "超时" in before.detail
    assert payloads == [source.encode("utf-8")] * 2
    before_cmd, cleanup_cmd, after_cmd = commands
    before_name = before_cmd[before_cmd.index("--name") + 1]
    assert cleanup_cmd == ["docker", "rm", "-f", before_name]
    assert before_name != after_cmd[after_cmd.index("--name") + 1]
    assert f"type=bind,source={EXAMPLE / 'before'},target=/app,readonly" in before_cmd
    assert f"type=bind,source={EXAMPLE / 'after_unchanged'},target=/app,readonly" in after_cmd
