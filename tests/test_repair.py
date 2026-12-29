import ast
import hashlib
import json
import sqlite3
from unittest.mock import Mock

import pytest

from pr_regression import agents, cli
from pr_regression.models import RunResult
from pr_regression.preflight import ExecutionContext
from pr_regression.repair import propose_repair, replace_expected_numbers
from pr_regression.models import TestCase as Case
from pr_regression.report import Evidence
from pr_regression.runner import _call_failure


@pytest.mark.parametrize(("rhs", "proposed", "allowed"), [
    ("[(author.pk, 2)]", "[(author.pk, 1)]", True),
    ("[read(2), 2]", "[read(1), 1]", False),
    ("[rows[2], 2]", "[rows[1], 1]", False),
])
def test_expected_number_patch(rhs, proposed, allowed):
    """验证反馈修复仅替换预期值，禁止变更求值调用或下标。"""
    test = Case(source=f"def test_query():\n    assert 查询结果 == {rhs}\n",
                node_id="test_case.py::test_query", assertion_line=2)
    revised = replace_expected_numbers(test, proposed)
    assert bool(revised) is allowed
    if revised:
        assert revised.source == test.source.replace(rhs, proposed)
        assert revised.assertion_line == test.assertion_line


@pytest.fixture
def entry():
    """构造旧版通过、新版在目标查询处缺列的原始证据。"""
    return Evidence(
        path="db.py", line=1, trigger="查询子表", expected="返回一行", suspected="查询 child.id 缺列",
        test={"node_id": "test_case.py::test_query", "assertion_line": 3,
              "source": "def test_query():\n    rows = query()\n    assert rows == [1]\n"},
        before=RunResult(outcome="pass", detail="", duration_ms=1),
        after=RunResult(outcome="unverified", detail="call", duration_ms=1,
                        failure={"test_line": 2, "missing_column": "app_child.id",
                                 "error_class": "sqlite3.OperationalError"}),
    )


def test_query_repair(entry):
    """验证目标缺列触发断言、正常结果仍按原契约判断，其他异常向外传播。"""
    test = propose_repair(entry)
    assert test.source.splitlines()[test.assertion_line - 1].strip().startswith("assert ")
    namespace = {"query": lambda: [1]}
    exec(test.source, namespace)
    namespace["test_query"]()
    namespace["query"] = lambda: []
    with pytest.raises(AssertionError):
        namespace["test_query"]()
    for message, expected in [("no such column: app_child.id", AssertionError),
                              ("no such column: other.id", sqlite3.OperationalError),
                              ("database is locked", sqlite3.OperationalError)]:
        def query():
            """模拟同类异常的不同错误消息。"""
            raise sqlite3.OperationalError(message)

        namespace["query"] = query
        with pytest.raises(expected):
            namespace["test_query"]()


def test_repair_requires_specific_evidence(entry):
    """验证无关列、断言所在行、单版参数错误和触发所需参数均不修复。"""
    entry.suspected = "其他列 other.id"
    assert propose_repair(entry) is None
    entry.suspected = "缺列 child.id"
    entry.after.failure.test_line = 3
    assert propose_repair(entry) is None
    entry.test.source = entry.test.source.replace("query()", "query(limit=1)")
    entry.after.failure = type(entry.after.failure)(test_line=2, unexpected_keyword="limit")
    assert propose_repair(entry) is None
    entry.before = entry.after
    entry.trigger = "指定 limit 参数"
    assert propose_repair(entry) is None


def test_call_failure_requires_complete_phases():
    """验证只有完整调用失败能进入修复，旧探针、清理失败和异常退出均跳过。"""
    call = {"phase": "call", "outcome": "failed", "exception": "TypeError",
            "test_line": 4, "unexpected_keyword": "extra"}
    phases = [{"phase": "setup", "outcome": "passed"}, call, {"phase": "teardown", "outcome": "passed"}]
    assert _call_failure(phases, 1).unexpected_keyword == "extra"
    assert _call_failure(phases, 2) is None
    assert _call_failure(phases[:-1], 1) is None
    phases[-1]["outcome"] = "failed"
    assert _call_failure(phases, 1) is None
    phases[-1]["outcome"] = "passed"
    del call["test_line"]
    assert _call_failure(phases, 1) is None


@pytest.fixture
def assertion_entry(entry):
    """构造退出隔离后读取关闭流的预测及对应的目标行异常证据。"""
    entry.test.source = "def test_query():\n    err = stream\n    assert err.getvalue() == b'done\\n'\n"
    entry.suspected = "退出后 err.getvalue() 抛出 ValueError: I/O operation on closed file。"
    call = {"phase": "call", "outcome": "failed", "exception": "ValueError", "test_line": 3,
            "error_class": "builtins.ValueError",
            "message_sha256": hashlib.sha256(b"I/O operation on closed file.").hexdigest()}
    phases = [{"phase": "setup", "outcome": "passed"}, call, {"phase": "teardown", "outcome": "passed"}]
    entry.after.failure = _call_failure(phases, 1, 3)
    return entry


def test_assertion_repair_preserves_comparison(assertion_entry):
    """验证原调用只执行一次，正常返回仍比较原值，仅精确预测的异常触发目标断言。"""
    test = propose_repair(assertion_entry)
    stream = Mock()
    namespace = {"stream": stream}
    exec(test.source, namespace)
    stream.getvalue.return_value = b"done\n"
    namespace["test_query"]()
    stream.getvalue.assert_called_once_with()
    stream.getvalue.return_value = b"wrong"
    with pytest.raises(AssertionError, match="返回值与原预期不符"):
        namespace["test_query"]()
    stream.getvalue.side_effect = ValueError("I/O operation on closed file.")
    with pytest.raises(AssertionError) as exc:
        namespace["test_query"]()
    assert exc.traceback[-1].lineno + 1 == test.assertion_line
    assert str(exc.value) == "err.getvalue() raised ValueError: I/O operation on closed file."
    for error in (ValueError("other"), RuntimeError("I/O operation on closed file."),
                  UnicodeError("I/O operation on closed file.")):
        stream.getvalue.side_effect = error
        with pytest.raises(type(error)) as raised:
            namespace["test_query"]()
        assert raised.value is error


@pytest.mark.parametrize("prediction", [
    "err.getvalue() 抛出 ValueError",
    "err.getvalue() 抛出 TypeError: I/O operation on closed file.",
    "err.getvalue() 抛出 ValueError: wrong message",
    "err.getvalue() 不会抛出 ValueError: I/O operation on closed file.",
    "err.getvalue(1) 抛出 ValueError: I/O operation on closed file.",
    "out.getvalue() 抛出 ValueError: I/O operation on closed file.",
    "err.getvalue() 成功，但 out.getvalue() 抛出 ValueError: I/O operation on closed file.",
    "err.getvalue() 返回空值。其他操作抛出 ValueError: I/O operation on closed file.",
])
def test_assertion_repair_requires_prediction(assertion_entry, prediction):
    """验证预测缺失、对象错误或异常不符均不构造补丁。"""
    assertion_entry.suspected = prediction
    assert propose_repair(assertion_entry) is None


def test_assertion_repair_requires_isolated_call(assertion_entry):
    """验证旧版未通过、诊断缺失或断言含多次调用时停止修复。"""
    assertion_entry.before.outcome = "unverified"
    assert propose_repair(assertion_entry) is None
    assertion_entry.before.outcome = "pass"
    assertion_entry.after.failure.message_sha256 = None
    assert propose_repair(assertion_entry) is None
    assertion_entry.after.failure.message_sha256 = hashlib.sha256(b"I/O operation on closed file.").hexdigest()
    original = assertion_entry.test.source
    assertion_entry.test.source = original.replace("assert ", "other(); assert ")
    assert propose_repair(assertion_entry) is None
    assertion_entry.test.source = original.replace("getvalue()", "getvalue(read())")
    assert propose_repair(assertion_entry) is None


@pytest.mark.parametrize("outcome", ["target_assertion_failed", "unverified", "pass"])
def test_assertion_repair_round_trip(assertion_entry, monkeypatch, tmp_path, outcome):
    """验证断言修复只审核一次、执行两组，并在报告中保留原始及修复证据。"""
    candidate = agents.Candidate(**assertion_entry.model_dump())
    monkeypatch.setattr(cli, "preflight", Mock(return_value=ExecutionContext()))
    monkeypatch.setattr(cli, "review", Mock(return_value=[candidate]))
    pair = cli.RevisionPair("a" * 40, "b" * 40, tmp_path, tmp_path, "patch")
    report = cli.Report(url="local", image="test", mode="dual", repair_tests=True, explore_related=True)
    model = Mock(input_tokens=0, output_tokens=0, requests=[])
    model.complete.return_value = agents.RepairDecision(apply=True, reason="关闭流症状与预测匹配")
    calls = []

    def run_pair(before_dir, after_dir, test, *, image, timeout_s, logs):
        """模拟两次容器执行，并为每次执行写入可区分的两版日志。"""
        calls.append(test.source)
        logs.update(before=f"local-before-{len(calls)}", after=f"local-after-{len(calls)}")
        if len(calls) == 1:
            return assertion_entry.before, assertion_entry.after
        return assertion_entry.before, RunResult(outcome=outcome, detail="retry", duration_ms=1)

    monkeypatch.setattr(cli, "run_pair", run_pair)
    cli.review_snapshot(pair, report, model)
    model.complete.assert_called_once()
    assert "local-after-1" not in model.complete.call_args.args[0][-1]["content"]
    result, = json.loads(report.model_dump_json())["candidates"]
    initial = result["initial_attempt"]
    assert calls == [candidate.test.source, result["test"]["source"]]
    assert initial["validation"]["executed_source"] == calls[0] != calls[1]
    assert result["validation"]["executed_source"] == calls[1]
    assert initial["after"]["failure"] == assertion_entry.after.failure.model_dump()
    assert initial["execution_logs"] == {"before": "local-before-1", "after": "local-after-1"}
    assert result["execution_logs"] == {"before": "local-before-2", "after": "local-after-2"}
    assert result["repair_decision"] == model.complete.return_value.model_dump()
    assert result["status"] == {"pass": "本次未发现", "unverified": "待验证",
                                "target_assertion_failed": "已复现"}[outcome]


@pytest.fixture
def assignment_entry(entry):
    """模拟同一行多个调用中最外层项目调用失败，候选没有预测异常消息。"""
    entry.test.source = "def test_query():\n    rows = query(build())\n    assert rows == [1]\n"
    entry.suspected = "计数可能有误"
    call = {"phase": "call", "outcome": "failed", "exception": "AttributeError",
            "test_line": 2, "error_class": "builtins.AttributeError",
            "message_sha256": hashlib.sha256(b"observed").hexdigest(),
            "call_span": [2, 2, 11, 25], "callee": "query", "callee_file": "/app/db.py",
            "file": "/app/db.py", "line": 2}
    phases = [{"phase": "setup", "outcome": "passed"}, call, {"phase": "teardown", "outcome": "passed"}]
    entry.after.failure = _call_failure(phases, 1, 3)
    return entry, phases


@pytest.mark.parametrize("change", [
    {"call_span": [2, 2, 17, 24], "callee": "build"}, {"call_span": None},
    {"call_span": [2, 2, 17, 24]}, {"callee_file": "/tests/test_case.py"},
    {"file": "/usr/lib/db.py"}, {"file": "/app/../lib/db.py"}, {"callee": "helper"},
])
def test_assignment_requires_project_outer_call(assignment_entry, change):
    """验证参数构造、未知位置、环境异常和辅助调用均不进入审核。"""
    entry, phases = assignment_entry
    phases[1].update(change)
    entry.after.failure = _call_failure(phases, 1, 3)
    assert propose_repair(entry) is None


@pytest.mark.parametrize("body", [
    "query(build())\n    rows = [1]", "data = query(build())", "rows = query(build())\n    setup()",
    "rows = query(build())\n    rows = [1]", "rows = query(query())", "rows = query(build()); setup()",
])
def test_assignment_requires_adjacent_result(assignment_entry, body):
    """验证数据准备、非依赖变量、插入操作和同名嵌套调用均跳过。"""
    entry, _ = assignment_entry
    entry.test.source = f"def test_query():\n    {body}\n    assert rows == [1]\n"
    entry.test.assertion_line = entry.test.source.count("\n")
    call = next(node for node in ast.walk(ast.parse(entry.test.source)) if isinstance(node, ast.Call))
    entry.after.failure.project_call.span = (2, 2, call.col_offset, call.end_col_offset)
    assert propose_repair(entry) is None


def test_assignment_exact_exception(assignment_entry):
    """验证成功时保留比较，失败时仅同一项目位置的精确异常能触发目标断言。"""
    entry, _ = assignment_entry
    test = propose_repair(entry)
    scope = {"build": Mock(), "error": None, "value": [1]}
    exec(compile("def query(arg):\n    if error: raise error\n    return value", "/app/db.py", "exec"), scope)
    exec(test.source, scope)
    scope["test_query"]()
    scope["build"].assert_called_once()
    scope["value"] = []
    with pytest.raises(AssertionError, match="返回值"):
        scope["test_query"]()
    scope["error"] = AttributeError("observed")
    with pytest.raises(AssertionError, match="query raised") as caught:
        scope["test_query"]()
    assert caught.traceback[-1].lineno + 1 == test.assertion_line
    for error in [AttributeError("different"), ValueError("observed"), type("Sub", (AttributeError,), {})("observed")]:
        scope["error"] = error
        with pytest.raises(type(error)):
            scope["test_query"]()
    scope["build"].side_effect = AttributeError("observed")
    with pytest.raises(AttributeError):
        scope["test_query"]()
    entry.before.outcome = "unverified"
    assert propose_repair(entry) is None


@pytest.mark.parametrize("related", [True, False])
@pytest.mark.parametrize("review", ["approve", "reject", "insufficient", "budget", "disabled"])
def test_variant_repair(assignment_entry, monkeypatch, tmp_path, related, review):
    """验证两条探索分支按变体自身预测审核，最多重跑一次且修复证据不重复计数。"""
    entry, _ = assignment_entry
    original = entry.test.model_copy(update={"source": "def test_query():\n    assert True\n", "assertion_line": 2})
    monkeypatch.setattr(cli, "preflight", Mock(return_value=ExecutionContext()))
    candidate = agents.Candidate(**entry.model_dump()).model_copy(update={"test": original})
    monkeypatch.setattr(cli, "review", Mock(return_value=[candidate]))
    monkeypatch.setattr(cli, "enumerate_scenarios", Mock(return_value=agents.Exploration(
        same_value="相同", scenarios=["变体条件"])))
    variant = agents.Variant(scenario_id=1, expected="返回 [1]", suspected="query 可能抛出异常", test=entry.test)
    monkeypatch.setattr(cli, "generate_variants", Mock(return_value=agents.Variants(variants=[variant])))
    failed = RunResult(outcome="target_assertion_failed", duration_ms=1, detail="")
    results = [(entry.before, failed if related else entry.before), (entry.before, entry.after), (entry.before, failed)]

    def run_pair(*args, logs=None, **kwargs):
        """按执行顺序提供容器结果及可区分的双版日志。"""
        if logs is not None:
            logs.update(before=f"before-{len(results)}", after=f"after-{len(results)}")
        return results.pop(0)

    monkeypatch.setattr(cli, "run_pair", run_pair)
    model = Mock(input_tokens=10, output_tokens=2, requests=[])
    model.complete.return_value = agents.CallReview(
        apply=review != "reject", reason="审核说明", valid_public_api=True, justified_expectation=True,
        internal_failure=True, related_to_diff=review != "insufficient", preserves_intent=True)
    if review == "budget":
        model.complete.side_effect = agents.ModelError("预算不足")
    report = cli.Report(url="local", image="test", mode="dual", repair_tests=review != "disabled",
                        explore_related=True)
    cli.review_snapshot(cli.RevisionPair("a" * 40, "b" * 40, tmp_path, tmp_path, "patch"), report, model)
    cli.enumerate_scenarios.assert_called_once()
    assert model.complete.call_count == int(review != "disabled")
    assert len(results) == int(review != "approve")
    case, = report.candidates[0].variant_attempts
    assert (case.expected, case.suspected) == (variant.expected, variant.suspected)
    if review != "disabled":
        sent = json.loads(model.complete.call_args.args[0][-1]["content"])["candidate"]
        assert (sent["expected"], sent["suspected"]) == (variant.expected, variant.suspected)
    assert report.confirmation_counts == {"首次执行直接确认": int(related), "执行反馈修复后确认": int(review == "approve")}
    if review == "approve":
        assert case.initial_attempt.test == entry.test
        assert (case.initial_attempt.expected, case.initial_attempt.suspected) == (variant.expected, variant.suspected)
        assert case.initial_attempt.execution_logs["after"] == "after-2"
        assert case.execution_logs["before"] == "before-1"
        assert case.initial_attempt.proposed_test == case.test
        assert "after-2" not in str(model.complete.call_args)
    else:
        assert case.status == "待验证"
        if review == "budget":
            assert case.retry_error == "预算不足"
        elif review != "disabled":
            assert not case.repair_decision.apply
