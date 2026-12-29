from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from pr_regression import agents, cli
from pr_regression.callers import RetrievalUse, retrieve_callers
from pr_regression.models import RunResult
from pr_regression.preflight import ExecutionContext
from pr_regression.report import Report
from pr_regression.source import RevisionPair


DIFF = """diff --git a/pkg/core.py b/pkg/core.py
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -2 +2 @@ def compute(value):
-    return value
+    return value or 1
"""
FINDING = dict(path="pkg/core.py", line=2, trigger="compute(0)", expected="0", suspected="1")
SCENARIO = dict(path="pkg/core.py", line=2, trigger="consume(0, True)", rationale="经过公开入口的条件判断",
                basis=dict(prior_state="开启转换", boundary_input="0", consumer="读取返回值", source_ids=[1]))
TEST = dict(source="def test_case():\n    assert True\n", node_id="test_case.py::test_case", assertion_line=2)
VARIANT = dict(scenario_id=1, expected="0", suspected="1",
               test=dict(TEST, source="def test_case():\n    assert 1 == 0\n"))


@pytest.fixture
def pair(tmp_path):
    """构造含别名调用、条件分支和同名旧版干扰文件的双版快照。"""
    before, after = tmp_path / "before", tmp_path / "after"
    for root in before, after:
        (root / "pkg").mkdir(parents=True)
    (before / "pkg/api.py").write_text("def previous(): return compute(0)\n")
    (after / "pkg/core.py").write_text("def compute(value):\n    return value or 1\n")
    (after / "pkg/api.py").write_text(
        "from .core import compute as calculate\n"
        "def consume(value, enabled):\n"
        "    if enabled:\n"
        "        return calculate(value)\n"
        "    return value\n")
    return RevisionPair("a" * 40, "b" * 40, before, after, DIFF)


def test_bounded_source_reads(pair, monkeypatch):
    """验证只打开三个生产文件，跳过测试和资料，且第 101 行不参与匹配。"""
    root = pair.after_dir
    for name in ("tests/api.py", "pkg/test_core.py", "pkg/caller_test.py", "reference/api.py",
                 "issues/caller.py", "answers/consumer.py", "evaluation/reference.py", "pkg/docs/consumer.py"):
        file = root / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("def hidden(): return compute(42)\n")
    for name in ("caller.py", "consumer.py", "extra.py"):
        (root / "pkg" / name).write_text("# blank\n" * 100 + "def hidden(): return compute(42)\n")
    opened = []
    original = Path.open

    def observe(file, *args, **kwargs):
        """记录检索实际打开的文件，以核对报告和磁盘读取边界。"""
        opened.append(file.relative_to(root).as_posix())
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    result = retrieve_callers(pair)
    assert opened == ["pkg/core.py", "pkg/api.py", "pkg/caller.py"]
    assert result.lines_read == {"pkg/core.py": 2, "pkg/api.py": 5, "pkg/caller.py": 100}
    item, = result.snippets
    assert (item.path, item.scope, item.symbol, item.branch_lines) == ("pkg/api.py", "consume", "compute", [3])
    assert (item.start_line, item.call_line, item.end_line) == (2, 4, 5)
    assert "calculate(value)" in item.code


def test_method_scope_and_truncated_source(pair):
    """验证没有 hunk 函数名时按变化行定位方法，并优先保留条件调用而忽略截断尾部。"""
    (pair.after_dir / "pkg/core.py").write_text("class Service:\n    def transform(self):\n        return 1\n")
    (pair.after_dir / "pkg/api.py").write_text(
        "def simple(obj): return obj.transform()\n"
        "def conditional(obj, flag):\n    if flag: return obj.transform()\n"
        + "\n" * 96 + "unfinished = (\n")
    diff = DIFF.replace("@@ -2 +2 @@ def compute(value):", "@@ -3 +3 @@")
    result = retrieve_callers(RevisionPair("a", "b", pair.before_dir, pair.after_dir, diff))
    item, = result.snippets
    assert (item.symbol, item.scope, item.call_line) == ("transform", "conditional", 3)


def test_changed_call_branch_is_not_a_caller(pair):
    """验证改动行引用的模块优先于无关文件，且下游分支与上游调用方向分开记录。"""
    for name in ("aaa", "abb", "abc"):
        (pair.after_dir / f"pkg/{name}.py").write_text("def other(): return 0\n")
    (pair.after_dir / "pkg/values.py").write_text(
        "def normalize_value(value):\n    if value is None: return 1\n    return value\n")
    diff = DIFF.replace("return value or 1", "return normalize_value(value)")
    data = retrieve_callers(RevisionPair("a", "b", pair.before_dir, pair.after_dir, diff))
    caller, downstream = data.snippets
    assert caller.kind == "caller" and downstream.kind == "callee_branch"
    assert downstream.path == "pkg/values.py" and downstream.symbol == "normalize_value"
    assert downstream.branch_lines == [2] and downstream.call_line is None


def test_ignored_diff_and_external_link(pair, monkeypatch):
    """验证测试文件变更不触发读取，且指向快照外的链接不能作为源码片段。"""
    ignored = DIFF.replace("pkg/core.py", "tests/test_core.py")
    assert not retrieve_callers(RevisionPair("a", "b", pair.before_dir, pair.after_dir, ignored)).lines_read
    # 模拟 Windows 联接解析到旧版目录，避免依赖创建符号链接的权限。
    original = Path.resolve

    def resolve(file, *args, **kwargs):
        """使目录检查观察到快照外的实际路径。"""
        if file == pair.after_dir / "pkg":
            return pair.before_dir / "pkg"
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    assert not retrieve_callers(pair).lines_read


@pytest.mark.parametrize("mode", ["single", "diff"])
def test_retrieval_requires_dual(mode):
    """验证非双阶段模式拒绝调用点检索开关。"""
    with pytest.raises(SystemExit):
        cli.main(["https://github.com/org/repo/pull/1", "--mode", mode, "--retrieve-callers"])


def test_no_exploration_no_reads(pair, monkeypatch):
    """验证开启检索但未进入探索时，不会提前读取任何源码。"""
    monkeypatch.setattr(cli, "CALLER_RETRIEVAL_ENABLED", True)
    monkeypatch.setattr(cli, "preflight", Mock(return_value=ExecutionContext()))
    monkeypatch.setattr(cli, "retrieve_callers", Mock())
    monkeypatch.setattr(cli, "review", Mock(return_value=[agents.Candidate(**FINDING)]))
    report = Report(url="local", mode="dual", image="test", retrieve_callers=True)
    cli.review_snapshot(pair, report, Mock(input_tokens=0, output_tokens=0, requests=[]))
    cli.retrieve_callers.assert_not_called()
    assert report.caller_retrieval is None


def _transport(monkeypatch, replies):
    """按顺序模拟模型 JSON 响应，通过真实客户端检查请求内容与计量。"""
    responses = [BytesIO(json.dumps({
        "choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }).encode()) for reply in replies]
    transport = Mock(side_effect=responses)
    monkeypatch.setattr(agents, "urlopen", transport)
    return transport


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("enabled", [False, True])
def test_retrieval_only_in_enumeration(pair, monkeypatch, empty, enabled):
    """验证旧脚本无法开启已关闭的检索，测试中恢复开关后各枚举分支仍共用一次检索。"""
    if enabled:
        monkeypatch.setattr(cli, "CALLER_RETRIEVAL_ENABLED", True)
    monkeypatch.setattr(cli, "preflight", Mock(return_value=ExecutionContext()))
    monkeypatch.setattr(cli, "retrieve_callers", Mock(wraps=retrieve_callers))
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    failed = RunResult(outcome="target_assertion_failed", duration_ms=1, detail="")
    enumeration = {"same_value": "原条件", "scenarios": [SCENARIO]}
    if not enabled:
        enumeration = {"scenarios": [{k: v for k, v in SCENARIO.items() if k != "basis"}]}
        if not empty:
            enumeration = {"same_value": "原条件", "scenarios": [SCENARIO["trigger"]]}
    variants = {"variants": [VARIANT]}
    if empty:
        replies = [{"candidates": []}, enumeration, variants]
        results = [(passed, failed)]
        indices = [2]
    else:
        # 第一条初测双通过，第二条直接确认，最后再对第二条做关联探索。
        replies = [{"candidates": [FINDING, dict(FINDING, line=3)]}, {"test": TEST}, {"test": TEST},
                   enumeration, variants, enumeration, variants]
        results = [(passed, passed), (passed, failed), (passed, failed), (passed, failed)]
        indices = [4, 6]
    transport = _transport(monkeypatch, replies)
    monkeypatch.setattr(cli, "run_pair", Mock(side_effect=results))
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    report = Report(url="local", mode="dual", image="test", retrieve_callers=True, explore_related=True)
    cli.review_snapshot(pair, report, model)
    payloads = [json.loads(c.args[0].data)["messages"] for c in transport.call_args_list]
    assert len(payloads) == len(replies)
    assert json.loads(payloads[0][1]["content"]) == {"diff": DIFF}
    for index, messages in enumerate(payloads, 1):
        assert ("calculate(value)" in messages[1]["content"]) == (enabled and index in indices)
        assert ("caller_snippets" in messages[0]["content"]) == (enabled and index in indices)
    assert report.input_tokens == 100 * len(replies) and report.output_tokens == 20 * len(replies)
    saved = Report.model_validate_json(report.model_dump_json())
    if not enabled:
        cli.retrieve_callers.assert_not_called()
        assert not saved.retrieve_callers and saved.caller_retrieval is None
        assert cli.run_pair.call_count == len(results)
        return
    cli.retrieve_callers.assert_called_once_with(pair)
    uses = saved.caller_retrieval.uses
    assert [use.request_index for use in uses] == indices
    assert [use.branch for use in uses] == (["empty_candidates"] if empty else ["both_pass", "related"])
    assert [use.candidate_index for use in uses] == ([None] if empty else [1, 2])
    for use in uses:
        assert use.added_input_bytes > 0 and use.source_ids == [1]
        assert (use.request_input_tokens, use.request_output_tokens) == (100, 20)
        assert use.scenario_basis[0].scenario_id == 1 and use.scenario_basis[0].rationale == SCENARIO["rationale"]
        assert use.scenario_basis[0].source_ids == [1]
        assert use.selected_ids == use.paired_result_ids == use.confirmed_ids == [1]


@pytest.mark.parametrize("budget_limited", [False, True])
def test_retrieval_fallback(pair, monkeypatch, budget_limited):
    """验证缺少匹配或预留额度不足时沿用原枚举，且不会增加模型请求。"""
    snippets = retrieve_callers(pair).snippets if budget_limited else []
    use = RetrievalUse(branch="empty_candidates", snippets=snippets)
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    if budget_limited:
        model.available_output = lambda messages: 1 if "caller_snippets" in messages[1]["content"] else 64000
    transport = _transport(monkeypatch, [{"scenarios": []}])
    assert agents.explore_empty_findings(pair, model, retrieval=use).scenarios == []
    assert transport.call_count == 1
    sent = json.loads(json.loads(transport.call_args.args[0].data)["messages"][1]["content"])
    assert "caller_snippets" not in sent and "combinations" not in sent
    assert use.skipped_reason and not use.source_ids and use.added_input_bytes == 0


def test_unprovided_source_id(pair, monkeypatch):
    """验证模型捏造片段编号时拒绝错误归因并保留请求计量。"""
    use = RetrievalUse(branch="empty_candidates", snippets=retrieve_callers(pair).snippets)
    bad = dict(SCENARIO, basis=dict(SCENARIO["basis"], source_ids=[3]))
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    _transport(monkeypatch, [{"scenarios": [bad]}])
    with pytest.raises(agents.ModelError, match="未提供"):
        agents.explore_empty_findings(pair, model, retrieval=use)
    assert use.request_index == 1 and not use.scenario_basis and model.input_tokens == 100


def test_budget_retains_higher_priority_caller(pair, monkeypatch):
    """验证预算仅够一个片段时先丢弃无分支的片段，实际请求编号与计费保持一致。"""
    (pair.after_dir / "pkg/consumer.py").write_text("def second(value): return compute(value)\n")
    use = RetrievalUse(branch="empty_candidates", snippets=retrieve_callers(pair).snippets)
    assert len(use.snippets) == 2
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    model.available_output = lambda messages: 1 if "def second(" in messages[1]["content"] else 64000
    transport = _transport(monkeypatch, [{"scenarios": [SCENARIO]}])
    agents.explore_empty_findings(pair, model, retrieval=use)
    messages = json.loads(transport.call_args.args[0].data)["messages"]
    sent = json.loads(messages[1]["content"])["caller_snippets"]
    assert list(sent) == ["1"] and sent["1"]["scope"] == "consume"
    assert use.source_ids == [1] and use.request_index == 1
    assert model.requests[0].usage.prompt_tokens == 100
