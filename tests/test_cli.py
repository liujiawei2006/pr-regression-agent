import ast
import json
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from pr_regression import agents, cli, source
from pr_regression.models import RunResult
from pr_regression.parameter_positions import PositionTargets
from pr_regression.preflight import ExecutionContext, RuntimeInfo
from pr_regression.repair import ExpectationReview
from pr_regression.source import PullRequest, RevisionPair, SourceError


TEST = {"source": "def test_value():\n    assert True\n", "node_id": "test_case.py::test_value", "assertion_line": 2}
FINDING = {"path": "qa.py", "line": 7, "trigger": "空结果", "expected": "提示资料不足", "suspected": "提示消失"}
PREDICTION = {"expected": "返回 3", "suspected": "计数可能变为 2"}
PUBLIC_SCENARIO = {"path": "qa.py", "line": 7, "trigger": "空结果", "rationale": "检验空结果分支的提示"}


@pytest.mark.parametrize("configuration", ["off", "enabled", "unknown"])
def test_parameter_position_experiment(app, configuration):
    """验证开关仅追加受审核的参数变体并保留原始证据，非法编号不影响常规结果。"""
    model, run = app
    source = (
        "def test_value():\n"
        "    下标 = Count('id', filter=Q())\n"
        "    total = Sum(下标)\n"
        "    unsafe = Sum(下标, **extra)\n"
        "    assert total == 3\n"
    )
    test = {**TEST, "source": source, "assertion_line": 5}
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    failed = RunResult(outcome="target_assertion_failed", duration_ms=1, detail="")
    cli.run_pair.side_effect = [(passed, passed), (passed, failed)]
    model.complete.side_effect = [
        agents.Findings(candidates=[agents.Candidate(**FINDING, test=TEST)]),
        agents.Verification(test=test),
        agents.Exploration(same_value="", scenarios=[]),
        PositionTargets(targets=[dict(call_id=3 if configuration != "unknown" else 99, reason="Sum 支持过滤参数")]),
    ]
    flags = ["--enumerate-parameter-positions"] if configuration != "off" else []
    report = run("--mode", "dual", *flags)
    assert report["enumerate_parameter_positions"] == bool(flags)
    assert report["candidates"][0]["test"] == test
    assert report["status"] == ("已复现" if configuration == "enabled" else "本次未发现")
    if configuration == "off":
        assert report["parameter_position_trials"] == []
        assert model.complete.call_count == 3 and cli.run_pair.call_count == 1
        return
    payload = json.loads(model.complete.call_args.args[0][-1]["content"])
    assert payload["calls"]["3"]["call"] == "Sum(下标)"
    assert "Sum(下标, **extra)" not in [call["call"] for call in payload["calls"].values()]
    trial, = report["parameter_position_trials"]
    assert trial["original_test"] == test
    if configuration == "unknown":
        assert trial["error"] and not trial["variants"] and cli.run_pair.call_count == 1
        return
    variant, = trial["variants"]
    assert cli.run_pair.call_count == 2 and variant["status"] == "已复现"
    original = ast.parse(source.replace("Count('id', filter=Q())", "Count('id')").replace(
        "total = Sum(下标)", "total = Sum(下标, filter=Q())"))
    assert ast.dump(ast.parse(variant["test"]["source"])) == ast.dump(original)
    assert variant["test"]["assertion_line"] == next(
        n.lineno for n in ast.walk(ast.parse(variant["test"]["source"])) if isinstance(n, ast.Assert))


@pytest.fixture
def app(monkeypatch, tmp_path):
    """注入固定提交和假依赖，使 CLI 用例能检查报告和调用次数。"""
    pr = PullRequest("owner", "repo", 1, "b" * 40, "c" * 40)
    pair = RevisionPair("a" * 40, pr.head_sha, tmp_path, tmp_path, "patch")
    model = Mock(input_tokens=10, output_tokens=5, requests=[], max_output_tokens=4096)
    model.available_output.return_value = 64000
    monkeypatch.setattr(cli, "read_pr", Mock(return_value=pr))
    monkeypatch.setattr(cli, "checkout_pr", Mock(return_value=pair))
    monkeypatch.setattr(cli.ModelClient, "from_env", Mock(return_value=model))
    runtime = RuntimeInfo(python="3.11.18", pytest="8.4.2", import_roots=["/app", "/tests"],
                          repository_tests="/app/tests", dependencies={"asgiref": "3.10.0"},
                          warnings=["仅供报告"], errors=[])
    monkeypatch.setattr(cli, "preflight", Mock(return_value=ExecutionContext(before=runtime, after=runtime)))
    monkeypatch.setattr(cli, "run_pair", Mock())
    monkeypatch.setattr(agents, "read_context", Mock(return_value="source text"))

    def run(*args):
        """通过正式入口运行一次并读取写出的 JSON。"""
        path = tmp_path / "report.json"
        assert cli.main(["https://github.com/owner/repo/pull/1", "--output", str(path), *args]) == 0
        return json.loads(path.read_text(encoding="utf-8"))

    return model, run


@pytest.mark.parametrize(("outcome", "status"), [
    ("target_assertion_failed", "已复现"), ("pass", "本次未发现"), ("unverified", "待验证"),
])
def test_single_evidence(app, capsys, outcome, status):
    """验证单会话收到 diff 和双版运行环境，报告保留诊断信息与执行证据。"""
    model, run = app
    model.complete.return_value = agents.Findings(candidates=[agents.Candidate(**FINDING, test=TEST)])
    cli.run_pair.return_value = (
        RunResult(outcome="pass", duration_ms=1, detail=""),
        RunResult(outcome=outcome, duration_ms=2, detail="detail"),
    )
    report = run("--mode", "single")
    assert status in capsys.readouterr().out
    assert report["status"] == status
    assert (report["before_sha"], report["after_sha"]) == ("a" * 40, "c" * 40)
    entry, = report["candidates"]
    assert {key: entry[key] for key in FINDING} == FINDING
    assert entry["test"] == TEST
    assert (entry["before"]["outcome"], entry["after"]["outcome"]) == ("pass", outcome)
    assert report["input_tokens"] == 10 and report["output_tokens"] == 5
    model.complete.assert_called_once()
    payload = json.loads(model.complete.call_args.args[0][-1]["content"])
    assert payload == {"diff": "patch", "execution_context": cli.preflight.return_value.test_input()}
    assert report["execution_context"]["before"]["warnings"] == ["仅供报告"]
    assert "warnings" not in payload["execution_context"]["before"]
    agents.read_context.assert_not_called()
    assert cli.run_pair.call_args.kwargs["timeout_s"] == 30


@pytest.mark.parametrize("mode", ["single", "dual"])
def test_preflight_stops_before_model(app, mode):
    """验证任一版本缺少依赖时保留 SHA 和失败原因，且不会请求模型或执行生成测试。"""
    model, run = app
    cli.preflight.return_value = ExecutionContext(errors=["新版：缺少依赖 asgiref"])
    report = run("--mode", mode, "--image", "local:check")
    pair = cli.checkout_pr.return_value
    cli.preflight.assert_called_once_with(pair.before_dir, pair.after_dir, image="local:check")
    assert (report["before_sha"], report["after_sha"]) == (pair.before_sha, pair.after_sha)
    assert report["status"] == "待验证" and "新版：缺少依赖 asgiref" in report["reason"]
    assert report["execution_context"]["errors"] == ["新版：缺少依赖 asgiref"]
    assert report["input_tokens"] == report["output_tokens"] == 0
    assert report["requests"] == report["candidates"] == []
    model.complete.assert_not_called()
    cli.run_pair.assert_not_called()


@pytest.mark.parametrize("mode", ["diff", "single", "dual"])
def test_cli_rejects_source_read(app, mode):
    """验证正式模式拒绝模型的源码读取请求。"""
    model, run = app
    model.complete.return_value = agents.ReadExcerpt(path="qa.py", revision="after", start_line=42)
    report = run("--mode", mode)
    assert report["status"] == "待验证"
    assert "不支持的请求" in report["reason"]
    agents.read_context.assert_not_called()
    cli.run_pair.assert_not_called()


@pytest.mark.parametrize(("body", "correctable"), [
    ("    assert True", True),
    ("    assert True\n    assert False", False),
    ("    def helper():\n        assert True", False),
])
def test_single_wrong_assertion_line(app, body, correctable):
    """验证错标行号只在目标函数直接包含唯一断言时修正并记录。"""
    model, run = app
    test = dict(TEST, source=f"def test_value():\n{body}\n", assertion_line=9)
    model.complete.return_value = agents.Findings(candidates=[dict(FINDING, test=test)])
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    entry, = run("--mode", "single")["candidates"]
    if correctable:
        assert entry["test"]["assertion_line"] == cli.run_pair.call_args.args[2].assertion_line == 2
    else:
        assert entry["status"] == "待验证"
        cli.run_pair.assert_not_called()


@pytest.mark.parametrize(("findings", "status"), [([], "本次未发现"), ([FINDING], "待验证")])
def test_diff_only(app, findings, status):
    """验证纯 diff 模式跳过环境预检，只报告候选并按结果汇总。"""
    model, run = app
    model.complete.return_value = agents.Findings(candidates=findings)
    assert run("--mode", "diff")["status"] == status
    cli.preflight.assert_not_called()
    agents.read_context.assert_not_called()
    cli.run_pair.assert_not_called()


def test_dual_mixed(app):
    """验证逐条生成用例后只对双通过候选重试，且每次请求仅包含当前候选。"""
    model, run = app
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING, dict(FINDING, line=9)]),
        agents.Verification(test=TEST),
        agents.Verification(test=None),
        agents.Exploration(same_value="普通调用", scenarios=[]),
    ]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    report = run()
    assert report["mode"] == "dual"
    assert report["status"] == "待验证"
    assert [c["status"] for c in report["candidates"]] == ["本次未发现", "待验证"]
    first, second, third, retry = model.complete.call_args_list
    assert first.args[0][0] != second.args[0][0]
    assert json.loads(first.args[0][1]["content"]) == {"diff": "patch"}
    cli.preflight.assert_called_once()
    shared = {"diff": "patch", "execution_context": cli.preflight.return_value.test_input()}
    assert json.loads(second.args[0][1]["content"]) == {**shared, "candidate": FINDING}
    assert json.loads(third.args[0][1]["content"]) == {**shared, "candidate": dict(FINDING, line=9)}
    assert all(len(call.args[0]) == 2 for call in (first, second, third))
    assert first.args[1].json_schema() == agents.Findings.model_json_schema()
    assert second.args[1].json_schema() == agents.Verification.model_json_schema()
    assert json.loads(retry.args[0][1]["content"])["test"] == TEST
    agents.read_context.assert_not_called()
    cli.run_pair.assert_called_once()


@pytest.mark.parametrize("outcome", ["target_assertion_failed", "pass", "unverified"])
def test_dual_directed_retry(app, outcome):
    """验证双通过后使用变体预测并在初始证据中保留原预测。"""
    model, run = app
    changed = dict(TEST, source="def test_value():\n    assert 2 == 3\n")
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING]), agents.Verification(test=TEST),
        agents.Exploration(same_value="原调用绑定了实例", scenarios=["改用合法非绑定调用"]),
        agents.Variants(variants=[{"scenario_id": 1, **PREDICTION, "test": changed}]),
    ]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.side_effect = [(passed, passed), (passed, RunResult(outcome=outcome, duration_ms=2, detail=""))]
    report = run()
    entry, = report["candidates"]
    assert report["status"] == {"pass": "本次未发现", "unverified": "待验证",
                                "target_assertion_failed": "已复现"}[outcome]
    assert entry["test"] == changed and entry["after"]["outcome"] == outcome
    for key, value in PREDICTION.items():
        assert entry[key] == entry["variant_attempts"][0][key] == value
        assert entry["initial_attempt"][key] == FINDING[key]
    assert entry["initial_attempt"]["test"] == TEST
    assert entry["initial_attempt"]["after"]["outcome"] == "pass"
    assert entry["initial_attempt"]["initial_attempt"] is None
    assert entry["refinement"]["same_value"] == "原调用绑定了实例"
    assert cli.run_pair.call_count == 2 and model.complete.call_count == 4
    sent = model.complete.call_args_list[2].args[0]
    assert len(sent) == 2
    variant_input = json.loads(model.complete.call_args_list[3].args[0][1]["content"])
    assert variant_input["execution_context"] == cli.preflight.return_value.test_input()
    assert json.loads(sent[1]["content"]) == {
        "diff": "patch", "candidate": FINDING, "test": TEST,
        "before": passed.model_dump(), "after": passed.model_dump()}
    agents.read_context.assert_not_called()


@pytest.mark.parametrize("field", ["expected", "suspected"])
@pytest.mark.parametrize("value", [None, "", "  \n"])
def test_variant_requires_prediction(field, value):
    """验证变体缺少预测或仅提供空白时拒绝该批回复，避免回退到初始预测。"""
    variant = {"scenario_id": 1, **PREDICTION, "test": TEST}
    if value is None:
        del variant[field]
    else:
        variant[field] = value
    with pytest.raises(ValidationError) as error:
        agents.Variants.model_validate_json(json.dumps({"variants": [variant]}))
    assert error.value.errors()[0]["loc"] == ("variants", 0, field)


@pytest.mark.parametrize("reply", ["null", "same", "error"])
def test_dual_retry_without_execution(app, reply):
    """验证未找到反例时保存分析，且没有新用例时保留首次证据。"""
    model, run = app
    replies = [agents.Findings(candidates=[FINDING]), agents.Verification(test=TEST)]
    if reply == "error":
        replies.append(agents.ModelError("预算不足"))
    else:
        replies.append(agents.Exploration(same_value="分析", scenarios=[] if reply == "null" else ["变体"]))
        if reply == "same":
            replies.append(agents.Variants(variants=[{"scenario_id": 1, **PREDICTION, "test": TEST}]))
    model.complete.side_effect = replies
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    entry, = run()["candidates"]
    assert entry["test"] == TEST and entry["initial_attempt"] is None
    assert entry["status"] == "本次未发现"
    assert bool(entry["retry_error"]) == (reply != "null")
    if reply == "null":
        assert entry["refinement"]["changed_condition"] == "尚未找到反例"
    assert model.complete.call_count == len(replies)
    cli.run_pair.assert_called_once()


@pytest.mark.parametrize(("before", "after"), [
    ("pass", "target_assertion_failed"), ("pass", "unverified"), ("unverified", "pass"),
    ("target_assertion_failed", "pass"),
])
def test_dual_does_not_retry_other_results(app, before, after):
    """验证已复现、环境故障和旧版失败均不触发定向重试。"""
    model, run = app
    model.complete.side_effect = [agents.Findings(candidates=[FINDING]), agents.Verification(test=TEST)]
    cli.run_pair.return_value = tuple(RunResult(outcome=value, duration_ms=1, detail="") for value in (before, after))
    run()
    assert model.complete.call_count == 2
    cli.run_pair.assert_called_once()


def test_old_evidence_defaults():
    """验证新增重试字段允许旧报告按原状态加载。"""
    from pr_regression.report import Evidence

    entry = Evidence.model_validate(dict(FINDING, test=TEST, status="本次未发现"))
    assert entry.initial_attempt is None and entry.refinement is None and entry.retry_error == ""


def test_refinement_format_failure_is_not_retried(monkeypatch, tmp_path):
    """验证定向重试格式错误只请求一次，并记录实际 Token 用量。"""
    pair = RevisionPair("a", "b", tmp_path, tmp_path, "patch")
    client = agents.ModelClient("https://model.example", "fixture", "", 64000)
    transport = Mock(return_value=BytesIO(json.dumps({
        "choices": [{"message": {"content": " "}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
    }).encode()))
    monkeypatch.setattr(agents, "urlopen", transport)
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    with pytest.raises(agents.ReplyFormatError):
        agents.enumerate_scenarios(pair, agents.Candidate(**FINDING, test=TEST), passed, passed, client)
    transport.assert_called_once()
    assert (client.input_tokens, client.output_tokens) == (20, 5)
    assert client.requests[0].validation_error == "empty_content"


def test_changed_head(app, capsys):
    """验证 head 移动时保留 API 元数据并停止审查和执行。"""
    model, run = app
    cli.checkout_pr.side_effect = SourceError("PR head changed")
    report = run()
    assert report["status"] == "待验证" and "待验证" in capsys.readouterr().out
    assert report["reason"] == "PR head changed" and report["pr"]["head_sha"] == "c" * 40
    assert report["before_sha"] is None and report["after_sha"] is None
    model.complete.assert_not_called()
    cli.run_pair.assert_not_called()


def test_budget_exhaustion(monkeypatch):
    """验证预算不足时停止请求，保留同一客户端已有的输入和输出计量。"""
    client = agents.ModelClient("https://model.example/chat/completions", "fixture", "", 120, 60, 30)
    transport = Mock()
    monkeypatch.setattr(agents, "urlopen", transport)
    with pytest.raises(agents.ModelError, match="预算"):
        client.complete([{"role": "user", "content": "diff"}], agents.TypeAdapter(agents.Findings))
    transport.assert_not_called()
    assert (client.input_tokens, client.output_tokens) == (60, 30)


@pytest.mark.parametrize("valid_retry", [True, False])
def test_model_format_retry(app, monkeypatch, valid_retry):
    """验证格式重试保留每次请求的实际参数、结束原因与独立用量。"""
    _, run = app
    endpoint = "https://api.deepseek.com/chat/completions" if valid_retry else "https://model.example/chat/completions"
    client = agents.ModelClient(endpoint, "deepseek-flash", "", 64000)
    monkeypatch.setattr(cli.ModelClient, "from_env", Mock(return_value=client))
    replies = ["[]", '{"candidates":[]}' if valid_retry else "[]"]
    transport = Mock(side_effect=[
        BytesIO(json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": reason}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 5}}).encode())
        for reply, reason in zip(replies, ["length", "stop"])
    ])
    monkeypatch.setattr(agents, "urlopen", transport)
    report = run("--mode", "single")
    assert transport.call_count == 2
    assert [r["finish_reason"] for r in report["requests"]] == ["length", "stop"]
    assert report["requests"][0]["validation_error"] == "schema_mismatch"
    assert report["requests"][0]["invalid_fields"] == ["$"]
    for request, call in zip(report["requests"], transport.call_args_list):
        sent = json.loads(call.args[0].data)
        assert request["max_tokens"] == sent["max_tokens"]
        assert request["model"] == sent["model"]
        assert request["thinking"] == sent.get("thinking", {}).get("type")
        assert request["usage"] == {"prompt_tokens": 20, "completion_tokens": 5}
    for call in transport.call_args_list:
        payload = json.loads(call.args[0].data)
        assert payload.get("thinking") == ({"type": "enabled"} if valid_retry else None)
    assert (report["input_tokens"], report["output_tokens"]) == (40, 10)
    assert report["status"] == ("本次未发现" if valid_retry else "待验证")


@pytest.mark.parametrize(("content", "expected"), [
    (None, "empty_content"),
    ("  ", "empty_content"),
    ('{"candidates":', "invalid_json"),
])
def test_model_reply_validation_diagnostic(monkeypatch, content, expected):
    """验证空正文和非法 JSON 各有独立诊断，结束原因仍可用于判断截断。"""
    client = agents.ModelClient("https://model.example", "fixture", "", 64000)
    reply = {"choices": [{"message": {"content": content}, "finish_reason": "length"}],
             "usage": {"prompt_tokens": 20, "completion_tokens": 5}}
    monkeypatch.setattr(agents, "urlopen", Mock(return_value=BytesIO(json.dumps(reply).encode())))
    with pytest.raises(agents.ReplyFormatError) as error:
        client.complete([], agents.TypeAdapter(agents.Findings))
    assert error.value.content == content
    request, = client.requests
    assert request.validation_error == expected
    assert request.finish_reason == "length"
    assert request.invalid_fields == []


@pytest.mark.parametrize("scenario", ["empty", "raised_limits", "no_thinking"])
def test_diff_candidate_retry(app, monkeypatch, scenario):
    """验证默认额度、截断后的双倍额度和不可分块时的关闭思考顺序。"""
    _, run = app
    client = agents.ModelClient("https://api.deepseek.com/chat/completions", "deepseek-v4-pro", "", 144000)
    monkeypatch.setattr(cli.ModelClient, "from_env", Mock(return_value=client))
    if scenario == "empty":
        replies = [('{"candidates":[]}', "stop")]
    else:
        replies = [(None, "length")] * (2 if scenario == "no_thinking" else 1)
        replies.append((json.dumps({"candidates": [FINDING]}), "stop"))
    transport = Mock(side_effect=[
        BytesIO(json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": reason}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 5}}).encode())
        for reply, reason in replies
    ])
    monkeypatch.setattr(agents, "urlopen", transport)
    report = run("--mode", "diff")
    sent = [json.loads(call.args[0].data) for call in transport.call_args_list]
    assert len(sent) == len(replies)
    assert client.thinking == "enabled"
    assert sent[0]["max_tokens"] == 16384
    if scenario != "empty":
        assert report["status"] == "待验证" and len(report["candidates"]) == 1
        assert client.budget == 288000
        assert all(request["messages"] == sent[0]["messages"] for request in sent)
        assert all(request["max_tokens"] == 32768 for request in sent[1:])
        assert sent[1]["thinking"]["type"] == "enabled"
        assert report["requests"][1]["candidate_trigger"] == "raised_limits"
        if scenario == "no_thinking":
            assert sent[2]["thinking"]["type"] == "disabled"
            assert report["requests"][2]["candidate_stage"] == "no_thinking"
    else:
        assert report["status"] == "本次未发现" and not report["candidates"]
        assert client.budget == 144000
        assert report["requests"][0]["candidate_count"] == 0
    assert (report["input_tokens"], report["output_tokens"]) == (20 * len(replies), 5 * len(replies))
    agents.read_context.assert_not_called()


@pytest.mark.parametrize("merge_result", ["stop", "keep_chunks", "no_thinking"])
def test_diff_candidate_chunks_and_merges(app, monkeypatch, merge_result):
    """验证汇总采用完整 diff，失败时保留候选或在没有候选时关闭思考。"""
    _, run = app
    before, after = cli.checkout_pr.return_value.before_dir, cli.checkout_pr.return_value.after_dir
    header = "diff --git a/qa.py b/qa.py\n--- a/qa.py\n+++ b/qa.py\n"
    hunks = ["@@ -2 +2 @@\n-old\n+new\n", "@@ -7 +7 @@\n-a\n+b\n"]
    other = "diff --git a/bar.py b/bar.py\n--- a/bar.py\n+++ b/bar.py\n@@ -4 +4 @@\n-x\n+y\n"
    diff = header + "".join(hunks) + other
    cli.checkout_pr.return_value = RevisionPair("a" * 40, "c" * 40, before, after, diff)
    client = agents.ModelClient("https://api.deepseek.com/chat/completions", "deepseek-v4-pro", "", 288000,
                               max_output_tokens=32768)
    monkeypatch.setattr(cli.ModelClient, "from_env", Mock(return_value=client))
    finding = json.dumps({"candidates": [FINDING]})
    replies = [(None, "length"), (finding, "stop"), ('{"candidates":[]}', "stop"),
               ('{"candidates":[]}', "stop"), (finding, "stop")]
    if merge_result != "stop":
        replies[-1] = (None, "length")
    if merge_result == "no_thinking":
        replies[1] = (None, "length")
        replies.append((finding, "stop"))
    transport = Mock(side_effect=[
        BytesIO(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": reason}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 5}}).encode())
        for content, reason in replies
    ])
    monkeypatch.setattr(agents, "urlopen", transport)
    report = run("--mode", "diff")
    assert len(report["candidates"]) == 1
    sent = [json.loads(call.args[0].data) for call in transport.call_args_list]
    data = [json.loads(request["messages"][1]["content"]) for request in sent]
    assert [part["diff"] for part in data[:5]] == [diff, header + hunks[0], header + hunks[1], other, diff]
    assert [r["candidate_stage"] for r in report["requests"][:5]] == ["full", "chunk", "chunk", "chunk", "merge"]
    assert all(request["thinking"]["type"] == "enabled" for request in sent[:5])
    if merge_result == "no_thinking":
        assert data[4]["chunk_candidates"] == [] and data[4]["unavailable_chunks"] == 1
        assert data[5] == {"diff": diff}
        assert sent[5]["messages"] == sent[0]["messages"]
        assert sent[5]["thinking"]["type"] == "disabled"
        assert report["requests"][5]["candidate_trigger"] == "merge_failed"
    else:
        assert len(sent) == 5
        assert data[4]["chunk_candidates"] == [FINDING] and data[4]["unavailable_chunks"] == 0
    agents.read_context.assert_not_called()


def test_dual_preserves_test_budget(app, monkeypatch):
    """验证预算仅够完整候选时，双阶段模式会留出测试额度并报告预算不足。"""
    _, run = app
    client = agents.ModelClient("https://api.deepseek.com/chat/completions", "deepseek-flash", "", 64000,
                               max_output_tokens=32768)
    monkeypatch.setattr(cli.ModelClient, "from_env", Mock(return_value=client))
    transport = Mock()
    monkeypatch.setattr(agents, "urlopen", transport)
    assert "预算不足" in run()["reason"]
    transport.assert_not_called()


def test_session_can_disable_format_retry(tmp_path):
    """验证调试会话在首个格式错误时终止，并保留失败正文供调用方读取。"""
    pair = RevisionPair("a" * 40, "b" * 40, tmp_path, tmp_path, "patch")
    model = Mock()
    model.complete.side_effect = agents.ReplyFormatError("格式错误", content="invalid")
    with pytest.raises(agents.ReplyFormatError) as error:
        agents._session(pair, model, "", {}, agents.Findings, False, retry_format=False)
    model.complete.assert_called_once()
    assert error.value.content == "invalid"


@pytest.mark.parametrize("final_content", ['{"candidates":[]}', '{"revision":"after","path":"qa.py"}'])
def test_candidate_session_reserves_final_output(monkeypatch, tmp_path, final_content):
    """验证源码片段挤占预算时仍发送完整额度的最终请求，并拒绝继续读取。"""
    pair = RevisionPair("a" * 40, "b" * 40, tmp_path, tmp_path, "patch")
    client = agents.ModelClient("https://model.example", "fixture", "", 6000, max_output_tokens=2000)
    read = Mock(return_value="\n".join(["x" * 100] * 100))
    monkeypatch.setattr(agents, "read_context", read)
    transport = Mock(side_effect=[
        BytesIO(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 300, "completion_tokens": 100}}).encode())
        for content in ['{"revision":"after","path":"qa.py"}', final_content]
    ])
    monkeypatch.setattr(agents, "urlopen", transport)
    if final_content.startswith('{"candidates"'):
        result = agents._session(pair, client, "", {"diff": pair.diff}, agents.Findings, True,
                                 excerpt_reads=True, reserve_final=True, retry_format=False)
        assert result.candidates == []
    else:
        with pytest.raises(agents.ReplyFormatError):
            agents._session(pair, client, "", {"diff": pair.diff}, agents.Findings, True,
                            excerpt_reads=True, reserve_final=True, retry_format=False)
    read.assert_called_once()
    assert transport.call_count == 2
    first, final = [json.loads(call.args[0].data) for call in transport.call_args_list]
    assert 0 < first["max_tokens"] < final["max_tokens"] == 2000
    assert "ReadExcerpt" in first["messages"][0]["content"]
    assert "ReadExcerpt" not in final["messages"][0]["content"]
    assert json.loads(final["messages"][-1]["content"]) == {"diff": "patch"}


@pytest.mark.parametrize(("allow_read", "read_first"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("last_reply", ['{"candidates":[]}', " "])
def test_candidate_read_recovery_and_final_request(monkeypatch, tmp_path, last_reply, read_first, allow_read):
    """验证首次或读后空白时只收尾一次，并保留已取得的片段。"""
    pair = RevisionPair("a", "b", tmp_path, tmp_path, "patch")
    client = agents.ModelClient("https://model.example", "fixture", "", 64000)
    first = '{"revision":"after","path":"qa.py","start_line":1}'
    replies = [" ", last_reply]
    if read_first:
        replies.insert(0, first + '\n{"revision":"after","path":"other.py","start_line":1}')
    transport = Mock(side_effect=[
        BytesIO(json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 10}}).encode())
        for reply in replies
    ])
    monkeypatch.setattr(agents, "urlopen", transport)
    read = Mock(return_value="source excerpt")
    monkeypatch.setattr(agents, "read_context", read)
    options = dict(excerpt_reads=True, retry_format=False, reserve_final=allow_read, recover_candidate_reads=True)
    if last_reply.strip():
        assert agents._session(pair, client, "", {"diff": "patch"}, agents.Findings, allow_read, **options).candidates == []
    else:
        with pytest.raises(agents.ReplyFormatError):
            agents._session(pair, client, "", {"diff": "patch"}, agents.Findings, allow_read, **options)
    if read_first:
        read.assert_called_once_with(pair, "after", "qa.py")
    else:
        read.assert_not_called()
    assert transport.call_count == len(replies)
    messages = json.loads(transport.call_args.args[0].data)["messages"]
    assert "ReadExcerpt" not in messages[0]["content"]
    expected = {"file_result": "source excerpt"} if read_first else {"diff": "patch"}
    assert json.loads(messages[-1]["content"]) == expected


@pytest.mark.parametrize("content", [
    '{"candidates":[]} extra',
    '{"path":"qa.py","start_line":1,"revision":"latest"} extra',
    '{"path":"qa.py","start_line":true,"revision":"after"} extra',
])
def test_recover_excerpt_rejects_other_objects(content):
    """验证候选列表和字段无效的读取对象都无法通过读取恢复路径。"""
    assert agents._recover_excerpt(agents.ReplyFormatError("invalid", content=content)) is None


@pytest.mark.parametrize(("budget", "expected_limit"), [(1000, 932), (64000, 8192)])
def test_disabled_thinking_transport_failure(monkeypatch, budget, expected_limit):
    """验证传输失败时仍记录思考开关、配置与预算共同决定的额度以及缺失的服务端数据。"""
    monkeypatch.setenv("PR_MODEL_URL", "https://api.deepseek.com/v1/chat/completions")
    monkeypatch.setenv("PR_MODEL_NAME", "fixture")
    monkeypatch.setenv("PR_DEEPSEEK_THINKING", "disabled")
    monkeypatch.setenv("PR_TOKEN_BUDGET", str(budget))
    monkeypatch.setenv("PR_MAX_OUTPUT_TOKENS", "8192")
    client = agents.ModelClient.from_env()
    transport = Mock(side_effect=OSError("network down"))
    monkeypatch.setattr(agents, "urlopen", transport)
    with pytest.raises(agents.ModelError, match="模型调用失败"):
        client.complete([{"role": "user", "content": "diff"}], agents.TypeAdapter(agents.Findings))
    sent = json.loads(transport.call_args.args[0].data)
    request, = client.requests
    assert request.thinking == sent["thinking"]["type"] == "disabled"
    assert request.max_tokens == sent["max_tokens"] == expected_limit
    assert request.finish_reason is None and request.usage is None


def test_reproduced_takes_priority(app):
    """验证缺少测试的候选和已复现候选同时出现时保留两份证据并优先报告已复现。"""
    model, run = app
    model.complete.return_value = agents.Findings(candidates=[FINDING, dict(FINDING, test=TEST)])
    cli.run_pair.return_value = (
        RunResult(outcome="pass", duration_ms=1, detail=""),
        RunResult(outcome="target_assertion_failed", duration_ms=1, detail="test_case.py:2"),
    )
    report = run("--mode", "single")
    assert report["status"] == "已复现"
    assert [entry["status"] for entry in report["candidates"]] == ["待验证", "已复现"]


def test_empty_candidates_no_scenarios(app):
    """验证零候选后只用原始 diff 枚举一次，无场景时不生成测试。"""
    model, run = app
    model.complete.side_effect = [agents.Findings(candidates=[]), agents.PublicScenarios(scenarios=[])]
    report = run("--explore-related", "--repair-tests")
    assert report["status"] == "本次未发现" and report["public_scenarios"] == {"scenarios": []}
    first, second = model.complete.call_args_list
    assert first.args[0][0] != second.args[0][0]
    assert second.args[0][1:] == [{"role": "user", "content": json.dumps({"diff": "patch"})}]
    cli.run_pair.assert_not_called()
    agents.read_context.assert_not_called()


def test_disabled_caller_flag(app, capsys):
    """验证兼容旧命令时明确提示检索已关闭，仍仅用 diff 完成空候选枚举。"""
    model, run = app
    model.complete.side_effect = [agents.Findings(candidates=[]), agents.PublicScenarios(scenarios=[])]
    report = run("--retrieve-callers", "--explore-related", "--repair-tests")
    assert "源码检索已关闭" in capsys.readouterr().err
    assert not report["retrieve_callers"] and report["caller_retrieval"] is None
    assert report["explore_related"] and report["repair_tests"]
    assert json.loads(model.complete.call_args.args[0][1]["content"]) == {"diff": "patch"}


def test_empty_candidates_budget(app):
    """验证额度不足时不发枚举请求，也不把预算错误计为未发现。"""
    model, run = app
    model.available_output.side_effect = [64000, 1]
    model.complete.return_value = agents.Findings(candidates=[])
    report = run()
    assert report["status"] == "待验证" and "预算不足" in report["reason"]
    model.complete.assert_called_once()


@pytest.mark.parametrize("branch", ["empty_candidates", "both_pass", "related"])
@pytest.mark.parametrize("risk_ranked", [False, True])
def test_structured_scenarios(app, branch, risk_ranked):
    """验证三种探索分支保留场景编号、对象状态及可选风险评分。"""
    model, run = app
    empty = branch == "empty_candidates"
    replies = [agents.Findings(candidates=[] if empty else [FINDING])]
    if not empty:
        replies.append(agents.Verification(test=TEST))
    values = [dict(id=f"v{i}", dimension="input_boundary", value=f"边界{i}") for i in range(1, 6)]
    proposals = [dict(PUBLIC_SCENARIO, combination_id=i, trigger=f"调用{i}", data_setup="",
                      prior_object_state="重新读取前缓存已被清空")
                 for i in range(5, 0, -1)]
    changed = dict(TEST, source=TEST["source"].replace("True", "1 == 1"))
    # 模型返回的第五项超出实际送测范围，第三项仍应按排序后的编号匹配。
    replies.append(agents.Dimensions(values=values, interactions=[], same_value="原条件"))
    if risk_ranked:
        replies.append(agents.ScenarioRiskScores(scores=[
            dict(id=f"v{i}", change=2 if i == 5 else 0, intent=0, indirect=0, compat=0, coverage={},
                 reason="由差异确定", test_evidence="无可见覆盖") for i in range(1, 6)
        ]))
    replies.extend([agents.Proposals(scenarios=proposals),
                    agents.Variants(variants=[dict(PREDICTION, scenario_id=i, test=changed) for i in (5, 3)])])
    model.complete.side_effect = replies
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    failed = RunResult(outcome="target_assertion_failed", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, failed if branch == "related" else passed)
    flag = "--risk-ranked-scenarios" if risk_ranked else "--structured-scenarios"
    report = run(flag, "--explore-related")
    assert report["structured_scenarios"] and model.complete.call_count == len(replies)
    assert report["risk_ranked_scenarios"] is risk_ranked
    sent = json.loads(model.complete.call_args.args[0][1]["content"])["scenarios"]
    assert list(sent) == ["1", "2", "3"]
    assert sent["3"]["conditions"] == {"input_boundary": "边界2" if risk_ranked else "边界3"}
    assert sent["3"]["prior_object_state"] == "重新读取前缓存已被清空"
    assert "prior_object_state 非空时" in model.complete.call_args.args[0][0]["content"]
    entry, = report["candidates"]
    plan = (report if empty else entry)["scenario_plan"]
    if risk_ranked:
        assert plan["risk_scores"]["scores"][-1]["id"] == "v5"
        assert plan["coverage_ranked_value_ids"][0] == ["v1"] and plan["combinations"][0]["value_ids"] == ["v5"]
    assert plan["selected_ids"] == [1, 2, 3] and plan["accepted_ids"] == [3]
    assert (entry if empty else entry["variant_attempts"][0])["trigger"] == "调用3"
    assert cli.run_pair.call_count == (1 if empty else 2)


def test_risk_ranking_rejects_unknown_scores(app, monkeypatch):
    """验证连续两次评分编号不全时保留维度和校验依据，停止场景核查。"""
    _, run = app
    replies = [
        agents.Findings(candidates=[]),
        agents.Dimensions(values=[dict(id="v", dimension="input_boundary", value="空")], interactions=[]),
        agents.ScenarioRiskScores(scores=[]),
        agents.ScenarioRiskScores(scores=[]),
    ]
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    monkeypatch.setattr(cli.ModelClient, "from_env", Mock(return_value=model))
    monkeypatch.setattr(agents, "urlopen", Mock(side_effect=[BytesIO(json.dumps({
        "choices": [{"message": {"content": item.model_dump_json()}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }).encode()) for item in replies]))
    report = run("--risk-ranked-scenarios")
    assert len(model.requests) == 4 and model.requests[-1].correction_of == 3
    assert "未完整覆盖" in model.requests[-1].validation_issues[0]["message"]
    assert report["scenario_plan"]["dimensions"]["values"][0]["id"] == "v"
    assert report["public_scenarios"] is None
    cli.run_pair.assert_not_called()


def test_structured_binding_expansion():
    """验证前提触发两个位置及依赖核查，正确位置随场景送测。"""
    values = [dict(id="p", dimension="prior_operation", value="prepare"),
              dict(id="x", dimension="input_boundary", value="空", requires=["p"]),
              dict(id="c", dimension="consumer", value="finish")]
    dims = agents.Dimensions(values=values, interactions=[dict(value_ids=["x", "c"], reason="检查输入")])
    base = dict(PUBLIC_SCENARIO, data_setup="", prior_object_state="已准备",
                result_dependency="state_only", dependency_detail="独立输入")
    replies = [dims, agents.Proposals(scenarios=[
        dict(base, combination_id=1, argument_binding="prior", trigger="错误改绑", argument_detail="prepare"),
        dict(base, combination_id=2, argument_binding="prior", trigger="prepare(Expr(x)).finish(y)",
             argument_detail="prepare.expr"),
        dict(base, combination_id=1, argument_binding="consumer", trigger="e=Expr(x); prepare().finish(e)",
             argument_detail="finish.expr"),
    ])]
    model = Mock(requests=[], max_output_tokens=4096)
    model.available_output.return_value = 144000
    model.complete.side_effect = replies
    plan = agents.ScenarioPlan()
    agents._plan_scenarios(model, {"diff": "patch"}, "both_pass", plan, 0)
    messages = model.complete.call_args.args[0]
    assert "分别构造独立表达式" in messages[0]["content"]
    assert json.loads(messages[1]["content"])["dependency_checks"]["1"] == ["uses_result", "state_only"]
    sent = json.loads(messages[1]["content"])["combinations"]
    assert sent["1"]["prerequisite_ids"] == ["p"]
    assert sent["1"]["argument_binding"] == "consumer"
    assert sent["2"] == dict(sent["1"], argument_binding="prior")
    assert plan.rejected == ["组合 1 参数作用位置不符"]
    assert [v["argument_detail"] for v in plan.test_inputs().values()] == ["finish.expr", "prepare.expr"]


def test_dependency_skip_correction(monkeypatch):
    """验证缺少依赖路径时仅补正一次，跳过原因和 diff 行号随计划保存。"""
    dims = agents.Dimensions(values=[dict(id="p", dimension="prior_operation", value="prepare")], interactions=[])
    plan = agents.ScenarioPlan(dimensions=dims, combinations=agents.build_combinations(dims))
    plan.enumerate_dependencies()
    item = dict(PUBLIC_SCENARIO, combination_id=1, data_setup="", prior_object_state="已准备",
                result_dependency="state_only", dependency_detail="独立读取")
    skip = dict(combination_id=1, result_dependency="uses_result", reason="无返回值",
                kind="incompatible", evidence_lines=[2])
    replies = [json.dumps(dict(scenarios=[item], skipped=items)) for items in ([], [skip])]
    monkeypatch.setattr(agents, "urlopen", Mock(side_effect=[BytesIO(json.dumps({
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }).encode()) for content in replies]))
    client = agents.ModelClient("https://model.example", "fixture", "", 144000)
    agents._check_combinations(client, {"diff": "header\n+return None"}, "both_pass", plan, 0)
    first, second = client.requests
    assert "uses_result" in first.validation_issues[0]["message"] and second.correction_of == 1
    assert plan.skipped[0].model_dump() == skip
    assert plan.test_inputs()[1]["result_dependency"] == "state_only"


@pytest.mark.parametrize("fault", ["duplicate", "unknown", "coverage"])
def test_risk_number_correction(monkeypatch, fault):
    """验证重复、错号及空消费集合的错误覆盖均能纠错一次并保留诊断。"""
    item = dict(id="i", change=1, intent=0, indirect=0, compat=1, coverage={}, reason="输入", test_evidence="无")
    invalid = {"duplicate": [item, item], "unknown": [dict(item, id="other")],
               "coverage": [dict(item, coverage={"i": 1})]}[fault]
    replies = [json.dumps(dict(scores=items)) for items in (invalid, [item])]
    monkeypatch.setattr(agents, "urlopen", Mock(side_effect=[BytesIO(json.dumps({
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }).encode()) for text in replies]))
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    scores = agents._scenario_request(model, "评分", {"inputs": {"i": "空"}, "consumers": {}},
                                      agents.ScenarioRiskScores)
    assert scores.scores[0].model_dump() == item
    first, retry = model.requests
    assert first.invalid_reply == replies[0] and retry.correction_of == 1
    assert retry.candidate_stage == "scenario_risk"


def test_structured_budget_preserves_dimensions(app):
    """验证结构化组合核查预算不足时保留已提取维度并停止请求。"""
    model, run = app
    model.available_output.side_effect = [64000, 64000, 1]
    model.complete.side_effect = [agents.Findings(candidates=[]), agents.Dimensions(
        values=[dict(id="one", dimension="input_boundary", value="空")], interactions=[])]
    report = run("--structured-scenarios")
    assert "预算不足" in report["reason"] and model.complete.call_count == 2
    assert report["scenario_plan"]["combinations"][0]["value_ids"] == ["one"]


def test_empty_candidates_can_select_fifth_scenario(app):
    """验证空候选分支将全部五个场景交给模型，并允许只验证第五个场景。"""
    model, run = app
    scenarios = [dict(PUBLIC_SCENARIO, trigger=f"调用{i}") for i in range(1, 6)]
    model.complete.side_effect = [
        agents.Findings(candidates=[]),
        agents.PublicScenarios(scenarios=scenarios),
        agents.Variants(variants=[{"scenario_id": 5, **PREDICTION, "test": TEST}]),
    ]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    report = run()
    assert not report["structured_scenarios"] and report["scenario_plan"] is None
    entry, = report["candidates"]
    sent = json.loads(model.complete.call_args.args[0][1]["content"])
    assert list(sent["scenarios"].values()) == scenarios
    assert entry["public_scenario_id"] == 5 and entry["trigger"] == "调用5"
    assert model.complete.call_count == 3
    cli.run_pair.assert_called_once()


def test_empty_candidates_preserve_scenarios(app):
    """验证测试生成失败仍保留场景，重复用例只执行一次且双通过不递归。"""
    model, run = app
    scenarios = agents.PublicScenarios(scenarios=[PUBLIC_SCENARIO, dict(PUBLIC_SCENARIO, trigger="先清空")])
    initial = [agents.Findings(candidates=[]), scenarios]
    model.complete.side_effect = [
        *initial, agents.ModelError("测试生成失败"), *initial,
        agents.Variants(variants=[{"scenario_id": i, **PREDICTION, "test": TEST} for i in (2, 1, 3)]),
    ]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    failed = run()
    assert failed["public_scenarios"] == scenarios.model_dump() and failed["reason"] == "测试生成失败"
    generated = json.loads(model.complete.call_args_list[2].args[0][1]["content"])
    assert generated["execution_context"] == cli.preflight.return_value.test_input()
    report = run()
    entry, = report["candidates"]
    assert entry["public_scenario_id"] == 2 and entry["trigger"] == "先清空"
    assert "相同用例" in report["reason"] and "越界" in report["reason"]
    cli.run_pair.assert_called_once()


@pytest.mark.skipif(shutil.which("docker") is None, reason="需要 Docker")
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(("version", "status", "outcome"), [
    ("after_regression", "已复现", "target_assertion_failed"),
    ("after_unchanged", "本次未发现", "pass"),
    ("after_missing_dependency", "待验证", "unverified"),
])
def test_sample_pipeline(tmp_path, monkeypatch, version, status, outcome, empty):
    """用固定模型回复和真实 Git、Docker 验证常规候选与补充场景的三种判定。"""
    examples = Path(__file__).resolve().parents[1] / "examples" / "empty_retrieval"
    repo = tmp_path / "origin"
    repo.mkdir()

    def git(*args):
        """在样例仓库执行 Git 操作并读取输出。"""
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    config = tmp_path / "gitconfig"
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    git("config", "--file", str(config), f"url.{repo.as_uri()}.insteadOf", "https://github.com/owner/repo.git")
    git("init", "-q")
    commits = []
    for revision in ("before", version):
        shutil.copyfile(examples / revision / "qa.py", repo / "qa.py")
        git("add", "qa.py")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.org", "commit", "-qm", revision)
        commits.append(git("rev-parse", "HEAD"))
    git("update-ref", "refs/pull/1/head", commits[1])
    metadata = {"base": {"sha": commits[0]}, "head": {"sha": commits[1]}}
    monkeypatch.setattr(source, "urlopen", Mock(return_value=BytesIO(json.dumps(metadata).encode())))
    monkeypatch.setenv("PR_MODEL_URL", "https://model.example/chat/completions")
    monkeypatch.setenv("PR_MODEL_NAME", "fixture")
    monkeypatch.delenv("PR_MODEL_KEY", raising=False)
    monkeypatch.setenv("PR_TOKEN_BUDGET", "288000")
    test = {
        "source": (examples / "test_empty_retrieval.py").read_text(encoding="utf-8"),
        "node_id": "test_case.py::test_empty_retrieval_explains_why_it_cannot_answer",
        "assertion_line": 5,
    }
    replies = [{"candidates": [FINDING]}, {"test": test}]
    if empty:
        replies = [{"candidates": []}, {"scenarios": [PUBLIC_SCENARIO]},
                   {"variants": [{"scenario_id": 1, "expected": FINDING["expected"],
                                  "suspected": FINDING["suspected"], "test": test}]}]
    elif version == "after_unchanged":
        replies.append({"same_value": "返回值相同", "scenarios": []})
    responses = [BytesIO(json.dumps({
        "choices": [{"message": {"content": json.dumps(reply)}}],
        "usage": {"prompt_tokens": 180, "completion_tokens": 90},
    }).encode()) for reply in replies]
    monkeypatch.setattr(agents, "urlopen", Mock(side_effect=responses))
    output = tmp_path / "report.json"
    assert cli.main(["https://github.com/owner/repo/pull/1", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [report["before_sha"], report["after_sha"]] == commits
    assert report["status"] == status
    evidence, = report["candidates"]
    assert evidence["before"]["outcome"] == "pass" and evidence["after"]["outcome"] == outcome
    assert evidence["test"] == test
    if empty:
        assert [r["candidate_stage"] for r in report["requests"]] == ["full", "public_scenarios", "scenario_tests"]
        assert report["requests"][0]["candidate_count"] == 0
        assert report["public_scenarios"] == replies[1] and evidence["public_scenario_id"] == 1
        assert report["confirmation_counts"]["首次执行直接确认"] == int(status == "已复现")
    else:
        assert report["public_scenarios"] is None
    assert report["mode"] == "dual"
    assert (report["input_tokens"], report["output_tokens"]) == (180 * len(replies), 90 * len(replies))


def test_related_exploration_preserves_source(app):
    """验证关联探索保留首个复现候选，并独立保存各变体的预测及结果。"""
    model, run = app
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    failed = RunResult(outcome="target_assertion_failed", duration_ms=2, detail="原断言失败")
    changed = dict(TEST, source="def test_value():\n    assert check(1)\n")
    other = dict(TEST, source="def test_value():\n    assert check(2)\n")
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING, dict(FINDING, line=9)]),
        agents.Verification(test=TEST), agents.Verification(test=TEST),
        agents.Exploration(same_value="原调用", scenarios=["条件一", "条件二"]),
        agents.Variants(variants=[
            {"scenario_id": 1, "expected": "接受 1", "suspected": "拒绝 1", "test": changed},
            {"scenario_id": 2, "expected": "接受 2", "suspected": "拒绝 2", "test": other}]),
    ]
    cli.run_pair.side_effect = [(passed, failed), (passed, failed), (passed, passed), (passed, failed)]
    report = run("--explore-related")
    first, second = report["candidates"]
    assert report["explore_related"] and report["status"] == first["status"] == "已复现"
    assert first["test"] == TEST and first["trigger"] == FINDING["trigger"]
    assert (first["expected"], first["suspected"]) == (FINDING["expected"], FINDING["suspected"])
    assert [(v["expected"], v["suspected"]) for v in first["variant_attempts"]] == [
        ("接受 1", "拒绝 1"), ("接受 2", "拒绝 2")]
    assert first["after"] == failed.model_dump() and first["validation"]["executed_source"] == TEST["source"]
    assert first["initial_attempt"] is None and first["refinement"] is None
    assert [item["status"] for item in first["variant_attempts"]] == ["本次未发现", "已复现"]
    assert second["exploration"] is None and not second["variant_attempts"]
    assert model.complete.call_count == 5 and cli.run_pair.call_count == 4
    generated = json.loads(model.complete.call_args_list[4].args[0][1]["content"])
    assert generated["execution_context"] == cli.preflight.return_value.test_input()
    system, user = model.complete.call_args_list[3].args[0]
    assert "新版在目标断言失败" in system["content"] and "两版均通过" not in system["content"]
    assert json.loads(user["content"]) == {
        "diff": "patch", "candidate": FINDING, "test": TEST,
        "before": passed.model_dump(), "after": failed.model_dump()}


@pytest.mark.parametrize("exhausted", [False, True])
def test_related_exploration_stops_without_variants(app, exhausted):
    """验证无关联场景或生成预算耗尽时保留已复现证据，不追加执行。"""
    model, run = app
    replies = [agents.Findings(candidates=[FINDING]), agents.Verification(test=TEST),
               agents.Exploration(same_value="原条件", scenarios=["另一条件"] if exhausted else [])]
    if exhausted:
        replies.append(agents.ModelError("预算不足"))
    model.complete.side_effect = replies
    cli.run_pair.return_value = (RunResult(outcome="pass", duration_ms=1, detail=""),
                                 RunResult(outcome="target_assertion_failed", duration_ms=2, detail="失败"))
    entry, = run("--explore-related")["candidates"]
    assert entry["status"] == "已复现" and entry["test"] == TEST
    assert entry["exploration"]["same_value"] == "原条件" and not entry["variant_attempts"]
    assert entry["retry_error"] == ("预算不足" if exhausted else "")
    assert entry["refinement"] is None and model.complete.call_count == len(replies)
    cli.run_pair.assert_called_once()


@pytest.mark.parametrize("mode", ["diff", "single"])
@pytest.mark.parametrize("flag", ["--explore-related", "--structured-scenarios", "--risk-ranked-scenarios"])
def test_related_exploration_requires_dual(mode, flag):
    """验证其他审查模式在访问 PR 前拒绝关联探索和结构化组合参数。"""
    with pytest.raises(SystemExit) as error:
        cli.main(["https://github.com/owner/repo/pull/1", "--mode", mode, flag])
    assert error.value.code == 2


def test_multiple_variants(app):
    """验证乱序返回的三个变体均匹配各自的预测，顶层展示已复现场景。"""
    model, run = app
    scenarios = ["输入一", "输入二", "输入三", "输入四", "输入五"]
    variants = [{"scenario_id": i, "expected": f"返回 {i}", "suspected": f"遗漏 {i}",
                 "test": dict(TEST, source=TEST["source"].replace("True", str(i)))}
                for i in (5, 2, 3)]
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING]), agents.Verification(test=TEST),
        agents.Exploration(same_value="原输入", scenarios=scenarios), agents.Variants(variants=variants)]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    failed = RunResult(outcome="target_assertion_failed", duration_ms=1, detail="")
    cli.run_pair.side_effect = [(passed, passed), (passed, passed), (passed, failed), (passed, passed)]
    entry, = run()["candidates"]
    assert entry["status"] == "已复现" and entry["trigger"] == "输入二"
    assert (entry["expected"], entry["suspected"]) == ("返回 2", "遗漏 2")
    assert entry["exploration"]["scenarios"] == scenarios
    assert [attempt["trigger"] for attempt in entry["variant_attempts"]] == ["输入五", "输入二", "输入三"]
    assert entry["initial_attempt"]["test"] == TEST
    assert model.complete.call_count == cli.run_pair.call_count == 4
    assert json.loads(model.complete.call_args.args[0][1]["content"])["scenarios"]["5"] == "输入五"


def test_flash_wire_settings(monkeypatch):
    """验证官方 Flash 直连使用思考和最大输出，显式的小额预算仍可生效。"""
    monkeypatch.setenv("PR_MODEL_NAME", "deepseek-flash")
    monkeypatch.setenv("PR_MODEL_URL", "https://api.deepseek.com/chat/completions")
    for key in ("PR_MODEL_KEY", "PR_TOKEN_BUDGET", "PR_MAX_OUTPUT_TOKENS", "PR_DEEPSEEK_THINKING"):
        monkeypatch.delenv(key, raising=False)
    client = agents.ModelClient.from_env()
    response = {"choices": [{"message": {"content": '{"candidates":[]}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    transport = Mock(return_value=BytesIO(json.dumps(response).encode()))
    monkeypatch.setattr(agents, "urlopen", transport)
    agents._candidate_findings(client, "检查", {"diff": "patch"}, reserve_test=True)
    payload = json.loads(transport.call_args.args[0].data)
    assert payload["max_tokens"] == 393216 and payload["thinking"] == {"type": "enabled"}
    monkeypatch.setenv("PR_TOKEN_BUDGET", "10000")
    monkeypatch.setenv("PR_MAX_OUTPUT_TOKENS", "2048")
    client = agents.ModelClient.from_env()
    assert (client.budget, client.max_output_tokens) == (10000, 2048)


def test_variant_filtering_and_failure(app):
    """验证重复用例、越界编号和重复编号跳过，后续生成失败仍保留枚举结果。"""
    model, run = app
    changed = dict(TEST, source="def test_value():\n    assert 4\n")
    exploration = agents.Exploration(same_value="原条件", scenarios=["第一种", "第二种"])
    initial = [agents.Findings(candidates=[FINDING]), agents.Verification(test=TEST), exploration]
    model.complete.side_effect = [*initial, agents.Variants(variants=[
        {"scenario_id": 4, **PREDICTION, "test": TEST}, {"scenario_id": 1, **PREDICTION, "test": changed},
        {"scenario_id": 1, **PREDICTION, "test": TEST}]), *initial, agents.ModelError("预算不足")]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    first, = run()["candidates"]
    assert len(first["variant_attempts"]) == 1 and "编号 4" in first["retry_error"]
    assert "编号 1" in first["retry_error"]
    second, = run()["candidates"]
    assert second["exploration"] == exploration.model_dump()
    assert second["retry_error"] == "预算不足" and second["test"] == TEST
    assert cli.run_pair.call_count == 3


def test_flash_truncation_keeps_thinking(monkeypatch):
    """验证官方 Flash 截断且无法分块时维持思考设置并停止。"""
    client = agents.ModelClient("https://api.deepseek.com/chat/completions", "deepseek-flash", "",
                                1048576, max_output_tokens=393216)
    response = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 393216}}
    transport = Mock(return_value=BytesIO(json.dumps(response).encode()))
    monkeypatch.setattr(agents, "urlopen", transport)
    with pytest.raises(agents.CandidateTruncated):
        agents._candidate_findings(client, "检查", {"diff": "patch"}, reserve_test=True)
    transport.assert_called_once()
    assert client.requests[0].thinking == "enabled"


def test_flash_chunk_budget(monkeypatch):
    """验证首轮耗尽最大输出后仍能分块汇总，并为后续测试留出预算。"""
    client = agents.ModelClient("https://api.deepseek.com/chat/completions", "deepseek-flash", "",
                                1048576, max_output_tokens=393216)
    replies = []
    for index in range(4):
        content = "" if index == 0 else '{"candidates":[]}'
        response = {
            "choices": [{"message": {"content": content}, "finish_reason": "length" if index == 0 else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 393216 if index == 0 else 100},
        }
        replies.append(BytesIO(json.dumps(response).encode()))
    monkeypatch.setattr(agents, "urlopen", Mock(side_effect=replies))
    diff = "diff --git a/a b/a\n@@ -1 +1 @@\n-a\n+b\n@@ -4 +4 @@\n-c\n+d\n"
    agents._candidate_findings(client, "检查", {"diff": diff}, reserve_test=True)
    assert [r.candidate_stage for r in client.requests] == ["full", "chunk", "chunk", "merge"]
    assert all(r.thinking == "enabled" and r.max_tokens <= 393216 for r in client.requests)

@pytest.mark.parametrize("outcome", ["pass", "unverified", "target_assertion_failed"])
def test_dual_repair_once(app, outcome):
    """验证相同参数错误只修复一次，保留原证据且不触发任何探索。"""
    model, run = app
    test = dict(TEST, source="def test_value():\n    x = read(7, extra=False)\n    assert x == 10\n", assertion_line=3)
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING]), agents.Verification(test=test),
        agents.RepairDecision(apply=True, reason="多余配置"),
    ]
    error = RunResult(outcome="unverified", duration_ms=2, detail="call",
                      failure={"test_line": 2, "unexpected_keyword": "extra"})
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.side_effect = [(error, error), (passed, RunResult(outcome=outcome, duration_ms=1, detail=""))]
    report = run("--explore-related", "--repair-tests")
    entry, = report["candidates"]
    assert report["repair_tests"] and model.complete.call_count == 3 and cli.run_pair.call_count == 2
    assert entry["initial_attempt"]["test"] == test
    assert entry["initial_attempt"]["before"]["failure"]["unexpected_keyword"] == "extra"
    assert entry["test"]["source"] == "def test_value():\n    x = read(7)\n    assert x == 10\n"
    assert entry["repair_decision"]["apply"]
    assert report["status"] == {"pass": "本次未发现", "unverified": "待验证",
                                "target_assertion_failed": "已复现"}[outcome]


@pytest.mark.parametrize("repair", [False, True])
def test_old_expectation_uses_only_baseline_feedback(app, repair):
    """验证独立推导先于执行，且仅在启用修复时用旧版反馈审核并双版重跑。"""
    model, run = app
    original = dict(TEST, source="def test_value():\n    assert read() == 6\n")
    decision = ExpectationReview(apply=True, expected_rhs="3", reason="按分组求和为 3")
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING]), agents.Verification(test=original), decision, decision,
    ]
    failed = RunResult(outcome="target_assertion_failed", duration_ms=1, detail="")
    passed = RunResult(outcome="pass", duration_ms=1, detail="")

    def run_versions(*args, logs=None, **kwargs):
        """提供可区分的两版反馈并核对首次执行前已完成独立推导。"""
        if args[2].source == original["source"]:
            assert model.complete.call_count == 3
            if logs is not None:
                logs.update(before="E       assert 3 == 6", after="E       assert 4 == 6")
            return failed, failed
        assert args[2].source == original["source"].replace("6", "3")
        return passed, failed

    cli.run_pair.side_effect = run_versions
    flags = ["--check-old-expectation"]
    if repair:
        flags.append("--repair-tests")
    report = run(*flags)
    assert report["check_old_expectation"]
    entry, = report["candidates"]
    assert entry["expectation_prediction"]["expected_rhs"] == "3"
    assert "old_assertion" not in json.loads(model.complete.call_args_list[2].args[0][1]["content"])
    if repair:
        payload = json.loads(model.complete.call_args.args[0][1]["content"])
        assert payload["old_assertion"] == ["E       assert 3 == 6"]
        assert "4 == 6" not in json.dumps(payload)
        assert entry["initial_attempt"]["test"] == original
        assert entry["expectation_audit"]["apply"]
        assert report["confirmation_counts"]["执行反馈修复后确认"] == 1
    else:
        assert model.complete.call_count == 3 and cli.run_pair.call_count == 1
        assert entry["test"] == original and entry["expectation_audit"] is None


@pytest.mark.parametrize("reject", [True, False, None])
def test_repair_rejected_or_invalid(app, reject):
    """验证默认不请求修复，启用后拒绝或格式错误也保留首轮结果。"""
    model, run = app
    test = dict(TEST, source="def test_value():\n    x = read(extra=False)\n    assert x\n", assertion_line=3)
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING]), agents.Verification(test=test),
        agents.RepairDecision(apply=False, reason="影响输入") if reject else agents.ReplyFormatError("格式错误"),
    ]
    error = RunResult(outcome="unverified", duration_ms=2, detail="call",
                      failure={"test_line": 2, "unexpected_keyword": "extra"})
    cli.run_pair.return_value = error, error
    report = run() if reject is None else run("--repair-tests")
    entry, = report["candidates"]
    assert entry["status"] == "待验证" and entry["test"] == test
    if reject is None:
        assert not report["repair_tests"] and entry["repair_decision"] is None
        assert model.complete.call_count == 2 and cli.run_pair.call_count == 1
        return
    assert model.complete.call_count == 3 and cli.run_pair.call_count == 1
    if reject:
        assert entry["repair_decision"]["reason"] == "影响输入"
    else:
        assert entry["retry_error"] == "格式错误"


@pytest.mark.parametrize("change", ["requires", "excludes", "interaction", "value", "subset"])
def test_dimension_correction_semantics(monkeypatch, change):
    """验证纠错允许缩减冲突交互，拒绝替换端点、篡改依赖或改写原取值。"""
    values = [dict(id="a", dimension="consumer", value="read", requires=["missing"]),
              dict(id="b", dimension="consumer", value="write"),
              dict(id="x", dimension="input_boundary", value="空"),
              dict(id="y", dimension="object_state", value="缓存")]
    original = json.dumps(dict(values=values, interactions=[dict(value_ids=["a", "b", "x"], reason="冲突")]))
    values[0].pop("requires")
    if change in ("requires", "excludes"):
        values[0][change] = ["y"]
    elif change == "value":
        values[0]["value"] = "reset"
    ids = ["a", "y" if change == "interaction" else "x"]
    corrected = json.dumps(dict(values=values, interactions=[dict(value_ids=ids, reason="缩减")]))
    monkeypatch.setattr(agents, "urlopen", Mock(side_effect=[BytesIO(json.dumps({
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }).encode()) for text in [original, corrected]]))
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    args = (model, "维度", {}, agents.Dimensions)
    if change == "subset":
        assert agents._scenario_request(*args).interactions[0].value_ids == ids
    else:
        with pytest.raises(agents.ReplyFormatError):
            agents._scenario_request(*args)
        assert model.requests[-1].invalid_reply == corrected
        assert "纠错" in model.requests[-1].validation_issues[0]["message"]
    assert len(model.requests) == 2 and model.requests[-1].correction_of == 1


@pytest.mark.parametrize("corrected", [True, False])
def test_dimension_correction_preserves_reply(monkeypatch, corrected):
    """验证重复编号改名后保留取值、原文和计量，连续失败也只纠错一次。"""
    invalid = json.dumps({"values": [{"id": "x", "dimension": "consumer", "value": "read"}] * 2,
                          "interactions": []})
    replies = [invalid, invalid.replace('"x"', '"y"', 1) if corrected else invalid]
    transport = Mock(side_effect=[BytesIO(json.dumps({
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }).encode()) for text in replies])
    monkeypatch.setattr(agents, "urlopen", transport)
    model = agents.ModelClient("https://model.example", "fixture", "", 144000)
    args = (model, "提取维度", {"diff": "patch"}, agents.Dimensions, "both_pass")
    if corrected:
        assert [v.id for v in agents._scenario_request(*args).values] == ["y", "x"]
    else:
        with pytest.raises(agents.ReplyFormatError):
            agents._scenario_request(*args)
    first, retry = model.requests
    assert first.invalid_reply == invalid and first.validation_issues[0]["path"] == "$"
    assert "取值编号重复" in first.validation_issues[0]["message"]
    assert retry.correction_of == 1 and retry.candidate_stage == first.candidate_stage == "scenario_dimensions"
    assert model.input_tokens == 200 and model.output_tokens == 40
    messages = json.loads(transport.call_args.args[0].data)["messages"]
    assert messages[-2]["content"] == invalid and "取值编号重复" in messages[-1]["content"]


@pytest.mark.parametrize("outcome,verdict,status", [
    ("pass", "mismatch", "待验证"),
    ("target_assertion_failed", "unknown", "待验证"),
    ("target_assertion_failed", "matched", "已复现"),
])
def test_trigger_check_preserves_outcomes(app, outcome, verdict, status):
    """验证触发条件不符或无法确认时保留两版结果，并阻止误确认和双通过探索。"""
    model, run = app
    model.complete.side_effect = [
        agents.Findings(candidates=[dict(FINDING, trigger="关闭缓存后读取")]),
        agents.Verification(test=TEST), agents.TriggerCheck(verdict=verdict, reason="核查配置"),
    ]
    cli.run_pair.return_value = (RunResult(outcome="pass", duration_ms=1, detail=""),
                                 RunResult(outcome=outcome, duration_ms=1, detail=""))
    report = run("--check-trigger")
    entry, = report["candidates"]
    assert report["check_trigger"] and entry["trigger_check"]["verdict"] == verdict
    assert entry["status"] == report["status"] == status
    assert entry["after"]["outcome"] == outcome and model.complete.call_count == 3
    data = json.loads(model.complete.call_args.args[0][1]["content"])
    assert set(data) == {"trigger", "test", "context"} and data["test"] == TEST


def test_expectation_source_budget(tmp_path, monkeypatch):
    """验证仅读取旧版指定范围，两次读取和最终回复共享独立预算。"""
    before, after = tmp_path / "old", tmp_path / "new"
    before.mkdir()
    after.mkdir()
    (before / "code.py").write_text("\n".join(str(i) for i in range(1, 151)))
    (after / "code.py").write_text("new-only")
    pair = RevisionPair("old", "new", before, after, "diff")
    client = agents.ModelClient("https://model.example", "fixture", "", 64000, old_expectation_output_tokens=200)
    replies = [dict(revision="before", path="code.py", start_line=3),
               dict(revision="before", path="../outside.py", start_line=1),
               dict(apply=False, expected_rhs="", reason="已有依据")]
    transport = Mock(side_effect=[BytesIO(json.dumps({
        "choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30},
    }).encode()) for reply in replies])
    monkeypatch.setattr(agents, "urlopen", transport)
    assert not cli.derive_expectation(pair, agents.Candidate(**FINDING, test=TEST), client).apply
    sent = [json.loads(call.args[0].data) for call in transport.call_args_list]
    assert [p["max_tokens"] for p in sent] == [200, 170, 140]
    assert "OldSourceRequest" not in sent[-1]["messages"][0]["content"]
    assert json.loads(sent[1]["messages"][-1]["content"])["file_result"].splitlines() == [
        str(i) for i in range(3, 103)]
    assert [r.old_source_status for r in client.requests] == ["included", "unavailable", None]
    assert all(r.candidate_stage == "old_expectation" for r in client.requests)
    assert client.output_tokens == 90 and client.input_tokens == 300


def test_expectation_limit_from_env(monkeypatch):
    """验证推导额度独立配置并拒绝无效额度。"""
    monkeypatch.setenv("PR_MODEL_URL", "https://model.example")
    monkeypatch.setenv("PR_MODEL_NAME", "fixture")
    monkeypatch.setenv("PR_OLD_EXPECTATION_OUTPUT_TOKENS", "256")
    assert agents.ModelClient.from_env().old_expectation_output_tokens == 256
    monkeypatch.setenv("PR_OLD_EXPECTATION_OUTPUT_TOKENS", "0")
    with pytest.raises(agents.ModelError, match="PR_OLD_EXPECTATION_OUTPUT_TOKENS"):
        agents.ModelClient.from_env()
