import json
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from pr_regression import agents, cli, source
from pr_regression.models import RunResult
from pr_regression.source import PullRequest, RevisionPair, SourceError


TEST = {"source": "def test_value():\n    assert True\n", "node_id": "test_case.py::test_value", "assertion_line": 2}
FINDING = {"path": "qa.py", "line": 7, "trigger": "空结果", "expected": "提示资料不足", "suspected": "提示消失"}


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
    """验证单会话读取源码后按双版本运行结果输出状态及完整证据。"""
    model, run = app
    model.complete.side_effect = [
        agents.ReadFile(revision="after", path="qa.py"),
        agents.Findings(candidates=[agents.Candidate(**FINDING, test=TEST)]),
    ]
    cli.run_pair.return_value = (
        RunResult(outcome="pass", duration_ms=1, detail=""),
        RunResult(outcome=outcome, duration_ms=2, detail="detail"),
    )
    report = run()
    assert status in capsys.readouterr().out
    assert report["status"] == status
    assert (report["before_sha"], report["after_sha"]) == ("a" * 40, "c" * 40)
    entry, = report["candidates"]
    assert {key: entry[key] for key in FINDING} == FINDING
    assert entry["test"] == TEST
    assert (entry["before"]["outcome"], entry["after"]["outcome"]) == ("pass", outcome)
    assert report["input_tokens"] == 10 and report["output_tokens"] == 5
    assert "source text" in model.complete.call_args.args[0][-1]["content"]
    assert cli.run_pair.call_args.kwargs["timeout_s"] == 30


def test_single_reads_requested_excerpt(app):
    """验证单会话从指定行读取最多一百行，超出文件末尾时能获知总行数。"""
    model, run = app
    agents.read_context.return_value = "\n".join(str(i) for i in range(1, 251))
    model.complete.side_effect = [
        agents.ReadExcerpt(path="qa.py", revision="after", start_line=42),
        agents.ReadExcerpt(path="qa.py", revision="after", start_line=251),
        agents.Findings(candidates=[]),
    ]
    run()
    messages = model.complete.call_args.args[0]
    excerpts = [json.loads(m["content"])["file_result"] for m in messages
                if m["role"] == "user" and "file_result" in json.loads(m["content"])]
    assert excerpts == ["\n".join(str(i) for i in range(42, 142)), "文件在第 250 行结束"]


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
    entry, = run()["candidates"]
    if correctable:
        assert entry["test"]["assertion_line"] == cli.run_pair.call_args.args[2].assertion_line == 2
    else:
        assert entry["status"] == "待验证"
        cli.run_pair.assert_not_called()


@pytest.mark.parametrize(("findings", "status"), [([], "本次未发现"), ([FINDING], "待验证")])
def test_diff_only(app, findings, status):
    """验证纯 diff 模式只报告候选，空列表和有候选时分别汇总。"""
    model, run = app
    model.complete.return_value = agents.Findings(candidates=findings)
    assert run("--mode", "diff")["status"] == status
    agents.read_context.assert_not_called()
    cli.run_pair.assert_not_called()


def test_dual_mixed(app):
    """验证独立验证会话为原候选分配用例且未验证候选优先于通过。"""
    model, run = app
    model.complete.side_effect = [
        agents.Findings(candidates=[FINDING, dict(FINDING, line=9)]),
        agents.Verification(test=TEST),
        agents.Verification(test=None),
    ]
    passed = RunResult(outcome="pass", duration_ms=1, detail="")
    cli.run_pair.return_value = (passed, passed)
    report = run("--mode", "dual")
    assert report["status"] == "待验证"
    assert [c["status"] for c in report["candidates"]] == ["本次未发现", "待验证"]
    first, second, third = model.complete.call_args_list
    assert first.args[0][0] != second.args[0][0]
    assert "qa.py" in second.args[0][1]["content"]
    assert second.args[0] is third.args[0]
    assert json.loads(third.args[0][-2]["content"])["candidate"]["line"] == 9
    cli.run_pair.assert_called_once()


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
    report = run()
    assert transport.call_count == 2
    assert [r["finish_reason"] for r in report["requests"]] == ["length", "stop"]
    assert report["requests"][0]["validation_error"] == "schema_mismatch"
    assert report["requests"][0]["invalid_fields"] == ["Findings", "ReadExcerpt"]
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
    report = run()
    assert report["status"] == "已复现"
    assert [entry["status"] for entry in report["candidates"]] == ["待验证", "已复现"]


@pytest.mark.skipif(shutil.which("docker") is None, reason="需要 Docker")
@pytest.mark.parametrize(("version", "status", "outcome"), [
    ("after_regression", "已复现", "target_assertion_failed"),
    ("after_unchanged", "本次未发现", "pass"),
    ("after_missing_dependency", "待验证", "unverified"),
])
def test_sample_pipeline(tmp_path, monkeypatch, version, status, outcome):
    """用固定的外部响应、真实 Git 和容器验证三种样例的完整证据链。"""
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
    monkeypatch.setenv("PR_TOKEN_BUDGET", "64000")
    test = {
        "source": (examples / "test_empty_retrieval.py").read_text(encoding="utf-8"),
        "node_id": "test_case.py::test_empty_retrieval_explains_why_it_cannot_answer",
        "assertion_line": 5,
    }
    reply = {"candidates": [dict(FINDING, test=test)]}
    envelope = {"choices": [{"message": {"content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 180, "completion_tokens": 90}}
    monkeypatch.setattr(agents, "urlopen", Mock(return_value=BytesIO(json.dumps(envelope).encode())))
    output = tmp_path / "report.json"
    assert cli.main(["https://github.com/owner/repo/pull/1", "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [report["before_sha"], report["after_sha"]] == commits
    assert report["status"] == status
    evidence, = report["candidates"]
    assert evidence["before"]["outcome"] == "pass" and evidence["after"]["outcome"] == outcome
    assert evidence["test"] == test
    assert (report["input_tokens"], report["output_tokens"]) == (180, 90)
