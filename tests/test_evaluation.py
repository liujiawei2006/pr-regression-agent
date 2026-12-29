import json
from unittest.mock import Mock

from evaluation import run
from evaluation.run import LabeledCase, summarize
from pr_regression.agents import ModelClient
from pr_regression.report import Evidence, Report
from pr_regression.source import PullRequest, RevisionPair


def test_scores_fixed_batch():
    """验证同一行为只计一次、正常 PR 误报去重、待验证标签独立且 SHA 不符时跳过。"""
    cases = [
        LabeledCase(url=f"https://github.com/example/sample/pull/{i}", before_sha="a"*40,
                    after_sha="b"*40, label=label, behaviors=behaviors)
        for i, (label, behaviors) in enumerate([
            ("regression", [{"path": "qa.py", "trigger_any": ["空检索"], "expected_any": ["资料不足"]}]),
            ("normal", []), ("unverified", []),
        ], 1)
    ]
    hit = Evidence(path="qa.py", line=4, trigger="空检索结果", expected="提示资料不足",
                   suspected="丢失提示", status="已复现")
    reports = [
        Report(url=c.url, mode="single", image="test", before_sha=c.before_sha,
               after_sha=c.after_sha, candidates=[hit, hit], duration_ms=7,
               input_tokens=8, output_tokens=2) for c in cases
    ]
    wrong_sha = reports[0].model_copy(update={"after_sha": "c"*40, "mode": "dual"})
    metrics = summarize(cases, [*reports, wrong_sha])
    single = metrics["single"]
    assert (single.detected, single.false_positives, single.reproduced) == (1, 1, 1)
    assert (single.unverified_cases, single.duration_ms, single.input_tokens, single.output_tokens) == (1, 21, 24, 6)
    assert metrics["dual"].included == 0 and metrics["dual"].excluded == 1


def test_diff_candidate_does_not_claim_reproduction():
    """验证只读 diff 提出的候选可计入检出，尚未运行的候选不计复现。"""
    case = LabeledCase(url="https://github.com/example/sample/pull/1", before_sha="a"*40,
                       after_sha="b"*40, label="regression",
                       behaviors=[{"path": "qa.py", "trigger_any": ["空"], "expected_any": ["资料不足"]}])
    report = Report(url=case.url, mode="diff", image="test", before_sha=case.before_sha,
                    after_sha=case.after_sha, candidates=[Evidence(
                        path="qa.py", line=1, trigger="空", expected="资料不足", suspected="提示缺失")])
    metrics = summarize([case], [report])["diff"]
    assert metrics.detected == 1 and metrics.reproduced == 0


def test_batch_reuses_revisions_and_resets_budget(tmp_path, monkeypatch):
    """验证各模式共用快照、预算独立，且实验开关只应用于 dual。"""
    case = LabeledCase(url="https://github.com/example/sample/pull/1", before_sha="a"*40,
                       after_sha="b"*40, label="normal")
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps([case.model_dump()]), encoding="utf-8")
    pair = RevisionPair(case.before_sha, case.after_sha, tmp_path, tmp_path, "diff")
    checkout = Mock(return_value=pair)
    monkeypatch.setattr(run, "read_pr", Mock(return_value=PullRequest("example", "sample", 1, case.before_sha, case.after_sha)))
    monkeypatch.setattr(run, "checkout_pr", checkout)
    client = ModelClient("https://model.example", "fixture", "", 64000)
    monkeypatch.setattr(run.ModelClient, "from_env", Mock(return_value=client))
    calls = []

    def review(snapshot, report, model):
        """记录固定输入并模拟消耗，下一模式须从零用量开始。"""
        assert snapshot is pair and model.input_tokens == 0 and model.budget == 64000
        model.input_tokens = 10
        report.input_tokens = 10
        calls.append(report.mode)

    monkeypatch.setattr(run, "review_snapshot", review)
    assert run.main(["--cases", str(cases_file), "--output", str(tmp_path), "--retrieve-callers",
                     "--risk-ranked-scenarios", "--check-old-expectation", "--repair-tests", "--check-trigger",
                     "--enumerate-parameter-positions"]) == 0
    batch, = tmp_path.glob("batch-*")
    raw = [Report.model_validate_json(path.read_bytes()) for path in batch.glob("001-*.json")]
    saved = json.loads((batch / "summary.json").read_bytes())
    assert calls == ["diff", "single", "dual"] and len(raw) == 3
    assert not saved["retrieve_callers"] and not any(r.retrieve_callers for r in raw)
    assert saved["structured_scenarios"] and [r.mode for r in raw if r.structured_scenarios] == ["dual"]
    assert saved["risk_ranked_scenarios"] and [r.mode for r in raw if r.risk_ranked_scenarios] == ["dual"]
    assert saved["check_old_expectation"] and [r.mode for r in raw if r.check_old_expectation] == ["dual"]
    assert saved["check_trigger"] and [r.mode for r in raw if r.check_trigger] == ["dual"]
    assert saved["repair_tests"] and [r.mode for r in raw if r.repair_tests] == ["dual"]
    assert saved["enumerate_parameter_positions"]
    assert [r.mode for r in raw if r.enumerate_parameter_positions] == ["dual"]
    assert saved["metrics"] == {mode: m.model_dump() for mode, m in summarize([case], raw).items()}
    assert all(r.input_tokens == 10 for r in raw)
    checkout.assert_called_once()
