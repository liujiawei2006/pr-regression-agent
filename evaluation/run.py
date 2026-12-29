import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic
from typing import Literal
import json

from pydantic import BaseModel, Field, TypeAdapter, model_validator

from pr_regression.agents import Mode, ModelClient, ModelError
from pr_regression.cli import resolve_caller_retrieval, review_snapshot
from pr_regression.report import Evidence, Report, write_report
from pr_regression.source import SourceError, checkout_pr, read_pr

MODES: tuple[Mode, ...] = ("diff", "single", "dual")


class Behavior(BaseModel):
    path: str
    trigger_any: list[str] = Field(min_length=1)
    expected_any: list[str] = Field(min_length=1)

    def matches(self, item: Evidence) -> bool:
        """按文件、触发条件和预期行为匹配，组内的词语是同义表述。"""
        return (
            item.path.removeprefix("./") == self.path
            and any(word and word.casefold() in item.trigger.casefold() for word in self.trigger_any)
            and any(word and word.casefold() in item.expected.casefold() for word in self.expected_any)
        )


class LabeledCase(BaseModel):
    url: str
    before_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    after_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    label: Literal["regression", "normal", "unverified"]
    behaviors: list[Behavior] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_label(self):
        """要求回归标签包含可匹配的行为，避免标签缺失导致漏计。"""
        if (self.label == "regression") != bool(self.behaviors):
            raise ValueError("仅 regression 标签须列出预期行为")
        return self


class Metrics(BaseModel):
    included: int = 0
    excluded: int = 0
    failed_runs: int = 0
    detected: int = 0
    false_positives: int = 0
    reproduced: int = 0
    unverified_cases: int = 0
    unverified_reports: int = 0
    parameter_position_variants: int = 0
    parameter_position_confirmed: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def summarize(cases: list[LabeledCase], reports: list[Report]) -> dict[str, Metrics]:
    """按模式汇总固定 SHA 的报告；同一模式的一份 PR 只允许计入一次。"""
    labels = {case.url: case for case in cases}
    if len(labels) != len(cases):
        raise ValueError("标签中有重复的 PR URL")
    metrics = {mode: Metrics() for mode in MODES}
    included = set()
    for report in reports:
        totals = metrics[report.mode]
        case = labels.get(report.url)
        if not case or (case.before_sha, case.after_sha) != (report.before_sha, report.after_sha):
            totals.excluded += 1
            continue
        key = (report.mode, report.url)
        if key in included:
            raise ValueError(f"同一 PR 和模式有重复报告：{key}")
        included.add(key)
        totals.included += 1
        totals.duration_ms += report.duration_ms
        totals.input_tokens += report.input_tokens
        totals.output_tokens += report.output_tokens
        totals.unverified_reports += report.status == "待验证"
        totals.failed_runs += bool(report.reason)
        for trial in report.parameter_position_trials:
            totals.parameter_position_variants += len(trial.variants)
            totals.parameter_position_confirmed += sum(variant.status == "已复现" for variant in trial.variants)
        if case.label == "unverified":
            # 此类样例缺少可判定的真值，不作为误报或检出的依据。
            totals.unverified_cases += 1
            continue
        found, reproduced, false_alarms = set(), set(), set()
        for item in report.candidates:
            matches = [i for i, behavior in enumerate(case.behaviors) if behavior.matches(item)]
            if len(matches) > 1:
                raise ValueError(f"{case.url} 的候选命中多个标签，请细化匹配条件")
            if matches:
                found.add(matches[0])
                if item.status == "已复现":
                    reproduced.add(matches[0])
            else:
                false_alarms.add((item.path, item.trigger.strip(), item.expected.strip(), item.suspected.strip()))
        totals.detected += len(found)
        totals.reproduced += len(reproduced)
        totals.false_positives += len(false_alarms)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    """每个样例只取一次快照，保存三种模式的原始报告和同批汇总。"""
    parser = argparse.ArgumentParser(description="比较三种 PR 功能回归审查模式")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--image", default="pr-regression-test")
    parser.add_argument("--structured-scenarios", action="store_true", help="仅对 dual 使用结构化场景组合")
    parser.add_argument("--risk-ranked-scenarios", action="store_true", help="仅对 dual 启用结构化组合与五维风险排序")
    parser.add_argument("--check-old-expectation", action="store_true", help="仅对 dual 独立推导旧版预期")
    parser.add_argument("--check-trigger", action="store_true", help="仅对 dual 审核实际用例是否满足候选触发条件")
    parser.add_argument("--enumerate-parameter-positions", action="store_true", help="仅对 dual 验证空过滤参数的其他调用位置")
    parser.add_argument("--repair-tests", action="store_true", help="仅对 dual 启用执行反馈修复")
    parser.add_argument("--retrieve-callers", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.structured_scenarios |= args.risk_ranked_scenarios
    args.retrieve_callers = resolve_caller_retrieval(args.retrieve_callers)
    cases = TypeAdapter(list[LabeledCase]).validate_json(args.cases.read_bytes())
    if not cases or len({case.url for case in cases}) != len(cases):
        parser.error("批次需要至少一个样例，且 PR URL 必须唯一")
    args.output.mkdir(parents=True, exist_ok=True)
    batch = Path(mkdtemp(prefix="batch-", dir=args.output))
    (batch / "cases.json").write_text(TypeAdapter(list[LabeledCase]).dump_json(cases, indent=2).decode(), encoding="utf-8")
    try:
        config = ModelClient.from_env()
        config_error = ""
    except ModelError as error:
        config, config_error = None, str(error)
    reports = []
    for index, case in enumerate(cases, 1):
        with TemporaryDirectory(prefix="pr-eval-") as tmp:
            pr = pair = None
            reason = ""
            try:
                pr = read_pr(case.url)
                pair = checkout_pr(pr, Path(tmp))
                if (pair.before_sha, pair.after_sha) != (case.before_sha, case.after_sha):
                    reason = "SHA 与样例标签不符"
            except (SourceError, OSError) as error:
                reason = str(error)
            for mode in MODES:
                report = Report(url=case.url, pr=pr, mode=mode, image=args.image,
                                structured_scenarios=mode == "dual" and args.structured_scenarios,
                                risk_ranked_scenarios=mode == "dual" and args.risk_ranked_scenarios,
                                check_old_expectation=mode == "dual" and args.check_old_expectation,
                                check_trigger=mode == "dual" and args.check_trigger,
                                enumerate_parameter_positions=mode == "dual" and args.enumerate_parameter_positions,
                                repair_tests=mode == "dual" and args.repair_tests,
                                retrieve_callers=mode == "dual" and args.retrieve_callers,
                                before_sha=pair.before_sha if pair else None,
                                after_sha=pair.after_sha if pair else None, reason=reason or config_error)
                started = monotonic()
                if not report.reason:
                    try:
                        # 每种模式从相同总预算开始，dual 内部的两个会话共享该份额度。
                        review_snapshot(pair, report, replace(config))
                    except (ModelError, SourceError, OSError) as error:
                        report.reason = str(error)
                report.duration_ms = int((monotonic() - started) * 1000)
                report.status = report.summarize()
                write_report(report, batch / f"{index:03}-{mode}.json")
                reports.append(report)
    metrics = summarize(cases, reports)
    summary = {"model": config.name if config else None, "token_budget": config.budget if config else None,
               "image": args.image, "retrieve_callers": args.retrieve_callers,
               "structured_scenarios": args.structured_scenarios,
               "risk_ranked_scenarios": args.risk_ranked_scenarios,
               "check_old_expectation": args.check_old_expectation, "repair_tests": args.repair_tests,
               "check_trigger": args.check_trigger,
               "enumerate_parameter_positions": args.enumerate_parameter_positions,
               "metrics": {mode: counts.model_dump() for mode, counts in metrics.items()}}
    (batch / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(batch.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(any(r.reason for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
