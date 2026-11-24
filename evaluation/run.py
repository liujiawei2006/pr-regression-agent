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
from pr_regression.cli import review_snapshot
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
    args = parser.parse_args(argv)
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
               "image": args.image, "metrics": {mode: counts.model_dump() for mode, counts in metrics.items()}}
    (batch / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(batch.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(any(r.reason for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
