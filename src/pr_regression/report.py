from pathlib import Path

from pydantic import BaseModel, Field, computed_field

from .agents import CallReview, Candidate, Exploration, Mode, PublicScenarios, Refinement, RepairDecision, RequestDiagnostic
from .models import RunResult, Status, TestCase
from .preflight import ExecutionContext
from .source import PullRequest
from .validation import Validation


class Evidence(Candidate):
    public_scenario_id: int | None = None
    validation: Validation | None = None
    status: Status = "待验证"
    reason: str = ""
    before: RunResult | None = None
    after: RunResult | None = None
    initial_attempt: "Evidence | None" = None
    repair_decision: CallReview | RepairDecision | None = None
    proposed_test: TestCase | None = None
    execution_logs: dict[str, str] = Field(default_factory=dict)
    refinement: Refinement | None = None
    retry_error: str = ""
    exploration: Exploration | None = None
    variant_attempts: list["Evidence"] = Field(default_factory=list)

    @computed_field
    @property
    def confirmation(self) -> str | None:
        """标明严格确认发生在原始执行还是执行反馈修复之后。"""
        if self.status != "已复现":
            return None
        return "执行反馈修复后确认" if self.repair_decision and self.repair_decision.apply else "首次执行直接确认"


class Report(BaseModel):
    url: str
    mode: Mode
    image: str
    explore_related: bool = False
    repair_tests: bool = False
    status: Status = "待验证"
    reason: str = ""
    pr: PullRequest | None = None
    before_sha: str | None = None
    after_sha: str | None = None
    execution_context: ExecutionContext | None = None
    public_scenarios: PublicScenarios | None = None
    candidates: list[Evidence] = Field(default_factory=list)
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    requests: list[RequestDiagnostic] = Field(default_factory=list)

    @computed_field
    @property
    def confirmation_counts(self) -> dict[str, int]:
        """按实际用例统计确认来源，跳过双通过分支提升到顶层的重复变体。"""
        counts = {"首次执行直接确认": 0, "执行反馈修复后确认": 0}
        for entry in self.candidates:
            cases = list(entry.variant_attempts)
            if not (entry.initial_attempt and entry.variant_attempts):
                cases.append(entry)
            for case in cases:
                if case.confirmation:
                    counts[case.confirmation] += 1
        return counts

    def summarize(self) -> Status:
        """优先报告已复现行为，其次报告流程错误或尚未验证的候选。"""
        statuses = {entry.status for entry in self.candidates}
        if "已复现" in statuses:
            return "已复现"
        if self.reason or "待验证" in statuses:
            return "待验证"
        return "本次未发现"


def write_report(report: Report, path: Path) -> None:
    """在指定位置写入包含候选、运行证据和用量的 UTF-8 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
