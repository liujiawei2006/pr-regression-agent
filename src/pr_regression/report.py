from pathlib import Path

from pydantic import BaseModel, Field

from .agents import Candidate, Exploration, Mode, Refinement, RequestDiagnostic
from .models import RunResult, Status
from .source import PullRequest
from .validation import Validation


class Evidence(Candidate):
    validation: Validation | None = None
    status: Status = "待验证"
    reason: str = ""
    before: RunResult | None = None
    after: RunResult | None = None
    initial_attempt: "Evidence | None" = None
    refinement: Refinement | None = None
    retry_error: str = ""
    exploration: Exploration | None = None
    variant_attempts: list["Evidence"] = Field(default_factory=list)


class Report(BaseModel):
    url: str
    mode: Mode
    image: str
    explore_related: bool = False
    status: Status = "待验证"
    reason: str = ""
    pr: PullRequest | None = None
    before_sha: str | None = None
    after_sha: str | None = None
    candidates: list[Evidence] = Field(default_factory=list)
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    requests: list[RequestDiagnostic] = Field(default_factory=list)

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
