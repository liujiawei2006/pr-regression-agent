from typing import Literal

from pydantic import BaseModel

Outcome = Literal["pass", "target_assertion_failed", "target_call_failed", "unverified"]
Status = Literal["已复现", "本次未发现", "待验证"]


class ProjectCall(BaseModel):
    span: tuple[int, int, int, int]
    callee: str
    callee_file: str
    origin_file: str
    origin_line: int


class CallFailure(BaseModel):
    test_line: int
    unexpected_keyword: str | None = None
    missing_column: str | None = None
    error_class: str | None = None
    message_sha256: str | None = None
    project_call: ProjectCall | None = None


class RunResult(BaseModel):
    outcome: Outcome
    duration_ms: int
    detail: str
    failure: CallFailure | None = None


class TestCase(BaseModel):
    source: str
    node_id: str
    assertion_line: int
