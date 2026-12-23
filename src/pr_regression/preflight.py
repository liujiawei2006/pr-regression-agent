import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError

from .models import TestCase
from .runner import run_pair


Version = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._+!-]{1,100}$")]
Package = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._-]{1,128}$")]


class RuntimeInfo(BaseModel):
    python: Version
    pytest: Version
    import_roots: list[Literal["/app", "/app/src", "/app/tests", "/tests"]]
    repository_tests: Literal["/app/tests"] | None
    dependencies: dict[Package, Version]
    warnings: list[str]
    errors: list[str]


class ExecutionContext(BaseModel):
    source_root: str = "/app"
    test_file: str = "/tests/test_case.py"
    writable_tmp: str = "/tmp"
    network: bool = False
    before: RuntimeInfo | None = None
    after: RuntimeInfo | None = None
    errors: list[str] = Field(default_factory=list)

    def test_input(self) -> dict:
        """仅向测试生成阶段提供已核验的环境字段，排除诊断文本与原始容器日志。"""
        return self.model_dump(exclude={"errors": True, "before": {"errors", "warnings"},
                                        "after": {"errors", "warnings"}})

    def input_bytes(self) -> int:
        """按模型请求的 JSON 编码为后续测试预留环境信息的输入开销。"""
        return len(json.dumps({"execution_context": self.test_input()}, ensure_ascii=False).encode())


def preflight(before_dir: Path, after_dir: Path, *, image: str) -> ExecutionContext:
    """用正式执行器在两版各运行一次环境探针，区分容器失败与项目依赖缺失。"""
    probe = TestCase(
        source=Path(__file__).with_name("environment_probe.py").read_text(encoding="utf-8"),
        node_id="test_case.py::test_environment",
        # 环境探针没有业务断言，不能判为目标断言失败。
        assertion_line=0,
    )
    logs = {}
    results = run_pair(before_dir, after_dir, probe, image=image, timeout_s=30, logs=logs)
    context = ExecutionContext()
    prefix = "PR_REGRESSION_ENV "
    for side, label, result in zip(("before", "after"), ("旧版", "新版"), results):
        if result.outcome != "pass":
            context.errors.append(f"{label}探针失败：{result.detail}")
            continue
        records = [line[len(prefix):] for line in logs[side].splitlines() if line.startswith(prefix)]
        if len(records) != 1:
            context.errors.append(f"{label}缺少唯一的环境记录")
            continue
        try:
            info = RuntimeInfo.model_validate_json(records[0])
        except ValidationError:
            context.errors.append(f"{label}环境记录格式错误")
            continue
        setattr(context, side, info)
        context.errors.extend(f"{label}：{error}" for error in info.errors)
    return context
